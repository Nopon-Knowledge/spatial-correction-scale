"""Training entry points. Only validation images participate in checkpoint selection."""

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from .data import WEATHER, batches, load_manifest, pair, seed_all, subset, tensor
from .deploy import (
    ACTIONS,
    CorrectionHead,
    Selector,
    choose,
    head_loss,
    selector_input,
    view_psnr,
)
from .model import ContrastiveQueue, Restoration


def save(path, payload):
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_teacher(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    from .transfer import make_teacher

    model = make_teacher(ck["architecture"])
    model.load_state_dict(ck["weights"])
    return model.to(device).eval(), ck["id"]


def load_heads(folder, device, backbone_id):
    heads, ids = {}, []
    for name in ACTIONS[1:]:
        ck = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        if ck["parent"] != backbone_id or ck["action"] != name:
            raise ValueError(f"Incompatible {name} and backbone checkpoints")
        head = CorrectionHead(name)
        head.load_state_dict(ck["weights"])
        heads[name] = head.to(device).eval()
        ids.append(ck["id"])
    return heads, ids


def load_selector(folder, device, head_ids):
    ck = torch.load(folder / "selector.pt", map_location="cpu", weights_only=True)
    if ck["parents"] != head_ids:
        raise ValueError("Selector was trained with different heads")
    net = Selector()
    net.load_state_dict(ck["weights"])
    return net.to(device).eval(), ck["threshold"], ck["tie"]


@torch.no_grad()
def validate(rows, device, predict):
    by_weather = defaultdict(list)
    for row in rows:
        x, y = (tensor(a)[None].to(device) for a in pair(row))
        by_weather[row["weather"]].append(view_psnr(predict(x), y).item())
    return float(np.mean([np.mean(v) for v in by_weather.values()]))


def cosine(step, steps, start, end):
    return end + (start - end) * (1 + math.cos(math.pi * step / max(steps - 1, 1))) / 2


def train_backbone(a, train, val):
    spec = {
        "variant": a.stage,
        "width": a.width,
        "groups": a.groups,
        "blocks": a.blocks,
    }
    model = Restoration(**spec).to(a.device)
    contrast = ContrastiveQueue(model.encoder, a.batch).to(a.device)
    pool = batches(train, a.batch, a.crop, random.Random(a.seed))
    best = -math.inf
    for phase, n in (("encoder", a.pretrain), ("joint", a.steps)):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        for step in range(n):
            lr = (
                (1e-3 if step < 0.6 * n else 1e-4)
                if phase == "encoder"
                else cosine(step, n, 1e-4, 1e-6)
            )
            optimizer.param_groups[0]["lr"] = lr
            x, y, key = (v.to(a.device) for v in next(pool))
            z, features = model.encoder(x)
            g, severity, maps = model.states(z, features)
            residual = (x - y).abs().mean(1, keepdim=True)
            local_loss = (
                sum(
                    F.l1_loss(m, F.adaptive_avg_pool2d(residual, m.shape[-2:]))
                    for m in maps
                )
                / 3
            )
            state_loss = 0.5 * (local_loss + F.l1_loss(severity, residual.mean((2, 3))))
            contrast_loss = contrast(model.encoder, z, key)
            if phase == "encoder":
                loss = state_loss + contrast_loss
            else:
                y0, _ = model.reconstruct(x, g)
                pred = model.correction(x, y0) if model.correction else y0
                loss = F.l1_loss(pred, y) + state_loss + 0.1 * contrast_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if phase == "joint" and (
                (step + 1) % a.validate_every == 0 or step + 1 == n
            ):
                model.eval()
                score = validate(val, a.device, lambda x: model(x)[1])
                print(
                    f"{a.stage} step {step + 1} validation macro {score:.5f}",
                    flush=True,
                )
                if score > best:
                    save(
                        a.run / (a.stage + ".pt"),
                        {
                            "architecture": spec,
                            "weights": model.state_dict(),
                            "step": step + 1,
                            "macro": score,
                            "seed": a.seed,
                            "id": uuid4().hex,
                        },
                    )
                    best = score
                model.train()


def train_head(a, train, val, model, parent):
    head = CorrectionHead(a.stage).to(a.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    pool = batches(train, a.batch, a.crop, random.Random(a.seed))
    best = -math.inf
    warmup = min(1000, a.steps // 2)
    for step in range(a.steps):
        lr = (
            2e-4 * (step + 1) / max(warmup, 1)
            if step < warmup
            else cosine(step - warmup, a.steps - warmup, 2e-4, 2e-6)
        )
        optimizer.param_groups[0]["lr"] = lr
        x, y, _ = next(pool)
        with torch.no_grad():
            y0, features = model.preliminary(x.to(a.device))
        loss = head_loss(head(y0, features), y.to(a.device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % a.validate_every == 0 or step + 1 == a.steps:
            score = validate(val, a.device, lambda x: head(*model.preliminary(x)))
            print(f"{a.stage} step {step + 1} validation macro {score:.5f}", flush=True)
            if score > best:
                save(
                    a.run / (a.stage + ".pt"),
                    {
                        "action": a.stage,
                        "parent": parent,
                        "id": uuid4().hex,
                        "weights": head.state_dict(),
                        "seed": a.seed,
                        "step": step + 1,
                        "macro": score,
                    },
                )
                best = score


@torch.no_grad()
def router_examples(rows, device, model, heads):
    thumbs, stats, scores = [], [], []
    for row in rows:
        x, y = (tensor(z)[None].to(device) for z in pair(row))
        y0, feat = model.preliminary(x)
        thumb, stat = selector_input(x, y0)
        score = torch.stack(
            [view_psnr(y0, y)]
            + [view_psnr(heads[n](y0, feat), y) for n in ACTIONS[1:]],
            1,
        )
        if not torch.isfinite(score).all():
            raise ValueError(f"Nonfinite routing target at {row['id']}")
        thumbs.append(thumb.cpu())
        stats.append(stat.cpu())
        scores.append(score.cpu())
    return torch.cat(thumbs), torch.cat(stats), torch.cat(scores)


def train_selector(a, train, val, model, parent):
    heads, ids = load_heads(a.run, a.device, parent)
    thumb, stat, score = router_examples(train, a.device, model, heads)
    vt, vs, vq = router_examples(val, a.device, model, heads)
    net = Selector().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(a.seed)
    train_idx = [np.flatnonzero([r["weather"] == w for r in train]) for w in WEATHER]
    val_idx = [np.flatnonzero([r["weather"] == w for r in val]) for w in WEATHER]
    best = -math.inf
    for step in range(a.steps):
        idx = np.concatenate([rng.choice(g, a.batch // 3) for g in train_idx])
        gains = net(thumb[idx].to(a.device), stat[idx].to(a.device))
        loss = F.huber_loss(
            gains, (score[idx] - score[idx, :1]).to(a.device), delta=0.05
        )
        opt.param_groups[0]["lr"] = cosine(step, a.steps, 3e-4, 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % a.validate_every == 0 or step + 1 == a.steps:
            with torch.no_grad():
                predictions = torch.cat(
                    [
                        net(t.to(a.device), s.to(a.device)).cpu()
                        for t, s in zip(vt.split(48), vs.split(48))
                    ]
                )
                for threshold in (0.0, 0.010, 0.020):
                    choice = choose(predictions, threshold)
                    q = vq[torch.arange(len(val)), choice]
                    macro = np.mean([q[g].mean().item() for g in val_idx])
                    if macro > best:
                        save(
                            a.run / "selector.pt",
                            {
                                "parents": ids,
                                "weights": net.state_dict(),
                                "step": step + 1,
                                "threshold": threshold,
                                "tie": 0.005,
                                "macro": float(macro),
                                "seed": a.seed,
                            },
                        )
                        best = macro
            print(
                f"selector step {step + 1} best validation macro {best:.5f}", flush=True
            )


def load_gate(folder, device, d32_id):
    ck = torch.load(folder / "gate.pt", map_location="cpu", weights_only=True)
    if ck["parent"] != d32_id:
        raise ValueError("Gate was trained with a different D32")
    gate = Selector(outputs=1)
    gate.load_state_dict(ck["weights"])
    return gate.to(device).eval()


def train_gate(a, train, val, model, parent):
    heads, ids = load_heads(a.run, a.device, parent)
    head = heads["D32"]
    net = Selector(outputs=1).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    bank = []
    # The manuscript does not specify a scalar target. Supervise the gate with
    # the highest clean-reference PSNR on a fixed training-only strength grid.
    with torch.no_grad():
        for row in train:
            x, y = (tensor(z)[None].to(a.device) for z in pair(row))
            y0, feat = model.preliminary(x)
            delta = head(y0, feat) - y0
            t, s = selector_input(x, y0)
            levels = torch.linspace(0, 1, 65, device=a.device)
            quality = torch.stack(
                [view_psnr(y0 + alpha * delta, y) for alpha in levels]
            )
            bank.append(
                (t.cpu(), s.cpu(), levels[quality.argmax()].reshape(1, 1).cpu())
            )
    thumb, stat, label = [torch.cat(column) for column in zip(*bank)]
    groups = [np.flatnonzero([r["weather"] == w for r in train]) for w in WEATHER]
    rng = np.random.default_rng(a.seed)
    best = -math.inf

    def prediction(x):
        y0, feat = model.preliminary(x)
        alpha = net(*selector_input(x, y0)).sigmoid()[:, :, None, None]
        return y0 + alpha * (head(y0, feat) - y0)

    for step in range(a.steps):
        idx = np.concatenate([rng.choice(g, a.batch // 3) for g in groups])
        alpha = net(thumb[idx].to(a.device), stat[idx].to(a.device)).sigmoid()
        loss = F.huber_loss(alpha, label[idx].to(a.device), delta=0.05)
        opt.param_groups[0]["lr"] = cosine(step, a.steps, 3e-4, 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % a.validate_every == 0 or step + 1 == a.steps:
            score = validate(val, a.device, prediction)
            if score > best:
                save(
                    a.run / "gate.pt",
                    {
                        "weights": net.state_dict(),
                        "parent": ids[-1],
                        "seed": a.seed,
                        "step": step + 1,
                        "macro": score,
                    },
                )
                best = score
            print(f"gate step {step + 1} validation macro {score:.5f}", flush=True)


def train_alternative(a, train, val):
    from .transfer import LocalLUT, TransformerTeacher

    if a.stage == "LocalLUT":
        model, parent = load_teacher(a.run / "B2.pt", a.device)
        base = torch.load(a.run / "B2.pt", map_location="cpu", weights_only=True)
        spec = {**base["architecture"], "variant": "LocalLUT"}
        model.requires_grad_(False)
        model.correction = LocalLUT().to(a.device)
    else:
        spec = {"variant": a.stage, "width": a.width, "blocks": a.blocks}
        model = TransformerTeacher(**spec).to(a.device)
        parent = None
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    pool = batches(train, a.batch, a.crop, random.Random(a.seed))
    best = -math.inf
    for step in range(a.steps):
        x, y, _ = next(pool)
        loss = F.l1_loss(model(x.to(a.device))[1], y.to(a.device))
        opt.param_groups[0]["lr"] = cosine(step, a.steps, 1e-4, 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % a.validate_every == 0 or step + 1 == a.steps:
            model.eval()
            score = validate(val, a.device, lambda x: model(x)[1])
            if score > best:
                save(
                    a.run / (a.stage + ".pt"),
                    {
                        "architecture": spec,
                        "weights": model.state_dict(),
                        "id": uuid4().hex,
                        "parent": parent,
                        "step": step + 1,
                        "macro": score,
                        "seed": a.seed,
                    },
                )
                best = score
            if a.stage != "LocalLUT":
                model.train()
            print(f"{a.stage} step {step + 1} validation macro {score:.5f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "B0",
            "B2",
            "Restormer",
            "PromptIR",
            "LocalLUT",
            *ACTIONS[1:],
            "selector",
            "gate",
        ),
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for arg, default in (
        ("seed", 101),
        ("width", None),
        ("groups", 5),
        ("blocks", None),
        ("crop", 256),
        ("pretrain", 8000),
        ("steps", None),
        ("batch", None),
        ("validate-every", None),
    ):
        p.add_argument("--" + arg, type=int, default=default)
    a = p.parse_args()
    transformer = a.stage in ("Restormer", "PromptIR")
    a.width = (32 if transformer else 64) if a.width is None else a.width
    a.blocks = (2 if transformer else 5) if a.blocks is None else a.blocks
    selector = a.stage in ("selector", "gate")
    a.batch = (48 if selector else 12) if a.batch is None else a.batch
    a.steps = (20000 if selector else 60000) if a.steps is None else a.steps
    a.validate_every = (
        (500 if selector else 2000) if a.validate_every is None else a.validate_every
    )
    if (
        min(a.steps, a.batch, a.validate_every, a.width, a.groups, a.blocks) < 1
        or a.batch % 3
        or a.crop < 11
        or a.pretrain < 0
    ):
        p.error("Invalid training dimensions or schedule")
    seed_all(a.seed)
    rows = load_manifest(a.manifest)
    train, val = subset(rows, "train"), subset(rows, "val")
    if any({r["weather"] for r in part} != set(WEATHER) for part in (train, val)):
        p.error("Each training/validation split requires rain, haze, snow")
    a.run.mkdir(parents=True, exist_ok=True)
    details = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    details.update(
        torch_version=str(torch.__version__),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        train_views=len(train),
        validation_views=len(val),
    )
    if transformer or a.stage == "LocalLUT":
        train_alternative(a, train, val)
    elif a.stage in ("B0", "B2"):
        train_backbone(a, train, val)
    else:
        model, parent = load_teacher(a.run / "B2.pt", a.device)
        model.requires_grad_(False)
        if a.stage == "gate":
            train_gate(a, train, val, model, parent)
        elif selector:
            train_selector(a, train, val, model, parent)
        else:
            train_head(a, train, val, model, parent)
    (a.run / (a.stage + ".json")).write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
