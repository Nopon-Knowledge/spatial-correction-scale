"""Offline analysis, synthetic fixtures and restoration from trained checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .analysis import cases, diagnostic, paired_summary, write_rows
from .data import load_manifest, numeric_image, pair, subset, tensor
from .deploy import ACTIONS, route, selector_input
from .metrics import alex_lpips, scores
from .training import load_gate, load_heads, load_selector, load_teacher


def hwc(v):
    return v[0].detach().float().cpu().permute(1, 2, 0).numpy()


@torch.inference_mode()
def evaluate(a):
    rows = subset(load_manifest(a.manifest), a.split)
    a.output.mkdir(parents=True, exist_ok=True)
    model = load_teacher(a.checkpoint, a.device)[0] if a.checkpoint else None
    perceptual = alex_lpips() if a.lpips else None
    long, labels = [], []
    for i, row in enumerate(rows):
        x, y = pair(row)
        extra = []
        if model is not None:
            v = tensor(x)[None].to(a.device)
            init, _ = model.preliminary(v)
            if model.correction is None:
                raise ValueError("For scale analysis provide a B2 checkpoint")
            y0 = hwc(init)
            if hasattr(model.correction, "fields"):
                gain, bias = model.correction.fields(v, init)
                c = hwc(gain * init + bias)
                avg = hwc(
                    gain.mean((2, 3), keepdim=True) * init
                    + bias.mean((2, 3), keepdim=True)
                )
                extra.append(
                    dict(method="mean_coefficients", **scores(avg, y, c, perceptual))
                )
            else:
                c = hwc(model.correction(v, init))
        else:
            if not all(row.get(key) for key in ("y0", "c")):
                raise ValueError(
                    "Provide --checkpoint or floating HWC .npy endpoints y0,c"
                )
            if any(row[key].suffix.lower() != ".npy" for key in ("y0", "c")):
                raise ValueError(
                    "Diagnostic endpoints must be unquantized floating .npy files"
                )
            y0, c = [numeric_image(row[key]) for key in ("y0", "c")]
        if y0.shape != y.shape or c.shape != y.shape:
            raise ValueError(f"Endpoint shape mismatch at {row['id']}")
        meta = {k: row[k] for k in ("id", "weather", "scene")}
        report, stop = diagnostic(
            y0.astype(float), c.astype(float), y.astype(float), a.cells, perceptual
        )
        long.extend({**meta, **r} for r in report + extra)
        labels.append({**meta, **stop})
        print(f"[{i + 1}/{len(rows)}] {row['id']} {stop['stop_0.020']}", flush=True)
    write_rows(a.output / "per_view.csv", long)
    write_rows(a.output / "stopping.csv", labels)
    write_rows(a.output / "cases.csv", cases(long))
    contrasts = [("C", "F"), ("C", "skip")] + [(f"S{k}", "F") for k in a.cells]
    if 16 in a.cells and 4 in a.cells:
        contrasts.append(("S16", "S4"))
    summary = {f"{l}-{r}": paired_summary(long, l, r) for l, r in contrasts}
    (a.output / "paired.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


@torch.inference_mode()
def predict(a):
    teacher_actions = ("B0", "B2", "Restormer", "PromptIR", "LocalLUT")
    name = a.action if a.action in teacher_actions else "B2"
    model, parent = load_teacher(a.run / (name + ".pt"), a.device)
    x = tensor(numeric_image(a.input))[None].to(a.device)
    action = a.action
    if action == "routed":
        heads, ids = load_heads(a.run, a.device, parent)
        selector, threshold, tie = load_selector(a.run, a.device, ids)
        out, choice = route(model, heads, selector, x, threshold, tie)
        action = ACTIONS[choice.item()]
    elif action == "gate":
        heads, ids = load_heads(a.run, a.device, parent)
        gate = load_gate(a.run, a.device, ids[-1])
        y0, feat = model.preliminary(x)
        alpha = gate(*selector_input(x, y0)).sigmoid()[:, :, None, None]
        out = torch.lerp(y0, heads["D32"](y0, feat), alpha)
    elif action in teacher_actions:
        out = model(x)[1]
    else:
        y0, feat = model.preliminary(x)
        out = y0
        if action != "skip":
            from .deploy import CorrectionHead

            ck = torch.load(
                a.run / (action + ".pt"), weights_only=True, map_location="cpu"
            )
            if ck["parent"] != parent or ck["action"] != action:
                raise ValueError("Mismatched fixed head")
            head = CorrectionHead(action).to(a.device).eval()
            head.load_state_dict(ck["weights"])
            out = head(y0, feat)
    image = hwc(out)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.suffix.lower() == ".npy":
        np.save(a.output, image)
    elif a.output.suffix.lower() == ".png":
        Image.fromarray((image.clip(0, 1) * 255).round().astype("uint8")).save(a.output)
    else:
        raise ValueError("Use .npy for raw output or .png for display")
    print(f"{action} -> {a.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("example")
    demo.add_argument("folder", type=Path)
    demo.add_argument("--size", type=int, default=80)
    ev = sub.add_parser("evaluate")
    ev.add_argument("manifest", type=Path)
    ev.add_argument("output", type=Path)
    ev.add_argument("--checkpoint", type=Path)
    ev.add_argument("--cells", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    ev.add_argument("--split", default="test")
    ev.add_argument("--lpips", action="store_true")
    infer = sub.add_parser("restore")
    infer.add_argument("input", type=Path)
    infer.add_argument("output", type=Path)
    infer.add_argument("run", type=Path)
    infer.add_argument(
        "--action",
        choices=(
            "B0",
            "B2",
            "Restormer",
            "PromptIR",
            "LocalLUT",
            *ACTIONS,
            "routed",
            "gate",
        ),
        default="B2",
    )
    for parser in (ev, infer):
        parser.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    a = p.parse_args()
    if a.cmd == "example":
        from .example import synthetic_dataset

        print(synthetic_dataset(a.folder, a.size))
    elif a.cmd == "evaluate":
        if a.cells != sorted(set(a.cells)) or any(
            k not in (2, 4, 8, 16, 32) for k in a.cells
        ):
            p.error("--cells must be an increasing subset of 2 4 8 16 32")
        evaluate(a)
    else:
        predict(a)


if __name__ == "__main__":
    main()
