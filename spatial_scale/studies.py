"""Pixel controls, controlled haze interventions, local readouts and deployment policies."""

import argparse
import json
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .analysis import paired_summary, write_rows
from .capacity import held_out
from .cli import hwc
from .data import load_manifest, numeric_image, pair, subset, tensor
from .deploy import ACTIONS, choose, resize, route, selector_input
from .fog import placements, rank_field, scatter, transmission
from .metrics import alex_lpips, luminance, mse, psnr, scores
from .projection import affine, candidates
from .training import load_gate, load_heads, load_selector, load_teacher


def endpoints(x, row, model, device):
    if model is None:
        out = []
        for k in ("y0", "c"):
            if not row.get(k) or row[k].suffix.lower() != ".npy":
                raise ValueError(
                    "Provide a B2 run or unquantized y0,c .npy endpoint paths"
                )
            out.append(numeric_image(row[k]).astype(float))
    else:
        a, b, _ = model(tensor(x)[None].to(device))
        out = [hwc(a).astype(float), hwc(b).astype(float)]
    if any(img.shape != x.shape for img in out):
        raise ValueError("Diagnostic endpoints must match input shape")
    return out


def patch_values(images, top, left, tile):
    cells = []
    for i in range(3):
        for j in range(3):
            yy, xx = top + i * tile, left + j * tile
            if yy + tile > images["Y"].shape[0] or xx + tile > images["Y"].shape[1]:
                raise ValueError("Readout outside image; specify --top, --left, --tile")
            values = {}
            error_luma = {}
            for name, image in images.items():
                roi = image[yy : yy + tile, xx : xx + tile]
                pixels = luminance(roi) * 255
                values[name] = pixels.mean()
                if name in ("F", "C", "Y"):
                    error_luma[name] = pixels
            pixel_gain = np.mean(
                np.abs(error_luma["F"] - error_luma["Y"])
                - np.abs(error_luma["C"] - error_luma["Y"])
            )
            gain = abs(values["F"] - values["Y"]) - abs(values["C"] - values["Y"])
            cells.append(
                dict(
                    row=i,
                    col=j,
                    top=yy,
                    left=xx,
                    **values,
                    abs_mean_error_drop=gain,
                    pixel_mae_drop=pixel_gain,
                )
            )
    return cells


def pixel_study(a, rows, model, metric):
    records = []
    for row in rows:
        x, y = pair(row)
        y0, c = endpoints(x, row, model, a.device)
        meta = {k: row[k] for k in ("scene", "id", "weather")}
        if a.study == "capacity":
            images, dfs = held_out(y0, c, a.probes)
            for name, image in images.items():
                records.append(
                    dict(
                        **meta,
                        method=name,
                        **scores(image, y, c, metric),
                        df=dfs.get(name),
                    )
                )
        else:
            images = {n: im for n, im, _ in candidates(y0, c, (4, 16))}
            images.update(X=x, Y=y)
            records.extend(
                [{**meta, **r} for r in patch_values(images, a.top, a.left, a.tile)]
            )
    write_rows(a.output / (a.study + ".csv"), records)


def paired_ci(scene_effects):
    values = np.array([np.mean(v) for v in scene_effects.values()])
    draws = np.random.default_rng(17011).choice(values, (10000, len(values))).mean(1)
    return {
        "scenes": len(values),
        "gain": values.mean(),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def fog_study(a, rows, model, metric):
    if len({r["scene"] for r in rows}) != len(rows):
        raise ValueError(
            "Controlled haze requires one independent clean base per scene"
        )
    records, displaced, effects = [], [], defaultdict(list)
    for row in rows:
        clean = numeric_image(row["y"]).astype(float)
        depth = np.load(row["depth"], allow_pickle=False) if a.depth else None
        lengths = (a.lengths[0], a.lengths[-1]) if a.depth else a.lengths
        for realization in (1729, 4093):
            seed = zlib.crc32(row["scene"].encode(), realization)
            field = {
                length: rank_field(clean.shape[:2], length, seed, depth)
                for length in lengths
            }
            gains = {}
            for amp in (0.1,) if a.depth else (0.0, 0.05, 0.10, 0.15):
                for length in lengths if amp else (0,):
                    ranks, measured = field[length] if amp else (None, None)
                    t = transmission(clean.shape[:2], amp, ranks)
                    x = scatter(clean, t)
                    y0, c = endpoints(x, row, model, a.device)
                    stages = {n: im for n, im, _ in candidates(y0, c, (4, 16))}
                    stages["affine"] = affine(y0, c)
                    meta = {
                        "scene": row["scene"],
                        "id": row["id"],
                        "seed": realization,
                        "amplitude": amp,
                        "length": length,
                        "measured_length": measured,
                        "mean_t": t.mean(),
                        "sd_t": t.std(),
                    }
                    for name, im in stages.items():
                        records.append(
                            dict(**meta, method=name, **scores(im, clean, c, metric))
                        )
                    gain = psnr(stages["S16"], clean) - psnr(stages["S4"], clean)
                    if amp == 0.1:
                        gains[length] = gain
                        if not a.depth and length in (lengths[0], lengths[-1]):
                            for name, out in placements(
                                y0, stages["S4"], stages["S16"], seed, a.block, a.shift
                            ):
                                displaced.append(
                                    dict(
                                        **meta,
                                        method=name,
                                        energy=mse(out, stages["S4"]),
                                        **scores(out, clean, c, metric),
                                    )
                                )
            effects[row["scene"]].append(gains[lengths[0]] - gains[lengths[-1]])
        print(f"completed {row['scene']}", flush=True)
    write_rows(a.output / "haze_conditions.csv", records)
    if displaced:
        write_rows(a.output / "placement.csv", displaced)
    (a.output / "haze_contrast.json").write_text(
        json.dumps(paired_ci(effects), indent=2)
    )


def policy_study(a, rows, model, parent, metric):
    heads, ids = load_heads(a.run, a.device, parent)
    net, threshold, tie = load_selector(a.run, a.device, ids)
    gate = load_gate(a.run, a.device, ids[-1]) if (a.run / "gate.pt").exists() else None
    records, choices = [], []
    for row in rows:
        x, y = pair(row)
        v = tensor(x)[None].to(a.device)
        initial, features = model.preliminary(v)
        c = hwc(model.correction(v, initial))
        outputs = {"skip": hwc(initial)}
        for name in ACTIONS[1:]:
            outputs[name] = hwc(heads[name](initial, features))
        choice = ACTIONS[
            choose(net(*selector_input(v, initial)), threshold, tie).item()
        ]
        oracle = max(ACTIONS, key=lambda n: psnr(outputs[n], y))
        if gate is not None:
            alpha = gate(*selector_input(v, initial)).sigmoid().item()
            outputs["gate"] = outputs["skip"] + alpha * (
                outputs["D32"] - outputs["skip"]
            )
        outputs.update(selected=outputs[choice], oracle=outputs[oracle], C=c)
        from .projection import fit_curve

        outputs["F"] = fit_curve(outputs["skip"], c)
        meta = {k: row[k] for k in ("id", "scene", "weather")}
        fixed = psnr(outputs["D16"], y)
        selected = psnr(outputs[choice], y)
        fscore = psnr(outputs["F"], y)
        choices.append(
            dict(
                **meta,
                action=choice,
                best=oracle,
                regret=psnr(outputs[oracle], y) - selected,
                loss_vs_D16=fixed - selected,
                severe_loss=fixed - selected > 0.10,
                full_harmed=psnr(c, y) < fscore - 0.005,
                routed_harmed=selected < fscore - 0.005,
            )
        )
        for name, im in outputs.items():
            records.append(
                dict(**meta, method=name, **scores(im.astype(float), y, c, metric))
            )
    write_rows(a.output / "policies.csv", records)
    write_rows(a.output / "decisions.csv", choices)
    (a.output / "routing_ci.json").write_text(
        json.dumps(paired_summary(records, "selected", "D16"), indent=2)
    )


def profile(a, rows, model, parent):
    heads, ids = load_heads(a.run, a.device, parent)
    net, threshold, tie = load_selector(a.run, a.device, ids)
    cuda = torch.device(a.device).type == "cuda"
    if a.precision == "fp16" and not cuda:
        raise ValueError("FP16 timing requires CUDA")
    samples = []
    for r in rows:
        v = tensor(numeric_image(r["x"]))[None]
        samples.append(resize(v, (a.size, a.size)) if a.size else v)

    def run(mode, v):
        if mode == "routed":
            return route(model, heads, net, v, threshold, tie)[0]
        initial, feat = model.preliminary(v)
        if mode == "all":
            return [heads[n](initial, feat) for n in ACTIONS[1:]]
        if mode == "skip":
            return initial
        return heads[mode](initial, feat)

    records = []
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    modes = ("skip", "D16", "D32", "routed", "all")

    def execute(mode, v):
        result = run(mode, v)
        if isinstance(result, list):
            return [value.clamp(0, 1) for value in result]
        return result.clamp(0, 1)

    with torch.autocast("cuda", enabled=a.precision == "fp16", dtype=torch.float16):
        for mode in modes:
            for step in range(a.warmup):
                execute(mode, samples[step % len(samples)].to(a.device))
        for rep in range(a.rounds):
            for mode in modes:
                times, peaks = [], []
                for sample in samples:
                    v = sample.to(a.device)
                    if cuda:
                        torch.cuda.synchronize(v.device)
                        torch.cuda.reset_peak_memory_stats(v.device)
                        start, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        start.record(torch.cuda.current_stream(v.device))
                        execute(mode, v)
                        end.record(torch.cuda.current_stream(v.device))
                        end.synchronize()
                        times.append(start.elapsed_time(end))
                    else:
                        tick = time.perf_counter()
                        execute(mode, v)
                        times.append(1000 * (time.perf_counter() - tick))
                    if cuda:
                        peaks.append(torch.cuda.max_memory_allocated(v.device) / 2**30)
                records.append(
                    {
                        "method": mode,
                        "round": rep + 1,
                        "views": len(times),
                        "mean_ms": np.mean(times),
                        "peak_GiB": max(peaks) if peaks else None,
                        "precision": a.precision,
                        "device": torch.cuda.get_device_name(a.device)
                        if cuda
                        else "CPU",
                    }
                )
    write_rows(a.output / "timing.csv", records)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "study", choices=("capacity", "haze", "patch", "policies", "profile")
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", default="test")
    p.add_argument("--id", help="Restrict to one view (e.g. a selected local readout)")
    p.add_argument("--lpips", action="store_true")
    p.add_argument(
        "--depth", action="store_true", help="Use depth .npy field from manifest"
    )
    p.add_argument("--lengths", nargs=3, type=int, default=(16, 64, 128))
    for name, default in (
        ("probes", 0),
        ("top", 0),
        ("left", 0),
        ("tile", 32),
        ("block", 32),
        ("shift", 64),
        ("warmup", 100),
        ("rounds", 5),
        ("size", 0),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    a = p.parse_args()
    if a.study in ("haze", "policies", "profile") and a.run is None:
        p.error("--run is required for this study")
    if (
        min(a.tile, a.block, a.rounds, *a.lengths) < 1
        or min(a.probes, a.top, a.left, a.warmup, a.size) < 0
    ):
        p.error("Invalid dimensions or repeats")
    if list(a.lengths) != sorted(set(a.lengths)):
        p.error("Use three increasing lengths")
    rows = subset(load_manifest(a.manifest), a.split)
    if a.id:
        rows = [r for r in rows if r["id"] == a.id]
        if not rows:
            p.error("View absent from split")
    a.output.mkdir(parents=True, exist_ok=True)
    model, parent = load_teacher(a.run / "B2.pt", a.device) if a.run else (None, None)
    metric = alex_lpips() if a.lpips else None
    if a.study == "haze":
        fog_study(a, rows, model, metric)
    elif a.study == "policies":
        policy_study(a, rows, model, parent, metric)
    elif a.study == "profile":
        profile(a, rows, model, parent)
    else:
        pixel_study(a, rows, model, metric)


if __name__ == "__main__":
    main()
