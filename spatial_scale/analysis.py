import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import mse, scores
from .projection import affine, candidates


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def stopping(q, eps):
    if eps < 0:
        raise ValueError("Tolerance must be nonnegative")
    cutoff = max(q.values()) - eps
    return next(name for name, score in q.items() if score >= cutoff)


def diagnostic(x, c, y, cells=(2, 4, 8, 16, 32), perceptual=None):
    rows, prev, labels = [], None, {}
    for name, image, steps in candidates(x, c, cells):
        row = dict(method=name, **scores(image, y, c, perceptual))
        if steps:
            inc = image - prev
            energy = float(np.mean(inc**2))
            cross = float(np.mean((c - y) * inc))
            row.update(
                iterations=max(steps),
                energy=energy,
                cross=cross,
                fit_identity_error=mse(prev, c) - row["fit_mse"] - energy,
                clean_identity_error=mse(prev, y)
                - row["clean_mse"]
                - energy
                + 2 * cross,
            )
        prev = image
        labels[name] = row["psnr"]
        rows.append(row)
    rows.append(dict(method="affine", **scores(affine(x, c), y, c, perceptual)))
    return rows, {
        f"stop_{eps:.3f}": stopping(labels, eps)
        for eps in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)
    }


def paired_summary(records, left, right, draws=10000, seed=17011):
    """Paired dB gain: mean views within scene; draw scenes within each weather."""
    by_view = defaultdict(dict)
    for r in records:
        by_view[r["weather"], r["scene"], r["id"]][r["method"]] = float(r["psnr"])
    groups = defaultdict(lambda: defaultdict(list))
    for (weather, scene, _), values in by_view.items():
        groups[weather][scene].append(values[left] - values[right])
    rng = np.random.default_rng(seed)
    intervals = []
    result = {}
    for weather, scenes in sorted(groups.items()):
        means = np.array([np.mean(scenes[s]) for s in sorted(scenes)])
        boot = rng.choice(means, (draws, len(means)), replace=True).mean(1)
        intervals.append(boot)
        result[weather] = {
            "scenes": len(means),
            "gain": float(means.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    result["macro"] = {
        "gain": float(np.mean([v["gain"] for v in result.values()])),
        "ci95": np.quantile(np.mean(intervals, axis=0), [0.025, 0.975]).tolist(),
    }
    return result


def cases(rows):
    pool = defaultdict(dict)
    for r in rows:
        pool[r["weather"], r["id"]][r["method"]] = r["psnr"]
    groups = defaultdict(list)
    for (weather, sample), scores_ in pool.items():
        groups[weather].append((scores_["C"] - scores_["F"], sample))
    result = []
    for weather, values in groups.items():
        values.sort()
        for name, entry in [
            (f"P{int(p * 100)}", values[int(np.ceil(p * len(values))) - 1])
            for p in (0.1, 0.5, 0.9)
        ] + [("nearest_zero", min(values, key=lambda p: abs(p[0])))]:
            result.append(
                {"weather": weather, "case": name, "id": entry[1], "gain": entry[0]}
            )
    return result
