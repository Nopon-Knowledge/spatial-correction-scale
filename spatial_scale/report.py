"""Aggregate fresh per-view scores, and paired t intervals over training seeds."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .analysis import write_rows


def read_scores(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            key = tuple(r[k] for k in ("id", "scene", "weather", "method"))
            if key in rows:
                raise ValueError(f"Duplicate entry {key} in {path}")
            rows[key] = r
    if not rows:
        raise ValueError(f"Empty score file: {path}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="One per_view.csv or policies.csv per distinct seed",
    )
    p.add_argument("--contrast", nargs=2, default=("S16", "S4"))
    a = p.parse_args()
    if len({path.resolve() for path in a.runs}) != len(a.runs):
        p.error("Duplicate run file")
    per_seed, all_groups, expected = [], [], None
    for path in a.runs:
        scores = read_scores(path)
        if expected is not None and scores.keys() != expected:
            raise ValueError(
                "All seeds must cover the same views, scenes, weather groups and methods"
            )
        expected = scores.keys()
        groups = defaultdict(list)
        for (_, _, weather, method), row in scores.items():
            groups[weather, method].append(row)
        summary = {}
        for (weather, method), rows in groups.items():
            metrics = {
                k: float(np.mean([float(r[k]) for r in rows]))
                for k in ("psnr", "ssim", "fit_mse", "clean_mse", "delta_e76", "lpips")
                if rows[0].get(k)
            }
            summary[weather, method] = metrics
            all_groups.append(
                dict(
                    run=str(path),
                    weather=weather,
                    method=method,
                    views=len(rows),
                    **metrics,
                )
            )
        methods = sorted({method for weather, method in summary})
        macro = {}
        for method in methods:
            subset = [m for (w, n), m in summary.items() if n == method]
            macro[method] = {k: np.mean([m[k] for m in subset]) for k in subset[0]}
            all_groups.append(
                dict(run=str(path), weather="macro", method=method, **macro[method])
            )
        left, right = a.contrast
        per_seed.append(macro[left]["psnr"] - macro[right]["psnr"])
    a.output.mkdir(parents=True, exist_ok=True)
    write_rows(a.output / "quality_by_weather.csv", all_groups)
    if len(per_seed) > 1:
        mean = np.mean(per_seed)
        half = (
            np.std(per_seed, ddof=1)
            / np.sqrt(len(per_seed))
            * t.ppf(0.975, len(per_seed) - 1)
        )
        write_rows(
            a.output / "paired_seed_ci.csv",
            [
                {
                    "left": left,
                    "right": right,
                    "seeds": len(per_seed),
                    "mean_gain": mean,
                    "lower": mean - half,
                    "upper": mean + half,
                }
            ],
        )


if __name__ == "__main__":
    main()
