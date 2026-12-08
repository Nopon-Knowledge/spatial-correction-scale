"""Build a small, explicitly synthetic paired cohort for functional checks."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import WEATHER


def synthetic_dataset(folder, side=80, seed=17011):
    if side < 32:
        raise ValueError("Example images need at least 32 pixels per axis")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Use an empty destination: {folder}")
    rng = np.random.default_rng(seed)
    fields = ["id", "split", "scene", "weather", "x", "y", "y0", "c"]
    with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "val", "test"):
            for weather in WEATHER:
                for idx in range(2):
                    scene = f"synthetic-{split}-{weather}-{idx}"
                    texture = gaussian_filter(
                        rng.random((side + 4, side + 4, 3)), (2, 2, 0)
                    )
                    texture += rng.normal(0, 0.08, texture.shape)
                    for view, shift in (("A", 0), ("B", 4)):
                        sample = f"{scene}-{view}"
                        y = texture[shift : shift + side, shift : shift + side].clip(
                            0, 1
                        )
                        if weather == "rain":
                            x = (
                                y
                                + gaussian_filter(
                                    rng.binomial(1, 0.018, y.shape[:2]).astype(float),
                                    (2, 0.1),
                                )[..., None]
                            )
                        elif weather == "snow":
                            x = (
                                y
                                + 0.5
                                * (gaussian_filter(rng.random(y.shape[:2]), 1) > 0.60)[
                                    ..., None
                                ]
                            )
                        else:
                            t = (
                                0.64
                                + 0.18
                                * np.sin(2 * np.pi * np.arange(side) / side)[
                                    None, :, None
                                ]
                            )
                            x = t * y + (1 - t) * 0.88
                        x = x.clip(0, 1)
                        # Analytic endpoints deliberately use the clean image in this fixture.
                        # They exercise offline fits independently of any learned checkpoint.
                        y0 = 0.6 * x + 0.4 * y
                        yy, xx = np.mgrid[:side, :side] / side
                        c = (
                            0.96 * y0
                            + 0.017
                            + 0.028
                            * np.sin(4 * np.pi * xx)[..., None]
                            * np.cos(3 * np.pi * yy)[..., None]
                        )
                        row = {
                            "id": sample,
                            "split": split,
                            "scene": scene,
                            "weather": weather,
                        }
                        for name, value in (("x", x), ("y", y), ("y0", y0), ("c", c)):
                            row[name] = sample + "-" + name + ".npy"
                            np.save(folder / row[name], value.astype(np.float32))
                        writer.writerow(row)
    return folder / "manifest.csv"
