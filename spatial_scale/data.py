import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WEATHER = ("rain", "haze", "snow")


def numeric_image(path):
    if path.suffix.lower() == ".npy":
        value = np.load(path, allow_pickle=False)
        if (
            value.dtype.kind != "f"
            or value.ndim != 3
            or value.shape[-1] != 3
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"{path}: expected finite floating point H x W x 3 sRGB")
        return value
    with Image.open(path) as img:
        if img.mode != "RGB":
            raise ValueError(f"{path}: expected 8-bit RGB, got {img.mode}")
        return np.asarray(img, dtype=np.float32) / 255


def tensor(image):
    return torch.from_numpy(
        np.array(image.transpose(2, 0, 1), dtype=np.float32, order="C", copy=True)
    )


def load_manifest(path):
    path = Path(path)
    seen, scenes, references, images, rows = set(), {}, {}, {}, []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "split", "scene", "weather", "x", "y"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires {sorted(required)}")
        for row in reader:
            if any(not row[k] for k in required) or row["id"] in seen:
                raise ValueError(f"Missing field or duplicate id: {row}")
            seen.add(row["id"])
            group = (row["split"], row["weather"])
            if scenes.setdefault(row["scene"], group) != group:
                raise ValueError(f"Split/weather leakage for scene {row['scene']}")
            for k in ("x", "y", "y0", "c", "depth"):
                if row.get(k):
                    row[k] = (path.parent / row[k]).resolve()
                    if not row[k].is_file():
                        raise FileNotFoundError(row[k])
            for key, registry in (("y", references), ("x", images)):
                if registry.setdefault(row[key], row["split"]) != row["split"]:
                    raise ValueError(f"Cross-split reuse: {row[key]}")
            rows.append(row)
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def subset(rows, split):
    part = [r for r in rows if r["split"] == split]
    if not part:
        raise ValueError(f"Missing {split} split")
    return part


def pair(row):
    x, y = numeric_image(row["x"]), numeric_image(row["y"])
    if x.shape != y.shape:
        raise ValueError(f"Unaligned sizes at {row['id']}")
    return x, y


def batches(rows, batch, size, rng):
    groups = [[r for r in rows if r["weather"] == w] for w in WEATHER]
    if not all(groups) or batch <= 0 or batch % 3:
        raise ValueError(
            "Training requires rain/haze/snow and a positive batch divisible by 3"
        )

    def crop(x, y):
        h, w = x.shape[:2]
        if min(h, w) < size:
            raise ValueError(f"Crop {size} exceeds image {h} x {w}")
        top, left = rng.randint(0, h - size), rng.randint(0, w - size)
        flip, turns = rng.random() < 0.5, rng.randrange(4)

        def augment(v):
            v = v[top : top + size, left : left + size]
            return tensor(np.rot90(v[:, ::-1] if flip else v, turns))

        return augment(x), augment(y)

    while True:
        inputs, refs, keys = [], [], []
        for group in groups:
            for row in rng.choices(group, k=batch // 3):
                x, y = pair(row)
                q, ref = crop(x, y)
                key, _ = crop(x, y)
                inputs.append(q)
                refs.append(ref)
                keys.append(key)
        yield torch.stack(inputs), torch.stack(refs), torch.stack(keys)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
