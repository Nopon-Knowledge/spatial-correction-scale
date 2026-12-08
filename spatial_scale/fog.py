"""Matched empirical transmission histograms, scattering in linear light and E5."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.stats import rankdata

from .projection import local_projection


def correlation_length(field):
    h, w = field.shape
    v = field - field.mean()
    if np.ptp(v) == 0:
        return float("nan")
    acf = fftconvolve(v, v[::-1, ::-1], mode="full")
    dy, dx = np.ogrid[1 - h : h, 1 - w : w]
    radii = np.rint(np.hypot(dy, dx)).astype(int)
    acf /= (h - np.abs(dy)) * (w - np.abs(dx))
    radial = np.bincount(radii.ravel(), weights=acf.ravel()) / np.bincount(
        radii.ravel()
    ).clip(1)
    radial /= radial[0]
    lower = np.flatnonzero(radial[: min(h, w)] <= np.exp(-1))
    if not len(lower):
        return float("nan")
    i = lower[0]
    return float(i - 1 + (radial[i - 1] - np.exp(-1)) / (radial[i - 1] - radial[i]))


def rank_field(shape, length, seed, depth=None):
    noise = np.random.default_rng(seed).standard_normal(shape)
    # Calibrate the smoothing bandwidth on this finite reflected field.
    # Retain the nearest measured crossing when sample autocorrelation is noisy.
    low, high, best = 0.15, max(2.0, length * 1.7), None
    for _ in range(11):
        sigma = (low + high) / 2
        ordering = gaussian_filter(noise, sigma, mode="reflect")
        r = rankdata(ordering.ravel(), method="ordinal").reshape(shape)
        if depth is not None:
            if depth.shape != shape or not np.isfinite(depth).all():
                raise ValueError("Depth must match the clean image")
            r = rankdata(
                r - rankdata(depth, method="average").reshape(shape), method="ordinal"
            ).reshape(shape)
        field = (r - (r.size + 1) / 2) / np.sqrt((r.size**2 - 1) / 12)
        measured = correlation_length(field)
        error = abs(measured - length) if np.isfinite(measured) else np.inf
        if best is None or error < best[0]:
            best = error, field, measured
        if measured < length:
            low = sigma
        else:
            high = sigma
    return best[1], best[2]


def transmission(shape, amplitude, rank_map=None):
    if amplitude == 0:
        return np.full(shape, 0.65)
    return 0.65 + amplitude * rank_map


def scatter(clean, t):
    linear = np.where(clean <= 0.04045, clean / 12.92, ((clean + 0.055) / 1.055) ** 2.4)
    light = t[..., None] * linear + (1 - t[..., None]) * np.array([0.85, 0.87, 0.90])
    return np.where(
        light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055
    )


def placements(y0, s4, s16, seed, block=32, shift=64):
    d = s16 - s4
    h, w, channels = d.shape
    if h % block or w % block or h * w <= block**2:
        raise ValueError("Block derangement requires multiple complete square blocks")
    blocks = d.reshape(h // block, block, w // block, block, channels).swapaxes(1, 2)
    tiles = blocks.reshape(-1, block, block, channels)
    rng = np.random.default_rng(seed)
    order = np.arange(len(tiles))
    while np.any((perm := rng.permutation(len(tiles))) == order):
        pass
    swapped = tiles[perm].reshape(blocks.shape).swapaxes(1, 2).reshape(d.shape)
    p16, _ = local_projection(y0, swapped, 16)
    p4, _ = local_projection(y0, swapped, 4)
    yield "S4", s4
    yield "fitted", s16
    norm = np.linalg.norm(d)
    for name, moved in (
        ("shift", np.roll(d, shift, 1)),
        ("blocks", swapped),
        ("reproject", p16 - p4),
    ):
        denom = np.linalg.norm(moved)
        if norm and denom == 0:
            raise ValueError("Cannot energy-match a zero projected increment")
        yield name, s4 + (moved * norm / denom if denom else moved)
