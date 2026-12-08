"""Held-out pixel and grid-origin controls (E3)."""

from itertools import product

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr

from .projection import affine, fit_curve, local_projection


def lut_basis(image, size):
    point = image.reshape(-1, 3) * (size - 1)
    lower = np.floor(point).astype(int).clip(0, size - 2)
    frac = point - lower
    cols, weights = [], []
    for corner in product((0, 1), repeat=3):
        coords = (lower + corner).T
        cols.append(np.ravel_multi_index(coords, (size,) * 3))
        weights.append(np.prod(np.where(corner, frac, 1 - frac), axis=1))
    return sparse.csr_matrix(
        (
            np.stack(weights, 1).ravel(),
            np.stack(cols, 1).ravel(),
            np.arange(0, point.shape[0] * 8 + 1, 8),
        ),
        shape=(len(point), size**3),
    )


def lut(image, target, mask, size, penalty):
    basis = lut_basis(image, size)
    a = basis[mask.ravel()]
    y = target[mask]
    if penalty:
        indices = np.arange(size**3).reshape((size,) * 3)
        edges = np.concatenate(
            [
                np.stack(
                    (
                        np.take(indices, range(size - 1), axis=d).ravel(),
                        np.take(indices, range(1, size), axis=d).ravel(),
                    ),
                    1,
                )
                for d in range(3)
            ]
        )
        diff = sparse.csr_matrix(
            (
                np.tile([-1.0, 1.0], len(edges)),
                edges.ravel(),
                np.arange(0, 2 * len(edges) + 1, 2),
            ),
            shape=(len(edges), size**3),
        )
        a = sparse.vstack(
            [a, np.sqrt(penalty * len(y) / len(edges)) * diff], format="csr"
        )
        y = np.vstack((y, np.zeros((len(edges), 3))))
    cols = []
    for channel in y.T:
        solution = lsmr(a, channel, atol=1e-11, btol=1e-11, maxiter=4000)
        if solution[1] == 7:
            raise RuntimeError("LUT solver exceeded iteration budget")
        cols.append(basis @ solution[0])
    return np.stack(cols, 1).reshape(image.shape)


def mappings(x, c, mask, shifted=True):
    yield "affine", affine(x, c, mask)
    yield "matrix", affine(x, c, mask, mix=True)
    for n in (9, 17, 33):
        curve = fit_curve(x, c, n, mask)
        yield f"F{n}", curve
        if n == 17:
            base = curve
    for size, penalty in ((4, 1e-4), (8, 1e-3)):
        yield f"LUT{size}", lut(x, c, mask, size, penalty)
    offsets = list(product((0.0, 0.5), repeat=2)) if shifted else [(0.0, 0.0)]
    for k in (4, 16):
        for offset in offsets:
            delta, _ = local_projection(x, c - base, k, mask, offset)
            yield f"S{k}@{offset[0]},{offset[1]}", base + delta


def held_out(x, c, probes=0, seed=101):
    """Each out-of-fold pixel is predicted once. Optional finite-difference df."""
    y, col = np.indices(x.shape[:2])
    fold = (y % 2) * 2 + col % 2
    assembled, df = {}, {}
    rng = np.random.default_rng(seed)
    for test in range(4):
        train = fold != test
        fitted = dict(mappings(x, c, train))
        for name, image in fitted.items():
            assembled.setdefault(name, np.empty_like(c))[~train] = image[~train]
        for _ in range(probes):
            noise = rng.normal(0.0, 1e-4, c.shape)
            for name, perturbed in mappings(x, c + noise, train):
                value = np.sum(noise[train] * (perturbed - fitted[name])[train]) / 1e-8
                df[name] = df.get(name, 0.0) + value / (4 * probes)
    return assembled, df
