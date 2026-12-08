"""Per-view RGB fits to an unclipped teacher. No clean image enters a fit."""

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import LinearOperator, cg


def rgb(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite H x W x 3 image")
    return image


def design_1d(x, count):
    """Uniform [0,1] knots with linear continuation outside the end knots."""
    pos = x.ravel() * (count - 1)
    left = np.floor(pos).astype(int).clip(0, count - 2)
    frac = pos - left
    cols = np.stack((left, left + 1), axis=1)
    weights = np.stack((1 - frac, frac), axis=1)
    return sparse.csr_matrix(
        (weights.ravel(), cols.ravel(), np.arange(0, 2 * pos.size + 1, 2)),
        shape=(pos.size, count),
    )


def fit_curve(initial, teacher, count=17, mask=None):
    """Exact monotonicity via one free intercept and nonnegative knot increments."""
    x, target = rgb(initial), rgb(teacher)
    pick = slice(None) if mask is None else mask.ravel()
    outputs = []
    for band in range(3):
        basis = design_1d(x[..., band], count)
        a = basis[pick]
        y = target[..., band].ravel()[pick]
        # Compress the least squares objective to <= count rows before solving.
        values, vectors = np.linalg.eigh((a.T @ a).toarray())
        keep = values > np.finfo(float).eps * count * values.max()
        roots = np.sqrt(values[keep])
        compact = roots[:, None] * vectors[:, keep].T
        rhs = (vectors[:, keep].T @ (a.T @ y)) / roots
        steps = np.tril(np.ones((count, count)))
        lower = np.r_[-np.inf, np.zeros(count - 1)]
        result = lsq_linear(
            compact @ steps, rhs, bounds=(lower, np.inf), method="bvls", tol=1e-13
        )
        if not result.success:
            raise RuntimeError(result.message)
        outputs.append((basis @ (steps @ result.x)).reshape(x.shape[:2]))
    return np.stack(outputs, axis=-1)


def grid_basis(shape, cells, offset=(0.0, 0.0)):
    """Bilinear hat functions. A positive offset adds an exterior boundary node."""
    if cells < 1:
        raise ValueError("cells must be positive")
    axes = []
    for size, shift in zip(shape, offset):
        if not 0 <= shift < 1:
            raise ValueError("offset must be in [0,1) cell widths")
        pos = np.linspace(0, cells, size) + shift
        nodes = cells + 1 + int(shift > 0)
        lo = np.minimum(pos.astype(int), nodes - 2)
        frac = pos - lo
        axes.append(
            sparse.csr_matrix(
                (
                    np.stack((1 - frac, frac), axis=1).ravel(),
                    np.stack((lo, lo + 1), axis=1).ravel(),
                    np.arange(0, 2 * size + 1, 2),
                ),
                shape=(size, nodes),
            )
        )
    return sparse.kron(*axes, format="csr")


def local_projection(initial, residual, cells, mask=None, offset=(0.0, 0.0)):
    """Project onto the area-zero gain/bias space in float64, starting from zero.

    The coefficient-space projector is orthogonal, so zero-start CG in the
    range of the projected Gram matrix selects the minimum-norm solution.
    """
    x, r = rgb(initial), rgb(residual)
    if x.shape != r.shape:
        raise ValueError("Grid inputs must have equal shapes")
    basis = grid_basis(x.shape[:2], cells, offset)
    weight = np.asarray(basis.sum(axis=0)).ravel()
    weight /= np.linalg.norm(weight)
    pick = slice(None) if mask is None else mask.ravel()

    # Reflect the area-weight vector onto the first coordinate axis. Dropping
    # that coordinate gives an orthonormal basis for the constraint nullspace.
    house = weight.copy()
    house[0] += 1
    house /= np.linalg.norm(house)

    def reflect(pair):
        return pair - 2 * (pair @ house)[:, None] * house

    def reduce(full):
        return reflect(full.reshape(2, -1))[:, 1:].ravel()

    def expand(reduced):
        padded = np.pad(reduced.reshape(2, -1), ((0, 0), (1, 0)))
        return reflect(padded).ravel()

    outputs, iters = [], []
    for band in range(3):
        values = x[..., band].ravel()
        sample = basis[pick]
        design = sparse.hstack(
            (sample.multiply(values[pick, None]), sample), format="csr"
        )
        gram = (design.T @ design).tocsr()
        raw = design.T @ r[..., band].ravel()[pick]
        rhs = reduce(raw)
        if np.linalg.norm(rhs) <= 64 * np.finfo(float).eps * np.linalg.norm(raw):
            outputs.append(np.zeros(x.shape[:2]))
            iters.append(0)
            continue
        op = LinearOperator(
            (rhs.size, rhs.size),
            lambda v, g=gram: reduce(g @ expand(v)),
            dtype=np.float64,
        )
        calls = 0

        def counted(_):
            nonlocal calls
            calls += 1

        params, status = cg(
            op, rhs, rtol=5e-11, atol=0.0, maxiter=4000, callback=counted
        )
        error = np.linalg.norm(op @ params - rhs)
        if status or error > 1e-10 * max(np.linalg.norm(rhs), 1e-24):
            raise RuntimeError(
                f"S{cells} channel {band}: unconverged normal residual {error:g}"
            )
        gain, bias = expand(params).reshape(2, -1)
        outputs.append(((basis @ gain) * values + basis @ bias).reshape(x.shape[:2]))
        iters.append(calls)
    return np.stack(outputs, axis=-1), iters


def affine(initial, teacher, mask=None, mix=False):
    x, y = initial.reshape(-1, 3), teacher.reshape(-1, 3)
    pick = slice(None) if mask is None else mask.ravel()
    preds = []
    for band in range(3):
        features = x if mix else x[:, band : band + 1]
        a = np.column_stack((features, np.ones(len(x))))
        coef = np.linalg.lstsq(a[pick], y[pick, band], rcond=None)[0]
        preds.append(a @ coef)
    return np.stack(preds, axis=-1).reshape(initial.shape)


def candidates(initial, teacher, cells=(2, 4, 8, 16, 32)):
    x, c = rgb(initial), rgb(teacher)
    if x.shape != c.shape:
        raise ValueError("Teacher endpoints must have identical sizes")
    yield "skip", x, []
    base = fit_curve(x, c)
    yield "F", base, []
    for k in cells:
        inc, steps = local_projection(x, c - base, k)
        yield f"S{k}", base + inc, steps
    yield "C", c, []
