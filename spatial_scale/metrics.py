"""Paper-domain metrics: unclipped RGB errors and clipped sRGB luminance quality."""

import numpy as np
from scipy.ndimage import correlate1d
from skimage.color import rgb2lab

LUMA = np.array([65.481, 128.553, 24.966]) / 255


def luminance(image):
    return 16 / 255 + np.clip(image, 0, 1) @ LUMA


def mse(a, b):
    return float(np.mean(np.square(a - b), dtype=np.float64))


def psnr(a, b):
    err = mse(luminance(a), luminance(b))
    return -10 * np.log10(err) if err else float("inf")


def ssim(a, b):
    if min(a.shape[:2]) < 11:
        raise ValueError("Valid-window Y-SSIM requires at least 11 pixels per axis")
    a, b = luminance(a), luminance(b)
    kernel = np.exp(-(np.arange(-5, 6, dtype=float) ** 2) / (2 * 1.5**2))
    kernel /= kernel.sum()

    def avg(v):
        return correlate1d(correlate1d(v, kernel, axis=0), kernel, axis=1)[5:-5, 5:-5]

    ma, mb = avg(a), avg(b)
    cov = avg(a * b) - ma * mb
    varsum = avg(a * a) + avg(b * b) - ma * ma - mb * mb
    return float(
        np.mean(
            (2 * ma * mb + 0.01**2)
            * (2 * cov + 0.03**2)
            / ((ma * ma + mb * mb + 0.01**2) * (varsum + 0.03**2))
        )
    )


def scores(pred, clean, teacher, perceptual=None):
    lab_diff = rgb2lab(pred.clip(0, 1)) - rgb2lab(clean.clip(0, 1))
    result = {
        "psnr": psnr(pred, clean),
        "ssim": ssim(pred, clean),
        "delta_e76": float(np.linalg.norm(lab_diff, axis=-1).mean()),
        "fit_mse": mse(pred, teacher),
        "clean_mse": mse(pred, clean),
    }
    if perceptual is not None:
        result["lpips"] = perceptual(pred, clean)
    return result


def alex_lpips():
    import lpips
    import torch

    model = lpips.LPIPS(net="alex", version="0.1").eval()

    @torch.inference_mode()
    def evaluate(a, b):
        def tensor(x):
            return (
                torch.from_numpy(x.clip(0, 1).transpose(2, 0, 1)).float()[None] * 2 - 1
            )

        return model(tensor(a), tensor(b)).item()

    return evaluate
