"""Regression controls for projection geometry, evaluation domains and routing."""

import unittest

import numpy as np
import torch

from spatial_scale.analysis import stopping
from spatial_scale.deploy import CorrectionHead, choose
from spatial_scale.fog import placements, rank_field, scatter, transmission
from spatial_scale.metrics import luminance, mse, psnr, ssim
from spatial_scale.model import Photometric
from spatial_scale.projection import (
    affine,
    candidates,
    fit_curve,
    grid_basis,
    local_projection,
)


class ProjectionControls(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17011)
        self.x = self.rng.uniform(-0.05, 1.03, (65, 77, 3))

    def test_known_monotone_curve(self):
        y = 0.03 + 0.8 * self.x + 0.15 * np.maximum(self.x - 0.25, 0)
        np.testing.assert_allclose(fit_curve(self.x, y), y, atol=1e-11)
        self.assertGreater(mse(affine(self.x, y), y), 1e-6)

    def test_matching_grid(self):
        for k in (4, 16):
            basis = grid_basis(self.x.shape[:2], k)
            a, b = [
                (basis @ self.rng.normal(0, 0.04, (basis.shape[1], 3))).reshape(
                    self.x.shape
                )
                for _ in range(2)
            ]
            target = (a - a.mean((0, 1))) * self.x + b - b.mean((0, 1))
            fine, _ = local_projection(self.x, target, k)
            coarse, _ = local_projection(self.x, target, k // 2)
            self.assertLess(mse(target, fine), 1e-16)
            self.assertGreater(mse(target, coarse), 1e-5)

    def test_constant_channel_min_norm(self):
        x = self.x * 0 + 0.5
        r = self.rng.normal(size=x.shape)
        p, _ = local_projection(x, r, 4)
        np.testing.assert_allclose(p.mean((0, 1)), 0, atol=1e-12)
        self.assertLess(abs(mse(r, p) + np.mean(p * p) - np.mean(r * r)), 1e-10)
        orthogonal, _ = local_projection(x, np.ones_like(x), 4)
        np.testing.assert_allclose(orthogonal, 0, atol=1e-12)
        shared = fit_curve(x, r)
        np.testing.assert_allclose(shared[0, 0], r.mean((0, 1)), atol=1e-11)

    def test_both_identities_and_refinement_reversal(self):
        c = self.x + 0.02 * np.sin(np.arange(65)[:, None, None] / 4)
        clean = fit_curve(self.x, c)
        prev = None
        for name, out, _ in candidates(self.x, c, (2, 4, 8, 16)):
            if name.startswith("S"):
                d = out - prev
                energy = np.mean(d * d)
                self.assertAlmostEqual(mse(prev, c) - mse(out, c), energy, places=12)
                self.assertAlmostEqual(
                    mse(prev, clean) - mse(out, clean),
                    energy - 2 * np.mean((c - clean) * d),
                    places=12,
                )
                self.assertGreater(mse(out, clean), mse(prev, clean))
            prev = out

    def test_heldout_targets_cannot_change_fit(self):
        train = np.indices(self.x.shape[:2]).sum(axis=0) % 2 == 0
        y = 0.2 * self.x + 0.3
        y2 = y.copy()
        y2[~train] += self.rng.normal(size=y2[~train].shape)
        base = fit_curve(self.x, y, mask=train)
        np.testing.assert_array_equal(base, fit_curve(self.x, y2, mask=train))
        a, _ = local_projection(self.x, y - base, 4, train)
        b, _ = local_projection(self.x, y2 - base, 4, train)
        np.testing.assert_array_equal(a, b)


class WeatherAndRouting(unittest.TestCase):
    def test_equal_histograms(self):
        ranks1, l1 = rank_field((80, 96), 5, 1729)
        ranks2, l2 = rank_field((80, 96), 18, 1729)
        t1, t2 = [transmission(ranks1.shape, 0.1, r) for r in (ranks1, ranks2)]
        np.testing.assert_array_equal(np.sort(t1.ravel()), np.sort(t2.ravel()))
        self.assertAlmostEqual(t1.mean(), 0.65)
        self.assertAlmostEqual(t2.std(), 0.1)
        self.assertLess(l1, l2)

    def test_constant_haze_affine_inverse_in_linear_light(self):
        y = np.random.default_rng(2).uniform(0.08, 0.92, (48, 64, 3))
        t = np.full(y.shape[:2], 0.65)
        x = scatter(y, t)

        def linear(v):
            return ((v + 0.055) / 1.055) ** 2.4

        np.testing.assert_allclose(affine(linear(x), linear(y)), linear(y), atol=1e-12)

    def test_placement_preserves_energy(self):
        x = np.random.default_rng(2).uniform(0, 1, (64, 64, 3))
        yy, xx = np.mgrid[:64, :64]
        c = x * (1 + 0.05 * np.sin(xx / 4) * np.cos(yy / 8))[..., None]
        s = {n: v for n, v, _ in candidates(x, c, (4, 16))}
        energies = [
            mse(out, s["S4"])
            for n, out in placements(x, s["S4"], s["S16"], 4, 16, 8)
            if n != "S4"
        ]
        np.testing.assert_allclose(energies, energies[0], rtol=1e-12)

    def test_stopping_and_ties(self):
        scores = {"skip": 30.0, "F": 30.015, "S2": 30.03, "C": 30.025}
        self.assertEqual(stopping(scores, 0.02), "F")
        values = torch.tensor(
            [[0.0, 0.004, 0.008, 0.010, 0.009], [0.0, 0.011, 0.020, 0.024, 0.021]]
        )
        self.assertEqual(choose(values).tolist(), [0, 2])

    def test_metric_domains_and_initial_heads(self):
        zeros = np.zeros((32, 32, 3))
        self.assertAlmostEqual(mse(zeros, zeros - 0.3), 0.09)
        self.assertEqual(psnr(zeros, zeros - 0.3), float("inf"))
        self.assertAlmostEqual(ssim(zeros, zeros - 0.3), 1.0)
        self.assertAlmostEqual(float(luminance(zeros)[0, 0]), 16 / 255)
        x = torch.rand(2, 3, 33, 37)
        torch.testing.assert_close(Photometric()(x, x), x)
        feat = torch.rand(2, 32, 33, 37)
        for name in ("G", "D4", "D16", "D32"):
            torch.testing.assert_close(CorrectionHead(name)(x, feat), x)


if __name__ == "__main__":
    unittest.main()
