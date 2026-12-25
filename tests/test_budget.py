import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import welch
from scipy.special import jv

from fringebudget import project
from fringebudget.__main__ import main, example


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.t, self.x = example()
        self.opts = dict(band_hz=(10, 50), nperseg=4096, field_ratio=1e-6)

    def test_constant_surface(self):
        r = project(self.t, np.zeros_like(self.x), **self.opts)
        self.assertEqual(r.maximum_m, 0)

    def test_field_scaling(self):
        r = project(self.t, self.x, **self.opts)
        s = project(self.t, self.x, **dict(self.opts, field_ratio=3e-6))
        self.assertAlmostEqual(s.maximum_m / r.maximum_m, 3)

    def test_position_origin_invariance(self):
        r = project(self.t, self.x, **self.opts)
        s = project(self.t, self.x + 82e-9, **self.opts)
        np.testing.assert_allclose([r.minimum_m, r.maximum_m], [s.minimum_m, s.maximum_m],
                                   rtol=1e-11, atol=0)

    def test_harmonic_solution(self):
        # Jacobi-Anger expansion. Odd harmonics in sine, even in cosine.
        r = project(self.t, self.x, **self.opts)
        scale = 1064e-9 / (4 * np.pi)
        n = np.arange(7, 34)
        power = 2 * (1e-6 * scale * jv(n, 2.4e-6 / scale))**2
        expected = sorted(np.sqrt(power[n % 2 == i].sum()) for i in [0, 1])
        np.testing.assert_allclose([r.minimum_m, r.maximum_m], expected, rtol=1e-10, atol=0)

    def test_sweep_against_direct_welch(self):
        t = self.t[:4096]
        x = self.x[:4096] + 57e-9 + 95e-9 * np.cos(2*np.pi*3.1*t)
        r = project(t, x, **dict(self.opts, band_hz=(36, 40)))
        k = 4 * np.pi / 1064e-9
        def direct(angle):
            y = 1e-6 / k * np.sin(k*x + angle)
            f, p = welch(y, fs=1024, window="hann", nperseg=4096)
            return np.sqrt(p[(f >= 36) & (f <= 40)].sum() * 0.25)
        grid = [direct(a) for a in np.linspace(0, np.pi, 721)]
        np.testing.assert_allclose([min(grid), max(grid)], [r.minimum_m, r.maximum_m],
                                   rtol=2e-5, atol=0)
        self.assertAlmostEqual(direct(r.worst_phase_rad)/r.maximum_m, 1, places=11)

    def test_envelope_is_not_the_band_maximum(self):
        r = project(self.t, self.x, **self.opts)
        lo, hi = r.envelope()
        fixed = r.asd(r.worst_phase_rad)
        use = (r.frequency_hz >= 10) & (r.frequency_hz <= 50)
        self.assertGreater(np.linalg.norm(hi[use]) * .5, 1.4 * r.maximum_m)
        self.assertAlmostEqual(np.linalg.norm(fixed[use]) * .5 / r.maximum_m, 1)
        self.assertTrue(np.all(lo <= hi))

    def test_small_signal(self):
        r = project(self.t, self.x / 2.4e6, **dict(self.opts, band_hz=(1, 2)))
        self.assertAlmostEqual(r.maximum_m / (1e-18 / np.sqrt(2)), 1, places=9)

    def test_peak_rate(self):
        r = project(self.t, self.x, **self.opts)
        self.assertAlmostEqual(r.peak_fringe_hz, 4*np.pi*1.5*2.4e-6/1064e-9, places=3)

    def test_reject_undersampling(self):
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            project(self.t, self.x * 15, **self.opts)

    def test_reject_bad_inputs(self):
        for change in (dict(field_ratio=-1), dict(wavelength_m=0), dict(field_ratio=np.nan),
                       dict(nperseg=4), dict(band_hz=(600, 700)), dict(band_hz=(1.1, 1.2))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                project(self.t, self.x, **dict(self.opts, **change))
        for t in (self.t[::-1], self.t[:-1], np.sqrt(self.t), self.t * np.nan):
            with self.assertRaises(ValueError):
                project(t, self.x, **self.opts)

    def test_csv_cli(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/"trace.csv", Path(d)/"run"
            np.savetxt(src, np.c_[self.t, self.x], header="time_s,displacement_m",
                       comments="", delimiter=",")
            args = ["fringebudget", "--csv", str(src), "--field-ratio", "1e-6", "--out", str(dst)]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                main()
            result = json.loads((dst/"summary.json").read_text())
            self.assertAlmostEqual(result["maximum_rms_m"] * 1e15, 55.053789, places=5)
            self.assertEqual(np.loadtxt(dst/"asd.csv", delimiter=",", skiprows=1).shape, (2049, 4))


if __name__ == "__main__":
    unittest.main()
