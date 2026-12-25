"""Single-path scattered-light projections in equivalent displacement."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.signal import csd, welch


@dataclass(frozen=True)
class Budget:
    """One-sided spectral density matrix and bounds for one selected band."""
    frequency_hz: np.ndarray
    matrix: np.ndarray
    band_hz: tuple[float, float]
    fs_hz: float
    minimum_m: float
    maximum_m: float
    worst_phase_rad: float
    peak_fringe_hz: float

    def asd(self, phase_rad):
        """ASD in m/sqrt(Hz) at a single static phase, in radians."""
        if not np.isfinite(phase_rad):
            raise ValueError("Phase must be finite")
        u = np.array([np.cos(phase_rad), np.sin(phase_rad)])
        return np.sqrt(np.maximum(0, np.einsum("i,fij,j->f", u, self.matrix, u)))

    def envelope(self):
        """Return pointwise minimum and maximum ASD. Phases can differ by bin."""
        lo, hi = np.sqrt(np.maximum(0, np.linalg.eigvalsh(self.matrix))).T
        return lo, hi


def project(time_s, displacement_m, *, field_ratio, band_hz, wavelength_m=1064e-9,
            nperseg=2048):
    """Project relative longitudinal motion onto a weak, single return path.

    Use uniformly sampled seconds and metres. field_ratio is the returning
    field amplitude divided by the carrier amplitude, not a power fraction.
    The band includes both endpoints on the Welch frequency grid.
    """
    t, x = (np.asarray(z, dtype=float) for z in (time_s, displacement_m))
    if t.ndim != 1 or t.shape != x.shape or not np.isfinite([t, x]).all():
        raise ValueError("Supply equal-length finite 1D time and displacement arrays")
    if not isinstance(nperseg, (int, np.integer)) or not 8 <= nperseg <= t.size:
        raise ValueError("Segment length must lie between 8 and the sample count")
    if not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("Wavelength must be finite and positive")
    if not np.isfinite(field_ratio) or not 0 <= field_ratio < 1:
        raise ValueError("A weak return needs a field ratio in [0, 1)")
    if field_ratio > 0.01:
        warnings.warn("Check weak-field approximation for this return ratio", UserWarning)
    dt = np.diff(t)
    step = (t[-1] - t[0]) / (len(t) - 1)
    if step <= 0 or not np.allclose(dt, step, rtol=1e-5, atol=0):
        raise ValueError("Use increasing, uniformly spaced relative timestamps")
    fs = 1 / step
    lo, hi = band_hz
    if not 0 <= lo < hi <= fs / 2 * (1 + 1e-12):
        raise ValueError("Use 0 <= low < high <= Nyquist")
    peak = float(2 * np.max(np.abs(np.diff(x))) * fs / wavelength_m)
    if peak >= fs / 2:
        raise ValueError("Fringe rate reaches Nyquist. Reacquire at a higher sample rate")
    if peak >= fs / 4:
        warnings.warn("Low sampling margin. Check convergence at a higher rate", UserWarning)

    scale = wavelength_m / (4 * np.pi)
    # Remove a constant before detrending. Difference identities preserve
    # tiny signals around a static bias and give exact zero for no motion.
    half_delta = (x - x[0]) / (2 * scale)
    midpoint = x[0] / scale + half_delta
    amplitude = 2 * scale * field_ratio * np.sin(half_delta)
    a = amplitude * np.cos(midpoint)
    b = -amplitude * np.sin(midpoint)
    opts = dict(fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
                detrend="constant", scaling="density", return_onesided=True)
    f, aa = welch(a, **opts)
    _, bb = welch(b, **opts)
    _, ab = csd(a, b, **opts)
    matrix = np.empty((len(f), 2, 2))
    matrix[:, 0, 0], matrix[:, 1, 1] = aa, bb
    matrix[:, 0, 1] = matrix[:, 1, 0] = ab.real
    df = fs / nperseg
    selected = (f >= lo - df * 1e-9) & (f <= hi + df * 1e-9)
    if not selected.any():
        raise ValueError("No spectral bins in band. Increase segment length or widen band")
    # Integrate first so one physical static phase applies to the whole band.
    eig, vec = np.linalg.eigh(matrix[selected].sum(axis=0) * df)
    rms = np.sqrt(np.maximum(0, eig))
    angle = np.arctan2(vec[1, 1], vec[0, 1]) % np.pi
    return Budget(f, matrix, (lo, hi), float(fs), float(rms[0]), float(rms[1]),
                  float(angle), peak)
