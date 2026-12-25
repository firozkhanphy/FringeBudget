# FringeBudget

**How much scattered-light noise can one moving surface put into your measurement band?**

FringeBudget takes a displacement trace, a laser wavelength and the fraction of the carrier **field** that returns. It computes the smallest and largest band-limited RMS displacement consistent with one unknown, fixed optical phase. It also reports which phase gives the largest result.

I worked on scattered-light mitigation for the AEI 10 m Prototype during my physics PhD. A practical difficulty in building a noise budget is that we can estimate the motion of a surface much more readily than its absolute optical phase. I built this independent project with Codex to make that uncertainty explicit and testable.

**Firoz Khan** · Primary maintainer · Python 3.10+ · MIT

## A reproducible example

A surface moves sinusoidally at 1.5 Hz with a peak displacement of 2.4 µm. At 1064 nm, the peak fringe rate reaches 42.52 Hz. A disturbance far below the 10–50 Hz measurement band can put substantial power inside it.

![Odd and even harmonics peak at different phases. The integrated binwise bound is 77.63 fm, while the maximum at one fixed phase is 55.05 fm.](examples/benchmark.png)

| Calculation for a field ratio of 10⁻⁶ | RMS in 10–50 Hz |
| --- | ---: |
| Minimum over one fixed phase | 54.74 fm |
| Maximum over one fixed phase | 55.05 fm |
| Upper bound from maximizing each frequency bin independently | 77.63 fm |

The last calculation allows each harmonic to choose its own phase. Here it overstates the physically attainable fixed-phase maximum by **41%**. That difference matters when deciding whether a path exceeds a noise allocation. These numbers come entirely from synthetic data.

## Run it

From a local copy of this repository, in a fresh Python environment, run

```sh
python -m pip install .
fringebudget --demo --out results
python -m unittest discover -s tests -v
```

To regenerate the figure, install the plotting extra with `python -m pip install ".[plot]"` and run `python examples/figure.py`.

### Use your own displacement data

Prepare a comma-separated file with the header `time_s,displacement_m`. Use uniformly spaced relative times in seconds and relative longitudinal displacement in metres. Supply at least one full segment. Several segments are preferable. Choose a new output directory for each run.

```sh
fringebudget --csv trace.csv --wavelength-nm 1064 --field-ratio 1e-6 \
  --band 10 50 --segment 4096 --out trial-01
```

The example ratio corresponds to a mode-matched returning **power** fraction of 10⁻¹². Use the square root of the power fraction. The script writes parameters, the estimated peak fringe rate, RMS bounds and a maximizing phase to `summary.json`. In `asd.csv`, the last column gives the spectrum at that single maximizing phase. The preceding two columns give pointwise envelopes in m/√Hz.

### Use the Python API

```python
import numpy as np
from fringebudget import project

t = np.arange(32 * 1024) / 1024
x = 2.4e-6 * np.sin(2 * np.pi * 1.5 * t)
budget = project(t, x, field_ratio=1e-6, band_hz=(10, 50), nperseg=4096)
print(f"{budget.maximum_m * 1e15:.2f} fm RMS")  # 55.05 fm RMS
spectrum = budget.asd(budget.worst_phase_rad)
```

## How the bound works

Assume one weak, coherent return at normal incidence. With round-trip phase coefficient $k=4\pi/\lambda$, field ratio $r$ and static phase $\phi$, the equivalent displacement in a simple phase readout is

$$y(t)=\frac{r}{k}\sin(k x(t)+\phi)=a(t)\cos\phi+b(t)\sin\phi.$$

The two basis traces are $a=(r/k)\sin(kx)$ and $b=(r/k)\cos(kx)$. Removing constants from either trace has no effect after segment detrending. For each frequency, form the real symmetric matrix of their two power spectral densities and the real part of their cross spectrum. The implementation uses one-sided Welch spectra, periodic Hann windows, constant detrending and 50% overlap (rounded down in samples).

Sum these matrices over the selected bin centres, including the endpoints, and multiply by the frequency spacing. The resulting matrix $M$ gives the band variance $u^T M u$ for $u=(\cos\phi,\sin\phi)^T$. Its eigenvalues give the two extreme variances. The principal eigenvector gives a maximizing phase modulo π. When the eigenvalues coincide, every phase gives the same RMS. The bounds are exact for this discrete spectral estimator and model.

## Validation and limits

- The tests compare the estimate with a 721-point direct phase sweep on a two-tone trace, and with an independent Bessel-function expansion for sinusoidal motion. They also check the small-motion limit, displacement-offset invariance, field scaling, input validation and CSV output.
- Supply a sufficiently fast trace. The finite-difference estimate of $2|v|/\lambda$ can miss unresolved peaks. The sampling check cannot guarantee freedom from aliasing. Confirm convergence by repeating the analysis at a higher sample rate.
- The model assumes a constant weak return, one path and one static phase over the full record. It omits readout transfer functions, cavity response, radiation pressure and other paths. The result is a model projection in metres. Detector strain requires an instrument-specific calibration.
- This is independent research software with synthetic benchmarks. No institute or collaboration endorsement, detector data or proprietary code is implied.

## Further reading

- [LIGO technical note T980101 on fringe wrapping](https://dcc-lho.ligo.org/public/0029/T980101/000/T980101-00.pdf) gives the underlying phase model.
- [GWDetChar optical scattering](https://gwdetchar.readthedocs.io/en/latest/scattering/) describes tools for identifying scattering signatures from optic motion. FringeBudget focuses on the band-integrated displacement uncertainty of a specified path.

See [contributing and planned work](CONTRIBUTING.md) to reproduce an issue or propose a benchmark.
