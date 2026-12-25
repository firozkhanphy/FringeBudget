# Contributing to FringeBudget

Please open an issue with the Python, NumPy and SciPy versions, a minimal synthetic trace, the command, and the expected and observed results with units. Keep private laboratory data and instrument configurations out of public issues.

Run `python -m pip install .` and `python -m unittest discover -s tests -v` from the repository root. For a physics change, include a test derived from a limiting case, an analytical result or an independently computed reference. Document any change to units or conventions. Update the example when changing benchmark results.

## Planned work

1. **Frequency-dependent response.** Add a user-supplied readout transfer function. Check that a flat response reproduces the existing bounds and a single notch removes the predicted harmonic.
2. **Interoperability.** Add an optional adapter for calibrated GWpy time series. Verify that equivalent CSV and in-memory inputs produce the same spectra.
3. **Multiple paths.** Publish a benchmark comparing coherent two-path sums with the independent-path approximation, including cancellation and constructive interference.
4. **Reproducible releases.** Use Codex to turn reproducible issues into failing tests, review numerical changes against analytical limits and draft release notes. The maintainer reviews physics assumptions, test tolerances and releases.

These are proposed milestones. The current package covers a single return path.
