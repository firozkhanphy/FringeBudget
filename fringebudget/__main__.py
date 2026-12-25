"""Run a synthetic benchmark or process a two-column displacement trace."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import project


def example():
    t = np.arange(32 * 1024) / 1024
    x = 2.4e-6 * np.sin(2 * np.pi * 1.5 * t)
    return t, x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="32 s sinusoidal example")
    source.add_argument("--csv", type=Path, help="Header time_s,displacement_m")
    parser.add_argument("--field-ratio", type=float, help="Amplitude ratio (demo default 1e-6)")
    parser.add_argument("--band", type=float, nargs=2, default=(10, 50), metavar=("LOW", "HIGH"))
    parser.add_argument("--wavelength-nm", type=float, default=1064)
    parser.add_argument("--segment", type=int, default=4096, help="Welch segment length in samples")
    parser.add_argument("--out", type=Path, help="New directory for summary and spectral data")
    args = parser.parse_args()
    ratio = args.field_ratio
    if args.csv and ratio is None:
        parser.error("--csv requires --field-ratio")
    if ratio is None:
        ratio = 1e-6
    try:
        if args.demo:
            t, x = example()
        else:
            data = np.genfromtxt(args.csv, delimiter=",", names=True, ndmin=1)
            if data.dtype.names != ("time_s", "displacement_m"):
                raise ValueError("CSV header must be time_s,displacement_m")
            t, x = data["time_s"], data["displacement_m"]
        r = project(t, x, field_ratio=ratio, band_hz=tuple(args.band),
                    wavelength_m=args.wavelength_nm * 1e-9, nperseg=args.segment)
        summary = json.dumps(dict(
            source="synthetic" if args.demo else args.csv.name, samples=len(t),
            fs_hz=r.fs_hz, wavelength_nm=args.wavelength_nm, field_ratio=ratio,
            segment_samples=args.segment, band_hz=r.band_hz, peak_fringe_hz=r.peak_fringe_hz,
            minimum_rms_m=r.minimum_m, maximum_rms_m=r.maximum_m,
            worst_phase_rad=r.worst_phase_rad), indent=2, allow_nan=False)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / "summary.json").write_text(summary + "\n", encoding="utf-8")
            table = np.column_stack((r.frequency_hz, *r.envelope(), r.asd(r.worst_phase_rad)))
            np.savetxt(args.out / "asd.csv", table, delimiter=",", comments="",
                       header="frequency_hz,min_m_rtHz,max_m_rtHz,band_worst_m_rtHz")
        print(summary)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
