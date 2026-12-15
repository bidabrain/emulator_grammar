#!/usr/bin/env python3
"""
Stage 4c of the calibration (optional target `sfrd`): the cosmic star-formation
rate density (SFRD) history of every design run, from SWIFT's SFR.txt, written
as one swiftemulator YAML per run for calibrate_gsmf.py --observables ...,sfrd.

For each run:
    1. Read SFR.txt (col 1 time, col 3 redshift, col 7 total SFR of all gas).
       A restart appends to SFR.txt and repeats steps; the last occurrence of
       each step is kept.
    2. SFRD = SFR / V_box, with V_box the comoving box volume. The SFR unit is
       read from the SFR.txt header (the Msun/yr line of column 7); the box from
       one snapshot of the run (Header/BoxSize x InternalCodeUnits length unit),
       or --box-mpc.
    3. Bin in log10(1+z) (--bins, default 0:1:0.05, i.e. z = 0-9): time-weighted
       mean SFRD per bin (weights = step length dt), bins with fewer than
       --min-steps steps are left out. The error of a bin is the standard error
       of the mean of log10 SFRD over its steps, at least --min-error dex. It is
       a measure of the step-to-step noise only, not of cosmic variance.

Output: OUT_DIR/run_<id>.yml, relation `cosmic_star_formation_history`, line
`mean`: centers = 1+z, values = SFRD [Msun yr^-1 cMpc^-3] (linear; the log error
is stored as asymmetric linear scatter, as measure_halos.py does). calibrate_gsmf.py
reads them with log10 on both axes, so the emulator works in log10(1+z) and
log10 SFRD.

    python measure_sfrd.py --run-template "/scratch/gsmf_runs/run_{id}" \\
        --design design_gsmf/design_parameters.json --out-dir sfrd_measured
    # SFR.txt files not inside run directories (e.g. downloaded): give the file
    # template and the box size
    python measure_sfrd.py --sfr-template "/data/sfr/LH_{id}.txt" --box-mpc 37.2523 \\
        --design design.json --out-dir sfrd_measured
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

RELATION = "cosmic_star_formation_history"
_MPC_CM = 3.08567758e24


def parse_bins(s):
    lo, hi, step = (float(v) for v in s.split(":"))
    return np.round(np.arange(lo, hi + 0.5 * step, step), 6)


def sfr_unit_msun_per_yr(path):
    """Msun/yr per internal SFR unit, from the header block of column (7)."""
    block = False
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if re.match(r"#\s*\(7\)", line):
                block = True
            elif block and re.match(r"#\s*\(\d+\)", line):
                break
            elif block:
                m = re.search(r"Unit\s*=\s*([0-9.eE+-]+)\s*Msun/yr", line)
                if m:
                    return float(m.group(1))
    raise ValueError(f"{path}: no 'Unit = ... Msun/yr' line for column (7) in the header")


def read_sfr_txt(path):
    """(t, z, sfr) arrays in internal units, one row per step (last occurrence)."""
    rows = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            v = line.split()
            if len(v) < 8:
                continue                       # truncated last line of a killed run
            try:
                rows[int(v[0])] = (float(v[1]), float(v[3]), float(v[7]))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"{path}: no data rows")
    a = np.array([rows[k] for k in sorted(rows)])
    return a[:, 0], a[:, 1], a[:, 2]


def box_mpc_from_snapshot(run_dir):
    """Comoving box side [Mpc] from the first readable *.hdf5 snapshot in run_dir."""
    import h5py
    for f in sorted(Path(run_dir).glob("*.hdf5")):
        try:
            with h5py.File(f, "r") as h:
                if "Header" not in h or "BoxSize" not in h["Header"].attrs:
                    continue
                box = float(np.atleast_1d(h["Header"].attrs["BoxSize"])[0])
                ul = _MPC_CM
                if "InternalCodeUnits" in h:
                    ul = float(np.atleast_1d(h["InternalCodeUnits"].attrs["Unit length in cgs (U_L)"])[0])
                return box * ul / _MPC_CM
        except OSError:
            continue                           # half-written snapshot
    raise ValueError(f"no readable snapshot with Header/BoxSize in {run_dir}; use --box-mpc")


def sfrd_binned(t, z, sfr, sfr_unit, box_mpc, edges, min_steps=5, min_error=0.01):
    """Time-weighted mean SFRD [Msun/yr/cMpc^3] in bins of log10(1+z).
    Returns centres (log10(1+z)), log10 SFRD, error [dex], steps per bin."""
    o = np.argsort(t)
    t, z, sfr = t[o], z[o], sfr[o]
    dt = np.gradient(t)
    x = np.log10(1.0 + np.maximum(z, 0.0))
    sfrd = sfr * sfr_unit / box_mpc ** 3
    xc, yc, ec, nc = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & (sfrd > 0) & (dt > 0)
        if m.sum() < min_steps:
            continue
        mean = np.sum(sfrd[m] * dt[m]) / np.sum(dt[m])
        err = np.std(np.log10(sfrd[m])) / np.sqrt(m.sum())
        xc.append(0.5 * (a + b)); yc.append(np.log10(mean))
        ec.append(max(err, min_error)); nc.append(int(m.sum()))
    return np.array(xc), np.array(yc), np.array(ec), np.array(nc)


def write_yaml(path, logx, logy, logerr, counts, comment):
    """swiftemulator `lines: mean:` file; values LINEAR, log error as asymmetric
    linear scatter so that load_pipeline_outputs(log_dependent=...) gives +-err."""
    y = 10.0 ** logy
    lower, upper = y - y * 10.0 ** (-logerr), y * 10.0 ** logerr - y
    data = {RELATION: {
        "lines": {
            "mean": {"centers": [float(v) for v in 10.0 ** logx], "centers_units": "dimensionless (1+z)",
                     "values": [float(v) for v in y], "values_units": "Msun/yr/Mpc**3 (comoving)",
                     "scatter": [[float(v) for v in lower], [float(v) for v in upper]]},
            "histogram": {"centers": [float(v) for v in 10.0 ** logx],
                          "values": [int(v) for v in counts]},
        },
        "metadata": {"comment": comment},
    }}
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-template", help='run directory with SFR.txt and a snapshot, with "{id}"')
    g.add_argument("--sfr-template", help='SFR.txt path with "{id}" (needs --box-mpc)')
    p.add_argument("--design", type=Path, required=True, help="design_parameters.json (run ids)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", default=None, help="comma-separated run ids (default: all in the design)")
    p.add_argument("--box-mpc", type=float, default=None,
                   help="comoving box side [Mpc, no h]; default: from a snapshot of each run")
    p.add_argument("--bins", default="0:1:0.05", help="log10(1+z) bin edges lo:hi:step")
    p.add_argument("--min-steps", type=int, default=5, help="minimum time steps per bin")
    p.add_argument("--min-error", type=float, default=0.01, help="error floor per bin [dex]")
    args = p.parse_args()
    if args.sfr_template and args.box_mpc is None:
        p.error("--sfr-template needs --box-mpc")
    edges = parse_bins(args.bins)
    ids = list(json.loads(args.design.read_text()))
    if args.runs:
        ids = [r for r in args.runs.split(",") if r]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done, missing = [], []
    for rid in ids:
        if args.run_template:
            run = Path(args.run_template.format(id=rid))
            f = run / "SFR.txt"
        else:
            run, f = None, Path(args.sfr_template.format(id=rid))
        if not f.exists():
            missing.append(rid)
            continue
        try:
            unit = sfr_unit_msun_per_yr(f)
            t, z, sfr = read_sfr_txt(f)
            box = args.box_mpc if args.box_mpc is not None else box_mpc_from_snapshot(run)
        except (OSError, ValueError) as e:
            print(f"run {rid}: {e}, skipped")
            missing.append(rid)
            continue
        x, y, e, n = sfrd_binned(t, z, sfr, unit, box, edges, args.min_steps, args.min_error)
        if z.min() > 1e-3:
            print(f"run {rid}: SFR.txt ends at z = {z.min():.3f} (run not finished)")
        write_yaml(args.out_dir / f"run_{rid}.yml", x, y, e, n,
                   f"SFRD from {f}: box {box:.4g} cMpc, SFR unit {unit:.6g} Msun/yr, "
                   f"time-weighted mean per log10(1+z) bin")
        done.append(rid)
        print(f"run {rid}: {len(x)} bins, z = {z.min():.3f}-{z.max():.2f}, box {box:.4g} cMpc")
    print(f"wrote {len(done)} runs to {args.out_dir}/" + (f"; no SFR.txt: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
