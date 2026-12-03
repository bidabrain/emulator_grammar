#!/usr/bin/env python3
"""
Stage 1 of the calibration: Latin-hypercube design of the feedback parameters.

Writes, into a NEW directory (--out; refuses to overwrite an existing one):
    run_<id>.yml            SWIFT parameter file = --base with the design
                            parameters replaced (SWIFT values)
    design_parameters.json  {id: {parameter: value}} in SAMPLING space (log10
                            for the log-sampled parameters, see
                            gsmf_parameters.LOG_PARAMS); Stages 4-5 read it
    design_spec.json        the parameter set used: names, limits, which are
                            log-sampled, seed, base file; calibrate_gsmf.py
                            takes its prior box from here
    design_corner.png       the design points

Parameter sets (--spec, defined in gsmf_parameters.py):
    pilot   the 6 parameters / ranges of the 6-point pilot designs
    bprime  7 parameters: + AGN coupling efficiency; f_E,max [0.5, 5],
            f_E,min [0.05, 0.3], log M_seed [4.5, 6]

    # 40-point 7-parameter design
    PYTHONPATH=. python design_gsmf.py --spec bprime --n 40 --seed 2034 \\
        --base templet.yml --out design_gsmf_v2

    # the original pilot design (6 points, pilot ranges, 25 cMpc template)
    PYTHONPATH=. python design_gsmf.py --spec pilot --n 6 --base templet.yml --out design_gsmf_new

Run ids are 0..n-1 (+ --first-id). The hypercube is pyDOE's maximin LHS via
swiftemulator.design.latin, made reproducible with --seed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from swiftemulator.design import latin
from swiftemulator.io.swift import write_parameter_files
from gsmf_parameters import LOG_PARAMS, RANGES, get_spec, transforms_for


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", choices=sorted(RANGES), default="pilot", help="parameter set")
    p.add_argument("--n", type=int, required=True, help="number of design points (simulations)")
    p.add_argument("--out", type=Path, required=True, help="NEW output directory")
    p.add_argument("--base", type=Path, default=Path("templet.yml"), help="SWIFT template .yml")
    p.add_argument("--seed", type=int, default=2026, help="random seed of the hypercube")
    p.add_argument("--first-id", type=int, default=0, help="id of the first run")
    args = p.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out (existing designs are never overwritten)")
    if not args.base.exists():
        raise SystemExit(f"base parameter file {args.base} not found")
    spec = get_spec(args.spec)
    names = spec.parameter_names
    base = yaml.safe_load(args.base.read_text())
    for n in names:
        sec, key = n.split(":")
        if key not in (base.get(sec) or {}):
            raise SystemExit(f"{n} is not in {args.base}")

    np.random.seed(args.seed)                    # pyDOE's lhs draws from numpy's global state
    mp = latin.create_hypercube(model_specification=spec, number_of_samples=args.n)
    if args.first_id:
        mp.model_parameters = {str(int(k) + args.first_id): v for k, v in mp.model_parameters.items()}
    params = mp.model_parameters

    # min <= max for the ColibrePressure energy fractions
    lo = "EAGLEFeedback:SNII_energy_fraction_min"
    hi = "EAGLEFeedback:SNII_energy_fraction_max"
    bad = [k for k, v in params.items() if lo in v and hi in v and v[lo] > v[hi]]
    if bad:
        raise SystemExit(f"runs {bad}: f_E,min > f_E,max; fix the ranges in gsmf_parameters.py")

    args.out.mkdir(parents=True)
    mp.plot_model(model_specification=spec, filename=args.out / "design_corner.png",
                  corner_kwargs=dict(bins=8))
    write_parameter_files(filenames={k: args.out / f"run_{k}.yml" for k in params},
                          model_parameters=mp, parameter_transforms=transforms_for(names),
                          base_parameter_file=args.base)
    (args.out / "design_parameters.json").write_text(json.dumps(params, indent=2))
    (args.out / "design_spec.json").write_text(json.dumps({
        "spec": args.spec, "parameter_names": names,
        "parameter_limits": [list(map(float, l)) for l in spec.parameter_limits],
        "log_sampled": [n for n in names if n in LOG_PARAMS],
        "n": args.n, "seed": args.seed, "first_id": args.first_id,
        "base_parameter_file": str(args.base.resolve())}, indent=2))
    print(f"spec {args.spec}: {len(names)} parameters, {args.n} points, seed {args.seed}")
    print(f"base config : {args.base}")
    print(f"wrote {args.out}/: run_*.yml, design_parameters.json, design_spec.json, design_corner.png")


if __name__ == "__main__":
    main()
