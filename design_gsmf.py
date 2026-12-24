#!/usr/bin/env python3
"""
Stage 1 of the calibration: space-filling design of the feedback parameters
(maximin Latin hypercube by default, or a scrambled Sobol sequence).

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
or any other set from a JSON file (--spec-file, format in
gsmf_parameters.load_spec_file): parameter names ("Section:key" of the .yml),
ranges in sampling space, which are log-sampled, axis labels. Use it for a new
subgrid model (e.g. SIMBA) instead of editing gsmf_parameters.py.

Samplers (--sampler):
    lhs     pyDOE maximin Latin hypercube (swiftemulator.design.latin), default
    sobol   scrambled Sobol sequence (scipy.stats.qmc.Sobol). Best balanced for
            --n a power of 2; the first 2^k points of a longer sequence with the
            same --seed are the same, so a design can be extended
            (--n 64 --first-id 32 --skip 32 adds points 32..63 to a 32-run one).

    # 40-point 7-parameter design
    PYTHONPATH=. python design_gsmf.py --spec bprime --n 40 --seed 2034 \\
        --base templet.yml --out design_gsmf_v2

    # the original pilot design (6 points, pilot ranges, 25 cMpc template)
    PYTHONPATH=. python design_gsmf.py --spec pilot --n 6 --base templet.yml --out design_gsmf_new

    # 32-point Sobol design of a parameter set defined in a JSON file
    PYTHONPATH=. python design_gsmf.py --spec-file simba_spec.json --sampler sobol \\
        --n 32 --seed 1 --base templet_simba.yml --out design_simba

Run ids are 0..n-1 (+ --first-id). Both samplers are reproducible with --seed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from swiftemulator.design import latin
from swiftemulator.design.transform import transform_to_model_spec
from swiftemulator.io.swift import write_parameter_files
from gsmf_parameters import LOG_PARAMS, RANGES, get_spec, load_spec_file, make_spec, transforms_for


def sobol_design(spec, n, seed, skip=0):
    """Scrambled Sobol points (n of them, after the first `skip`) in the prior box."""
    from scipy.stats import qmc
    if n & (n - 1) or (skip and skip & (skip - 1)):
        print(f"note: Sobol balance properties hold for powers of 2 (n={n}, skip={skip})")
    sampler = qmc.Sobol(d=spec.number_of_parameters, scramble=True, seed=seed)
    if skip:
        sampler.fast_forward(skip)
    unit = sampler.random(n)
    return transform_to_model_spec(input_array=unit, model_specification=spec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--spec", choices=sorted(RANGES), default=None,
                   help="built-in parameter set (default pilot)")
    g.add_argument("--spec-file", type=Path, default=None,
                   help="parameter set from a JSON file (see gsmf_parameters.load_spec_file)")
    p.add_argument("--sampler", choices=("lhs", "sobol"), default="lhs",
                   help="maximin Latin hypercube (default) or scrambled Sobol sequence")
    p.add_argument("--skip", type=int, default=0,
                   help="sobol only: skip the first SKIP points of the sequence (to extend a design)")
    p.add_argument("--n", type=int, required=True, help="number of design points (simulations)")
    p.add_argument("--out", type=Path, required=True, help="NEW output directory")
    p.add_argument("--base", type=Path, default=Path("templet.yml"), help="SWIFT template .yml")
    p.add_argument("--seed", type=int, default=2026, help="random seed of the design")
    p.add_argument("--first-id", type=int, default=0, help="id of the first run")
    args = p.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out (existing designs are never overwritten)")
    if not args.base.exists():
        raise SystemExit(f"base parameter file {args.base} not found")
    if args.skip and args.sampler != "sobol":
        raise SystemExit("--skip only applies to --sampler sobol")
    if args.spec_file:
        spec_name, ranges, log_params, labels = load_spec_file(args.spec_file)
        spec = make_spec(ranges, labels)
    else:
        spec_name, log_params = args.spec or "pilot", LOG_PARAMS
        spec = get_spec(spec_name)
    names = spec.parameter_names
    base = yaml.safe_load(args.base.read_text())
    for n in names:
        sec, key = n.split(":")
        if key not in (base.get(sec) or {}):
            raise SystemExit(f"{n} is not in {args.base}")

    if args.sampler == "sobol":
        mp = sobol_design(spec, args.n, args.seed, args.skip)
    else:
        np.random.seed(args.seed)                # pyDOE's lhs draws from numpy's global state
        mp = latin.create_hypercube(model_specification=spec, number_of_samples=args.n)
    if args.first_id:
        mp.model_parameters = {str(int(k) + args.first_id): v for k, v in mp.model_parameters.items()}
    params = mp.model_parameters

    # min <= max for the ColibrePressure energy fractions
    lo = "EAGLEFeedback:SNII_energy_fraction_min"
    hi = "EAGLEFeedback:SNII_energy_fraction_max"
    bad = [k for k, v in params.items() if lo in v and hi in v and v[lo] > v[hi]]
    if bad:
        raise SystemExit(f"runs {bad}: f_E,min > f_E,max; fix the parameter ranges")

    args.out.mkdir(parents=True)
    mp.plot_model(model_specification=spec, filename=args.out / "design_corner.png",
                  corner_kwargs=dict(bins=8))
    write_parameter_files(filenames={k: args.out / f"run_{k}.yml" for k in params},
                          model_parameters=mp, parameter_transforms=transforms_for(names, log_params),
                          base_parameter_file=args.base)
    (args.out / "design_parameters.json").write_text(json.dumps(params, indent=2))
    (args.out / "design_spec.json").write_text(json.dumps({
        "spec": spec_name, "parameter_names": names,
        "parameter_limits": [list(map(float, l)) for l in spec.parameter_limits],
        "log_sampled": [n for n in names if n in log_params],
        "labels": dict(zip(names, spec.parameter_printable_names)),
        "spec_file": str(args.spec_file.resolve()) if args.spec_file else None,
        "sampler": args.sampler, "skip": args.skip,
        "n": args.n, "seed": args.seed, "first_id": args.first_id,
        "base_parameter_file": str(args.base.resolve())}, indent=2))
    print(f"spec {spec_name}: {len(names)} parameters, {args.n} points ({args.sampler}), seed {args.seed}")
    print(f"base config : {args.base}")
    print(f"wrote {args.out}/: run_*.yml, design_parameters.json, design_spec.json, design_corner.png")


if __name__ == "__main__":
    main()
