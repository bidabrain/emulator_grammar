#!/usr/bin/env python3
"""
Stage 5 of the GSMF calibration: train a Gaussian-process emulator on the
measured z=0 GSMFs and calibrate the 6 feedback parameters against the
observed GSMF (Driver+2022).

Inputs
    --design        design_parameters.json from Stage 1 (sampling space: three
                    parameters in log10, see gsmf_parameters.py)
    --measured-dir  Stage 4 output for ONE aperture, e.g. gsmf_measured/ap_50kpc
                    (run_<id>.yml, physical Msun and Mpc^-3)

Steps
    1. Load every run that has a GSMF file; bins with N=1 (infinite log error)
       are dropped, then only bins inside --fit-range are kept.
    2. Train swiftemulator's GaussianProcessEmulator on log10 phi(log10 M*,
       theta) with a mean model (--mean-model, default auto: linear with
       >= 12 runs, else constant) and report a leave-one-out
       cross-check (how well each run is predicted from the others).
    3. Penalty scan: emulate --n-scan uniform random points in the prior box
       and score each with the capped L2 penalty of swiftemulator's
       L2PenaltyCalculator, min(((obs - model) / offset)^2, 1), averaged over
       the fit range.
    4. MCMC (emcee): flat prior on the box, Gaussian likelihood in log10 phi
       with variance = emulator variance + obs_sigma^2, walkers started around
       the best penalty point.

Outputs (--out-dir)
    summary.json, penalty_scan_top.csv, loo_crosscheck.csv, mcmc_chain.npz,
    bestfit_penalty.yml / bestfit_mcmc_median.yml (SWIFT parameter files from
    --base-yml with the 6 keys replaced), and figures
    gsmf_training.png, loo_crosscheck.png, calibration.png, mcmc_corner.png.

Observations: Driver+2022 GAMA DR4 z<0.1 total GSMF, double Schechter fit
(logM*=10.745, log phi1=-2.437, a1=-0.466, log phi2=-3.201, a2=-1.530) for
H0=70. Converted to the simulation h (--hubble): M ~ h^-2, phi ~ h^3.

    PYTHONPATH=. python calibrate_gsmf.py \
        --design design_gsmf/design_parameters.json \
        --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from swiftemulator import ModelParameters, ModelValues  # noqa: E402
from swiftemulator.emulators.gaussian_process import GaussianProcessEmulator  # noqa: E402
from swiftemulator.io.swift import load_pipeline_outputs, write_parameter_files  # noqa: E402
from swiftemulator import mean_models  # noqa: E402

from gsmf_parameters import SPEC, TRANSFORMS  # noqa: E402

SCALING = "stellar_mass_function"
NAMES = SPEC.parameter_names
LIMITS = np.array(SPEC.parameter_limits, dtype=float)
LABELS = SPEC.parameter_printable_names


# ---------------------------------------------------------------- observations
def driver2022_logphi(logm, hubble):
    """log10 phi [Mpc^-3 dex^-1] of Driver+2022 at log10 M* [Msun], both for
    the simulation h (fit published for H0=70)."""
    h70 = 0.7
    logm70 = logm + 2.0 * np.log10(hubble / h70)        # M ~ h^-2
    x = 10.0 ** (logm70 - 10.745)
    phi = np.log(10.0) * np.exp(-x) * (10 ** -2.437 * x ** (1 - 0.466)
                                       + 10 ** -3.201 * x ** (1 - 1.530))
    return np.log10(phi) + 3.0 * np.log10(hubble / h70)  # phi ~ h^3


# ---------------------------------------------------------------- emulator
def make_mean_model(kind):
    if kind == "none":
        return None
    if kind == "offset":
        return mean_models.OffsetMeanModel()
    if kind == "linear":
        return mean_models.LinearMeanModel()
    if kind == "poly2":
        return mean_models.PolynomialMeanModel(degree=2)
    raise ValueError(kind)


def train(params, values, mean_model):
    emu = GaussianProcessEmulator(mean_model=make_mean_model(mean_model))
    emu.fit_model(model_specification=SPEC, model_parameters=params, model_values=values)
    return emu


def predict(emu, logm, thetas, return_var=True, chunk=20000):
    """Emulate log10 phi at the masses `logm` for many parameter vectors.
    thetas: (n, 6) in NAMES order. Returns (n, len(logm)) mean [, variance]."""
    thetas = np.atleast_2d(thetas)
    n, m = len(thetas), len(logm)
    t = np.empty((n * m, 1 + len(NAMES)), dtype=np.float64)
    t[:, 0] = np.tile(logm, n)
    t[:, 1:] = np.repeat(thetas, m, axis=0)
    mu = np.empty(n * m)
    var = np.empty(n * m) if return_var else None
    for i in range(0, n * m, chunk):
        out = emu.emulator.predict(emu.dependent_variables, t[i:i + chunk],
                                   return_cov=False, return_var=return_var)
        if return_var:
            mu[i:i + chunk], var[i:i + chunk] = out
        else:
            mu[i:i + chunk] = out
    mu = mu.reshape(n, m)
    return (mu, var.reshape(n, m)) if return_var else mu


def to_swift(theta):
    """Sampling-space vector -> {name: value SWIFT reads}."""
    return {k: float(TRANSFORMS[k](v)) if k in TRANSFORMS else float(v)
            for k, v in zip(NAMES, theta)}


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, default=Path("design_gsmf/design_parameters.json"))
    p.add_argument("--measured-dir", type=Path, required=True,
                   help="Stage 4 output for one aperture (run_<id>.yml files)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fit-range", type=float, nargs=2, default=[8.5, 11.0],
                   metavar=("LO", "HI"),
                   help="log10 M* [Msun] range used for training and calibration; "
                        "keep LO above the 32-star-particle limit")
    p.add_argument("--grid-step", type=float, default=0.1,
                   help="log10 M* step of the grid the emulator is compared to the obs on")
    p.add_argument("--hubble", type=float, default=0.6933,
                   help="simulation h, for converting Driver+2022 from H0=70")
    p.add_argument("--obs-sigma", type=float, default=0.1,
                   help="observational + systematic uncertainty in log10 phi [dex]")
    p.add_argument("--penalty-offset", type=float, default=0.2,
                   help="L2 penalty reaches its cap at this offset from the obs [dex]")
    p.add_argument("--mean-model", choices=("auto", "none", "offset", "linear", "poly2"),
                   default="auto",
                   help="GP mean model. auto = linear if there are >= 2 x n_params runs, "
                        "else offset (a linear surface in 7 dimensions fitted to a few "
                        "runs extrapolates wildly in the leave-one-out check)")
    p.add_argument("--n-scan", type=int, default=50000)
    p.add_argument("--walkers", type=int, default=48)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--burn", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-yml", type=Path, default=Path("templet.yml"),
                   help="SWIFT template for the best-fit parameter files")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = args.fit_range

    # ---- 1. data
    design = json.loads(args.design.read_text())
    for rid, par in design.items():
        if set(par) != set(NAMES):
            raise SystemExit(f"run {rid}: parameter names differ from gsmf_parameters.SPEC")
    files = {rid: args.measured_dir / f"run_{rid}.yml" for rid in design}
    missing = sorted((r for r, f in files.items() if not f.exists()), key=int)
    files = {r: f for r, f in files.items() if f.exists()}
    print(f"runs with a GSMF: {sorted(files, key=int)}; missing: {missing}")
    if len(files) < 3:
        raise SystemExit("need at least 3 runs to train and cross-check")

    vals, units = load_pipeline_outputs(filenames=files, scaling_relations=[SCALING],
                                        log_independent=[SCALING], log_dependent=[SCALING],
                                        sanitize_output=True)
    vals = vals[SCALING]
    clipped = {}
    for rid, d in vals.model_values.items():
        m = (d["independent"] >= lo) & (d["independent"] <= hi)
        if m.sum() < 2:
            print(f"  run {rid}: only {m.sum()} bins in fit range, dropped")
            continue
        clipped[rid] = {k: np.asarray(v)[m] for k, v in d.items()}
    ids = sorted(clipped, key=int)
    values = ModelValues(model_values=clipped)
    params = ModelParameters(model_parameters={r: design[r] for r in ids})
    theta_runs = np.array([[design[r][n] for n in NAMES] for r in ids])
    if len(ids) < 2 * len(NAMES):
        print(f"WARNING: {len(ids)} runs for {len(NAMES)} parameters; the emulator is "
              "not trustworthy (aim for >= 8 runs per parameter). Use this only to "
              "test the pipeline.")

    if args.mean_model == "auto":
        args.mean_model = "linear" if len(ids) >= 2 * len(NAMES) else "offset"
        print(f"mean model: {args.mean_model} ({len(ids)} runs)")
    grid = np.arange(lo, hi + 1e-9, args.grid_step)
    obs = driver2022_logphi(grid, args.hubble)

    # ---- 2. train + leave-one-out
    emu = train(params, values, args.mean_model)
    loo_rows = []
    for r in ids:
        rest = [x for x in ids if x != r]
        e = train(ModelParameters(model_parameters={x: design[x] for x in rest}),
                  ModelValues(model_values={x: clipped[x] for x in rest}), args.mean_model)
        x = clipped[r]["independent"]
        mu, var = predict(e, x, np.array([[design[r][n] for n in NAMES]]))
        for xi, yi, ei, mi, vi in zip(x, clipped[r]["dependent"], clipped[r]["dependent_error"],
                                      mu[0], var[0]):
            loo_rows.append([r, xi, yi, ei, mi, np.sqrt(max(vi, 0.0))])
    loo = np.array([row[1:] for row in loo_rows], dtype=float)
    loo_rms = float(np.sqrt(np.mean((loo[:, 3] - loo[:, 1]) ** 2)))
    print(f"leave-one-out: rms(pred - true) = {loo_rms:.3f} dex over {len(loo)} bins")

    # ---- 3. penalty scan
    scan = LIMITS[:, 0] + rng.random((args.n_scan, len(NAMES))) * (LIMITS[:, 1] - LIMITS[:, 0])
    mu_scan = predict(emu, grid, scan, return_var=False)
    pen = np.minimum(((mu_scan - obs) / args.penalty_offset) ** 2, 1.0).mean(axis=1)
    order = np.argsort(pen)
    best_pen = scan[order[0]]
    run_pen = np.minimum(((predict(emu, grid, theta_runs, return_var=False) - obs)
                          / args.penalty_offset) ** 2, 1.0).mean(axis=1)
    print(f"penalty scan: best {pen[order[0]]:.3f} (runs: "
          + ", ".join(f"{r}={v:.3f}" for r, v in zip(ids, run_pen)) + ")")

    # ---- 4. MCMC
    import emcee

    def log_prob(thetas):
        thetas = np.atleast_2d(thetas)
        lp = np.full(len(thetas), -np.inf)
        inside = np.all((thetas >= LIMITS[:, 0]) & (thetas <= LIMITS[:, 1]), axis=1)
        if inside.any():
            mu, var = predict(emu, grid, thetas[inside])
            s2 = np.maximum(var, 0.0) + args.obs_sigma ** 2
            lp[inside] = -0.5 * np.sum((mu - obs) ** 2 / s2 + np.log(s2), axis=1)
        return lp

    width = 0.02 * (LIMITS[:, 1] - LIMITS[:, 0])
    p0 = np.clip(best_pen + width * rng.standard_normal((args.walkers, len(NAMES))),
                 LIMITS[:, 0] + 1e-9, LIMITS[:, 1] - 1e-9)
    np.random.seed(args.seed)                  # emcee draws from the global state
    sampler = emcee.EnsembleSampler(args.walkers, len(NAMES), log_prob, vectorize=True)
    sampler.run_mcmc(p0, args.steps, progress=False)
    chain = sampler.get_chain(discard=args.burn, flat=True)
    logp = sampler.get_log_prob(discard=args.burn, flat=True)
    try:
        tau = sampler.get_autocorr_time(discard=args.burn, quiet=True)
    except Exception:
        tau = np.full(len(NAMES), np.nan)
    acc = float(np.mean(sampler.acceptance_fraction))
    q = np.percentile(chain, [16, 50, 84], axis=0)
    map_theta = chain[np.argmax(logp)]
    print(f"MCMC: acceptance {acc:.2f}, max autocorr {np.nanmax(tau):.0f} steps "
          f"({args.steps - args.burn} kept)")

    # ---- outputs: tables
    with open(out / "penalty_scan_top.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "penalty"] + NAMES)
        for k, i in enumerate(order[:50]):
            w.writerow([k, f"{pen[i]:.4f}"] + [f"{v:.5g}" for v in scan[i]])
    with open(out / "loo_crosscheck.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "log10M", "log10phi_true", "err_true", "log10phi_pred", "sigma_pred"])
        w.writerows(loo_rows)
    np.savez(out / "mcmc_chain.npz", chain=sampler.get_chain(), log_prob=sampler.get_log_prob(),
             names=np.array(NAMES), burn=args.burn)

    mu_best, var_best = predict(emu, grid, best_pen)
    mu_med, var_med = predict(emu, grid, q[1])
    summary = {
        "runs_used": ids, "runs_missing": missing, "measured_dir": str(args.measured_dir),
        "fit_range_log10Msun": [lo, hi], "hubble": args.hubble, "obs": "Driver+2022",
        "obs_sigma_dex": args.obs_sigma, "penalty_offset_dex": args.penalty_offset,
        "mean_model": args.mean_model, "loo_rms_dex": loo_rms,
        "penalty_best": {"penalty": float(pen[order[0]]),
                         "sampling_space": dict(zip(NAMES, map(float, best_pen))),
                         "swift": to_swift(best_pen),
                         "rms_vs_obs_dex": float(np.sqrt(np.mean((mu_best[0] - obs) ** 2)))},
        "penalty_runs": dict(zip(ids, map(float, run_pen))),
        "mcmc": {"walkers": args.walkers, "steps": args.steps, "burn": args.burn,
                 "acceptance": acc, "autocorr_steps": [float(t) for t in tau],
                 "p16": dict(zip(NAMES, map(float, q[0]))),
                 "median": dict(zip(NAMES, map(float, q[1]))),
                 "p84": dict(zip(NAMES, map(float, q[2]))),
                 "map": dict(zip(NAMES, map(float, map_theta))),
                 "median_swift": to_swift(q[1]),
                 "rms_vs_obs_dex_at_median": float(np.sqrt(np.mean((mu_med[0] - obs) ** 2)))},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- outputs: best-fit SWIFT parameter files
    if args.base_yml.exists():
        bf = ModelParameters(model_parameters={
            "penalty": dict(zip(NAMES, map(float, best_pen))),
            "mcmc_median": dict(zip(NAMES, map(float, q[1])))})
        write_parameter_files(
            filenames={"penalty": out / "bestfit_penalty.yml",
                       "mcmc_median": out / "bestfit_mcmc_median.yml"},
            model_parameters=bf, parameter_transforms=TRANSFORMS,
            base_parameter_file=args.base_yml)
    else:
        print(f"note: {args.base_yml} not found, no best-fit .yml written")

    # ---- outputs: figures
    obs_full = np.linspace(7.5, 12.0, 200)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for r in ids:
        d = vals.model_values[r]
        ax.errorbar(d["independent"], d["dependent"], yerr=d["dependent_error"],
                    fmt="o-", ms=3, lw=1, capsize=2, label=f"run {r}")
    ax.plot(obs_full, driver2022_logphi(obs_full, args.hubble), "k-", lw=2, label="Driver+2022")
    ax.axvspan(lo, hi, color="0.9", zorder=0, label="fit range")
    ax.set(xlabel=r"$\log_{10} M_\star\,[M_\odot]$",
           ylabel=r"$\log_{10}\phi\,[{\rm Mpc^{-3}\,dex^{-1}}]$", title="Training GSMFs",
           xlim=(7.5, 12.0), ylim=(obs.min() - 2.0, obs.max() + 1.0))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "gsmf_training.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.errorbar(loo[:, 1], loo[:, 3], xerr=loo[:, 2], yerr=loo[:, 4], fmt="o", ms=3, alpha=0.7)
    a, b = loo[:, [1, 3]].min(), loo[:, [1, 3]].max()
    ax.plot([a, b], [a, b], "k-", lw=1)
    ax.set(xlabel=r"true $\log_{10}\phi$", ylabel=r"leave-one-out prediction",
           title=f"LOO cross-check, rms = {loo_rms:.3f} dex")
    fig.tight_layout(); fig.savefig(out / "loo_crosscheck.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(obs_full, driver2022_logphi(obs_full, args.hubble), "k-", lw=2, label="Driver+2022")
    ax.fill_between(grid, obs - args.obs_sigma, obs + args.obs_sigma, color="0.85",
                    label=fr"obs $\pm${args.obs_sigma} dex")
    for (mu, var), lab, c in (((mu_best, var_best), "emulator, best penalty", "C1"),
                              ((mu_med, var_med), "emulator, MCMC median", "C2")):
        s = np.sqrt(np.maximum(var[0], 0))
        ax.plot(grid, mu[0], color=c, lw=2, label=lab)
        ax.fill_between(grid, mu[0] - s, mu[0] + s, color=c, alpha=0.25)
    ax.set(xlabel=r"$\log_{10} M_\star\,[M_\odot]$",
           ylabel=r"$\log_{10}\phi\,[{\rm Mpc^{-3}\,dex^{-1}}]$",
           title=f"Calibration ({len(ids)} runs)", xlim=(lo - 0.5, hi + 0.5),
           ylim=(obs.min() - 1.0, obs.max() + 0.7))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=150); plt.close(fig)

    import corner
    fig = corner.corner(chain, labels=LABELS, range=[tuple(l) for l in LIMITS],
                        quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".2f",
                        truths=best_pen, truth_color="C1")
    fig.savefig(out / "mcmc_corner.png", dpi=110); plt.close(fig)

    print(f"best penalty point (SWIFT values): {to_swift(best_pen)}")
    print(f"MCMC median (SWIFT values): {to_swift(q[1])}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
