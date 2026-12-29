#!/usr/bin/env python3
"""
Stage 5 of the calibration: train Gaussian-process emulators on the measured
z=0 relations of the design runs and calibrate the feedback parameters
against observations. The GSMF is the default target; the halo-based targets
are optional and can be combined with it in any way (--observables):

    gsmf      GSMF vs Driver+2022                       (Stage 4: measure_gsmf.py)
    bh_mhalo  median M_BH vs M200c vs Marasco+2021      (Stage 4b: measure_halos.py)
    fgas      median f_gas,500 vs M500c vs Lovisari+2015
              and Giodini+2009 (the IllustrisTNG data)  (Stage 4b: measure_halos.py)
    sfrd      cosmic SFR density vs redshift vs
              Madau & Dickinson 2014                    (Stage 4c: measure_sfrd.py)

Inputs
    --design             design_parameters.json from Stage 1 (sampling space:
                         three parameters in log10, see gsmf_parameters.py)
    --measured-dir       gsmf: Stage 4 output for ONE aperture (run_<id>.yml)
    --measured-dir-bh-mhalo, --measured-dir-fgas
                         Stage 4b output (OUT_DIR/bh_mhalo, OUT_DIR/fgas)
    --measured-dir-sfrd  Stage 4c output (measure_sfrd.py OUT_DIR)

Steps (each selected observable separately, then combined)
    1. Load every run that has all selected files; bins with infinite log
       error are dropped, then only bins inside that observable's fit range
       are kept (--fit-range, --fit-range-bh-mhalo, --fit-range-fgas,
       --fit-range-sfrd; the last one is in redshift).
    2. Train one swiftemulator GaussianProcessEmulator per observable on
       log10 y(log10 x, theta) with a mean model (--mean-model, default auto:
       linear with >= 12 runs, else constant) and run a leave-one-out
       cross-check (how well each run is predicted from the others).
       The model parameters enter the GP mapped to [0, 1] with the prior box
       (--input-scaling, default on; the abscissa log10 x is not scaled).
       swiftemulator starts every kernel length scale at 1 in input units, so
       on raw values a parameter with a range << 1 (e.g. Omega_b, 0.04) is
       invisible to the kernel and the hyperparameter fit stalls (CAMELS
       IllustrisTNG, 28 parameters: GSMF rms 0.25 -> 0.10 dex at 512 runs).
    3. Penalty scan: emulate --n-scan uniform random points in the prior box
       and score each with the capped L2 penalty of swiftemulator's
       L2PenaltyCalculator, min(((obs - model) / offset)^2, 1), averaged over
       the bins of each observable and then over the observables.
    4. MCMC (emcee): flat prior on the box; log-likelihood = sum over the
       observables of a Gaussian in log10 y with variance sigma_emu^2 +
       sigma_obs^2, each normalised by its number of bins (--normalize-bins,
       default on; see gaussian_loglike), walkers started around the best
       penalty point. sigma_emu is set by --emu-error (per observable):
         loo        (default) one constant, the leave-one-out rms of step 2, as
                    in COLIBRE (Chaikin+25); robust with few training runs
         gp         the GP predictive standard deviation at theta
         gp-scaled  k * GP standard deviation, with k fitted so that the
                    leave-one-out residuals have chi^2 per bin = 1
       The leave-one-out z-scores of the raw GP variance (rms, fraction with
       |z| < 1) are written to summary.json to show whether the GP variance
       is trustworthy (rms(z) ~ 1, ~68% within 1).

Observations (observations.py; tables in obs_data/)
    gsmf      Driver+2022 GAMA DR4 z<0.1 total GSMF, double Schechter fit
              (Table 7) for H0=70, plus --driver-renorm (default 0.0807 dex:
              renormalisation of GAMA to the SDSS volume x1.159 and evolution
              to z=0 x1.039, their Section 6; COLIBRE uses it). The fit is
              already corrected for Eddington bias, so no scatter is added to
              the simulated M*. sigma_obs = --obs-sigma (0.1 dex) everywhere.
              --gsmf-obs leja2020 --gsmf-redshift Z instead: the Leja+2020
              continuity model (Chabrier, 0.2 <= z <= 3) at redshift Z, for
              design runs measured at a z > 0 snapshot (--driver-renorm unused).
    bh_mhalo  Marasco+2021 Table 1, median log M_BH in the simulation's M200c
              bins (>= 3 galaxies); sigma_obs = bootstrap error of the median
              (+) --obs-syst-bh-mhalo (0.3 dex: dynamical BH samples favour
              massive BHs).
    fgas      Lovisari+2015 (20 groups) + Giodini+2009 (binned, M500 < 2e14):
              hydrostatic X-ray masses, --fgas-hse-bias (default 1 = none, as
              TNG). A line log f = a + b (log M500 - 13.5) is fitted and
              evaluated at the simulation's M500c bins: below ~2e13 this is an
              EXTRAPOLATION (our box has few such haloes). sigma_obs = fit
              error (+) --obs-syst-fgas (0.15 dex).
    sfrd      Madau & Dickinson 2014 eq. 15 (UV + IR compilation to z ~ 8),
              Salpeter -> Chabrier x0.63 (MD14's factor), evaluated at the simulation's
              log10(1+z) bins inside --fit-range-sfrd (default z = 0-4: above
              z ~ 3 the data are UV only with uncertain dust corrections, above
              z ~ 6 they depend on the faint-end integration limit, and a small
              low-resolution box misses the star formation of unresolved
              haloes). sigma_obs = --obs-sigma-sfrd (0.2 dex) everywhere.
    All converted to the simulation h (--hubble).

Outputs (--out-dir)
    summary.json (per observable under "observables"; for gsmf also the
    previous top-level keys), penalty_scan_top.csv, loo_crosscheck.csv (gsmf)
    and loo_crosscheck_<obs>.csv, mcmc_chain.npz, bestfit_penalty.yml /
    bestfit_mcmc_median.yml / bestfit_mcmc_map.yml (SWIFT parameter files from
    --base-yml with the 6 keys replaced), and figures gsmf_training.png /
    training_<obs>.png, loo_crosscheck.png / loo_<obs>.png, calibration.png
    (one panel per observable; emulator at the best penalty point, the MCMC
    median and the MCMC MAP), mcmc_corner.png.
    The MAP (highest-posterior sample) is the best fit; the MCMC median
    combines the six 1-D marginal medians and, when parameters are
    unconstrained, sits mid-box and need not fit well. summary.json gives the
    rms offset from each target at both (rms_vs_obs_dex_at_median / _at_map).

    PYTHONPATH=. python calibrate_gsmf.py \\
        --design design_gsmf/design_parameters.json \\
        --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
    # GSMF + BH-halo mass + gas fraction
    PYTHONPATH=. python calibrate_gsmf.py --observables gsmf,bh_mhalo,fgas \\
        --design design_gsmf/design_parameters.json \\
        --measured-dir gsmf_measured/ap_50kpc \\
        --measured-dir-bh-mhalo halos_measured/bh_mhalo \\
        --measured-dir-fgas halos_measured/fgas --out-dir calibration/all3
    # GSMF + cosmic SFR density (z = 0-4)
    PYTHONPATH=. python calibrate_gsmf.py --observables gsmf,sfrd \\
        --design design_gsmf/design_parameters.json \\
        --measured-dir gsmf_measured/ap_50kpc \\
        --measured-dir-sfrd sfrd_measured --out-dir calibration/gsmf_sfrd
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

from gsmf_parameters import SPEC, TRANSFORMS, make_spec  # noqa: E402
import observations  # noqa: E402
from observations import DRIVER2022_RENORM_DEX, driver2022_logphi  # noqa: E402,F401

SCALING = "stellar_mass_function"
NAMES = SPEC.parameter_names
LIMITS = np.array(SPEC.parameter_limits, dtype=float)
LABELS = SPEC.parameter_printable_names
PARAMETER_SET = "pilot (gsmf_parameters.SPEC)"
SCALE_INPUTS = True     # map the parameters to [0, 1] with LIMITS before the GP (--input-scaling)


def use_design_spec(spec_file):
    """Switch the parameter set (names, prior box, log-sampled parameters) to
    the one design_gsmf.py saved in design_spec.json. Designs made before that
    file existed (the 6-parameter pilots) keep the pilot set."""
    global SPEC, TRANSFORMS, NAMES, LIMITS, LABELS, PARAMETER_SET
    d = json.loads(Path(spec_file).read_text())
    SPEC = make_spec(dict(zip(d["parameter_names"], d["parameter_limits"])), d.get("labels"))
    TRANSFORMS = {n: (lambda x: 10.0 ** x) for n in d.get("log_sampled", [])}
    NAMES = SPEC.parameter_names
    LIMITS = np.array(SPEC.parameter_limits, dtype=float)
    LABELS = SPEC.parameter_printable_names
    PARAMETER_SET = f"{d.get('spec', '?')} ({spec_file})"

# name -> scaling relation in the Stage 4 YAML, axis labels
OBSERVABLES = {
    "gsmf": {"scaling": SCALING, "obs": "Driver+2022",
             "xlabel": r"$\log_{10} M_\star\,[M_\odot]$",
             "ylabel": r"$\log_{10}\phi\,[{\rm Mpc^{-3}\,dex^{-1}}]$"},
    "bh_mhalo": {"scaling": "bh_mass_halo_mass", "obs": "Marasco+2021",
                 "xlabel": r"$\log_{10} M_{\rm 200c}\,[M_\odot]$",
                 "ylabel": r"$\log_{10} M_{\rm BH}\,[M_\odot]$"},
    "fgas": {"scaling": "gas_fraction_halo_mass", "obs": "Lovisari+2015, Giodini+2009 (fit)",
             "xlabel": r"$\log_{10} M_{\rm 500c}\,[M_\odot]$",
             "ylabel": r"$\log_{10} f_{\rm gas,500}$"},
    "sfrd": {"scaling": "cosmic_star_formation_history", "obs": "Madau & Dickinson 2014",
             "xlabel": r"$\log_{10}(1+z)$",
             "ylabel": r"$\log_{10}\,{\rm SFRD}\,[M_\odot\,{\rm yr^{-1}\,cMpc^{-3}}]$"},
}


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


def to_unit(thetas):
    """Parameters (n, len(NAMES)) in NAMES order -> [0, 1] over the prior box LIMITS."""
    return (np.asarray(thetas, dtype=float) - LIMITS[:, 0]) / (LIMITS[:, 1] - LIMITS[:, 0])


def train(params, values, mean_model):
    """GP emulator of one observable. With SCALE_INPUTS the parameters are mapped to
    [0, 1] first; the emulator remembers this (emu.unit_inputs) and predict() applies
    the same map, so callers always pass parameters in sampling space."""
    if SCALE_INPUTS:
        mp = params.model_parameters
        u = to_unit([[mp[r][n] for n in NAMES] for r in mp])
        params = ModelParameters(model_parameters={r: dict(zip(NAMES, map(float, row)))
                                                   for r, row in zip(mp, u)})
    emu = GaussianProcessEmulator(mean_model=make_mean_model(mean_model))
    emu.fit_model(model_specification=SPEC, model_parameters=params, model_values=values)
    emu.unit_inputs = SCALE_INPUTS
    return emu


def predict(emu, logm, thetas, return_var=True, chunk=20000):
    """Emulate log10 y at the abscissae `logm` for many parameter vectors.
    thetas: (n, len(NAMES)) in NAMES order. Returns (n, len(logm)) mean [, variance]."""
    thetas = np.atleast_2d(thetas)
    if getattr(emu, "unit_inputs", False):
        thetas = to_unit(thetas)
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


def gaussian_loglike(mu, obs, s2, normalize=True):
    """Gaussian log-likelihood of ONE observable for many parameter vectors.

    mu, s2 : (n_theta, n_bins) emulated values and total variance; obs : (n_bins,)
    Returns (n_theta,): -1/2 sum_n [(mu - obs)^2 / s2 + ln s2], divided by n_bins
    if `normalize` (the mean per-bin term, as FLAMINGO, Kugel+23 eq. 24).

    Normalising makes (i) the posterior independent of how finely the observable
    is sampled (--grid-step: the Driver+22 target is a smooth fit, so its "bins"
    are a choice, not independent data) and (ii) every observable carry the same
    weight when several are summed in log_prob. Side effect: the posterior is
    ~sqrt(n_bins) wider than with the plain sum.
    """
    lp = -0.5 * np.sum((mu - obs) ** 2 / s2 + np.log(s2), axis=1)
    return lp / mu.shape[1] if normalize else lp


def to_swift(theta):
    """Sampling-space vector -> {name: value SWIFT reads}."""
    return {k: float(TRANSFORMS[k](v)) if k in TRANSFORMS else float(v)
            for k, v in zip(NAMES, theta)}


def load_observable(files, scaling, lo, hi):
    """Stage 4 YAMLs -> {run: {independent, dependent, dependent_error}} in
    log10, clipped to [lo, hi]; runs with < 2 bins left are left out."""
    vals, _ = load_pipeline_outputs(filenames=files, scaling_relations=[scaling],
                                    log_independent=[scaling], log_dependent=[scaling],
                                    sanitize_output=True)
    raw = vals[scaling].model_values
    clipped = {}
    for rid, d in raw.items():
        m = (d["independent"] >= lo - 1e-9) & (d["independent"] <= hi + 1e-9)
        if m.sum() < 2:
            print(f"  {scaling}: run {rid} has only {m.sum()} bins in [{lo}, {hi}], dropped")
            continue
        clipped[rid] = {k: np.asarray(v)[m] for k, v in d.items()}
    return raw, clipped


def leave_one_out(ids, design, clipped, mean_model):
    """Rows [run, x, y_true, err_true, y_pred, sigma_gp] and the GP-variance
    check: rms, rms(z), fraction |z| < 1, scale factor k (chi^2/bin = 1)."""
    rows = []
    for r in ids:
        rest = [x for x in ids if x != r]
        e = train(ModelParameters(model_parameters={x: design[x] for x in rest}),
                  ModelValues(model_values={x: clipped[x] for x in rest}), mean_model)
        x = clipped[r]["independent"]
        mu, var = predict(e, x, np.array([[design[r][n] for n in NAMES]]))
        for xi, yi, ei, mi, vi in zip(x, clipped[r]["dependent"], clipped[r]["dependent_error"],
                                      mu[0], var[0]):
            rows.append([r, xi, yi, ei, mi, np.sqrt(max(vi, 0.0))])
    loo = np.array([row[1:] for row in rows], dtype=float)
    rms = float(np.sqrt(np.mean((loo[:, 3] - loo[:, 1]) ** 2)))
    # z = LOO residual / sqrt(GP var + error of the left-out run)
    d2, gv, e2 = (loo[:, 3] - loo[:, 1]) ** 2, loo[:, 4] ** 2, loo[:, 2] ** 2
    z = np.sqrt(d2 / np.maximum(gv + e2, 1e-30))

    def chi2_per_bin(k):
        return np.mean(d2 / np.maximum(k ** 2 * gv + e2, 1e-30))

    klo, khi = 1e-2, 1e3                   # chi2_per_bin decreases with k: bisect in log k
    if chi2_per_bin(klo) < 1.0:
        k = klo
    elif chi2_per_bin(khi) > 1.0:
        k = khi
    else:
        for _ in range(100):
            km = np.sqrt(klo * khi)
            klo, khi = (km, khi) if chi2_per_bin(km) > 1.0 else (klo, km)
        k = float(np.sqrt(klo * khi))
    return rows, loo, {"rms": rms, "z_rms": float(np.sqrt(np.mean(z ** 2))),
                       "frac_abs_z_lt_1": float(np.mean(z < 1.0)), "k": k}


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, default=Path("design_gsmf/design_parameters.json"))
    p.add_argument("--observables", default="gsmf",
                   help="comma-separated subset of " + ",".join(OBSERVABLES) + " (default gsmf)")
    p.add_argument("--out-dir", type=Path, required=True)
    # gsmf
    p.add_argument("--measured-dir", type=Path, default=None,
                   help="gsmf: Stage 4 output for one aperture (run_<id>.yml files)")
    p.add_argument("--fit-range", type=float, nargs=2, default=[8.5, 11.0],
                   metavar=("LO", "HI"),
                   help="gsmf: log10 M* [Msun] range used for training and calibration; "
                        "keep LO above the 32-star-particle limit")
    p.add_argument("--grid-step", type=float, default=0.1,
                   help="gsmf: log10 M* step of the grid the emulator is compared to the obs on")
    p.add_argument("--driver-renorm", type=float, default=DRIVER2022_RENORM_DEX,
                   help="gsmf: dex added to Driver+2022 phi for the SDSS renormalisation and "
                        "evolution to z=0 (their Section 6); 0 = raw Table 7 fit")
    p.add_argument("--gsmf-obs", choices=sorted(observations.GSMF_OBS), default="driver2022",
                   help="gsmf: observed GSMF: driver2022 (z~0, default) or leja2020 "
                        "(continuity model at --gsmf-redshift)")
    p.add_argument("--gsmf-redshift", type=float, default=None,
                   help="gsmf: redshift of the measured snapshot; required for --gsmf-obs "
                        "leja2020 (0.2-3)")
    p.add_argument("--obs-sigma", type=float, default=0.1,
                   help="gsmf: observational + systematic uncertainty in log10 phi [dex]")
    # bh_mhalo
    p.add_argument("--measured-dir-bh-mhalo", type=Path, default=None,
                   help="bh_mhalo: Stage 4b output (measure_halos.py OUT_DIR/bh_mhalo)")
    p.add_argument("--fit-range-bh-mhalo", type=float, nargs=2, default=[11.5, 13.5],
                   metavar=("LO", "HI"), help="bh_mhalo: log10 M200c [Msun] range")
    p.add_argument("--obs-syst-bh-mhalo", type=float, default=0.3,
                   help="bh_mhalo: systematic error added in quadrature to the Marasco+21 "
                        "bin medians [dex]")
    p.add_argument("--min-count-bh-mhalo", type=int, default=3,
                   help="bh_mhalo: minimum number of Marasco+21 galaxies per bin")
    # fgas
    p.add_argument("--measured-dir-fgas", type=Path, default=None,
                   help="fgas: Stage 4b output (measure_halos.py OUT_DIR/fgas)")
    p.add_argument("--fit-range-fgas", type=float, nargs=2, default=[12.0, 13.5],
                   metavar=("LO", "HI"), help="fgas: log10 M500c [Msun] range")
    p.add_argument("--obs-syst-fgas", type=float, default=0.15,
                   help="fgas: systematic error added in quadrature to the fit error [dex]")
    p.add_argument("--fgas-hse-bias", type=float, default=1.0,
                   help="fgas: hydrostatic bias b, observed M500 -> M500/b (1 = none, as "
                        "IllustrisTNG; FLAMINGO used 0.74)")
    # sfrd
    p.add_argument("--measured-dir-sfrd", type=Path, default=None,
                   help="sfrd: Stage 4c output (measure_sfrd.py OUT_DIR)")
    p.add_argument("--fit-range-sfrd", type=float, nargs=2, default=[0.0, 4.0],
                   metavar=("ZLO", "ZHI"),
                   help="sfrd: REDSHIFT range used for training and calibration (default 0-4; "
                        "the observations are less certain at higher z)")
    p.add_argument("--obs-sigma-sfrd", type=float, default=0.2,
                   help="sfrd: observational + systematic uncertainty in log10 SFRD [dex]")
    # common
    p.add_argument("--hubble", type=float, default=0.6933,
                   help="simulation h, for converting the observations")
    p.add_argument("--penalty-offset", type=float, default=0.2,
                   help="L2 penalty reaches its cap at this offset from the obs [dex]")
    p.add_argument("--mean-model", choices=("auto", "none", "offset", "linear", "poly2"),
                   default="auto",
                   help="GP mean model. auto = linear if there are >= 2 x n_params runs, "
                        "else offset (a linear surface in 7 dimensions fitted to a few "
                        "runs extrapolates wildly in the leave-one-out check)")
    p.add_argument("--input-scaling", action=argparse.BooleanOptionalAction, default=True,
                   help="map the model parameters to [0, 1] with the prior box before the GP "
                        "(default on; --no-input-scaling = raw values, as before 2026-12)")
    p.add_argument("--emu-error", choices=("loo", "gp", "gp-scaled"), default="loo",
                   help="emulator error in the likelihood: loo = constant leave-one-out rms "
                        "(default), gp = GP predictive std, gp-scaled = GP std times a "
                        "factor fitted to the leave-one-out residuals")
    p.add_argument("--normalize-bins", action=argparse.BooleanOptionalAction, default=True,
                   help="divide each observable's log-likelihood by its number of bins "
                        "(default on; --no-normalize-bins = plain sum over bins)")
    p.add_argument("--n-scan", type=int, default=50000)
    p.add_argument("--walkers", type=int, default=48)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--burn", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base-yml", type=Path, default=None,
                   help="SWIFT template for the best-fit parameter files (default: "
                        "base_parameter_file of design_spec.json, else templet.yml)")
    p.add_argument("--design-spec", type=Path, default=None,
                   help="parameter set (names, limits, log-sampled); default "
                        "design_spec.json next to --design if it exists, else the "
                        "pilot set of gsmf_parameters.py")
    args = p.parse_args()
    spec_file = args.design_spec or args.design.parent / "design_spec.json"
    if args.design_spec is not None or spec_file.exists():
        use_design_spec(spec_file)
        if args.base_yml is None:
            base = json.loads(spec_file.read_text()).get("base_parameter_file")
            args.base_yml = Path(base) if base else None
    if args.base_yml is None:
        args.base_yml = Path("templet.yml")
    global SCALE_INPUTS
    SCALE_INPUTS = args.input_scaling
    if args.gsmf_obs == "leja2020":
        if args.gsmf_redshift is None or not 0.2 <= args.gsmf_redshift <= 3.0:
            raise SystemExit("--gsmf-obs leja2020 needs --gsmf-redshift in [0.2, 3] "
                             "(the redshift of the measured snapshot)")
        OBSERVABLES["gsmf"]["obs"] = f"Leja+2020 (z={args.gsmf_redshift:g})"
    print(f"parameter set: {PARAMETER_SET}, {len(NAMES)} parameters; GP inputs "
          f"{'scaled to [0, 1]' if SCALE_INPUTS else 'raw (--no-input-scaling)'}")
    rng = np.random.default_rng(args.seed)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    selected = [s.strip() for s in args.observables.split(",") if s.strip()]
    bad = [s for s in selected if s not in OBSERVABLES]
    if bad or not selected:
        raise SystemExit(f"--observables: unknown {bad}; choose from {list(OBSERVABLES)}")
    cfg = {
        "gsmf": (args.measured_dir, args.fit_range),
        "bh_mhalo": (args.measured_dir_bh_mhalo, args.fit_range_bh_mhalo),
        "fgas": (args.measured_dir_fgas, args.fit_range_fgas),
        # the emulator works in log10(1+z); the option is in redshift
        "sfrd": (args.measured_dir_sfrd, tuple(float(np.log10(1.0 + z)) for z in args.fit_range_sfrd)),
    }
    for name in selected:
        if cfg[name][0] is None:
            flag = "--measured-dir" + ("" if name == "gsmf" else "-" + name.replace("_", "-"))
            raise SystemExit(f"observable {name} needs {flag}")

    # ---- 1. data
    design = json.loads(args.design.read_text())
    for rid, par in design.items():
        if set(par) != set(NAMES):
            raise SystemExit(f"run {rid}: parameter names differ from the parameter set "
                             f"{PARAMETER_SET}")
    obs = {}
    for name in selected:
        mdir, (lo, hi) = cfg[name]
        files = {rid: mdir / f"run_{rid}.yml" for rid in design}
        missing = sorted((r for r, f in files.items() if not f.exists()), key=int)
        files = {r: f for r, f in files.items() if f.exists()}
        print(f"{name}: runs with a file: {sorted(files, key=int)}; missing: {missing}")
        if len(files) < 3:
            raise SystemExit(f"{name}: need at least 3 runs to train and cross-check")
        raw, clipped = load_observable(files, OBSERVABLES[name]["scaling"], lo, hi)
        obs[name] = {"dir": mdir, "range": (lo, hi), "raw": raw, "clipped": clipped,
                     "missing": missing}
    ids = sorted(set.intersection(*(set(o["clipped"]) for o in obs.values())), key=int)
    print(f"runs used (all selected observables): {ids}")
    if len(ids) < 3:
        raise SystemExit(f"only {len(ids)} runs have >= 2 bins in the fit range of every "
                         f"selected observable ({', '.join(selected)}); need at least 3")
    for name, o in obs.items():
        o["clipped"] = {r: o["clipped"][r] for r in ids}
    theta_runs = np.array([[design[r][n] for n in NAMES] for r in ids])
    params = ModelParameters(model_parameters={r: design[r] for r in ids})
    if len(ids) < 2 * len(NAMES):
        print(f"WARNING: {len(ids)} runs for {len(NAMES)} parameters; the emulator is "
              "not trustworthy (aim for >= 8 runs per parameter). Use this only to "
              "test the pipeline.")
    if args.mean_model == "auto":
        args.mean_model = "linear" if len(ids) >= 2 * len(NAMES) else "offset"
        print(f"mean model: {args.mean_model} ({len(ids)} runs)")

    # observational targets on each observable's comparison grid
    for name, o in obs.items():
        lo, hi = o["range"]
        if name == "gsmf":
            grid = np.arange(lo, hi + 1e-9, args.grid_step)
            o["x"], o["y"], o["sigma"] = observations.gsmf_target(
                grid, args.hubble, args.obs_sigma, args.driver_renorm,
                obs=args.gsmf_obs, redshift=args.gsmf_redshift or 0.0)
            continue
        centres = np.unique(np.round(np.concatenate([c["independent"] for c in o["clipped"].values()]), 4))
        width = float(np.median(np.diff(centres))) if len(centres) > 1 else 0.25
        if name == "bh_mhalo":
            x, y, s = observations.bh_mhalo_target(centres, width, args.hubble,
                                                   args.obs_syst_bh_mhalo, args.min_count_bh_mhalo)
        elif name == "sfrd":
            x, y, s = observations.sfrd_target(centres, args.hubble, args.obs_sigma_sfrd)
        else:
            x, y, s = observations.fgas_target(centres, args.hubble, args.obs_syst_fgas,
                                               args.fgas_hse_bias)
        if len(x) == 0:
            raise SystemExit(f"{name}: no observational bins inside the simulation bins {centres}")
        o["x"], o["y"], o["sigma"] = x, y, s
        print(f"{name}: comparison at log x = {np.round(x, 3).tolist()} "
              f"(sim bin width {width:.2f} dex)")

    # ---- 2. train + leave-one-out (one emulator per observable)
    for name, o in obs.items():
        o["emu"] = train(params, ModelValues(model_values=o["clipped"]), args.mean_model)
        o["loo_rows"], o["loo"], o["check"] = leave_one_out(ids, design, o["clipped"], args.mean_model)
        c = o["check"]
        print(f"{name}: leave-one-out rms(pred - true) = {c['rms']:.3f} dex over {len(o['loo'])} bins; "
              f"GP variance check rms(z) = {c['z_rms']:.2f}, |z|<1 for {c['frac_abs_z_lt_1']:.0%} "
              f"(ideal ~1 and ~68%), gp-scaled k = {c['k']:.2f}")

    def emu_var(var, o):
        """Emulator variance of observable o used in the likelihood and the figures."""
        if args.emu_error == "loo":
            return np.full_like(var, o["check"]["rms"] ** 2)
        if args.emu_error == "gp-scaled":
            return o["check"]["k"] ** 2 * np.maximum(var, 0.0)
        return np.maximum(var, 0.0)
    print(f"emulator error in the likelihood: {args.emu_error}")

    def penalty(thetas):
        """Mean over observables of the mean capped L2 penalty; also per observable."""
        per = {name: np.minimum(((predict(o["emu"], o["x"], thetas, return_var=False) - o["y"])
                                 / args.penalty_offset) ** 2, 1.0).mean(axis=1)
               for name, o in obs.items()}
        return np.mean(list(per.values()), axis=0), per

    # ---- 3. penalty scan
    scan = LIMITS[:, 0] + rng.random((args.n_scan, len(NAMES))) * (LIMITS[:, 1] - LIMITS[:, 0])
    pen, _ = penalty(scan)
    order = np.argsort(pen)
    best_pen = scan[order[0]]
    run_pen, run_pen_per = penalty(theta_runs)
    print(f"penalty scan: best {pen[order[0]]:.3f} (runs: "
          + ", ".join(f"{r}={v:.3f}" for r, v in zip(ids, run_pen)) + ")")

    # ---- 4. MCMC
    import emcee

    def log_prob(thetas):
        thetas = np.atleast_2d(thetas)
        lp = np.full(len(thetas), -np.inf)
        inside = np.all((thetas >= LIMITS[:, 0]) & (thetas <= LIMITS[:, 1]), axis=1)
        if inside.any():
            total = np.zeros(int(inside.sum()))
            for o in obs.values():                       # one term per observable
                mu, var = predict(o["emu"], o["x"], thetas[inside])
                s2 = emu_var(var, o) + o["sigma"] ** 2
                total += gaussian_loglike(mu, o["y"], s2, args.normalize_bins)
            lp[inside] = total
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
    for name, o in obs.items():
        fn = "loo_crosscheck.csv" if name == "gsmf" else f"loo_crosscheck_{name}.csv"
        with open(out / fn, "w", newline="") as fh:
            w = csv.writer(fh)
            if name == "gsmf":
                w.writerow(["run", "log10M", "log10phi_true", "err_true", "log10phi_pred", "sigma_pred"])
            else:
                w.writerow(["run", "log10x", "log10y_true", "err_true", "log10y_pred", "sigma_pred"])
            w.writerows(o["loo_rows"])
    np.savez(out / "mcmc_chain.npz", chain=sampler.get_chain(), log_prob=sampler.get_log_prob(),
             names=np.array(NAMES), burn=args.burn)

    per_obs = {}
    for name, o in obs.items():
        o["best"] = predict(o["emu"], o["x"], best_pen)
        o["med"] = predict(o["emu"], o["x"], q[1])
        o["map"] = predict(o["emu"], o["x"], map_theta)
        per_obs[name] = {
            "measured_dir": str(o["dir"]), "fit_range": list(o["range"]),
            "obs": OBSERVABLES[name]["obs"], "n_bins": int(len(o["x"])),
            "x_log10": [float(v) for v in o["x"]], "y_obs_log10": [float(v) for v in o["y"]],
            "sigma_obs_dex": [float(v) for v in o["sigma"]],
            "loo_rms_dex": o["check"]["rms"],
            "gp_variance_check": {"z_rms": o["check"]["z_rms"],
                                  "frac_abs_z_lt_1": o["check"]["frac_abs_z_lt_1"],
                                  "gp_scale_k": o["check"]["k"]},
            "penalty_runs": dict(zip(ids, map(float, run_pen_per[name]))),
            "rms_vs_obs_dex_penalty_best": float(np.sqrt(np.mean((o["best"][0][0] - o["y"]) ** 2))),
            "rms_vs_obs_dex_at_median": float(np.sqrt(np.mean((o["med"][0][0] - o["y"]) ** 2))),
            "rms_vs_obs_dex_at_map": float(np.sqrt(np.mean((o["map"][0][0] - o["y"]) ** 2))),
        }
    if "bh_mhalo" in per_obs:
        per_obs["bh_mhalo"].update({"obs_syst_dex": args.obs_syst_bh_mhalo,
                                    "min_count": args.min_count_bh_mhalo})
    if "fgas" in per_obs:
        per_obs["fgas"].update({"obs_syst_dex": args.obs_syst_fgas, "hse_bias": args.fgas_hse_bias})
    if "sfrd" in per_obs:
        per_obs["sfrd"].update({"fit_range_redshift": list(args.fit_range_sfrd),
                                "obs_sigma_dex": args.obs_sigma_sfrd})
    summary = {
        "parameter_set": PARAMETER_SET, "parameter_names": NAMES,
        "observables_used": selected, "runs_used": ids,
        "runs_missing": sorted(set().union(*(o["missing"] for o in obs.values())), key=int),
        "hubble": args.hubble, "penalty_offset_dex": args.penalty_offset,
        "mean_model": args.mean_model, "emu_error": args.emu_error, "input_scaling": SCALE_INPUTS,
        "normalize_bins": args.normalize_bins,
        "observables": per_obs,
        "penalty_best": {"penalty": float(pen[order[0]]),
                         "sampling_space": dict(zip(NAMES, map(float, best_pen))),
                         "swift": to_swift(best_pen)},
        "penalty_runs": dict(zip(ids, map(float, run_pen))),
        "mcmc": {"walkers": args.walkers, "steps": args.steps, "burn": args.burn,
                 "acceptance": acc, "autocorr_steps": [float(t) for t in tau],
                 "p16": dict(zip(NAMES, map(float, q[0]))),
                 "median": dict(zip(NAMES, map(float, q[1]))),
                 "p84": dict(zip(NAMES, map(float, q[2]))),
                 "map": dict(zip(NAMES, map(float, map_theta))),
                 "median_swift": to_swift(q[1]), "map_swift": to_swift(map_theta)},
    }
    if "gsmf" in obs:                          # top-level keys of the GSMF-only version
        g = per_obs["gsmf"]
        summary.update({
            "measured_dir": g["measured_dir"], "fit_range_log10Msun": g["fit_range"],
            "obs": OBSERVABLES["gsmf"]["obs"], "gsmf_redshift": args.gsmf_redshift,
            "driver_renorm_dex": args.driver_renorm if args.gsmf_obs == "driver2022" else None,
            "obs_sigma_dex": args.obs_sigma, "loo_rms_dex": g["loo_rms_dex"],
            "n_bins_gsmf": g["n_bins"], "gp_variance_check": g["gp_variance_check"]})
        summary["penalty_best"]["rms_vs_obs_dex"] = g["rms_vs_obs_dex_penalty_best"]
        summary["mcmc"]["rms_vs_obs_dex_at_median"] = g["rms_vs_obs_dex_at_median"]
        summary["mcmc"]["rms_vs_obs_dex_at_map"] = g["rms_vs_obs_dex_at_map"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- outputs: best-fit SWIFT parameter files
    if args.base_yml.exists():
        bf = ModelParameters(model_parameters={
            "penalty": dict(zip(NAMES, map(float, best_pen))),
            "mcmc_median": dict(zip(NAMES, map(float, q[1]))),
            "mcmc_map": dict(zip(NAMES, map(float, map_theta)))})
        write_parameter_files(
            filenames={"penalty": out / "bestfit_penalty.yml",
                       "mcmc_median": out / "bestfit_mcmc_median.yml",
                       "mcmc_map": out / "bestfit_mcmc_map.yml"},
            model_parameters=bf, parameter_transforms=TRANSFORMS,
            base_parameter_file=args.base_yml)
    else:
        print(f"note: {args.base_yml} not found, no best-fit .yml written")

    # ---- outputs: figures
    def obs_curve(name, o):
        """Observations to draw: a smooth curve where there is one, else the points."""
        if name == "gsmf":
            xf = np.linspace(7.5, 12.0, 200)
            return xf, observations.gsmf_logphi(xf, args.hubble, args.gsmf_obs,
                                                args.gsmf_redshift or 0.0, args.driver_renorm)
        if name == "sfrd":
            xf = np.linspace(0.0, 1.0, 200)
            return xf, observations.sfrd_target(xf, args.hubble)[1]
        if name == "fgas":
            xf = np.linspace(o["range"][0] - 0.25, 14.3, 100)
            return xf, observations.fgas_target(xf, args.hubble, args.obs_syst_fgas,
                                                args.fgas_hse_bias)[1]
        return None, None

    for name, o in obs.items():
        meta = OBSERVABLES[name]
        lo, hi = o["range"]
        fig, ax = plt.subplots(figsize=(6.5, 5))
        few = len(ids) <= 12                   # label runs only when the legend stays readable
        for k, r in enumerate(ids):
            d = o["raw"][r]
            lab = f"run {r}" if few else (f"{len(ids)} runs" if k == 0 else None)
            ax.errorbar(d["independent"], d["dependent"], yerr=d["dependent_error"],
                        fmt="o-", ms=3 if few else 2, lw=1 if few else 0.7, capsize=2 if few else 0,
                        color=None if few else "0.55", alpha=1 if few else 0.6, label=lab)
        xf, yf = obs_curve(name, o)
        if xf is not None:
            ax.plot(xf, yf, "k-", lw=2, label=meta["obs"])
        if name == "bh_mhalo":
            lm, lb = observations.marasco2021(args.hubble)
            ax.plot(lm, lb, "kx", ms=4, alpha=0.6, label="Marasco+2021 galaxies")
        if name == "fgas":
            lm, lf, _, src = observations.fgas_tng_data(args.hubble, args.fgas_hse_bias)
            for s_, mk in (("Lovisari+15", "kx"), ("Giodini+09", "ks")):
                ax.plot(lm[src == s_], lf[src == s_], mk, ms=4, alpha=0.6, label=s_)
        ax.errorbar(o["x"], o["y"], yerr=o["sigma"], fmt="D", color="k", ms=5, capsize=3,
                    zorder=5, label="target")
        ax.axvspan(lo, hi, color="0.9", zorder=0, label="fit range")
        ax.set(xlabel=meta["xlabel"], ylabel=meta["ylabel"], title=f"Training data: {name}")
        if name == "gsmf":
            ax.set(xlim=(7.5, 12.0), ylim=(o["y"].min() - 2.0, o["y"].max() + 1.0))
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out / ("gsmf_training.png" if name == "gsmf" else f"training_{name}.png"), dpi=150)
        plt.close(fig)

        loo = o["loo"]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.errorbar(loo[:, 1], loo[:, 3], xerr=loo[:, 2], yerr=loo[:, 4], fmt="o", ms=3, alpha=0.7)
        a, b = loo[:, [1, 3]].min(), loo[:, [1, 3]].max()
        ax.plot([a, b], [a, b], "k-", lw=1)
        ax.set(xlabel=f"true {meta['ylabel']}", ylabel="leave-one-out prediction",
               title=f"LOO cross-check ({name}), rms = {o['check']['rms']:.3f} dex")
        fig.tight_layout()
        fig.savefig(out / ("loo_crosscheck.png" if name == "gsmf" else f"loo_{name}.png"), dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(obs), figsize=(6.5 * len(obs), 5), squeeze=False)
    for ax, (name, o) in zip(axes[0], obs.items()):
        meta = OBSERVABLES[name]
        lo, hi = o["range"]
        xf, yf = obs_curve(name, o)
        if xf is not None:
            ax.plot(xf, yf, "k-", lw=2, label=meta["obs"])
        ax.errorbar(o["x"], o["y"], yerr=o["sigma"], fmt="D", color="k", ms=5, capsize=3,
                    label="target $\\pm\\sigma_{\\rm obs}$")
        # bands: the emulator error used in the likelihood (--emu-error)
        for (mu, var), lab, c in ((o["best"], "emulator, best penalty", "C1"),
                                  (o["med"], "emulator, MCMC median", "C2")):
            s = np.sqrt(emu_var(var[0], o))
            ax.plot(o["x"], mu[0], color=c, lw=2, label=lab)
            ax.fill_between(o["x"], mu[0] - s, mu[0] + s, color=c, alpha=0.25)
        # MAP = highest-posterior sample: the best fit (the median combines the
        # 1-D marginal medians and need not be a good model itself)
        ax.plot(o["x"], o["map"][0][0], color="C3", lw=2, ls=":",
                label=f"emulator, MCMC MAP (rms {per_obs[name]['rms_vs_obs_dex_at_map']:.3f})")
        ax.set(xlabel=meta["xlabel"], ylabel=meta["ylabel"],
               title=f"Calibration: {name} ({len(ids)} runs)",
               xlim=(lo - 0.05, hi + 0.15) if name == "sfrd" else (lo - 0.5, hi + 0.5))
        if name == "gsmf":
            ax.set(ylim=(o["y"].min() - 1.0, o["y"].max() + 0.7))
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=150); plt.close(fig)

    import corner
    fig = corner.corner(chain, labels=LABELS, range=[tuple(l) for l in LIMITS],
                        quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".2f",
                        truths=best_pen, truth_color="C1")
    fig.savefig(out / "mcmc_corner.png", dpi=110); plt.close(fig)

    print(f"best penalty point (SWIFT values): {to_swift(best_pen)}")
    print(f"MCMC median (SWIFT values): {to_swift(q[1])}")
    print(f"MCMC MAP (SWIFT values): {to_swift(map_theta)}")
    print("rms(emulator - obs) at median / MAP: " + ", ".join(
        f"{n} {v['rms_vs_obs_dex_at_median']:.3f} / {v['rms_vs_obs_dex_at_map']:.3f}"
        for n, v in per_obs.items()))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
