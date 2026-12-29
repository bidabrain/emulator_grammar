"""
Observational targets of the calibration (calibrate_gsmf.py --observables).

Every target is returned at the simulation h, in log10 of physical units:
    target(x_grid, hubble, ...) -> (x, y, sigma)
x, y : log10 values on the grid the emulator is compared on (bins without
       data are dropped), sigma : 1-sigma uncertainty of y [dex].

    gsmf      Driver+2022 GAMA DR4 GSMF (Table 7 double-Schechter fit,
              +0.0807 dex), log phi [Mpc^-3 dex^-1] vs log M* [Msun];
              or (obs="leja2020") the Leja+2020 continuity model at any
              0.2 <= z <= 3 (for calibrating at z > 0)
    bh_mhalo  Marasco+2021 Table 1 (55 galaxies with dynamical BH masses,
              M200c), median log M_BH in bins of log M200c
    fgas      the IllustrisTNG data (Pillepich+2018a Fig. 4): Lovisari+2015
              Table 2 (20 X-ray groups) and Giodini+2009 Table 2 (binned,
              M500 < 2e14), fitted with log f_gas = a + b (log M500 - 13.5)
              and extrapolated to the grid, log f_gas,500 vs log M500c
    sfrd      Madau & Dickinson (2014) eq. 15 cosmic SFR density (Chabrier,
              x0.63), log SFRD [Msun yr^-1 cMpc^-3] vs log(1+z)

The tables are in obs_data/ (sources, units and cosmology in their headers).
"""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "obs_data"


def _read_csv(name):
    lines = [l for l in (DATA / name).read_text().splitlines() if l and not l.startswith("#")]
    cols = lines[0].split(",")
    rows = [l.split(",") for l in lines[1:]]
    out = {}
    for j, c in enumerate(cols):
        v = [r[j] for r in rows]
        try:
            out[c] = np.array(v, dtype=float)
        except ValueError:
            out[c] = np.array(v)
    return out


# ---------------------------------------------------------------- GSMF
DRIVER2022_RENORM_DEX = 0.0807     # log10(1.159 SDSS renorm. * 1.039 evolution to z=0)


def driver2022_logphi(logm, hubble, renorm_dex=DRIVER2022_RENORM_DEX):
    """log10 phi [Mpc^-3 dex^-1] of Driver+2022 at log10 M* [Msun], both for
    the simulation h (fit published for H0=70), plus renorm_dex (Driver+22
    Section 6; pass 0 for the raw Table 7 fit). The Table 7 fit is made with
    dffit/MML from per-galaxy mass errors, i.e. it is already corrected for
    Eddington bias: compare it with simulated M* WITHOUT added scatter."""
    h70 = 0.7
    logm70 = logm + 2.0 * np.log10(hubble / h70)        # M ~ h^-2
    x = 10.0 ** (logm70 - 10.745)
    phi = np.log(10.0) * np.exp(-x) * (10 ** -2.437 * x ** (1 - 0.466)
                                       + 10 ** -3.201 * x ** (1 - 1.530))
    return np.log10(phi) + 3.0 * np.log10(hubble / h70) + renorm_dex  # phi ~ h^3


# Leja et al. 2020 (ApJ 893, 111), "continuity model" of the total SMF, 0.2 < z < 3:
# median parameters from their Appendix B code. Chabrier IMF, H0 = 69.7.
# log phi1, log phi2 and log M* are given at the anchor redshifts z = 0.2, 1.6, 3.0
# and evolve as a quadratic in z through the three anchors; alpha1, alpha2 are
# redshift-independent. Both Schechter components share M*.
LEJA2020_H = 0.697
LEJA2020_ANCHOR_Z = (0.2, 1.6, 3.0)
LEJA2020 = {"logphi1": (-2.44, -3.08, -4.14), "logphi2": (-2.89, -3.29, -3.51),
            "logmstar": (10.79, 10.88, 10.84), "alpha1": -0.28, "alpha2": -1.48}


def _leja2020_param_at_z(y, z):
    """Quadratic in z through the three anchor values (Leja+20 eq. 17, App. B)."""
    z1, z2, z3 = LEJA2020_ANCHOR_Z
    y1, y2, y3 = y
    return (y1 * (z - z2) * (z - z3) / ((z1 - z2) * (z1 - z3))
            + y2 * (z - z1) * (z - z3) / ((z2 - z1) * (z2 - z3))
            + y3 * (z - z1) * (z - z2) / ((z3 - z1) * (z3 - z2)))


def leja2020_logphi(logm, z, hubble):
    """log10 phi [Mpc^-3 dex^-1] of the Leja+2020 continuity model at redshift z
    and log10 M* [Msun], both for the simulation h (published for H0=69.7).
    Valid for 0.2 <= z <= 3; at z ~ 2 it is mass-complete above log M* ~ 9.7
    (their Table 1) and describes the counts ~0.2-0.3 dex below that."""
    if not 0.2 <= z <= 3.0:
        raise ValueError(f"Leja+2020 continuity model covers 0.2 <= z <= 3, not z = {z}")
    logm = np.asarray(logm, dtype=float)
    logm_l = logm + 2.0 * np.log10(hubble / LEJA2020_H)        # M ~ h^-2
    lms = _leja2020_param_at_z(LEJA2020["logmstar"], z)
    phi = 0.0
    for k in ("1", "2"):
        lphi = _leja2020_param_at_z(LEJA2020["logphi" + k], z)
        alpha = LEJA2020["alpha" + k]
        phi = phi + (10.0 ** lphi * np.log(10.0) * 10.0 ** ((logm_l - lms) * (alpha + 1))
                     * np.exp(-10.0 ** (logm_l - lms)))
    return np.log10(phi) + 3.0 * np.log10(hubble / LEJA2020_H)  # phi ~ h^3


GSMF_OBS = {"driver2022": "Driver+2022", "leja2020": "Leja+2020"}


def gsmf_logphi(logm, hubble, obs="driver2022", redshift=0.0, renorm_dex=DRIVER2022_RENORM_DEX):
    """The GSMF target curve: Driver+2022 (z ~ 0; renorm_dex applies) or the
    Leja+2020 continuity model at `redshift`."""
    if obs == "driver2022":
        return driver2022_logphi(logm, hubble, renorm_dex)
    if obs == "leja2020":
        return leja2020_logphi(logm, redshift, hubble)
    raise ValueError(f"unknown GSMF observation {obs!r} (choose from {', '.join(GSMF_OBS)})")


def gsmf_target(grid, hubble, sigma, renorm_dex=DRIVER2022_RENORM_DEX, obs="driver2022",
                redshift=0.0):
    return (grid, gsmf_logphi(grid, hubble, obs, redshift, renorm_dex),
            np.full(len(grid), float(sigma)))


# ---------------------------------------------------------------- M_BH - M200c
MARASCO_H = 0.673                  # Planck 2013


def marasco2021(hubble):
    """(log M200c, log M_BH) of Marasco+21 Table 1 at the simulation h.
    M200c from v_flat / dynamics scales as h^-1 at fixed observables; the
    nearby-galaxy BH masses are left as published."""
    t = _read_csv("marasco2021_table1.csv")
    return t["log_m200c"] + np.log10(MARASCO_H / hubble), t["log_mbh"]


def bh_mhalo_target(centres, width, hubble, syst_dex=0.3, min_count=3, n_boot=2000, seed=0):
    """Median log M_BH of Marasco+21 in bins [c - width/2, c + width/2) of log
    M200c. sigma = bootstrap error of the median (+) syst_dex in quadrature
    (dynamical BH samples are biased to massive BHs, Shankar+2016)."""
    lm, lb = marasco2021(hubble)
    rng = np.random.default_rng(seed)
    x, y, s = [], [], []
    for c in np.atleast_1d(centres):
        v = lb[(lm >= c - width / 2) & (lm < c + width / 2)]
        if len(v) < min_count:
            continue
        boots = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
        x.append(c); y.append(float(np.median(v)))
        s.append(float(np.hypot(np.std(boots), syst_dex)))
    return np.array(x), np.array(y), np.array(s)


# ---------------------------------------------------------------- f_gas,500
def fgas_tng_data(hubble, hse_bias=1.0, mmax=2e14):
    """Group gas fractions of Lovisari+15 (per object) and Giodini+09 (binned,
    M500 < mmax) at the simulation h: M ~ h^-1, f_gas ~ h^-3/2 (X-ray). Both
    use hydrostatic masses; hse_bias b < 1 shifts them as M_true = M_HSE / b
    (masses only, as FLAMINGO; TNG applied none, the default).
    Returns log M500 [Msun], log f_gas, sigma(log f_gas), source label."""
    L = _read_csv("lovisari2015_table2.csv")
    m = L["M500_1e13"] * 1e13 * (0.70 / hubble)
    f = L["Mgas500_1e12"] * 1e12 / (L["M500_1e13"] * 1e13) * (0.70 / hubble) ** 1.5
    ef = f * np.hypot(L["err_Mgas500_1e12"] / L["Mgas500_1e12"], L["err_M500_1e13"] / L["M500_1e13"])
    G = _read_csv("giodini2009_table2.csv")
    g = G["M500_h72"] < mmax * (hubble / 0.72)
    mg = G["M500_h72"][g] * (0.72 / hubble)
    fg = G["f_gas500"][g] * (0.72 / hubble) ** 1.5
    efg = G["err_f_gas500"][g] * (0.72 / hubble) ** 1.5
    lm = np.log10(np.concatenate([m, mg]) / hse_bias)
    lf = np.log10(np.concatenate([f, fg]))
    sf = np.concatenate([ef, efg]) / (np.concatenate([f, fg]) * np.log(10.0))
    src = np.array(["Lovisari+15"] * len(m) + ["Giodini+09"] * len(mg))
    return lm, lf, sf, src


def fgas_fit(hubble, hse_bias=1.0, pivot=13.5):
    """Weighted straight-line fit log f = a + b (log M - pivot) to
    fgas_tng_data, with an intrinsic scatter chosen so that chi^2/dof = 1.
    Returns (a, b, cov(a, b), sigma_int)."""
    lm, lf, sf, _ = fgas_tng_data(hubble, hse_bias)
    X = np.vstack([np.ones_like(lm), lm - pivot]).T

    def solve(s_int):
        w = 1.0 / (sf ** 2 + s_int ** 2)
        A = X.T @ (w[:, None] * X)
        cov = np.linalg.inv(A)
        p = cov @ (X.T @ (w * lf))
        chi2 = float(np.sum(w * (lf - X @ p) ** 2))
        return p, cov, chi2

    dof = len(lm) - 2
    lo, hi = 0.0, 1.0
    if solve(0.0)[2] / dof <= 1.0:
        s_int = 0.0
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if solve(mid)[2] / dof > 1.0 else (lo, mid)
        s_int = 0.5 * (lo + hi)
    p, cov, _ = solve(s_int)
    return float(p[0]), float(p[1]), cov, s_int


def fgas_target(centres, hubble, syst_dex=0.15, hse_bias=1.0, pivot=13.5):
    """The fgas_fit line at log M500c = centres. sigma = fit uncertainty
    (grows with the extrapolation below the data, which start at ~2e13)
    (+) syst_dex in quadrature."""
    a, b, cov, _ = fgas_fit(hubble, hse_bias, pivot)
    x = np.atleast_1d(np.asarray(centres, dtype=float))
    X = np.vstack([np.ones_like(x), x - pivot]).T
    y = a + b * (x - pivot)
    s_fit = np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
    return x, y, np.hypot(s_fit, syst_dex)


# ---------------------------------------------------------------- cosmic SFRD
MD14_H = 0.70
SALPETER_TO_CHABRIER = 0.63   # MD14 p. 14: Chabrier SFRs -> Salpeter by dividing by 0.63


def madau_dickinson2014_sfrd(z, hubble=MD14_H):
    """Cosmic SFR density [Msun yr^-1 cMpc^-3] of Madau & Dickinson (2014),
    ARA&A 52, 415, eq. 15, converted from Salpeter to Chabrier (x0.63, the factor MD14 used
    for their own conversions, Sect. 2) and from
    h = 0.7 to `hubble`: a luminosity density scales as h, so SFRD x hubble/0.7."""
    z = np.asarray(z, dtype=float)
    psi = 0.015 * (1.0 + z) ** 2.7 / (1.0 + ((1.0 + z) / 2.9) ** 5.6)
    return psi * SALPETER_TO_CHABRIER * (hubble / MD14_H)


def sfrd_target(log1pz, hubble, sigma=0.2):
    """log10 SFRD of Madau & Dickinson (2014) at log10(1+z) = log1pz.
    sigma [dex] is one number for all redshifts: the fit compiles UV and IR data
    to z ~ 8; the dust correction (z > 3) and the faint-end integration limit
    (z > 6) make it less certain at high z, so keep the fit range at low z."""
    x = np.atleast_1d(np.asarray(log1pz, dtype=float))
    y = np.log10(madau_dickinson2014_sfrd(10.0 ** x - 1.0, hubble))
    return x, y, np.full(len(x), float(sigma))
