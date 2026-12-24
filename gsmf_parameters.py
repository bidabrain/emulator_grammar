"""
Calibration parameters and their prior ranges, shared by design_gsmf.py
(Stage 1) and calibrate_gsmf.py (Stage 5) so the two always use the same
names, ranges and sampling space.

Values are in SAMPLING space: the parameters listed in LOG_PARAMS are sampled
uniformly in log10 (their limits are log10 values); TRANSFORMS maps sampling
space to the value SWIFT reads.

Range sets (select with --spec in design_gsmf.py; design_gsmf.py saves the set
it used as design_spec.json next to the design, and calibrate_gsmf.py reads
the prior box from there):

  pilot   the 6 parameters and ranges of the 6-point pilot designs
          (design_gsmf/, design_gsmf_subgrid/). Kept unchanged for
          reproducibility. SPEC = the pilot set.
  bprime  7 parameters (2026-12-03): the 6 pilot parameters plus the AGN
          coupling efficiency, with ranges revised from the pilot results:
          f_E,max [0.4, 10] -> [0.5, 5]  (the 4 pilot runs with f_E,max >= 5
                                          all miss the GSMF; COLIBRE 4, EAGLE 3)
          f_E,min [0.05, 0.4] -> [0.05, 0.3]  (COLIBRE m7 0.1, EAGLE 0.3;
                                          lower resolution favours lower values)
          log M_seed [4, 6] -> [4.5, 6]  (seeds <= 1e4.7 give BH masses 1-1.7 dex
                                          below Marasco+21)
          coupling_efficiency eps_f [0.03, 0.5], log  (was fixed at 0.15; sets
                                          the BH mass normalisation)
          f_kin, Delta T_SN and P_pivot unchanged (not constrained by the pilot).
"""

from swiftemulator import ModelSpecification

# Keys MUST match flamingo.yml (section:key).
#
# f_E,min and f_E,max ranges are kept NON-OVERLAPPING (max of f_E,min <= min of
# f_E,max) so that SNII_energy_fraction_min <= max for EVERY Latin-hypercube
# sample (the ColibrePressure logistic requires min <= max).
LOG_PARAMS = (
    "EAGLEFeedback:SNII_delta_T_K",
    "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3",
    "SPINJETAGN:subgrid_seed_mass_Msun",
    "SPINJETAGN:coupling_efficiency",
)

_LABELS = {
    "EAGLEFeedback:SNII_f_kinetic": r"$f_{\rm kin}$",
    "EAGLEFeedback:SNII_delta_T_K": r"$\log_{10}\,\Delta T_{\rm SNe}\,[{\rm K}]$",
    "EAGLEFeedback:SNII_energy_fraction_min": r"$f_{\rm E,min}$",
    "EAGLEFeedback:SNII_energy_fraction_max": r"$f_{\rm E,max}$",
    "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3": r"$\log_{10}\,P_{\rm pivot}\,[{\rm K\,cm^{-3}}]$",
    "SPINJETAGN:subgrid_seed_mass_Msun": r"$\log_{10}\,M_{\rm seed}\,[M_\odot]$",
    "SPINJETAGN:coupling_efficiency": r"$\log_{10}\,\epsilon_{\rm f}$",
}

RANGES = {
    "pilot": {
        "EAGLEFeedback:SNII_f_kinetic": [0.0, 1.0],        # template 0.3; 0 = thermal, 1 = kinetic
        "EAGLEFeedback:SNII_delta_T_K": [6.5, 8.0],        # log10; template ~10^6.54, EAGLE 10^7.5
        "EAGLEFeedback:SNII_energy_fraction_min": [0.05, 0.4],   # template 0.1, <= f_E,max
        "EAGLEFeedback:SNII_energy_fraction_max": [0.4, 10.0],   # template 0.4, >= f_E,min
        "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3": [2.5, 4.5],  # log10; template 10^3.9
        "SPINJETAGN:subgrid_seed_mass_Msun": [4.0, 6.0],   # log10; template 10^5
    },
    "bprime": {
        "EAGLEFeedback:SNII_f_kinetic": [0.0, 1.0],
        "EAGLEFeedback:SNII_delta_T_K": [6.5, 8.0],
        "EAGLEFeedback:SNII_energy_fraction_min": [0.05, 0.3],
        "EAGLEFeedback:SNII_energy_fraction_max": [0.5, 5.0],
        "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3": [2.5, 4.5],
        "SPINJETAGN:subgrid_seed_mass_Msun": [4.5, 6.0],
        "SPINJETAGN:coupling_efficiency": [-1.523, -0.301],  # log10 of [0.03, 0.5]; template 0.15
    },
}


def make_spec(ranges, labels=None):
    """ModelSpecification from {section:key: [lo, hi]} (sampling space).
    Axis labels come from `labels` (e.g. a --spec-file), else _LABELS, else
    the bare parameter name."""
    names = list(ranges)
    labels = labels or {}
    return ModelSpecification(
        number_of_parameters=len(names),
        parameter_names=names,
        parameter_printable_names=[labels.get(n, _LABELS.get(n, n)) for n in names],
        parameter_limits=[list(map(float, ranges[n])) for n in names],
    )


def get_spec(name):
    if name not in RANGES:
        raise ValueError(f"unknown parameter set {name!r}; choose from {list(RANGES)}")
    return make_spec(RANGES[name])


def load_spec_file(path):
    """Read a parameter set from a JSON file (design_gsmf.py --spec-file), so a
    new model needs no code change here. Format:

        {"name": "simba4",
         "parameters": {
            "SIMBAFeedback:FIRE_eta_normalization":
                {"range": [-0.6, 0.6], "log": true, "label": "$\\log_{10}\\,\\eta$"},
            ...}}

    "range" is in SAMPLING space: log10 of the SWIFT value when "log" is true.
    "log" defaults to false, "label" to the parameter name.
    Returns (name, ranges, log_params, labels)."""
    import json
    from pathlib import Path
    d = json.loads(Path(path).read_text())
    pars = d.get("parameters")
    if not isinstance(pars, dict) or not pars:
        raise ValueError(f"{path}: needs a non-empty 'parameters' object")
    ranges, logs, labels = {}, [], {}
    for n, v in pars.items():
        if ":" not in n:
            raise ValueError(f"{path}: parameter {n!r} must be 'Section:key' as in the .yml")
        lo, hi = map(float, v["range"])
        if not lo < hi:
            raise ValueError(f"{path}: {n} range must have lo < hi, got {v['range']}")
        ranges[n] = [lo, hi]
        if v.get("log", False):
            logs.append(n)
        labels[n] = v.get("label", n)
    return d.get("name", Path(path).stem), ranges, tuple(logs), labels


def transforms_for(names, log_params=LOG_PARAMS):
    """Sampling space -> SWIFT value. Transform keys are the FULL "section:key"
    (write_parameter_files matches the full name, not the bare key)."""
    return {n: (lambda x: 10.0 ** x) for n in names if n in log_params}


# The pilot set, as before (used when no design_spec.json is given).
SPEC = get_spec("pilot")
TRANSFORMS = transforms_for(SPEC.parameter_names)
