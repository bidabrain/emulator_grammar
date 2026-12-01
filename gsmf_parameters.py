"""
The 6 GSMF calibration parameters, shared by design_gsmf.py (Stage 1) and
calibrate_gsmf.py (Stage 5) so the two always use the same names, ranges and
sampling space.

Values are in SAMPLING space: delta_T_K, P_pivot and M_seed are log10, the
other three linear. TRANSFORMS maps sampling space to the value SWIFT reads.
"""

from swiftemulator import ModelSpecification

# Keys MUST match flamingo.yml (section:key).
#
# f_E,min and f_E,max ranges are kept NON-OVERLAPPING ([.., 0.4] and [0.4, ..])
# so that SNII_energy_fraction_min <= max for EVERY Latin-hypercube sample
# (the ColibrePressure logistic requires min <= max).
#
# delta_T_K, P_pivot and M_seed span orders of magnitude -> sampled uniformly in
# log10 (parameter_limits are log10 values) and transformed to linear on write.
SPEC = ModelSpecification(
    number_of_parameters=6,
    parameter_names=[
        "EAGLEFeedback:SNII_f_kinetic",
        "EAGLEFeedback:SNII_delta_T_K",                       # log10-sampled
        "EAGLEFeedback:SNII_energy_fraction_min",
        "EAGLEFeedback:SNII_energy_fraction_max",
        "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3",  # log10-sampled
        "SPINJETAGN:subgrid_seed_mass_Msun",                  # log10-sampled
    ],
    parameter_printable_names=[
        r"$f_{\rm kin}$",
        r"$\log_{10}\,\Delta T_{\rm SNe}\,[{\rm K}]$",
        r"$f_{\rm E,min}$",
        r"$f_{\rm E,max}$",
        r"$\log_{10}\,P_{\rm pivot}\,[{\rm K\,cm^{-3}}]$",
        r"$\log_{10}\,M_{\rm seed}\,[M_\odot]$",
    ],
    parameter_limits=[
        [0.0, 1.0],      # f_kin        (current 0.3)      0=pure thermal, 1=pure kinetic
        [6.5, 8.0],      # log10 dT_SNe (current ~10^6.54; EAGLE 10^7.5)
        [0.05, 0.4],     # f_E,min      (current 0.1)      floor,   <= f_E,max
        [0.4, 10.0],     # f_E,max      (current 0.4)      ceiling, >= f_E,min
        [2.5, 4.5],      # log10 P_pivot(current 8e3 -> 10^3.9; COLIBRE ~10^3.4)
        [4.0, 6.0],      # log10 M_seed (current 1e5 -> 10^5)
    ],
)

# Transform keys are the FULL "section:key" (write_parameter_files matches the
# full name, not the bare key).
TRANSFORMS = {
    "EAGLEFeedback:SNII_delta_T_K": lambda x: 10.0 ** x,
    "EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3": lambda x: 10.0 ** x,
    "SPINJETAGN:subgrid_seed_mass_Msun": lambda x: 10.0 ** x,
}
