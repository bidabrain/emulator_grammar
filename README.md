SWIFT-Emulator
==============

[![Documentation Status](https://readthedocs.org/projects/swiftemulator/badge/?version=latest)](https://swiftemulator.readthedocs.io/en/latest/?badge=latest)
![Test Status](https://github.com/swiftsim/emulator/actions/workflows/pytest.yml/badge.svg)
[![PyPI version](https://badge.fury.io/py/swiftemulator.svg)](https://badge.fury.io/py/swiftemulator)
[![status](https://joss.theoj.org/papers/61d082196ef861cc0b612486c1fa6d40/status.svg)](https://joss.theoj.org/papers/61d082196ef861cc0b612486c1fa6d40)

The SWIFT-emulator (henceforth 'the emulator') was initially designed for [SWIFT](http://swift.dur.ac.uk)
outputs, and includes utilities to read and write SWIFT data.

The emulator can be used used to predict 
outputs of simulations without having to run them, by employing Gaussian Process
Regression with `george` and sensitivity analysis with `SALib`.

Dcumentation is available at [ReadTheDocs](https://swiftemulator.readthedocs.io/).

GSMF Calibration Pipeline (this fork)
-------------------------------------

This fork adds a pipeline that calibrates SWIFT feedback parameters (6 in
the pilot set, 7 in the `bprime` set; dual-channel thermal+kinetic SN +
spin-jet AGN, `ColibrePressure` f_E model)
against the **z=0 galaxy stellar mass function (GSMF)** of a 25 Mpc box, using
the same emulator method as COLIBRE (Chaikin et al. 2026) / FLAMINGO
(Kugel et al. 2023). Two halo-based targets can be added in any combination
with the GSMF (`calibrate_gsmf.py --observables`, both off by default): the
central black-hole mass vs M200c (Marasco et al. 2021) and the halo gas
fraction f_gas,500 vs M500c (Lovisari et al. 2015 and Giodini et al. 2009, the
data IllustrisTNG used). The cosmic star-formation rate density vs redshift
(Madau & Dickinson 2014, from each run's `SFR.txt`) is a third optional target.
Every target has its own fit range on its x axis (`--fit-range*`). Full details
in [`GSMF_CALIBRATION.md`](GSMF_CALIBRATION.md).

```
design_gsmf.py  ->  setup_runs.py  ->  SWIFT  ->  run_pgalf_gsmf.sbatch  ->  measure_gsmf.py  ->  calibrate_gsmf.py
 Latin hypercube    per-run dirs       48 sims   PGalF on z=0 snapshot       catalogue -> GSMF     GP emulator per
 48 x run_X.yml     + sbatch                      (or HBT-HERONS)             emulator YAML         observable, penalty
                                                                     ->  measure_halos.py     ->  scan + MCMC vs obs
                                                                         (optional) M200c, M500c,
                                                                         f_gas,500, central M_BH
                                                  SFR.txt ------------->  measure_sfrd.py
                                                                         (optional) cosmic SFRD(z)
```

Parameter names, ranges and log-sampling live in `gsmf_parameters.py`, shared by
Stage 1 and Stage 5. It holds named parameter sets (`RANGES`): `pilot` (the 6
parameters of the pilot designs, unchanged, also exported as `SPEC`) and
`bprime` (7 parameters: + AGN coupling efficiency, narrowed f_E,min/f_E,max
and M_seed ranges). `design_gsmf.py --spec <set>` picks one and writes it to
`design_spec.json` in the design directory, and `calibrate_gsmf.py` reads the
parameter set back from there.

For another subgrid model (e.g. SIMBA), define the parameter set in a JSON file
instead of editing `gsmf_parameters.py`: `design_gsmf.py --spec-file my_spec.json`
(names as `Section:key` of the .yml, ranges in sampling space, `"log": true` for
log-sampled parameters, optional axis labels; format in
`gsmf_parameters.load_spec_file`). `--sampler sobol` replaces the Latin
hypercube with a scrambled Sobol sequence (use a power of 2 for `--n`; extend a
design with `--skip`/`--first-id`).

### Quick start on the grammar cluster

```bash
cd /gpfs/dbi224/swift_eagle_flamingo/calibration/emulator_grammar
# 1. design (ONCE: re-running re-samples and overwrites design_gsmf/)
PYTHONPATH=. python design_gsmf.py --spec bprime --n 40 --seed 2034 --base templet.yml --out design_gsmf_v2
# 2. set up + run SWIFT for every run_X.yml (setup_runs.py, Stage 2 below);
#    wait until every run has its z=0 snapshot (same number, e.g. flamingo_0274.hdf5)
# 3. galaxy finder, one array task per run (PGalF, all 4 stages, last snapshot)
sbatch --array=0-47 run_pgalf_gsmf.sbatch
# 4. GSMF per run and aperture (a few seconds per run, login node is fine)
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}" \
    --snapshot 274 --design design_gsmf/design_parameters.json \
    --out-dir gsmf_measured --aperture-kpc 0 50
# 4b. (optional) halo observables for bh_mhalo / fgas (~1 min per run, batch job)
sbatch --export=ALL,DESIGN=design_gsmf/design_parameters.json,OUT=halos_measured run_measure_halos.sbatch
# 5. emulator + calibration for one aperture
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
# -> calibration/ap_50kpc/summary.json, calibration.png, mcmc_corner.png,
#    bestfit_mcmc_map.yml (SWIFT parameter file of the best fit, the MCMC MAP)
# 4c. (optional) cosmic SFRD of every run from its SFR.txt (seconds, login node is fine)
python measure_sfrd.py --run-template "/scratch/gsmf_runs/run_{id}" \
    --design design_gsmf/design_parameters.json --out-dir sfrd_measured
# 5'. the same with the optional targets (any subset of gsmf,bh_mhalo,fgas,sfrd)
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py --observables gsmf,bh_mhalo,fgas \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc \
    --measured-dir-bh-mhalo halos_measured/bh_mhalo \
    --measured-dir-fgas halos_measured/fgas --out-dir calibration/all3
# 5''. GSMF + cosmic SFRD, fitted at z = 0-4 (--fit-range-sfrd, in redshift)
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py --observables gsmf,sfrd \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc \
    --measured-dir-sfrd sfrd_measured --fit-range-sfrd 0 4 --out-dir calibration/gsmf_sfrd
```

Check `loo_rms_dex` in `summary.json` (leave-one-out error of the emulator)
before trusting the calibration. A test of the whole chain on the 6-point Zdep
pilot (`SUFFIX=_Zdep`, 5 runs at z=0) runs end to end; with so few runs it only
validates the code.

The calibrated knobs: `SNII_f_kinetic`, `SNII_delta_T_K`,
`SNII_energy_fraction_min/max`, `SNII_energy_fraction_P_pivot_K_p_cm3`,
`SPINJETAGN:subgrid_seed_mass_Msun` (pilot set), plus
`SPINJETAGN:coupling_efficiency` in the `bprime` set. Ranges: see the table in
[`GSMF_CALIBRATION.md`](GSMF_CALIBRATION.md).

**Stage 0 — environment** (once)

Run the scripts from a Python env with this repo (editable) installed. The
scripts import from source, so install the package and its dependencies:

```bash
# optional but recommended: a dedicated env instead of conda (base)
conda create -n emulator python=3.11 -y && conda activate emulator

cd /path/to/emulator_grammar
pip install -e .                 # swiftemulator + deps (attrs, george, SALib, corner, ...)
pip install "pyDOE==0.3.8"       # Latin hypercube; NOT plain `pip install pyDOE` (wrong 'pydoe' 1.5.0)
pip install emcee                # only needed for the Stage-5 MCMC calibration
```

A bare `ModuleNotFoundError: No module named 'attr'` means the deps aren't
installed yet — run `pip install -e .` above (`attr` is the import name of `attrs`).

**Stage 1 — design the parameter sweep** (`design_gsmf.py`)

```bash
python design_gsmf.py            # base template defaults to ./templet.yml
```
Writes `design_gsmf/run_<id>.yml` (48 complete SWIFT parameter files),
`design_parameters.json` (the sampled values, used later to train the emulator)
and a corner plot. Edit `parameter_limits` / `number_of_simulations` at the top
to change the ranges or sample count. Re-running RESAMPLES and overwrites, so
don't re-run once you've started simulating.

**Stage 2 — build ready-to-submit run directories** (`setup_runs.py`)

```bash
python setup_runs.py \
    --design   design_gsmf \
    --template run_template \     # a working dir of symlinks to swift_mpi, ICs,
    --sbatch   mpirun.sbatch \    #   cooling/yield/xray tables, output_list.txt
    --out      /scratch/gsmf_runs \
    [--dry-run] [--submit] [--force] [--only 0,1,2]
```
For every run it creates `<out>/run_<id>/` containing a copy of `run_template/`
(symlinks are kept AS symlinks, so the big ICs/tables are not duplicated), the
run's parameter file as `flamingo.yml`, and a rendered SLURM script. The
`--sbatch` template may use `{{RUN_ID}}`, `{{RUN_NAME}}`, `{{RUN_DIR}}`,
`{{PARAM_FILE}}` placeholders. With `--submit` it runs `sbatch` from each dir.

> Point `templet.yml`'s input paths at `./<file>` and place matching (absolute)
> symlinks in `run_template/`, so they resolve inside every run directory.

Submit all runs (from the `--out` directory). The subshell `cd` matters: the
sbatch uses relative paths (`./swift_mpi`, `flamingo.yml`, `output-%j.txt`) and
must be submitted from inside each run dir.

```bash
cd /scratch/gsmf_runs
for d in run_*/; do ( cd "$d" && sbatch mpirun.sbatch ); done
```

Equivalently, add `--submit` to the `setup_runs.py` call above to submit as the
directories are created.

Resume after a SLURM time limit. SWIFT writes restart files; add its `-r` flag
before `flamingo.yml` and resubmit every run. This one-liner is idempotent (it
will not add a second `-r` on later resumes):

```bash
cd /scratch/gsmf_runs
for d in run_*/; do grep -q 'swift_mpi.*-r.*flamingo.yml' "$d/mpirun.sbatch" || sed -i 's#\(swift_mpi.*\) flamingo.yml#\1 -r flamingo.yml#' "$d/mpirun.sbatch"; ( cd "$d" && sbatch mpirun.sbatch ); done
```

**Stage 3 — run the galaxy finder** (`run_pgalf_gsmf.sbatch`, on the cluster)

For each run's z=0 snapshot run pgalf to get a galaxy catalogue
(`FoF_Data/FoF.<NNNNN>/GALCATALOG.LIST.<NNNNN>`). The catalogue is in little-h
units (Msun/h, Mpc/h). `run_pgalf_gsmf.sbatch` does this as a job array (one
run per task, 4 ranks, 64 GB, ~30 min): it takes the last `flamingo_XXXX.hdf5`
in `$RUNS_DIR/run_<id><SUFFIX>` and writes to `$PGALF_OUT/run_<id><SUFFIX>`.

```bash
sbatch --array=0-47 run_pgalf_gsmf.sbatch                            # gsmf_runs/run_X
sbatch --array=0-5 --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch   # gsmf_runs/run_X_Zdep
```

> **Use pgalf_swift ≥ `6921243`.** Earlier gfind had an off-by-one in the
> nearest-neighbour insert of `Find_Near` (`nnost.c`): every FoF halo with
> < 10^5 particles got the wrong 32 neighbours, and multi-peak halos were
> dropped entirely (18% of the FoF stellar mass at z=0 in a 25 Mpc test box,
> GSMF ~0.15 dex low at 10^8.5–10.5). Old catalogues only need
> `run_pgalf.sh -S gfind,galcenter`.

> **Use pgalf_swift_grammar ≥ `2570de6` (rebuild NewDD).** SWIFT snapshots
> store lengths/masses without h and keep h in `/Cosmology/h`; older NewDD
> missed it and silently used h=1, so those catalogues are really in cMpc /
> Msun (FoF `box_size` = BoxSize instead of BoxSize×h). GSMFs measured from
> them have φ too low by ≈0.48 dex, M* too high by ≈0.16 dex and apertures
> ≈0.69× too small. Re-run PGalF from NewDD into a fresh output directory and
> re-measure. Details: `pgalf_swift_grammar/NewDD/NOTE_SWIFT_h_units.md`.

**Stage 4 — measure the GSMF** (`measure_gsmf.py`)

```bash
python measure_gsmf.py \
    --pgalf-repo    /path/to/pgalf_swift_grammar \
    --root-template "/path/to/pgalf/run_{id}" \
    --snapshot      <z=0 snapshot> \
    --design        design_gsmf/design_parameters.json \
    --out-dir       gsmf_measured
```
Bins each catalogue into a GSMF (converting little-h -> physical Msun, Mpc^-3)
and writes one `gsmf_measured/run_<id>.yml` per run in the format
`swiftemulator.io.swift.load_pipeline_outputs` expects. By default M* is the
stellar mass within a **3D 50 proper-kpc aperture** (COLIBRE / observational
convention, read from `GALFIND.DATA`); set `--aperture-kpc` to change the size,
or `--aperture-kpc 0` for the catalogue's total bound stellar mass. Several
values (e.g. `--aperture-kpc 0 30 50 100`) write one set of YAMLs per aperture
into `<out_dir>/ap_<X>kpc/` (`ap_total/` for 0), reading `GALFIND.DATA` once
per run; train on one of those directories.

The `GALFIND.DATA` reader comes from `--pgalf-repo`, which must be at least
`3d0b545` (auto-detects record sizes; older readers hard-code them and fail with
`Truncated subhalo header` on `NCHEM`/`NDUST` builds) and `ba53e2d` for several
apertures; the script checks this and asks you to `git pull` otherwise.

Before measuring each run the script checks the units: it compares the FoF
`box_size` with `BoxSize × h` of the SWIFT snapshot that `run_pgalf.sh` links
as `<root>/snap_XXXX.hdf5`, and stops if the catalogue was made by the old
NewDD (box_size = BoxSize) or matches neither. Runs without that link (or
without `h5py`) are listed as "little-h check SKIPPED"; `--skip-h-check`
disables the check.

`--center com|galcenter` (default `com`) picks the aperture centre: the subhalo
centre of mass of all particle types, or the GalCenter stellar centre from
`GALFIND.CENTER` (needs the PGalF galcenter stage; subhalos without a centre
fall back to the COM). `galcenter` is closer to the observational convention
and avoids apertures that miss an offset stellar body.

**Zoom-in runs.** In a zoom only the high-res region holds galaxies, so the
GSMF must be normalised by that volume, not the whole box: pass
`--volume-frac F` (φ uses `F × box volume`; e.g. 1/16 for a 1/4 × 1/4 × 1
high-res column, smaller if a contaminated edge is excluded), otherwise φ is
too low by 1/F. `--max-lowres-frac F` drops galaxies whose low-res DM mass
fraction exceeds F (both finders; `0` keeps only uncontaminated ones). Both
default to off, i.e. a uniform periodic box.

**Alternative finder: HBT-HERONS** (`--finder hbt`). Instead of PGalF, the
catalogues can come from HBT-HERONS run with
[HBT-HERONS-GRAMMAR](https://github.com/bidabrain/HBT-HERONS-GRAMMAR)'s
`grammar/run_hbt.sh` (needs SWIFT FoF group IDs in every snapshot and all
snapshots from early times; see that README):

```bash
python measure_gsmf.py --finder hbt \
    --hbt-repo      /path/to/HBT-HERONS-GRAMMAR \
    --root-template "/path/to/hbt/run_{id}" \
    --snapshot      <z=0 SWIFT snapshot> \
    --design        design_gsmf/design_parameters.json \
    --out-dir       gsmf_measured_hbt [--aperture-kpc 0 30 50 100]
```

Same YAML format and units. Galaxies are HBT self-bound subhaloes (≥20 bound
particles); M* counts bound star particles; apertures are centred on the most
bound particle (`--center mostbound`, default) or the bound centre of mass
(`--center com`). The little-h check is not needed (HBT reads h and units from
the SWIFT metadata). Keep the two finders' outputs in separate `--out-dir`s.

Notes for HBT:
- Use HBT-HERONS-GRAMMAR ≥ `456bcac`: older `grammar/read_hbt_catalog.py`
  crashes with h5py < 3.16 ("Cannot create cython.array from NULL pointer").
- `run_pgalf_gsmf.sbatch` runs PGalF only. For HBT, submit
  `HBT-HERONS-GRAMMAR/grammar/hbt_grammar.sbatch` once per run with `SIM` and
  `OUT` set to that run (HBT needs every snapshot, so it can only start once
  the run has reached z=0).
- On colibre_subsf at z=0 the HBT GSMF agrees with the fixed PGalF
  (pgalf_swift ≥ `6921243`) to 0.01–0.02 dex at 10^8.5–10.5 Msun/h, and
  matched galaxies have the same M*. Either finder can be used, but one
  training set must use one finder throughout.

**Stage 4b — halo observables** (`measure_halos.py`, optional)

```bash
sbatch run_measure_halos.sbatch          # DESIGN=, OUT=, ROOT_TEMPLATE=, SNAPSHOT= via --export
```

For every PGalF host halo above `--min-fof-mass` (10^11.3 Msun): centre = GalCenter
DM centre of the most massive subhalo; R200c/M200c and R500c/M500c from the
FoF member particles (`FoF_member_particle`, all species; particles outside
the FoF group are not counted); M_gas,500 within R500c (all gas, as
IllustrisTNG, and T > `--hot-tmin`); the most massive single BH of the central
subhalo (GALFIND.DATA; the catalogue's `msink` is a sum over BHs); M* within
50 pkpc. Writes `OUT/halos/run_<id>.csv` and the binned swiftemulator inputs
`OUT/bh_mhalo/run_<id>.yml` (median M_BH vs M200c, 0.25 dex bins) and
`OUT/fgas/run_<id>.yml` (median f_gas,500 vs M500c, 0.5 dex bins), each with a
bootstrap error of the median; bins with < 3 haloes are left out. Needs the
`pgalf_swift` reader with `FoFMembers`, `subhalo_max_sink_mass` and
`fof_rows_of_hosts`.

**Stage 4c — cosmic star-formation rate density** (`measure_sfrd.py`, optional)

```bash
python measure_sfrd.py --run-template "/scratch/gsmf_runs/run_{id}" \
    --design design_gsmf/design_parameters.json --out-dir sfrd_measured
# SFR.txt files outside run directories: give the file template and the box
python measure_sfrd.py --sfr-template "/data/sfr/run_{id}.txt" --box-mpc 25 \
    --design design_gsmf/design_parameters.json --out-dir sfrd_measured
```

Reads each run's `SFR.txt` (column 7, the SFR of all gas; repeated steps after
a restart keep their last occurrence), divides by the comoving box volume (box
from any readable snapshot of the run, `Header/BoxSize` × the length unit, or
`--box-mpc`; SFR unit from the `SFR.txt` header) and averages in bins of
log10(1+z) (`--bins`, default `0:1:0.05`, z = 0–9), weighting each step by its
length. Bins with fewer than `--min-steps` (5) steps are left out. The error
per bin is the standard error of log10 SFRD over its steps, at least
`--min-error` (0.01 dex); it measures step-to-step noise, not cosmic variance.
Writes `sfrd_measured/run_<id>.yml` (relation `cosmic_star_formation_history`,
line `mean`: 1+z vs SFRD in Msun yr⁻¹ cMpc⁻³). All redshifts are kept; the
calibration picks its range with `--fit-range-sfrd`. A run that has not reached
z = 0 is measured as far as it got (with a note).

**Stage 5 — train the emulator and calibrate** (`calibrate_gsmf.py`)

```bash
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
```

1. Loads every run with a GSMF file (bins with one galaxy are dropped) and keeps
   the bins inside `--fit-range` (default log10 M* = 8.5–11.0 Msun).
2. Trains swiftemulator's `GaussianProcessEmulator` on log10 φ(log10 M*, θ) with
   a mean model (`--mean-model auto`: linear with ≥ 12 runs, otherwise a
   constant) and runs a leave-one-out cross-check. The parameters enter the GP
   mapped to [0, 1] with the prior box (`--input-scaling`, default on;
   `--no-input-scaling` reproduces the earlier fits).
3. Penalty scan: `--n-scan` uniform points in the prior box, capped L2 penalty
   `min(((obs − model)/offset)², 1)` against Driver+2022 (converted from H0=70
   to `--hubble`), offset `--penalty-offset` (0.2 dex).
4. emcee MCMC with flat priors and a Gaussian likelihood (σ_emu² +
   `--obs-sigma`², 0.1 dex), started at the best penalty point. σ_emu is set
   by `--emu-error`: `loo` (default; constant leave-one-out rms, as COLIBRE),
   `gp` (GP predictive std) or `gp-scaled` (GP std × k, k fitted so that the
   LOO residuals have χ²/bin = 1). `--normalize-bins` (default on) divides
   each observable's log-likelihood by its number of bins (FLAMINGO, Kugel+23
   eq. 24), so the posterior does not depend on `--grid-step` and several
   observables weigh equally; `--no-normalize-bins` gives the plain sum. `summary.json` → `gp_variance_check` gives
   rms(z) of the raw GP variance and k; use `gp`/`gp-scaled` only when the
   training set is large and rms(z) ≈ 1.

Optional targets (`--observables`, any subset of `gsmf,bh_mhalo,fgas,sfrd`;
default `gsmf`): one emulator and one LOO check per observable, the penalty
is averaged over the observables and the log-likelihood is the sum of one
bin-normalised term per observable. Observations (`observations.py`, tables
in `obs_data/`): `bh_mhalo` = median log M_BH of Marasco+2021 in the
simulation's M200c bins, error = bootstrap ⊕ `--obs-syst-bh-mhalo` (0.3 dex);
`fgas` = a straight line fitted to Lovisari+2015 and Giodini+2009 (hydrostatic
masses, `--fgas-hse-bias`, default 1 = none, as TNG), error = fit ⊕
`--obs-syst-fgas` (0.15 dex). The f_gas data start at M500 ≈ 2×10^13, so in a
25 cMpc box the comparison is mostly an extrapolation. With only the spin-jet
seed mass among the AGN parameters, these targets constrain the AGN weakly.
`sfrd` = Madau & Dickinson (2014) eq. 15 (Salpeter → Chabrier ×0.63, the
factor MD14 use themselves; ×h/0.7) at the simulation's log10(1+z) bins, error
`--obs-sigma-sfrd` (0.2 dex) at every redshift.

Fit ranges, one per target, on that target's x axis; only bins inside are used
to train the emulator and in the calibration:

| target | option | x axis | default |
|---|---|---|---|
| `gsmf` | `--fit-range LO HI` | log10 M* [Msun] | 8.5 11.0 |
| `bh_mhalo` | `--fit-range-bh-mhalo LO HI` | log10 M200c [Msun] | 11.5 13.5 |
| `fgas` | `--fit-range-fgas LO HI` | log10 M500c [Msun] | 12.0 13.5 |
| `sfrd` | `--fit-range-sfrd ZLO ZHI` | **redshift** z | 0 4 |

Why z ≤ 4 for the SFRD by default: the observed SFRD is best known at z ≲ 3
(UV and IR); at z ≈ 3–6 it is UV only and depends on the dust correction, and
at z ≳ 6 on how far the UV luminosity function is integrated to faint galaxies
(MD14 fit data stop at z ≈ 8). On the simulation side, a small low-resolution
box misses star formation in unresolved haloes at high z, and SFR.txt shows a
reionisation feature that depends on the SF model. Widen the range only with
these caveats in mind. On the 40-run 50 cMpc test design the SFRD emulator has
a leave-one-out error of 0.07 dex (GSMF: 0.12 dex); with the 6-run pilots it
fails (it predicts a flat line), as expected for so few runs.

Outputs: `summary.json` (runs used, LOO rms, best penalty point and MCMC
16/50/84 %, in sampling space and as SWIFT values; per observable under
`observables`), `penalty_scan_top.csv`,
`loo_crosscheck.csv`, `mcmc_chain.npz`, `bestfit_penalty.yml` /
`bestfit_mcmc_median.yml` / `bestfit_mcmc_map.yml` (`--base-yml` with the 6
keys set) and the figures
`gsmf_training.png`, `loo_crosscheck.png`, `calibration.png`, `mcmc_corner.png`
(plus `training_<obs>.png`, `loo_<obs>.png`, `loo_crosscheck_<obs>.csv` for the
optional targets). Details and caveats: [`GSMF_CALIBRATION.md`](GSMF_CALIBRATION.md).

**Diagnostic — cosmic star-formation history** (`plot_sfh.py`)

Standalone (no swift-pipeline framework) overlay of the cosmic SFR density for
one or more runs vs three analytic fits: Madau & Dickinson (2014), Behroozi+2013
and Harikane+2022 (Chabrier IMF, same as the pipeline SFH plot). The curve is
read from each run's `SFR.txt`; one snapshot per run is loaded only for
units/box size, so it works mid-run as soon as any snapshot exists. Needs
`swiftsimio` and `unyt` (`pip install swiftsimio`).

```bash
python plot_sfh.py /scratch/gsmf_runs/run_0 /scratch/gsmf_runs/run_1 \
    --labels run0 run1 --output sfh.png

# all design runs on one figure:
python plot_sfh.py /scratch/gsmf_runs/run_* --output sfh_all.png
```

Options: `--labels` (legend names), `--snapshot-name` (default: auto-detect a
snapshot in each dir), `--no-obs` (drop the MD14 fit).

Predicting Simulations
----------------------

The emulator can predict a given scaling relation
(the relationship between two output variables in a simulation, for instance the
masses of galaxies and their size) when varying the underlying physical model
simulated in a continuous way.

As an example from cosmological simulations, imagine varing the energy that supernovae
release when they explode as a parameter `x`. This affects both the sizes and masses of galaxies.
The emulator, using a few 'base' simulations, performed with the real code,
at various values of `x` spaced evenly throughout the viable region, can predict
what the shape of the relationship between mass and size would be at other values
of `x`, given that it has been trained on the base simulation outputs.

Why SWIFT Emulator?
-------------------

The emulator works at a much higher level than other Gaussian Process Regression
libraries, such as `george` (which it is built on).

Working with base machine learning libraries can be tricky, as it typically
requries knowledge of how to structure input arrays in a specific way (both for
training and prediction). They also rarely also include model design routines.
Additionally, validation and visualisation routines
are typically missing.

The SWIFT Emulator package provides a one-stop solution, with a consistent API,
for developing a model design, running it (if using SWIFT), reading in data (
again if using SWIFT), building an emulation model, validating said model,
comparing the model against ground-truth data _across parameter space_ 
(e.g. observations), and visualising the results.

Installation
------------

The package can be installed easily from PyPI under the name `swiftemulator`,
so:

```
pip3 install swiftemulator
```

This will install all necessary dependencies.

The package can be installed from source, by cloning the repository and
then using `pip install -e .` for development purposes.


Requirements
------------

The package requires a number of numerical and experimental design packages.
These have been tested (and are continuously tested) using GitHub actions CI
to use the latest versions available on PyPI. See `requirements.txt` for
details for the packages required to develop SWIFT-Emulator. The packages
will be installed automatically by `pip` when installing from PyPI.


Authors
-------

+ Roi Kugel (@Moyoxkit)
+ Josh Borrow (@jborrow)
