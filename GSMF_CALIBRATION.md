# z=0 GSMF calibration workflow (dual-channel SN feedback + spin-jet AGN)

Calibrates the feedback parameters of SWIFT-LRD (Table 2, ColibrePressure
model; 6 in the pilot set, 7 in the `bprime` set) with SWIFT-Emulator, against the z=0 galaxy stellar mass function (GSMF)
of a 25 Mpc box. Optionally, in any combination with the GSMF
(`--observables`, off by default): the central black-hole mass vs M200c
(Marasco+2021) and the halo gas fraction f_gas,500 vs M500c (Lovisari+2015,
Giodini+2009; the data used by IllustrisTNG, Pillepich+2018a).

## Overview

```
 design_gsmf.py          SWIFT        run_pgalf_gsmf     measure_gsmf.py       calibrate_gsmf.py
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌──────────────────┐
│ Latin        │ → │ 48 sims      │ → │ galaxy       │ → │ catalogue → GSMF │ → │ GP emulator →    │
│ hypercube    │   │ (one per yml)│   │ catalogue    │   │ emulator YAML    │   │ fit to obs GSMF  │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────────┘   └──────────────────┘
   design_parameters.json ─────────────────────────────────────────────────────┘ (parameters, sampling space)
                                              │                                        ▲
                                              └──→ measure_halos.py (optional) ────────┘
                                                   M200c, M500c, f_gas,500, central M_BH
```

## Quick start (grammar cluster, end to end)

```bash
cd /gpfs/dbi224/swift_eagle_flamingo/calibration/emulator_grammar
# Stage 1  parameter design (run ONCE: re-running re-samples and overwrites design_gsmf/)
PYTHONPATH=. python design_gsmf.py --spec bprime --n 40 --seed 2034 --base templet.yml --out design_gsmf_v2
# Stage 2  setup_runs.py builds the run directories and submits SWIFT; wait until every
#          run has written the same z=0 snapshot (e.g. flamingo_0274.hdf5)
# Stage 3  PGalF, one array task per run (~30 min per run)
sbatch --array=0-47 run_pgalf_gsmf.sbatch
# Stage 4  GSMF per run and aperture (a few seconds per run, login node is fine)
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}" \
    --snapshot 274 --design design_gsmf/design_parameters.json \
    --out-dir gsmf_measured --aperture-kpc 0 50
# Stage 4b (optional) halo observables for bh_mhalo / fgas, batch job (~1 min per run)
sbatch --export=ALL,DESIGN=design_gsmf/design_parameters.json,OUT=halos_measured run_measure_halos.sbatch
# Stage 5  emulator + calibration (pick one aperture)
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
# Stage 4c (optional) cosmic SFRD for sfrd, from each run's SFR.txt (seconds)
python measure_sfrd.py --run-template "/scratch/gsmf_runs/run_{id}" \
    --design design_gsmf/design_parameters.json --out-dir sfrd_measured
# Stage 5 with optional targets: --observables is any subset of gsmf,bh_mhalo,fgas,sfrd
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py --observables gsmf,fgas \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc \
    --measured-dir-fgas halos_measured/fgas --out-dir calibration/gsmf_fgas
```

What to look at, in order:
1. `loo_rms_dex` in `calibration/ap_50kpc/summary.json` (leave-one-out error of
   the emulator). It must be clearly smaller than the spread between the runs'
   GSMFs and smaller than `--obs-sigma` for the emulator to be trusted.
2. `gsmf_training.png` (do the runs bracket the observations?) and
   `loo_crosscheck.png`.
3. `calibration.png`, `mcmc_corner.png`, and `mcmc.median` / `p16` / `p84` in
   `summary.json`.
4. `bestfit_mcmc_map.yml` (best fit) and `bestfit_mcmc_median.yml` are SWIFT parameter files with the 6 parameters
   filled in; run the MAP one with SWIFT to verify the best fit.

**Test status (2026-12-01):** the whole chain runs end to end on the 6-point
Zdep pilot (`SUFFIX=_Zdep`; run_4_Zdep only reached z=0.05 and is skipped, so 5
runs). Stage 3 took 23–29 min per run, Stage 4 found 800–1400 galaxies per run,
Stage 5 gave a LOO rms of 0.32 dex (constant mean model). Five points are far
fewer than the ~48 needed for 6 parameters, so this validates the code only and
is not a calibration result. Test commands for the Zdep pilot:

```bash
sbatch --array=0-3,5 --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}_Zdep" \
    --snapshot 274 --out-dir gsmf_measured_Zdep --aperture-kpc 0 50
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --measured-dir gsmf_measured_Zdep/ap_50kpc --out-dir calibration_Zdep_test/ap_50kpc
```

---

The calibrated parameters (everything else fixed). They are defined in
`gsmf_parameters.py` as named sets in `RANGES`; `design_gsmf.py --spec` picks
one. A set for another model can instead come from a JSON file
(`design_gsmf.py --spec-file`, format in `gsmf_parameters.load_spec_file`); it
is copied into `design_spec.json` (names, limits, log-sampled, labels), which
`calibrate_gsmf.py` reads. `--sampler sobol` draws the design from a scrambled
Sobol sequence instead of the maximin Latin hypercube.

| Table 2 symbol | yaml key                                             | `pilot` range | `bprime` range | sampling |
|----------------|------------------------------------------------------|---------------|----------------|----------|
| f_kin          | `EAGLEFeedback:SNII_f_kinetic`                       | [0, 1]        | [0, 1]         | linear   |
| ΔT_SNe         | `EAGLEFeedback:SNII_delta_T_K`                       | 10^[6.5, 8.0] | 10^[6.5, 8.0]  | **log**  |
| f_E,min        | `EAGLEFeedback:SNII_energy_fraction_min`             | [0.05, 0.4]   | [0.05, 0.3]    | linear   |
| f_E,max        | `EAGLEFeedback:SNII_energy_fraction_max`             | [0.4, 10.0]   | [0.5, 5.0]     | linear   |
| P_pivot        | `EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3` | 10^[2.5, 4.5] | 10^[2.5, 4.5]  | **log**  |
| M_seed         | `SPINJETAGN:subgrid_seed_mass_Msun`                  | 10^[4, 6]     | 10^[4.5, 6]    | **log**  |
| ε_f            | `SPINJETAGN:coupling_efficiency`                     | fixed 0.15    | [0.03, 0.5]    | **log**  |

- `pilot`: the ranges of the 6-point pilot designs (`design_gsmf/`,
  `design_gsmf_subgrid/`), unchanged so the pilot can be reproduced. It is
  also exported as `SPEC` / `TRANSFORMS`, which `calibrate_gsmf.py` still
  uses.
- `bprime` (2026-12-03): from the pilot results, f_E,max ≥ 5 always misses
  the GSMF (COLIBRE 4, EAGLE 3), seeds ≤ 10^4.7 give BH masses 1–1.7 dex
  below Marasco+21, f_E,min is narrowed towards the COLIBRE/EAGLE values, and
  the AGN coupling efficiency is added because it sets the BH mass
  normalisation (needed for the `bh_mhalo` and `fgas` targets).
- Log-sampled parameters are listed in `LOG_PARAMS`; their limits are log10
  values and `transforms_for()` converts them to SWIFT values (10^x).
- In both sets the `f_E,min` and `f_E,max` ranges do not overlap, so every
  sample has `f_E,min ≤ f_E,max` (required by the ColibrePressure logistic);
  `design_gsmf.py` also checks this.
- To add a set, add an entry to `RANGES` (and a label in `_LABELS` for a new
  parameter); do not edit an existing set once runs were made from it.
- `calibrate_gsmf.py` takes the parameter names, prior box and log-sampled
  parameters from the `design_spec.json` next to `--design` (or
  `--design-spec`). The pilot designs have no such file and use `SPEC`, the
  pilot set (results unchanged, checked on the Subgrid pilot).

---

## Environment (once)

```bash
pip install swiftemulator          # or, in this repo: pip install -e .
pip install "pyDOE==0.3.8"         # note: plain `pip install pyDOE` installs the wrong 'pydoe' 1.5.0
```

This repo is itself the `swiftemulator` source. Without a proper install, prefix
the commands with `PYTHONPATH=.` (it can be dropped everywhere below once
installed).

Training also needs `george`, `SALib`, `corner` and `emcee`.

---

## Stage 1 — parameter files (`design_gsmf.py`)

```bash
cd /gpfs/dbi224/swift_eagle_flamingo/calibration/emulator_grammar
PYTHONPATH=. python design_gsmf.py --spec bprime --n 40 --seed 2034 \
    --base templet.yml --out design_gsmf_v2
```

- `--spec` picks a parameter set from `gsmf_parameters.py` (`RANGES`):
  - `pilot`: the 6 parameters and ranges of the 6-point pilot designs
    (`design_gsmf/`, `design_gsmf_subgrid/`), kept for reproducibility;
  - `bprime` (2026-12-03): 7 parameters, the pilot six plus the AGN
    `SPINJETAGN:coupling_efficiency` ε_f [0.03, 0.5] (log), with f_E,max
    [0.5, 5], f_E,min [0.05, 0.3], log M_seed [4.5, 6] (reasons in the module
    docstring).
- `--n` points, `--seed` for a reproducible maximin hypercube, `--first-id`
  to start the run ids above 0, `--base` the SWIFT template (its
  `SNII_energy_fraction_model` must be `ColibrePressure`; every design
  parameter must already be in it).
- Outputs in the **new** directory `--out` (the script refuses an existing
  one, so a design can never be overwritten):
  - `run_<id>.yml` — SWIFT parameter files (base with the design keys set)
  - `design_parameters.json` — the parameter sets in **sampling space** (log
    parameters as log10)
  - `design_spec.json` — the parameter set used (names, limits, log-sampled
    ones, seed, base file)
  - `design_corner.png` — sample distribution
- `--base` can be any SWIFT template with the same parameters, e.g. one for a
  different box or resolution. If the mass resolution changes, scale the four
  softenings with the mean particle spacing (∝ m^(1/3); 8× the particle mass
  → softenings ×2).
- The seed: compare a few seeds by the largest correlation between two
  parameters and keep the lowest; for a 40-point bprime design seed 2034
  gives 0.22 (seed 2026: 0.39, median over 40 seeds 0.31).

---

## Stage 2 — run SWIFT (on the cluster)

Run SWIFT to z=0 once for each of the 48 `run_X.yml`, each in its own output
directory. The z=0 snapshot number is the same for all runs (set by
`output_list.txt`).

---

## Stage 3 — galaxy finder (pgalf)

Run pgalf on each run's z=0 snapshot to get a galaxy catalogue. Single run, with
`pgalf_swift/run_pgalf.sh`:

```bash
./run_pgalf.sh -i <sim_dir> -o <out_dir> -s <snap> -n 64 -N 4 -m "srun -n"
```

Output: `<out_dir>/FoF_Data/FoF.<NNNNN>/GALCATALOG.LIST.<NNNNN>` (binary; each
galaxy has `mstar` in Msun/h).

**Batch (recommended):** `run_pgalf_gsmf.sbatch` handles one run per array task.
It takes the last `flamingo_XXXX.hdf5` in the run directory, runs all 4 PGalF
stages and writes to `$PGALF_OUT/run_<id><SUFFIX>/`:

```bash
sbatch --array=0-47 run_pgalf_gsmf.sbatch                              # gsmf_runs/run_X
sbatch --array=0-5  --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch     # gsmf_runs/run_X_Zdep
```

Defaults: `RUNS_DIR=/gpfs/dbi224/swift_eagle_flamingo/calibration/gsmf_runs`,
`PGALF_OUT=/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs`; override with
`--export`. Each run uses 4 ranks and 64 GB, ~30 min for one z=0 snapshot.
**Before submitting, check that every run has reached z=0** (the last snapshot
number must be the same everywhere, since Stage 4 takes a single `--snapshot`).

> **Use pgalf_swift ≥ `6921243`.** Earlier gfind had an off-by-one in
> `Find_Near` (`INSERT` in `nnost.c`): FoF halos with < 10⁵ particles got the
> wrong 32 nearest neighbours and multi-peak halos were dropped entirely
> (colibre_subsf at z=0 lost 18% of the FoF stellar mass; the GSMF was ~0.15
> dex low at 10^8.5–10.5). Old catalogues only need `-S gfind,galcenter`.

> The pgalf cosmology is **hard-coded at compile time**
> (`#define REQUIRED_OMEGA_M/…/_H0`); a different cosmology needs a change in
> the C source and a rebuild. All 48 runs here share one cosmology, so nothing
> to change.

> **Use pgalf_swift ≥ `2570de6` (and rebuild NewDD).** SWIFT snapshots store
> lengths/masses without h; h is only in `/Cosmology/h`. The old NewDD did not
> read it and used h=1, so the catalogue was really in cMpc / Msun (FoF
> `box_size` = BoxSize instead of BoxSize×h). GSMFs measured from it have φ
> ~0.48 dex too low, M* ~0.16 dex too high and apertures ~0.69× the nominal
> size. Runs processed with the old NewDD must be re-run from NewDD (into a new
> directory, do not use `-r` on the old one) and re-measured. Details:
> `pgalf_swift/NewDD/NOTE_SWIFT_h_units.md`. Note that `hubble` (69.33) in the
> FoF header is a compile-time constant and cannot be used to tell.

---

## Stage 4 — measure the GSMF (`measure_gsmf.py`)

Turns each run's pgalf catalogue into the GSMF YAML the emulator reads.

```bash
cd /gpfs/dbi224/swift_eagle_flamingo/calibration/emulator_grammar
python3 measure_gsmf.py \
  --pgalf-repo    /home/dbi224/opt/pgalf_swift \
  --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}" \
  --snapshot      <z=0 snapshot number> \
  --design        design_gsmf/design_parameters.json \
  --out-dir       gsmf_measured
```

- `{id}` in `--root-template` is replaced by the run id ("0"…"47"); fill it in
  to match your directory layout.
- Run ids are read from `design_parameters.json` and **map one to one to the
  emulator's parameter keys**.
- Runs not yet processed by pgalf are listed as MISSING and skipped, so the
  script can be re-run incrementally.
- `--aperture-kpc` (default `50`): M* is the stellar mass inside a 3D 50
  proper-kpc aperture (COLIBRE/observational convention, read from
  `GALFIND.DATA`); `0` = the catalogue's total bound M*. Several values can be
  given at once (e.g. `--aperture-kpc 0 30 50 100`); each run's `GALFIND.DATA`
  is read once and the results go to `gsmf_measured/ap_<X>kpc/` (0 →
  `ap_total/`). Pick one of these directories for training.
- `--pgalf-repo` must be ≥ `3d0b545` (detects the `GALFIND.DATA` record size;
  older versions hard-coded it and fail with `Truncated subhalo header` in
  NCHEM/NDUST builds); several apertures need ≥ `ba53e2d`. The script stops and
  asks for a `git pull` if the version is too old.
- **Unit check:** before measuring each run, the script compares the FoF
  `box_size` with `BoxSize × h` from the `<root>/snap_XXXX.hdf5` that
  `run_pgalf.sh` links. If the catalogue was made by the old NewDD (box_size =
  BoxSize), or neither matches, it stops without writing a YAML. Runs without
  that link (or without `h5py`) are listed as "little-h check SKIPPED";
  `--skip-h-check` disables the check.
- `--center com|galcenter` (default `com`): aperture centre. `com` = centre of
  mass of all the subhalo's particles; `galcenter` = the stellar centre from
  GalCenter (`GALFIND.CENTER`, needs the galcenter stage), falling back to the
  centre of mass where missing. `galcenter` is closer to what observers do and
  avoids losing stars when the centre of mass is offset from the stellar body.
- **Zoom-in runs:** galaxies exist only in the high-resolution region, so φ
  must be normalised by that volume. Use `--volume-frac F` (φ uses `F × box
  volume`, e.g. 1/16 for a 1/4 × 1/4 × 1 high-res column, less if a
  contaminated edge is removed), otherwise φ is low by a factor 1/F.
  `--max-lowres-frac F` drops galaxies whose low-res DM mass fraction exceeds
  F (both finders; `0` keeps only uncontaminated ones). Both are off by
  default, i.e. a uniform periodic box.
- **Using HBT-HERONS instead** (`--finder hbt --hbt-repo <HBT-HERONS-GRAMMAR>`):
  Stage 3 then runs `HBT-HERONS-GRAMMAR/grammar/run_hbt.sh` (needs the SWIFT FoF
  `FOFGroupIDs` in every snapshot and must run from an early snapshot all the
  way to z=0; see that repo's README), and `--root-template` points to each
  run's HBT output. YAML format and units are unchanged. A galaxy is an HBT
  self-bound subhalo (≥20 bound particles), M* counts bound stars only, and the
  aperture centre defaults to the most-bound particle (`--center mostbound`,
  or `com`). HBT reads h and units from the SWIFT metadata, so no little-h
  check is needed. Write the two finders' results to different `--out-dir`s.
- Output `gsmf_measured/run_X.yml`, with the structure:

```yaml
stellar_mass_function:
  lines:
    mass_function:
      centers:       [...]          # M* bin centres (linear Msun)
      centers_units: Solar_Mass
      values:        [...]          # phi (linear Mpc^-3 dex^-1)
      values_units:  "1/Mpc**3"
      scatter:       [...]          # Poisson error on phi (linear)
    histogram:
      values:        [...]          # raw galaxy count per bin (reference only)
```

**Units:** pgalf works in h-units throughout; this script converts everything
to **physical units** (h removed, Msun / Mpc⁻³), so the next step compares
directly with observations (Baldry+2012 / Driver+2022, physical Msun) without
handling h again.

---

## Stage 4b — halo observables (`measure_halos.py`, optional)

Needed only for the optional targets `bh_mhalo` and `fgas`. Run it in a batch
job (`run_measure_halos.sbatch`; it reads ~2 GB of member particles per run):

```bash
sbatch run_measure_halos.sbatch     # defaults: Subgrid pilot design, OUT=halos_measured_subgrid
sbatch --export=ALL,DESIGN=design_gsmf/design_parameters.json,OUT=halos_measured run_measure_halos.sbatch
```

Everything comes from the PGalF output of the z=0 snapshot; the SWIFT
snapshot is not read.

- **Haloes:** every GALCATALOG host with FoF mass > `--min-fof-mass`
  (10^11.3 Msun). Hosts are matched to their FoF_halo_cat row by position and
  mass (`fof_rows_of_hosts`). Only centrals: one row per host.
- **Centre:** the GalCenter DM centre (`GALFIND.CENTER`, component `dmhalo`)
  of the host's most massive subhalo (its centre of mass if missing).
- **R200c, R500c:** all FoF member particles of the host (DM, gas, stars, BHs;
  `FoF_member_particle`, read with `FoFMembers`, record sizes auto-detected
  and checked against the catalogue masses) are sorted by periodic distance
  from the centre; R_Δ is the first radius, going outward, where the mean
  enclosed density falls below Δ ρ_crit(z), interpolated in log. Particles
  inside the sphere but outside the FoF group are not counted (a few per cent:
  the FoF b=0.2 surface lies outside R200c). If the density never falls below
  Δ ρ_crit the halo is flagged `so_truncated`. On run_0 of the Subgrid pilot:
  113 haloes, none truncated, median M500c/M200c = 0.79.
- **Gas:** M_gas,500 = gas within R500c, both all gas (`mgas500_all`; as
  IllustrisTNG, "cold and hot, ionized and neutral") and T > `--hot-tmin`
  (10^5.5 K; `mgas500_hot`; temperature from NewDD's internal energy with a
  fixed mean molecular weight). `--fgas-gas all|hot` chooses which goes into
  the emulator file (default all).
- **BH:** the most massive single BH of the central subhalo
  (`subhalo_max_sink_mass` on GALFIND.DATA). The catalogue field `msink` sums
  all BHs of a subhalo and is not used.
- **Units:** the FoF header field `hubble` is H0 (69.33), so h = hubble/100;
  outputs are physical Msun and kpc.
- **Outputs:** `OUT/halos/run_<id>.csv` (host_id, fof_row, m_fof, m200c,
  r200c_kpc, m500c, r500c_kpc, mgas500_all, mgas500_hot, fgas500_all,
  fgas500_hot, mstar_ap, mbh, so_truncated, x/y/z_cmpc_h = halo centre,
  octant = index 0–7 of the box octant containing it) and the swiftemulator inputs
  `OUT/bh_mhalo/run_<id>.yml` (`bh_mass_halo_mass`, median M_BH vs M200c,
  `--bh-mhalo-bins` 11.5:13.75:0.25) and `OUT/fgas/run_<id>.yml`
  (`gas_fraction_halo_mass`, median f_gas,500 vs M500c, `--fgas-bins`
  12.0:13.5:0.5; a 25 cMpc box has only ~6 haloes above M500c = 10^12.5).
  Each median has a bootstrap error in log10, stored as asymmetric linear
  [lower, upper] so that swiftemulator's log conversion returns exactly that
  error. Bins with fewer than `--min-count` (3) haloes are left out.

### Sub-volumes for the box-size test (`--subvolume`, Stages 4 and 4b)

To see how the constraints depend on the simulated volume at fixed resolution
and design, each run can also be measured in one part of its box only.
`--subvolume K` (with `--subvolume-split n`, default 2) divides the box into
n×n×n equal cubes, cube K having `ix = K % n, iy = (K // n) % n, iz = K // n²`,
and keeps only the galaxies (`measure_gsmf.py`: subhalo centre of mass) or
haloes (`measure_halos.py`: the halo centre of step 1) whose centre lies in
it. Their masses and radii are still measured from all their particles,
across the cube faces. `measure_gsmf.py` normalises φ by the cube's volume
(it sets `--volume-frac` to 1/n³; PGalF only). The selection is in
`subvolume.py`.

```bash
# whole box, then octant 0 (for a 50 cMpc box: a 25 cMpc cube)
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "<PGALF_OUT>/run_{id}" --snapshot <SNAP> \
    --design <DESIGN_DIR>/design_parameters.json \
    --aperture-kpc 50 --out-dir gsmf_measured_<TAG>/full
python measure_gsmf.py ...same... --subvolume 0 --out-dir gsmf_measured_<TAG>/sub8_0
sbatch --export=ALL,DESIGN=<DESIGN_DIR>/design_parameters.json,OUT=halos_measured_<TAG>/sub8_0,ROOT_TEMPLATE="<PGALF_OUT>/run_{id}",EXTRA_ARGS="--subvolume 0" run_measure_halos.sbatch
```

Checked on the 25 cMpc pilot: without `--subvolume` the outputs are unchanged,
the 8 octants add up exactly to the whole box (counts per bin, mean φ), and
octant K of `measure_halos.py` returns exactly the rows with `octant == K` of the
whole-box CSV. A cube is not an independent periodic box: it keeps the
large-scale modes of the parent box, and the octants differ from each other
(cosmic variance; in the 25 cMpc pilot the galaxy count per octant varies by
up to a factor 4).

---

## Stage 5 — train + calibrate (`calibrate_gsmf.py`)

Reads the parameters and the GSMFs of one aperture, trains a GP emulator, then
runs a penalty scan + emcee MCMC against the Driver+2022 z=0 GSMF:

```bash
PYTHONPATH=. python calibrate_gsmf.py \
  --design       design_gsmf/design_parameters.json \
  --measured-dir gsmf_measured/ap_50kpc \
  --out-dir      calibration/ap_50kpc
```

- **Parameters:** from `design_spec.json` next to `--design` (`--design-spec`
  to give another file); without it the 6-parameter pilot set. The
  `base_parameter_file` stored there is also the default `--base-yml`.
- **Data:** only runs with a `run_<id>.yml` in `--measured-dir` are used; the
  others are listed as missing. Bins with a single galaxy (infinite log error)
  are dropped, then only bins inside `--fit-range` are kept (default log10 M* =
  8.5–11.0 Msun; keep the lower limit above the 32-star-particle resolution
  limit).
- **Emulator:** swiftemulator's `GaussianProcessEmulator` with inputs (log M*,
  the 6 parameters in sampling space) and output log φ. `--mean-model` first
  fits a mean surface and the GP models the residuals. Default `auto`: `linear`
  when there are ≥ 2 × (number of parameters) runs, otherwise `offset`
  (constant). With too few points a linear surface in 7 dimensions
  extrapolates wildly: on the Zdep test (5 runs) the LOO rms was 35 dex with
  `linear` and 0.32 dex with `offset`.
- **Input scaling (default on, `--input-scaling`):** each parameter is mapped
  to [0, 1] with the prior box before it enters the GP (log M* is not scaled);
  `predict` applies the same map, so callers pass sampling-space values.
  swiftemulator starts every kernel length scale at 1 in input units, so with
  raw values a parameter whose range is much smaller than 1 is invisible to the
  kernel and the hyperparameter fit stalls. On CAMELS IllustrisTNG (28
  parameters, 512 runs) this took the 1P-test rms from 0.25 to 0.10 dex (GSMF)
  and from 0.45 to 0.22 dex (M_BH–M200c); SIMBA (6 parameters, ranges ~1) was
  unchanged. `--no-input-scaling` restores the old behaviour.
  A **leave-one-out cross-check** (each run predicted from an emulator trained
  on the others) is written to `summary.json`; it is the main measure of
  whether the emulator can be trusted.
- **Penalty scan:** `--n-scan` uniform points in the prior box, scored with the
  formula of swiftemulator's `L2PenaltyCalculator`, `min(((obs − model)/offset)², 1)`,
  averaged over the fit range (`--penalty-offset`, default 0.2 dex).
- **MCMC:** emcee with a uniform prior on the parameter box and a Gaussian
  likelihood in log φ, variance = σ_emu² + `--obs-sigma²` (default 0.1 dex);
  the walkers start around the best penalty point. `--emu-error` sets σ_emu:
  `loo` (default) = constant leave-one-out rms; `gp` = GP predictive std;
  `gp-scaled` = GP std × k with k fitted to the LOO residuals (χ²/bin = 1).
  On the 6 Subgrid pilot runs the raw GP variance was too small
  (rms(z) = 1.32, k = 1.63), hence the `loo` default.
  `--normalize-bins` (default on) divides the log-likelihood of each observable
  by its number of bins (`gaussian_loglike`), as FLAMINGO does: the target is a
  smooth fit sampled every `--grid-step`, so without it the posterior width
  depends on the grid; with it the posterior is ~√N_bins wider, and further
  observables can be added as extra `gaussian_loglike` terms with equal weight.
- **Observations:** Driver+2022 GAMA DR4 double Schechter (H0=70), converted
  with `--hubble` (default 0.6933; M ∝ h⁻², φ ∝ h³) to match the physical units
  of Stage 4, plus `--driver-renorm` (default 0.0807 dex): Driver+22 Tables 6
  and 7 exclude the renormalisation of GAMA to the SDSS volume (×1.159) and
  the evolution to z=0 (×1.039), which their Section 6 says to add (COLIBRE
  does). No Eddington-bias scatter is added to the simulated M*: the Table 7
  fit was made with dffit/MML from per-galaxy mass errors and is already
  corrected for it (and in 8.5–11.0 the effect is < 0.005 dex). Revisit this
  if the target is switched to the Table 6 binned values or the fit range is
  extended above 10^11.1.
- **Calibrating at z > 0 (`--gsmf-obs leja2020 --gsmf-redshift Z`):** for
  design runs measured at a z > 0 snapshot (Stage 4 `--snapshot` = that
  snapshot), the GSMF target is the Leja+2020 (ApJ 893, 111) continuity model
  at redshift Z (0.2–3): two Schechter functions with a common M*, whose
  log φ1, log φ2 and log M* are quadratic in z through their values at
  z = 0.2, 1.6, 3.0 (Appendix B code, median parameters); α1 = −0.28,
  α2 = −1.48. Chabrier IMF, published for H0 = 69.7 and converted with
  `--hubble` as above; `--driver-renorm` is not used. At z ≈ 2 the data are
  mass-complete above log M* ≈ 9.7 (their Table 1); the model describes the
  counts ~0.2–0.3 dex below that, so `--fit-range` 8.5–… extrapolates it at
  the low-mass end. `--obs-sigma` is still the flat target error.
- **Optional targets (`--observables`):** any subset of `gsmf`, `bh_mhalo`,
  `fgas` (default `gsmf`; the halo targets need Stage 4b and
  `--measured-dir-bh-mhalo` / `--measured-dir-fgas`). Each observable gets its
  own emulator, LOO check and `--emu-error` treatment; only runs that have
  every selected observable are used. The penalty is the mean over the
  observables, the log-likelihood the sum of one `gaussian_loglike` term per
  observable (bin-normalised, so each observable weighs the same). With only
  `gsmf` the results are identical to the GSMF-only version (checked).
  The targets live in `observations.py`, the tables in `obs_data/`:
  - `bh_mhalo`: Marasco+2021 (arXiv:2105.10508) Table 1, 55 galaxies with
    dynamical BH masses and M200c (Planck 2013; converted M200c ∝ h⁻¹). Median
    log M_BH in each simulation M200c bin with ≥ `--min-count-bh-mhalo` (3)
    galaxies; σ_obs = bootstrap error ⊕ `--obs-syst-bh-mhalo` (0.3 dex;
    dynamical samples favour massive BHs, Shankar+2016). Fit range
    `--fit-range-bh-mhalo` 11.5–13.5.
  - `fgas`: Lovisari+2015 Table 2 (20 X-ray groups, M500 = 2–14×10^13 h70⁻¹)
    and Giodini+2009 Table 2 (binned, M500 < 2×10^14), the data of
    IllustrisTNG's gas-fraction panel. Hydrostatic masses; `--fgas-hse-bias`
    b (default 1 = none, as TNG; FLAMINGO used 0.74) shifts M500 → M500/b.
    M ∝ h⁻¹, f_gas ∝ h⁻³ᐟ² (X-ray). A line log f = a + b (log M500 − 13.5)
    with intrinsic scatter is fitted and evaluated at the simulation M500c
    bins; σ_obs = fit error ⊕ `--obs-syst-fgas` (0.15 dex). Fit range
    `--fit-range-fgas` 12.0–13.5. The data start at ~2×10^13, so this is an
    extrapolation for most of our haloes; IllustrisTNG used these data only as
    a "rough guideline".
  - `sfrd` (Stage 4c, `measure_sfrd.py`, `--measured-dir-sfrd`): Madau &
    Dickinson (2014) eq. 15, Salpeter → Chabrier (×0.63, the factor MD14
    use for SFRs, their p. 14; the swift-pipeline plots use /1.7),
    × h/0.7 (a luminosity density ∝ h), evaluated at the simulation's
    log10(1+z) bins; σ_obs = `--obs-sigma-sfrd` (0.2 dex). Fit range
    `--fit-range-sfrd` in **redshift**, default 0–4: the data are UV + IR to
    z ≈ 3, UV only with uncertain dust corrections at z ≈ 3–6 and depend on
    the faint-end integration limit at z ≳ 6; small low-resolution boxes miss
    the star formation of unresolved haloes at high z.
  - Caveat: of the AGN parameters only the BH seed mass is varied in the
    current design. BH masses and group gas fractions depend mainly on the AGN
    coupling efficiency and heating temperature, so these targets constrain
    the present 6 parameters weakly.
- **Outputs:** `summary.json` (runs used, LOO rms, best penalty point, MCMC
  16/50/84%, both in sampling space and as SWIFT values), `penalty_scan_top.csv`,
  `loo_crosscheck.csv`, `mcmc_chain.npz`, `bestfit_penalty.yml` /
  `bestfit_mcmc_median.yml` / `bestfit_mcmc_map.yml` (`--base-yml` with the
  calibrated parameters set, ready to run with SWIFT), and the figures
  `gsmf_training.png`, `loo_crosscheck.png`, `calibration.png` (emulator at
  the best penalty point, MCMC median and MCMC MAP), `mcmc_corner.png`.
- **Best fit = MAP, not the MCMC median.** The median combines the six 1-D
  marginal medians; with unconstrained parameters it sits mid-box and need not
  be a good model (6 Subgrid runs, three observables: rms from the targets
  0.18 / 0.37 / 0.19 dex at the median, 0.16 / 0.21 / 0.07 dex at the MAP).
  `summary.json` gives both per observable (`rms_vs_obs_dex_at_median`,
  `rms_vs_obs_dex_at_map`); `mcmc.map` / `mcmc.map_swift` hold the MAP
  parameters and `bestfit_mcmc_map.yml` the SWIFT file to verify it.
- With fewer than 2 × (number of parameters) runs the script prints a warning:
  the result then only tests the pipeline and is not a calibration.
- On the login node limit the threads (`OMP_NUM_THREADS=4`); with 48 runs the
  MCMC is slower and is better run in Slurm.

> ⚠ **swiftemulator pitfall:** if `load_pipeline_outputs` is given both
> `histogram_for_error` and `log_dependent`, the values are not logged
> (`swift.py:155` is skipped), giving linear values with log errors.
> `calibrate_gsmf.py` uses the `scatter` field of the files with
> `sanitize_output=True` and does not use `histogram_for_error`.

---

## Key files

| File | Purpose |
|------|---------|
| `design_gsmf.py`             | Stage 1: Latin hypercube → 48 SWIFT parameter files |
| `gsmf_parameters.py`         | named parameter sets (`pilot`, `bprime`): names, ranges, log sampling (shared by Stages 1 and 5) |
| `run_pgalf_gsmf.sbatch`      | Stage 3: PGalF on each run's z=0 snapshot (job array) |
| `measure_gsmf.py`            | Stage 4: pgalf catalogue → emulator GSMF YAML |
| `measure_halos.py`           | Stage 4b (optional): M200c, M500c, f_gas,500, central M_BH per halo → emulator YAMLs for `bh_mhalo`, `fgas` |
| `run_measure_halos.sbatch`   | Stage 4b batch job |
| `subvolume.py`               | `--subvolume` selection of Stages 4 and 4b (box-size test) |
| `calibrate_gsmf.py`          | Stage 5: one GP emulator per observable + penalty scan + MCMC, writes best-fit SWIFT parameter files |
| `observations.py`, `obs_data/` | observational targets: Driver+2022, Marasco+2021, Lovisari+2015, Giodini+2009 |
| `design_gsmf/`               | Stage 1 outputs (run_*.yml, design_parameters.json, corner plot) |
| `gsmf_measured/`             | Stage 4 outputs (one GSMF YAML per run) |
| `calibration/`               | Stage 5 outputs (one subdirectory per aperture) |
| `templet.yml`                | SWIFT base template (ColibrePressure) |
