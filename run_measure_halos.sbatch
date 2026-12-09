#!/bin/bash
# Stage 4b of the calibration: halo observables (M200c, M500c, f_gas,500,
# central BH mass) from the PGalF output of every design run, for the
# optional calibration targets bh_mhalo and fgas (calibrate_gsmf.py
# --observables). Reads ~2 GB of FoF member particles per run (~1 min each).
#
#   sbatch run_measure_halos.sbatch                                   # Subgrid design, all runs
#   sbatch --export=ALL,DESIGN=design_gsmf/design_parameters.json,OUT=halos_measured run_measure_halos.sbatch
#   sbatch --export=ALL,DESIGN=<design>/design_parameters.json,OUT=halos_measured_<tag>/sub8_0,ROOT_TEMPLATE="<pgalf_out>/run_{id}",EXTRA_ARGS="--subvolume 0" run_measure_halos.sbatch   # octant 0 only
#
# Output: $OUT/{halos,bh_mhalo,fgas}/run_<id>.{csv,yml}
#SBATCH --job-name=measure_halos
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=measure_halos_%j.log
#SBATCH --error=measure_halos_%j.log
set -euo pipefail

PY=${PY:-/home/dbi224/miniconda3/bin/python}
DESIGN=${DESIGN:-design_gsmf_subgrid/design_parameters.json}
OUT=${OUT:-halos_measured_subgrid}
ROOT_TEMPLATE=${ROOT_TEMPLATE:-/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}}
SNAPSHOT=${SNAPSHOT:-274}
PGALF=${PGALF:-/home/dbi224/opt/pgalf_swift}

cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=2
"$PY" measure_halos.py --pgalf-repo "$PGALF" --root-template "$ROOT_TEMPLATE" \
    --snapshot "$SNAPSHOT" --design "$DESIGN" --out-dir "$OUT" ${EXTRA_ARGS:-}
