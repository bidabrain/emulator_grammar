#!/bin/bash
# Stage 3 of the GSMF calibration: run PGalF (all 4 stages) on the last
# snapshot of each calibration run. One run per array task.
#
#   sbatch --array=0-5 run_pgalf_gsmf.sbatch                       # Subgrid runs  gsmf_runs/run_X
#   sbatch --array=0-5 --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch   # Zdep pilot gsmf_runs/run_X_Zdep
#
# Output: $PGALF_OUT/run_<id><SUFFIX>/ (FoF_Data/FoF.NNNNN/...), which is what
# measure_gsmf.py --root-template "$PGALF_OUT/run_{id}<SUFFIX>" expects.
# Needs pgalf_swift >= 6921243 (Find_Near fix). The snapshot used is the last
# flamingo_XXXX.hdf5 in the run directory (SNAP=<n> to choose another, e.g. a z>0
# snapshot); check its redshift before Stage 4.
# STAGES (default all) is passed to run_pgalf.sh -S, e.g. STAGES=gfind,galcenter
# to redo the subhalo finding on existing NewDD/FoF output. Inside
# sbatch --export=... sbatch splits at commas, so write STAGES=gfind:galcenter
# there (':' is turned into ',') or set it in the environment instead. gfind time is set by
# the most complex halo: 50 cMpc runs need far more than 2 h (use --time=24:00:00).
#SBATCH --job-name=pgalf_gsmf
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --output=pgalf_gsmf_%A_%a.log
#SBATCH --error=pgalf_gsmf_%A_%a.log
set -euo pipefail

SUFFIX=${SUFFIX:-}
RUNS_DIR=${RUNS_DIR:-/gpfs/dbi224/swift_eagle_flamingo/calibration/gsmf_runs}
PGALF_OUT=${PGALF_OUT:-/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs}
PGALF=${PGALF:-/home/dbi224/opt/pgalf_swift}
PREFIX=${PREFIX:-flamingo}
STAGES=${STAGES:-all}
STAGES=${STAGES//:/,}

module purge
module load gnu14/14.2.0 openmpi5/5.0.7 hwloc/2.12.0 libfabric/1.18.0 gsl/2.8 hdf5/1.14.6
module unload ucx; module load ucx/1.18.0-mt
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:/home/dbi224/local/omp5/fftw3/lib:/home/dbi224/local/omp5/GKlib/lib:/home/dbi224/local/omp5/METIS/lib:/home/dbi224/local/omp5/ParMETIS/lib

RUN=run_${SLURM_ARRAY_TASK_ID}${SUFFIX}
SIM=$RUNS_DIR/$RUN
OUT=$PGALF_OUT/$RUN
SNAP=${SNAP:-$(ls -f "$SIM" | grep -E "^${PREFIX}_[0-9]{4}\.hdf5$" | sort | tail -1 | sed -E "s/^${PREFIX}_0*([0-9]+)\.hdf5$/\1/")}
[ -n "$SNAP" ] || { echo "no ${PREFIX}_XXXX.hdf5 in $SIM"; exit 1; }

echo "run=$RUN  sim=$SIM  out=$OUT  snapshot=$SNAP"
git -C "$PGALF" log --oneline -1
git -C "$PGALF" status --short NewGalFinder || true   # uncommitted gfind changes, if any
mkdir -p "$OUT"
cd "$PGALF"
./run_pgalf.sh -i "$SIM" -o "$OUT" -x "$PREFIX" -s "$SNAP" -n 4 -N 4 -m "mpirun -np" -S "$STAGES"
