#!/bin/bash
# The P1 semi-synthetic grid (`python -m qdann.semisynth --task i`), one array task per
# (cell, fold) of `semisynth.cells()`, 310 in all, ~20-40 min each (pre-registration
# .claude/notes/aggregation_da_prereg.md §8). It runs from its own copy of the repo,
# $HOME/qdann_semisynth, rsynced from the laptop with .git (for provenance), src/ and the
# inputs data/bags/{bags,pixels}_maize.parquet, data/source_mpc_maize_2008_2023_l7_2021.parquet
# and data/models/qdann_maize.pt (T6). It borrows the main checkout's py.sif and .venv.
#
#   cd $HOME/qdann_semisynth && mkdir -p logs && sbatch --array=0-309%60 sherlock/semisynth.sbatch
# A rerun skips tasks whose task_NNNN.json exists. Then, on the laptop:
#   rsync sherlock:'$SCRATCH/qdann/semisynth_v1/' data/semisynth/grid_v1/
#
# The B confirmation (research/b_confirmation_prereg.md): 70 tasks of ~50 min (75 worst),
# pinned to one CPU type so a laptop (Intel Haswell/Broadwell) refit reproduces them bit for bit:
#   sbatch --export=ALL,GRID=b -C CPU_SKU:E5-2640v4 --array=0-69%30 sherlock/semisynth.sbatch
#   rsync sherlock:'$SCRATCH/qdann/semisynth_b/' data/semisynth/grid_b/
# Its real-label part (§R, `qdann.realdistrict`; needs the US source table, NASS area and totals):
#   sbatch --export=ALL,GRID=real -C CPU_SKU:E5-2640v4 --time=4:00:00 --array=0-19 sherlock/semisynth.sbatch
#   rsync sherlock:'$SCRATCH/qdann/semisynth_real/' data/semisynth/grid_real/
#
#SBATCH --job-name=qdann-semisynth
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/semisynth_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
OUT_DIR="$SCRATCH/qdann/${OUT:-semisynth_${GRID:-v1}}"
if [ "${GRID:-v1}" = real ]; then
    ARGS=(-m qdann.realdistrict --task "$SLURM_ARRAY_TASK_ID" --out "$OUT_DIR")
else
    ARGS=(-m qdann.semisynth --grid "${GRID:-v1}" --task "$SLURM_ARRAY_TASK_ID" --out "$OUT_DIR")
fi
apptainer exec --env PYTHONPATH="$PWD/src" "$HOME/qdann/py.sif" "$HOME/qdann/.venv/bin/python" "${ARGS[@]}"
