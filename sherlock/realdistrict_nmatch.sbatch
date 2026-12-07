#!/bin/bash
# Amendment 1 of research/b_confirmation_prereg.md: the row-matched district rung for R-mech,
# 10 tasks (5 folds x 2 seed blocks) of ~30 min. From $HOME/qdann_semisynth, as semisynth.sbatch:
#   sbatch -C CPU_SKU:E5-2640v4 --array=0-9 sherlock/realdistrict_nmatch.sbatch
#   rsync sherlock:'$SCRATCH/qdann/semisynth_nmatch/' data/semisynth/grid_nmatch/
#SBATCH --job-name=qdann-nmatch
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/nmatch_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
apptainer exec --env PYTHONPATH="$PWD/src" "$HOME/qdann/py.sif" "$HOME/qdann/.venv/bin/python" \
    -m qdann.realdistrict_nmatch --task "$SLURM_ARRAY_TASK_ID" --out "$SCRATCH/qdann/semisynth_nmatch"
