#!/bin/bash
# Stage 0 (`qdann.tune`) on a source table: grid, held-out folds, leave-one-year-out,
# baselines, then the 3-seed model on every county, saved as data/models/qdann_<crop>_<NAME>.pt
# with tune_<crop>_<NAME>.json. Never the shipped name; shipping is Ale's call (CLAUDE.md).
# Copy the table to the same data/ path first (data/ is not in git).
#
#   SOURCE=data/source_mpc_maize_us_2008_2023_l7_2021.parquet NAME=us_2008_2023_l7_2021 \
#     sbatch --export=ALL sherlock/tune.sbatch
#   # smoke test first: SCALE=0.01 NAME=smoke_us ... sbatch --export=ALL --cpus-per-task=8 --time=1:00:00
#
# Resubmitting after a timeout resumes from data/tune_<crop>.jsonl (keyed on the table's sha256).
# `normal` only: a preempted owners job requeued after the save would stop on "exists".
#SBATCH --job-name=qdann-tune
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/tune_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python="apptainer exec py.sif .venv/bin/python"
: "${SOURCE:?set SOURCE}" "${NAME:?set NAME}"
# tune records the git commit; fail now, not after hours, if the container can't see it
$python -c "from qdann import tune; print(tune.provenance())"
sha256sum "$SOURCE"
echo "CPUs: $($python -c 'import os; print(os.process_cpu_count())')"
exec $python -m qdann.tune --crop "${CROP:-maize}" --source "$SOURCE" --name "$NAME" --scale "${SCALE:-1}"
