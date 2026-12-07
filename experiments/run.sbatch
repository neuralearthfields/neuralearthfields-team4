#!/usr/bin/env bash
#SBATCH --job-name=nef-trial
#SBATCH --partition=mlgpu_devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Run uv sync in the repository before submitting this job.' >&2
    exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$SLURM_CPUS_PER_TASK}"
exec .venv/bin/python -u -m experiments "$@"
