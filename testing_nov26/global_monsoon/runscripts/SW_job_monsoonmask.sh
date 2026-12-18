#!/bin/bash
#SBATCH --job-name=monsoon_mask
#SBATCH --output=monsoon_mask_%j.out
#SBATCH --error=monsoon_mask_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --partition=gpu

set -euo pipefail

PYTHON=/home/w/woodh/nobackups/miniforge/bin/python

# Usage: sbatch SW_job_monsoonmask.sh --levels <N> [--variant BettsMiller|DryBettsMiller|NoConv]
#   e.g. sbatch SW_job_monsoonmask.sh --levels 16
echo "Started: $(date)  args: $*"
$PYTHON SW_global_monsoon_mask.py "$@"
echo "Finished: $(date)"
