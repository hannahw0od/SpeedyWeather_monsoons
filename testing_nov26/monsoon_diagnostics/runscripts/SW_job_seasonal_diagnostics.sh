#!/bin/bash
#SBATCH --job-name=seasonal_diag
#SBATCH --output=seasonal_diag_%j.out
#SBATCH --error=seasonal_diag_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=gpu

set -euo pipefail

PYTHON=/home/w/woodh/nobackups/miniforge/bin/python

# Usage: sbatch SW_job_seasonal_diagnostics.sh --levels <N> [--variant BettsMiller|DryBettsMiller|NoConv]
cd /home/w/woodh/phd/testing_nov26/monsoon_diagnostics/runscripts

echo "Started: $(date)  args: $*"
$PYTHON SW_seasonal_diagnostics.py "$@"
echo "Finished: $(date)"
