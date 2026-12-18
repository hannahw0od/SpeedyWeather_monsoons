#!/bin/bash
#SBATCH --job-name=era_precip_clim
#SBATCH --output=era_precip_clim_%j.out
#SBATCH --error=era_precip_clim_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu

set -euo pipefail

PYTHON=/home/w/woodh/nobackups/miniforge/bin/python

cd /home/w/woodh/phd/testing_nov26/monsoon_diagnostics/runscripts

echo "Started: $(date)"
$PYTHON ERA_precip_climatology.py
echo "Finished: $(date)"
