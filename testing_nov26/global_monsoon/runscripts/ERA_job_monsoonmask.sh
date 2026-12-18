#!/bin/bash
#SBATCH --job-name=monsoon_mask
#SBATCH --output=monsoon_mask_%j.out
#SBATCH --error=monsoon_mask_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --partition=gpu

set -euo pipefail

PYTHON=/home/w/woodh/nobackups/miniforge/bin/python

echo "Started: $(date)"
$PYTHON ERA_global_monsoon_mask.py
echo "Finished: $(date)"