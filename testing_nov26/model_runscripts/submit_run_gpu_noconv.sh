#!/bin/bash
#SBATCH --job-name=speedyweather_sim
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --time=6:00:00
#SBATCH --output=sw_CAPE_%j.log
#SBATCH --error=sw_CAPE_%j.err
#SBATCH --partition=gpu
#SBATCH --mem-per-cpu=5G

set -euo pipefail

export JULIA_NUM_THREADS=4

julia --project=/home/w/woodh/.julia/environments/speedy-dev run_gpu_noconv.jl

echo "Finished $(date)"