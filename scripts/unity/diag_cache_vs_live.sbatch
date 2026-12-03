#!/bin/bash -l
#SBATCH -J vdr_diag_cache
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%j.out
# Runs diag_cache_vs_live.py; submit once per GPU type with --constraint=... to compare.
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/unity/diag_cache_vs_live.py ${R:-configs/retrievers/colqwen2_5.yaml}
