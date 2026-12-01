#!/bin/bash -l
#SBATCH -J vdr_zoom_grid
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%A_%a.out
# RQ3 week 2 (Member E): encode crops once per (crop strategy, fraction) at k=10 on ALL dev queries.
# Weight and k are swept offline afterwards (vdrloc zoom-grid), so 6 GPU runs cover the 36-cell grid.
# Retriever: R=configs/retrievers/colqwen2_5.yaml sbatch --export=ALL,R=... (default ColSmol).
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
R=${R:-configs/retrievers/colsmol.yaml}
STRATS=(peak_window top_cells)
FRACS=(0.05 0.1 0.2)
S=${STRATS[$((SLURM_ARRAY_TASK_ID / 3))]}
F=${FRACS[$((SLURM_ARRAY_TASK_ID % 3))]}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "retriever=$R strategy=$S fraction=$F"
vdrloc zoom --corpora dev --retriever "$R" --set encode_batch=2 --encode-batch 2 \
  --k 10 --weight 0.5 --fraction "$F" --crop-strategy "$S" --mode attribution
