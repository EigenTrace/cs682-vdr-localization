#!/bin/bash -l
#SBATCH -J vdr_retrieve_core_test
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%A_%a.out
# RQ3 (Member E): base retrieval on core_test, one corpus per array task. Page embeddings are cached,
# so a preempted task resumes where it stopped when resubmitted. Zoom on core_test reranks these runs.
# Retriever: sbatch --export=ALL,R=configs/retrievers/colqwen2_5.yaml ... (default ColSmol).
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
R=${R:-configs/retrievers/colsmol.yaml}
CORPORA=(hr pharmaceuticals finance_en)
C=${CORPORA[$SLURM_ARRAY_TASK_ID]}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "retriever=$R corpus=$C"
vdrloc retrieve --corpora "$C" --retriever "$R" --set encode_batch=2
