#!/bin/bash -l
#SBATCH -J vdr_retrieve_colqwen
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%j.out
# RQ3 (Member E): ColQwen2.5 base runs on core from Member C's page embeddings (copied from the
# team Drive into $VDRLOC_HOME/embeddings/colqwen2_5). A complete cache is only read, so this only
# encodes queries and scores. Compare nDCG@10 with results/summary/retrieval.csv (Member C).
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
R=configs/retrievers/colqwen2_5.yaml
for c in computer_science hr pharmaceuticals finance_en; do
  vdrloc check-cache --corpora "$c" --systems colqwen2_5
  vdrloc retrieve --corpora "$c" --retriever "$R"
done
