#!/bin/bash -l
#SBATCH -J vdr_zoom_core_test
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%A_%a.out
# RQ3 (Member E): the setting frozen on dev, run once on each core_test corpus (one per array task),
# with the random-crop control, then the paired tests overall and on Table / Chart queries.
#   sbatch --export=ALL,R=configs/retrievers/colqwen2_5.yaml scripts/unity/zoom_core_test.sbatch
# The setting is picked exactly as zoom_select_dev does (best attribution nDCG@10 of the offline
# k x weight sweep over this retriever's encoded dev runs). Only dev results are read for that, so
# this does not need to wait for the dev controls to finish.
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
R=${R:-configs/retrievers/colsmol.yaml}
BASE=$(python -c "import yaml; print(yaml.safe_load(open('$R'))['name'])")
CORPORA=(hr pharmaceuticals finance_en)
C=${CORPORA[$SLURM_ARRAY_TASK_ID]}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. the dev-chosen setting (written to a per-task temp file: no shared outputs are touched)
GRID=$(mktemp --suffix=.csv)
RUNS=$(cd "$VDRLOC_HOME/results/computer_science" && for d in ${BASE}__zoom_attribution_k10_*; do
  if [ -f "$d/zoom_details.jsonl" ] && ! grep -q derived_from "$d/metrics.json"; then echo "$d"; fi
done)
vdrloc zoom-grid --corpora dev --systems $RUNS --out "$GRID" > /dev/null
read -r S F K W < <(python - "$GRID" <<'EOF'
import csv, sys
from vdrloc.rerank.analysis import best_cell
# best attribution setting whose median crop covers <= 50% of the page (a real zoom)
b = best_cell(list(csv.DictReader(open(sys.argv[1]))))
g = lambda x: f"{float(x):g}"  # folder names format numbers with :g (1.0 -> 1)
print(b["crop_strategy"], g(b["fraction"]), b["k"], g(b["weight"]))
EOF
)
rm -f "$GRID"
echo "corpus=$C retriever=$BASE dev-chosen: strategy=$S fraction=$F k=$K weight=$W"
SUFFIX=""; [ "$S" != "peak_window" ] && SUFFIX="_$S"

# 2. zoom-in and the random-crop control at that setting, on all queries of this corpus
for MODE in attribution random; do
  vdrloc zoom --corpora "$C" --retriever "$R" --set encode_batch=2 --encode-batch 2 \
    --k "$K" --weight "$W" --fraction "$F" --crop-strategy "$S" --mode "$MODE"
done

# 3. paired tests against the base run, overall and on Table / Chart queries
vdrloc zoom-report --corpora "$C" --baseline "$BASE" \
  --systems "${BASE}__zoom_attribution_k${K}_f${F}_w${W}${SUFFIX}" \
            "${BASE}__zoom_random_k${K}_f${F}_w${W}${SUFFIX}" \
  --out "results/summary/zoom_core_test_report_${BASE}_${C}.csv"
