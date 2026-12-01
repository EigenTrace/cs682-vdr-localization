#!/bin/bash -l
#SBATCH -J vdr_zoom_select
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%j.out
# RQ3 week 2 (Member E), after zoom_grid_dev: pick the best (strategy, fraction, k, weight) on dev,
# run the controls at that setting, test them against the base run, draw the figure.
#   sbatch --dependency=afterok:<grid job id> --export=ALL,R=<retriever yaml> scripts/unity/zoom_select_dev.sbatch
# Controls: random crop of the same size (always) and, when configs/retrievers/<base>_hires.yaml
# exists, the whole page re-encoded at higher resolution (--mode full). The full control loads a
# second model, so submit ColQwen2.5 with --constraint="l4|v100-32g".
# ColSmol keeps the original file names; other retrievers get a _<base> suffix.
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
R=${R:-configs/retrievers/colsmol.yaml}
BASE=$(python -c "import yaml,sys; print(yaml.safe_load(open('$R'))['name'])")
TAG=""; [ "$BASE" != "colsmol" ] && TAG="_$BASE"
GRID=results/summary/zoom_dev_grid${TAG}.csv
REPORT=results/summary/zoom_dev_report${TAG}.csv
HIRES=configs/retrievers/${BASE}_hires.yaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. offline k x weight sweep of this retriever's encoded attribution runs; save the best cell
RUNS=$(cd "$VDRLOC_HOME/results/computer_science" && for d in ${BASE}__zoom_attribution_k10_*; do
  if [ -f "$d/zoom_details.jsonl" ] && ! grep -q derived_from "$d/metrics.json"; then echo "$d"; fi
done)
echo "grid runs:" $RUNS
vdrloc zoom-grid --corpora dev --systems $RUNS --save-best --out "$GRID"
read -r SRC S F K W < <(python - "$GRID" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["mode"] == "attribution"]
b = max(rows, key=lambda r: (float(r["ndcg@10"]), -int(r["k"]), -float(r["weight"])))
g = lambda x: f"{float(x):g}"  # folder names format numbers with :g (1.0 -> 1)
print(b["source_run"], b["crop_strategy"], g(b["fraction"]), b["k"], g(b["weight"]))
EOF
)
echo "BEST source=$SRC strategy=$S fraction=$F k=$K weight=$W"
SUFFIX=""; [ "$S" != "peak_window" ] && SUFFIX="_$S"
BEST="${BASE}__zoom_attribution_k${K}_f${F}_w${W}${SUFFIX}"
SYSTEMS=("$BEST")

# 2a. random-crop control at the chosen strategy / fraction (k=10 encode, then the chosen k, weight)
vdrloc zoom --corpora dev --retriever "$R" --set encode_batch=2 --encode-batch 2 \
  --k 10 --weight 0.5 --fraction "$F" --crop-strategy "$S" --mode random
vdrloc zoom-materialize --corpora dev --system "${BASE}__zoom_random_k10_f${F}_w0.5${SUFFIX}" \
  --k "$K" --weight "$W"
SYSTEMS+=("${BASE}__zoom_random_k${K}_f${F}_w${W}${SUFFIX}")

# 2b. full-page control: same k and weight, whole page re-encoded at higher resolution
if [ -f "$HIRES" ]; then
  vdrloc zoom --corpora dev --retriever "$R" --set encode_batch=2 --encode-batch 2 \
    --k "$K" --weight "$W" --mode full --crop-retriever "$HIRES"
  HNAME=$(python -c "import yaml; print(yaml.safe_load(open('$HIRES'))['name'])")
  SYSTEMS+=("${BASE}__zoom_full_k${K}_f0.1_w${W}_crop-${HNAME}")
fi

# 3. significance overall and on Table / Chart queries, then the summary CSVs and the figure
vdrloc zoom-report --corpora dev --baseline "$BASE" --systems "${SYSTEMS[@]}" --out "$REPORT"
vdrloc summarize --corpora dev
vdrloc zoom-figure --retriever "$R" --corpus computer_science --system "$BEST" --n 3
echo "CHOSEN $BEST  (controls: ${SYSTEMS[*]:1})"
