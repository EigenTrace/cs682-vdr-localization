#!/bin/bash -l
#SBATCH -J vdr_sanity_zoom_full
#SBATCH -A pi_juanzhai_umass_edu
#SBATCH -p gpu,gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="l4|v100|a4000|a16|2080ti"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o /work/pi_juanzhai_umass_edu/yisu_umass_edu/logs/%x-%j.out
# RQ3 (Member E) correctness check on the real model: zoom in "full" mode with the crop encoder set
# to the retriever itself (same resolution). The "crop" is then the whole page, re-encoded live, so
# its MaxSim must equal the base score that came from the cached page embeddings, and reranking must
# not change the order. Any mismatch points at the crop / encode / score path.
#   sbatch --export=ALL,R=configs/retrievers/colqwen2_5.yaml scripts/unity/sanity_zoom_full_same_res.sbatch
set -euo pipefail
cd /work/pi_juanzhai_umass_edu/yisu_umass_edu/cs682-vdr-localization
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
R=${R:-configs/retrievers/colqwen2_5.yaml}
N=${N:-20}
BASE=$(python -c "import yaml; print(yaml.safe_load(open('$R'))['name'])")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

vdrloc zoom --corpora dev --retriever "$R" --crop-retriever "$R" --set encode_batch=2 \
  --encode-batch 2 --mode full --k 10 --weight 1.0 --max-queries "$N"

python - "$VDRLOC_HOME/results/computer_science/${BASE}__zoom_full_k10_f0.1_w1_crop-${BASE}" <<'EOF'
import json, sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(f"{sys.argv[1]}/zoom_details.jsonl") if l.strip()]
base = np.array([r["base"] for r in rows])
crop = np.array([r["crop"] for r in rows])
rel = np.abs(crop - base) / np.abs(base)
by_q = defaultdict(list)
for r in rows:
    by_q[r["query_id"]].append(r)
same_order = sum(
    [r["corpus_id"] for r in sorted(rs, key=lambda r: -r["base"])]
    == [r["corpus_id"] for r in sorted(rs, key=lambda r: -r["crop"])]
    for rs in by_q.values()
)
corr = float(np.corrcoef(base, crop)[0, 1])
print(f"SANITY pages={len(rows)} queries={len(by_q)}")
print(f"SANITY base mean={base.mean():.3f}  crop mean={crop.mean():.3f}")
print(f"SANITY relative |crop-base|/base: median={np.median(rel):.2e}  max={rel.max():.2e}")
print(f"SANITY pearson(base, crop)={corr:.6f}")
print(f"SANITY queries whose top-10 order is unchanged: {same_order}/{len(by_q)}")
ok = rel.max() < 1e-2 and same_order >= len(by_q) - 1
print("SANITY RESULT:", "PASS" if ok else "FAIL")
EOF
