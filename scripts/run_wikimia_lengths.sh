#!/usr/bin/env bash
# SimMIA and PA-MIA on WikiMIA with passages of 32, 64 and 128 words for one target model
# (WikiMIA columns of Table 10). Same settings as scripts/run_pamia.sh; runs whose summary.csv
# already exists are skipped. Prints the mean AUC over the five held-out folds.
# usage: bash scripts/run_wikimia_lengths.sh [model] [gpu ids...]
#   e.g. for m in pythia-160m pythia-1.4b pythia-2.8b pythia-6.9b; do
#          bash scripts/run_wikimia_lengths.sh EleutherAI/$m 0; done
set -euo pipefail
MODEL=${1:-EleutherAI/pythia-6.9b}; shift || true; GPUS=${*:-0}
OUT=results/lengths/$(basename "$MODEL"); mkdir -p "$OUT"
COMMON="--sampling agentic_probe --postprocess process_relative_word_data --inference agentic_score \
  --probe rl_live --rl_probe_variant reliability --num_shots 7 --num_samples 10 --top_k 20 --prefix_ratio 0.0"
for L in 32 64 128; do
  sub=WikiMIA_length$L; res=$OUT/$sub
  if [[ -f "$res/summary.csv" ]]; then echo "skip $(basename "$MODEL") $sub (done)"; continue; fi
  pamia --model_name_or_path "$MODEL" --data swj0419/WikiMIA --sub_dataset "$sub" --split ngram_7_0.2 \
        --gpu_ids $GPUS --output_dir "$OUT/generations" $COMMON
  rec=$(find "$OUT/generations" -path "*/$sub/*" -name records.jsonl | head -1)
  # every length uses the WikiMIA feature configuration (domain key WikiMIA_length32)
  pamia-train features --run "WikiMIA_length32=$rec" --out "$res/features.pkl"
  pamia-train train --features "$res/features.pkl" --protocol crossfit --folds 5 --seed 13 \
        --epochs 44 --outdir "$res"
done
OUT="$OUT" python - <<'PY'
import os, pickle, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
out, cells = os.environ["OUT"], []
for L in (32, 64, 128):
    d = f"{out}/WikiMIA_length{L}"
    t = next(iter(pickle.load(open(f"{d}/features.pkl", "rb"))["domains"].values()))["table"].sort_values("passage_id")
    y, s = t.label.to_numpy(int), t.uniform_raw.to_numpy(float)
    folds = StratifiedKFold(5, shuffle=True, random_state=13).split(s, y)
    sim = np.mean([roc_auc_score(y[te], s[te]) for _, te in folds])
    pa = pd.read_csv(f"{d}/summary.csv").iloc[0].mean_unit_auc
    cells.append(f"{L}: SimMIA {100*sim:.1f}  PA-MIA {100*pa:.1f}")
print(os.path.basename(out) + "  |  " + "  |  ".join(cells))
PY
