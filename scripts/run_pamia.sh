#!/usr/bin/env bash
# PA-MIA on the eight datasets (Pythia-6.9B by default): generation, features, cross-fitted training.
# usage: bash scripts/run_pamia.sh [model] [gpu ids...]
set -euo pipefail
MODEL=${1:-EleutherAI/pythia-6.9b}; shift || true; GPUS=${*:-0}
OUT=results/pamia; mkdir -p "$OUT"
COMMON="--sampling agentic_probe --postprocess process_relative_word_data --inference agentic_score \
  --probe rl_live --rl_probe_variant reliability --num_shots 7 --num_samples 10 --top_k 20 --prefix_ratio 0.0"
run() {  # $1=data $2=sub_dataset [extra flags]
  local data=$1 sub=$2; shift 2
  pamia --model_name_or_path "$MODEL" --data "$data" --sub_dataset "$sub" --split ngram_7_0.2 \
        --gpu_ids $GPUS --output_dir "$OUT/generations" $COMMON "$@"
  local rec; rec=$(find "$OUT/generations" -path "*/$sub/*" -name records.jsonl | head -1)
  local flags=(); [[ "$*" == *exact_match_number* ]] && flags+=(--exact_match_number)
  pamia-train features --run "$sub=$rec" "${flags[@]}" --out "$OUT/$sub/features.pkl"
  pamia-train train --features "$OUT/$sub/features.pkl" --protocol crossfit --folds 5 --seed 13 \
        --epochs 44 --outdir "$OUT/$sub"
}
run swj0419/WikiMIA WikiMIA_length32
for d in arxiv github hackernews pile_cc pubmed_central "wikipedia_(en)"; do run iamgroot42/mimir "$d"; done
run iamgroot42/mimir dm_mathematics --exact_match_number
python experiments/export_features.py "$OUT"/*/features.pkl --out results/features.csv
python - <<'PY'
import glob, pandas as pd
P = pd.concat(pd.read_csv(f) for f in glob.glob("results/pamia/*/predictions.csv"))
P[["dataset", "passage_id", "label", "score"]].to_csv("results/pamia_predictions.csv", index=False)
print(P.groupby("dataset").size().to_string())
PY
