#!/usr/bin/env bash
# SimMIA and SaMIA baselines with the same toolkit (Pythia-6.9B by default).
# PETAL is run with its authors' code (see README); baselines/petal_match.py aligns its output.
# usage: bash scripts/run_baselines.sh [model] [gpu ids...]
set -euo pipefail
MODEL=${1:-EleutherAI/pythia-6.9b}; shift || true; GPUS=${*:-0}
run() {  # $1=data $2=sub_dataset [extra flags]
  local data=$1 sub=$2; shift 2
  pamia --model_name_or_path "$MODEL" --data "$data" --sub_dataset "$sub" --split ngram_7_0.2 --gpu_ids $GPUS \
        --output_dir results/simmia --sampling relative_word_by_word --postprocess process_relative_word_data \
        --inference relative_semantic_ratio --num_shots 7 --num_samples 10 --top_k 20 --prefix_ratio 0.0 "$@"
  pamia --model_name_or_path "$MODEL" --data "$data" --sub_dataset "$sub" --split ngram_7_0.2 --gpu_ids $GPUS \
        --output_dir results/samia --sampling generate_all_remaining --inference rouge_n \
        --num_shots 7 --num_samples 10 --top_k 50 --prefix_ratio 0.5
}
run swj0419/WikiMIA WikiMIA_length32
for d in arxiv github hackernews pile_cc pubmed_central "wikipedia_(en)"; do run iamgroot42/mimir "$d"; done
run iamgroot42/mimir dm_mathematics --exact_match_number
