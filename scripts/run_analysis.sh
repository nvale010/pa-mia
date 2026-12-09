#!/usr/bin/env bash
# Section 2 analyses (Tables 6-7, positional AUC, shared errors) from the baseline outputs.
# Requires scripts/run_baselines.sh and PETAL outputs in results/petal/<name>/records_postprocessed.jsonl.
set -euo pipefail
python analysis/property_signals.py --records $(find results/simmia -name records.jsonl) --out results/property_signals
python analysis/true_nll.py --input-root results/samia --output-dir results/true_nll
python baselines/samia_score.py
python baselines/petal_match.py
python baselines/petal_likelihood.py
python analysis/nll_categories.py --nll results/true_nll
python analysis/align_scores.py --simmia results/property_signals/simmia_passage_scores.csv \
  --samia results/samia_scores.csv --petal results/petal_scores.csv --nll results/true_nll --out results/aligned_scores.csv
python analysis/joint_errors.py --scores results/aligned_scores.csv
python analysis/reweighting.py --aligned results/aligned_scores.csv \
  --simmia_words results/property_signals/simmia_word_contributions.csv.gz --petal_scores results/petal_scores.csv
