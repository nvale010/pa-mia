#!/usr/bin/env bash
# Section 4 offline experiments from results/features.csv (written by scripts/run_pamia.sh).
set -euo pipefail
export PAMIA_FEATURES=${PAMIA_FEATURES:-results/features.csv}
python experiments/learned_alternatives.py          # fixed weights, All-8, stacked, supervised gate (Table 9)
python experiments/diagnostics.py                   # text-only and model-evidence-only rows (Table 9)
python experiments/domain_specificity.py            # Table 11
python experiments/alpha.py --pamia results/pamia_predictions.csv   # Fig. 3
