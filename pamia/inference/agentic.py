"""
Agentic inference dispatcher with per-probe score normalization.

Each record carries its probe name. We run that probe's deterministic score(),
then (crucially for MIXED-probe runs) normalize scores WITHIN each probe before
pooling into one AUC. Raw scores from different probes live on different scales;
pooling them un-normalized makes the AUC meaningless.

--normalize_scores:
  none  (default)  -> pool raw scores. Correct ONLY when all records share one
                      probe (single-domain runs). Warns otherwise.
  rank             -> label-free: rank-transform each probe's scores to [0,1],
                      then pool. Uses the test-set distribution (transductive),
                      which is standard in MIA eval.
  For a fully clean setup, replace 'rank' with per-probe Platt/isotonic
  calibration fit on a held-out labeled calibration split (see TODO below).
"""

import logging
from collections import defaultdict
from typing import List, Tuple

import numpy as np

from pamia._internal import INFERENCE_METHODS

logger = logging.getLogger(__name__)


def _normalize(raw, mode):
    """raw = [(probe, score, label), ...] -> preds aligned to raw order."""
    preds = [0.0] * len(raw)
    if mode == "none":
        for i, (_, s, _) in enumerate(raw):
            preds[i] = s
        return preds
    if mode == "rank":
        groups = defaultdict(list)
        for i, (p, _, _) in enumerate(raw):
            groups[p].append(i)
        for _, ids in groups.items():
            scores = np.array([raw[i][1] for i in ids], dtype=float)
            ranks = scores.argsort().argsort()            # 0..n-1, ties broken arbitrarily
            denom = max(len(ids) - 1, 1)
            for k, i in enumerate(ids):
                preds[i] = float(ranks[k]) / denom
        return preds
    # TODO: mode == "platt": load a per-probe calibrator fit on a labeled
    # calibration split disjoint from the test set; preds[i] = calib[p](score).
    raise ValueError(f"unknown --normalize_scores {mode!r}")


# @INFERENCE_METHODS.register("agentic_score")
# def agentic_score(args, records) -> Tuple[List[float], List[bool]]:
#     from pamia.probes import PROBE_REGISTRY

#     raw = []
#     for rec in records:
#         s = float(PROBE_REGISTRY[rec["probe"]].score(args, rec))
#         raw.append((rec["probe"], s, rec["label"]))

#     mode = getattr(args, "normalize_scores", "none")
#     probes_present = {p for p, _, _ in raw}
#     if len(probes_present) > 1 and mode == "none":
#         logger.warning(
#             "Mixed probes present (%s) with --normalize_scores none: pooled AUC "
#             "is NOT meaningful. Use --normalize_scores rank (or per-probe "
#             "calibration).", sorted(probes_present),
#         )

#     preds = _normalize(raw, mode)
#     answers = [lbl for _, _, lbl in raw]
#     assert len(preds) == len(answers) and answers, "no records to score"

#     # routing diagnostic: how often did the agent pick the domain-appropriate probe?
#     _log_routing_stats(records)
#     return preds, answers
@INFERENCE_METHODS.register("agentic_score")
def agentic_score(args, records) -> Tuple[List[float], List[bool]]:
    from pamia.probes import PROBE_REGISTRY

    if not records:
        raise ValueError("no records to score")

    # Dataset-level probes such as hackernews_hierarchical
    record_probe_names = {rec["probe"] for rec in records}

    if len(record_probe_names) == 1:
        probe_name = next(iter(record_probe_names))
        probe = PROBE_REGISTRY[probe_name]

        if hasattr(probe, "score_records"):
            preds, answers = probe.score_records(args, records)

            mode = getattr(args, "normalize_scores", "none")

            if mode == "rank":
                raw = [
                    (probe_name, float(s), y)
                    for s, y in zip(preds, answers)
                ]
                preds = _normalize(raw, mode)

            elif mode != "none":
                raise ValueError(
                    f"unknown --normalize_scores {mode!r}"
                )

            return list(preds), list(answers)

    # Normal per-record probe behavior
    raw = []
    for rec in records:
        s = float(PROBE_REGISTRY[rec["probe"]].score(args, rec))
        raw.append((rec["probe"], s, rec["label"]))

    mode = getattr(args, "normalize_scores", "none")
    probes_present = {p for p, _, _ in raw}

    if len(probes_present) > 1 and mode == "none":
        logger.warning(
            "Mixed probes present (%s) with --normalize_scores none: pooled AUC "
            "is NOT meaningful. Use --normalize_scores rank (or per-probe "
            "calibration).",
            sorted(probes_present),
        )

    preds = _normalize(raw, mode)
    answers = [lbl for _, _, lbl in raw]

    assert len(preds) == len(answers) and answers, "no records to score"

    return preds, answers
