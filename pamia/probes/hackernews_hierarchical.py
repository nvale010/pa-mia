"""
HackerNews hierarchical probe.

This is a probe-facing version of the offline HackerNews hierarchical attack.
It intentionally fits into the existing

    --sampling agentic_probe --inference agentic_score --probe hackernews_hierarchical

pipeline.

Unlike a conventional cloze probe, this probe's sampling stage collects the
same kind of black-box next-word samples used by SimMIA, but only at 120 evenly
spaced target positions.  Its scoring stage is *dataset-level*: a passage
repetition gate and ECDF calibrators are fitted inside each training fold, then
used to score the held-out fold.  inference/agentic.py detects the optional
``score_records`` method and dispatches the whole record list to it.

Locked architecture
-------------------
Low-repetition branch:
  punctuation-position low-uniqueness, with a conservative top-25% tail blend
  when at least 30 punctuation-bearing sampled positions are present.

High-repetition branch:
  ECDF-calibrated mixture of R47 and low-uniqueness at sampled positions
  50, 55, 58, 80 and 62.

Important: the numbered positions are positions in the 120-position evenly
sampled sequence, not original token/whitespace indices.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from pamia._internal import PROBE_REGISTRY
from pamia.model import LazyHF
from pamia.utils import word_tokenize
from .base import BaseProbe


DEFAULT_K = 120


def _normalize_passage_token(token: str) -> str:
    return re.sub(r"\W+", "", token.lower())


def passage_repetition(text: str) -> float:
    toks = re.findall(r"\S+", text or "")
    norm = [_normalize_passage_token(t) for t in toks]
    norm = [t for t in norm if t]
    if not norm:
        return 0.0
    return 1.0 - len(set(norm)) / float(len(norm))


def has_punctuation(target: str) -> bool:
    target = (target or "").strip()
    return any(not ch.isalnum() for ch in target)


def select_even_indices(length: int, k: int = DEFAULT_K) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=int)
    if length <= k:
        return np.arange(length, dtype=int)
    return np.linspace(0, length - 1, k).round().astype(int)


def _iter_sample_counts(site) -> Iterable[Tuple[str, int]]:
    if site is None:
        return
    for item in site:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text, count = item[0], item[1]
            try:
                count = int(count)
            except Exception:
                count = 1
            yield str(text), max(0, count)
        elif isinstance(item, str):
            yield item, 1


def exact_reconstruction(target: str, site) -> float:
    pairs = list(_iter_sample_counts(site))
    total = sum(c for _, c in pairs)
    if total <= 0:
        return 0.0
    t = (target or "").strip().lower()
    if not t:
        return 0.0
    hit = sum(c for s, c in pairs if s.strip().lower().startswith(t))
    return hit / float(total)


def low_uniqueness(site) -> float:
    pairs = list(_iter_sample_counts(site))
    total = sum(c for _, c in pairs)
    if total <= 0:
        return 0.0
    n_unique = sum(1 for _, c in pairs if c > 0)
    return 1.0 - n_unique / float(total)


def ecdf_fit_transform(train_values: np.ndarray, values: np.ndarray) -> np.ndarray:
    train = np.asarray(train_values, dtype=float)
    train = train[np.isfinite(train)]
    vals = np.asarray(values, dtype=float)
    if train.size == 0:
        return np.full_like(vals, 0.5, dtype=float)
    s = np.sort(train)
    lo = np.searchsorted(s, vals, side="left")
    hi = np.searchsorted(s, vals, side="right")
    return (lo + hi) / (2.0 * len(s))


def _top_fraction_mean(x: np.ndarray, frac: float) -> float:
    if x.size == 0:
        return 0.0
    m = max(1, int(math.ceil(frac * x.size)))
    return float(np.mean(np.sort(x)[-m:]))


def low_expert_raw(lowu_row: np.ndarray, punct_row: np.ndarray) -> float:
    vals = lowu_row[punct_row]
    if vals.size == 0:
        return float(np.mean(lowu_row)) if lowu_row.size else 0.0
    pmean = float(np.mean(vals))
    if vals.size < 30:
        return pmean
    top25 = _top_fraction_mean(vals, 0.25)
    return pmean + 0.35 * (top25 - pmean)


@dataclass
class _Features:
    y: np.ndarray
    repetition: np.ndarray
    recon: np.ndarray
    lowu: np.ndarray
    punct: np.ndarray


def _build_features(records: Sequence[dict], k: int) -> _Features:
    n = len(records)
    R = np.zeros((n, k), dtype=np.float64)
    U = np.zeros((n, k), dtype=np.float64)
    P = np.zeros((n, k), dtype=bool)
    rep = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.int64)

    for row, rec in enumerate(records):
        rep[row] = passage_repetition(str(rec.get("input", "")))
        y[row] = int(rec["label"])
        truths = rec.get("label_results") or []
        samps = rec.get("sample_results") or []
        L = min(len(truths), len(samps))
        if L < 80:
            raise ValueError(
                "hackernews_hierarchical needs at least 80 sampled sites per "
                f"record; record {row} has {L}. Increase passage length or use "
                "a different probe for short passages."
            )

        # If the probe produced exactly k sites they are already evenly sampled.
        # This also lets the scorer consume old full word_by_word records.
        idx = np.arange(L, dtype=int) if L <= k else select_even_indices(L, k)
        for col, j in enumerate(idx[:k]):
            target = str(truths[j])
            site = samps[j]
            R[row, col] = exact_reconstruction(target, site)
            U[row, col] = low_uniqueness(site)
            P[row, col] = has_punctuation(target)

    return _Features(y=y, repetition=rep, recon=R, lowu=U, punct=P)


def _site(arr: np.ndarray, pos_1based: int) -> np.ndarray:
    return arr[:, pos_1based - 1]


def _high_components(feat: _Features) -> dict[str, np.ndarray]:
    return {
        "R47": np.mean(feat.recon[:, :47], axis=1),
        "U50": _site(feat.lowu, 50),
        "U55": _site(feat.lowu, 55),
        "U58": _site(feat.lowu, 58),
        "U80": _site(feat.lowu, 80),
        "U62": _site(feat.lowu, 62),
    }


def _score_fold(feat: _Features, train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    threshold = float(np.median(feat.repetition[train_idx]))
    train_low_mask = feat.repetition[train_idx] <= threshold
    test_low_mask = feat.repetition[test_idx] <= threshold
    train_low_idx = train_idx[train_low_mask]
    train_high_idx = train_idx[~train_low_mask]

    if len(train_low_idx) == 0 or len(train_high_idx) == 0:
        raise ValueError("Training fold produced an empty repetition regime")

    low_all = np.array(
        [low_expert_raw(feat.lowu[i], feat.punct[i]) for i in range(len(feat.y))],
        dtype=float,
    )
    low_test = ecdf_fit_transform(low_all[train_low_idx], low_all[test_idx])

    comp = _high_components(feat)
    trc, tec = {}, {}
    for name, values in comp.items():
        ref = values[train_high_idx]
        trc[name] = ecdf_fit_transform(ref, values[train_high_idx])
        tec[name] = ecdf_fit_transform(ref, values[test_idx])

    high_train = 0.5 * trc["R47"] + 0.4 * trc["U50"] + 0.1 * trc["U55"]
    high_test = 0.5 * tec["R47"] + 0.4 * tec["U50"] + 0.1 * tec["U55"]
    for name in ("U58", "U80", "U62"):
        high_train = 0.9 * high_train + 0.1 * trc[name]
        high_test = 0.9 * high_test + 0.1 * tec[name]
    high_test = ecdf_fit_transform(high_train, high_test)

    out = np.empty(len(test_idx), dtype=float)
    out[test_low_mask] = low_test[test_low_mask]
    out[~test_low_mask] = high_test[~test_low_mask]
    return out


class HackerNewsHierarchicalProbe(BaseProbe):
    name = "hackernews_hierarchical"

    def default_config(self, args) -> dict:
        return {
            "num_samples": int(getattr(args, "num_samples", 10)),
            "positions": int(getattr(args, "hierarchical_positions", DEFAULT_K)),
            "max_new_tokens": 3,
        }

    async def diagnose(self, model, args, instance, config=None) -> dict:
        cfg = config or self.default_config(args)
        words = word_tokenize(instance["input"])
        n_candidates = max(0, len(words) - 1)
        return {
            "applicable": n_candidates >= 80,
            "n_sites": min(n_candidates, cfg["positions"]),
            "concentration": None,
            "kind": "hierarchical_word_by_word",
        }

    async def _sample_hf_site(self, model: LazyHF, prefix: str, n: int, args, max_new_tokens: int) -> List[str]:
        """Direct base-LM continuation so local HF sampling matches word_by_word.py."""
        import torch

        tokenizer = model.tokenizer
        inputs = tokenizer(prefix, return_tensors="pt")
        # LazyHF loads on demand; force load before asking for parameter device.
        if model._model is None:
            model._load_model()
        # Keep prompt + new tokens inside the positional window (left-truncate:
        # the tokens next to the prediction site are the ones that matter).
        from pamia.sampling.word_by_word import model_context_len
        keep = model_context_len(model) - max_new_tokens - 1
        if inputs["input_ids"].shape[1] > keep:
            inputs = {kk: vv[:, -keep:] for kk, vv in inputs.items()}
        device = next(model._model.parameters()).device
        inputs = {kk: vv.to(device) for kk, vv in inputs.items()}

        def _run(batch_size: int):
            with torch.inference_mode():
                out = model.lazy_generate(
                    **inputs,
                    num_return_sequences=batch_size,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                    top_k=getattr(args, "top_k", 20),
                )
            input_len = inputs["input_ids"].shape[1]
            return tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)

        samples: List[str] = []
        #batch = min(n, 2)
        batch = n 
        while len(samples) < n:
            try:
                need = min(batch, n - len(samples))
                samples.extend(await asyncio.to_thread(_run, need))
            except RuntimeError as exc:
                msg = str(exc).lower()

                cuda_memory_error = (
                    "out of memory" in msg
                    or "cublas_status_alloc_failed" in msg
                    or "cuda error: out of memory" in msg
                )

                if not cuda_memory_error or batch <= 1:
                    raise

                batch = max(1, batch // 2)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                print(
                    f"[hackernews_hierarchical] CUDA memory pressure; "
                    f"retrying generation with batch_size={batch}"
                )
        return samples[:n]

    async def _sample_api_site(self, model, prefix: str, n: int, args, max_new_tokens: int) -> List[str]:
        samples: List[str] = []
        per_call = min(n, 8)
        while len(samples) < n:
            res = await model.async_generate(
                system_prompt=(
                    "Return ONLY the single next token from the text. It can be "
                    "punctuation or one whole word. No quotes or extra text."
                ),
                user_message=f'Text so far: "{prefix}"',
                num_returns=per_call,
                max_output_tokens=max_new_tokens,
                top_k=getattr(args, "top_k", 20),
            )
            samples.extend(res)
        return samples[:n]

    async def sample(self, rank, args, model, instance, config=None) -> dict:
        cfg = config or self.default_config(args)
        k = cfg["positions"]
        if k < 80:
            raise ValueError("--hierarchical_positions must be >= 80 because the locked expert uses U80")

        words = word_tokenize(instance["input"])
        L = len(words) - 1
        if L < 80:
            raise ValueError(
                f"hackernews_hierarchical needs >=80 predictable positions; this passage has {L}"
            )

        selected = select_even_indices(L, k)
        label_results = []
        sample_results = []
        n = cfg["num_samples"]

        for j in selected:
            # word_by_word label_results[j] corresponds to words[j+1].
            target = words[j + 1]
            prefix = "".join(words[: j + 1])
            if isinstance(model, LazyHF):
                samples = await self._sample_hf_site(
                    model, prefix, n, args, cfg["max_new_tokens"]
                )
            else:
                samples = await self._sample_api_site(
                    model, prefix, n, args, cfg["max_new_tokens"]
                )
            label_results.append(target)
            sample_results.append(Counter(samples).most_common())

        return {
            "label_results": label_results,
            "sample_results": sample_results,
            "hierarchical_selected_indices": selected.tolist(),
            "hierarchical_positions": int(len(selected)),
        }

    def score(self, args, record) -> float:
        # agentic_score should call score_records() for this probe.  Keeping a
        # clear failure here prevents accidentally evaluating each record with
        # no train-fold calibration.
        raise RuntimeError(
            "hackernews_hierarchical requires dataset-level score_records(); "
            "use --inference agentic_score with the patched inference/agentic.py"
        )

    def score_records(self, args, records: Sequence[dict]) -> Tuple[List[float], List[bool]]:
        """Return one out-of-fold score per record using a single stratified CV run."""
        if not records:
            raise ValueError("No records to score")
        k = int(getattr(args, "hierarchical_positions", DEFAULT_K))
        folds = int(getattr(args, "hierarchical_folds", 5))
        if folds < 2:
            raise ValueError("--hierarchical_folds must be >= 2")

        feat = _build_features(records, k=k)
        if len(np.unique(feat.y)) != 2:
            raise ValueError("hackernews_hierarchical evaluation requires binary labels")

        skf = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=int(getattr(args, "seed", 42)),
        )
        oof = np.full(len(records), np.nan, dtype=float)
        for train_idx, test_idx in skf.split(np.zeros(len(records)), feat.y):
            oof[test_idx] = _score_fold(feat, train_idx, test_idx)

        if np.isnan(oof).any():
            raise RuntimeError("Internal error: some hierarchical OOF scores were not assigned")
        return oof.tolist(), feat.y.astype(bool).tolist()


PROBE_REGISTRY.register("hackernews_hierarchical")(HackerNewsHierarchicalProbe())
