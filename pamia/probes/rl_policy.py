"""Evidence collection for PA-MIA (Section 3.1-3.3).

For every passage this probe records
  * SimMIA's relative word-by-word semantic agreement, with and without the
    nonmember reference prefix (used for the property features),
  * on HackerNews, the evidence for the hierarchy specialist,
  * on Wikipedia, the exact-match and embedding evidence for the boundary specialist.
Scoring is done by the subclass in rl_live.py.
"""
from __future__ import annotations

import asyncio

import numpy as np

from pamia._internal import PROBE_REGISTRY
from pamia.model import LazyHF
from pamia.probes.base import BaseProbe
from pamia.utils import extract_first_word, get_start_idx

CATS = (
    "identifier_word", "numeric", "mixed_other", "keyword",
    "string_quote", "comment_marker", "punctuation_operator", "whitespace_newline",
)
POLICY_CATS = ("numeric", "identifier_word", "keyword", "punctuation_operator", "mixed_other")
STOPWORDS = {
    "a","an","the","and","or","but","of","to","in","on","at","for","from","with","by",
    "is","are","was","were","be","it","as","that","which","who","we","they","not",
    "do","does","has","had","have","will","would","should","can","if","then","else",
    "return","def","class",
}


def _category(raw: str) -> int:
    s = str(raw or "").strip()
    w = extract_first_word(raw).strip()
    if not s or any(c in str(raw) for c in "\n\r\t"):
        return 7
    if s in {"#", "//", "/*", "*/", "<!--", "-->"}:
        return 5
    if s.startswith(("\"", "'", "`")) or s.endswith(("\"", "'", "`")):
        return 4
    has_a = any(ch.isalpha() for ch in w)
    has_d = any(ch.isdigit() for ch in w)
    has_p = any(not ch.isalnum() for ch in w)
    if w.lower() in STOPWORDS:
        return 3
    if has_d and not has_a and not has_p:
        return 1
    if has_p and not has_a and not has_d:
        return 6
    if has_a and not has_d and not has_p:
        return 0
    return 2


def _semantic_row(rec: dict, prefix_ratio: float) -> dict:
    required = ("label_results", "freq_target", "prefix_freq_target", "sem_target", "prefix_sem_target")
    missing = [k for k in required if k not in rec]
    if missing:
        raise ValueError(
            "rl_policy requires --postprocess process_relative_word_data; "
            f"missing {missing}"
        )
    start = get_start_idx(len(rec["label_results"]), prefix_ratio)
    sums = np.zeros(8, float)
    counts = np.zeros(8, float)
    raw_sum = 0.0
    log_sum = 0.0
    for i in range(start, len(rec["label_results"])):
        sem = np.asarray(rec["sem_target"][i], float)
        freq = np.asarray(rec["freq_target"][i], float)
        psem = np.asarray(rec["prefix_sem_target"][i], float)
        pfreq = np.asarray(rec["prefix_freq_target"][i], float)
        orig = float(np.dot((sem + 1.0) / 2.0, freq))
        pref = float(np.dot((psem + 1.0) / 2.0, pfreq))
        v = -float(np.nan_to_num(pref / (orig + 1e-11), nan=0.0, posinf=0.0, neginf=0.0))
        z = float(np.sign(v) * np.log1p(abs(v)))
        k = _category(rec["label_results"][i])
        sums[k] += z
        counts[k] += 1.0
        raw_sum += v
        log_sum += z
    n = float(counts.sum())
    row = {
        "n_positions": n,
        "uniform_raw": raw_sum / max(n, 1.0),
        "uniform_log": log_sum / max(n, 1.0),
    }
    for j, name in enumerate(CATS):
        row[name + "_count"] = counts[j]
        row[name + "_mean"] = sums[j] / counts[j] if counts[j] else 0.0
    return row


def _boundary_summary(obj: dict) -> np.ndarray:
    ps = obj.get("per_position") or []
    v = np.asarray([q.get("score", np.nan) for q in ps], float)
    v = v[np.isfinite(v)]
    pv = np.asarray([q.get("p_score", np.nan) for q in ps], float)
    pv = pv[np.isfinite(pv)]
    if len(v) == 0:
        return np.full(7, np.nan, float)
    q = max(1, len(v) // 4)
    return np.asarray([
        np.mean(v), np.std(v), np.quantile(v, .1), np.quantile(v, .9),
        np.mean(v[:q]), np.mean(v[-q:]), np.mean(pv) if len(pv) else np.nan,
    ], float)


class RLPolicyProbe(BaseProbe):
    name = "rl_policy"

    def default_config(self, args) -> dict:
        return {
            "boundary_samples": int(getattr(args, "rl_boundary_samples", 20)),
            "boundary_sites": int(getattr(args, "rl_boundary_sites", 40)),
            "hierarchy_samples": int(getattr(args, "rl_hierarchy_samples", 10)),
            "hierarchy_positions": int(getattr(args, "hierarchical_positions", 120)),
        }

    def sample_hf(self, rank, args, model, instance, config=None) -> dict:
        """Collect live evidence for a local Hugging Face target.

        The main SimMIA channel is *exactly* the normal synchronous
        relative_word_by_word_hf() implementation.  The RL controller does not
        alter MIMIR/WikiMIA prompt construction, DynamicCache handling, or OOM
        batching.  Specialist evidence is collected only for the two retained
        specialist actions that require it.
        """
        from pamia.sampling.word_by_word import relative_word_by_word_hf

        device_rank = int(getattr(model, "rank", rank))
        base = relative_word_by_word_hf(
            rank=device_rank, args=args, model=model, instance=instance
        )
        out = {
            "label_results": base["label_results"],
            "sample_results": base["sample_results"],
            "prefix_sample_results": base["prefix_sample_results"],
            "context_trim": base.get("context_trim"),
        }

        dom = str(instance.get("domain") or getattr(args, "sub_dataset", ""))
        cfg = config or self.default_config(args)

        # These specialist probes were already designed as async probe classes.
        # Run them only when their action is actually available.  The main
        # SimMIA channel above remains entirely synchronous/original.
        if dom == "hackernews":
            probe = PROBE_REGISTRY["hackernews_hierarchical"]
            hcfg = probe.default_config(args)
            hcfg.update(
                num_samples=cfg["hierarchy_samples"],
                positions=cfg["hierarchy_positions"],
            )
            out["rl_hierarchy"] = asyncio.run(
                probe.sample(device_rank, args, model, instance, hcfg)
            )
        elif dom == "wikipedia_(en)":
            probe = PROBE_REGISTRY["boundary_cloze"]
            for sim in ("embed", "exact"):
                bcfg = probe.default_config(args)
                bcfg.update(
                    num_samples=cfg["boundary_samples"],
                    max_sites=cfg["boundary_sites"],
                    sim=sim,
                    k=1.0,
                    all_positions=False,
                    relative=False,
                )
                out["rl_boundary_" + sim] = asyncio.run(
                    probe.sample(device_rank, args, model, instance, bcfg)
                )
        return out

    async def sample(self, rank, args, model, instance, config=None) -> dict:
        """Async/API sampling path.

        Local Hugging Face runs normally reach sample_hf() through the
        synchronous SAMPLING_METHODS dispatcher.  This LazyHF fallback is kept
        only for compatibility with older callers.
        """
        from pamia.sampling.word_by_word import relative_word_by_word_api

        if isinstance(model, LazyHF):
            return self.sample_hf(rank, args, model, instance, config)

        base = await relative_word_by_word_api(
            rank=rank, args=args, model=model, instance=instance
        )
        out = {
            "label_results": base["label_results"],
            "sample_results": base["sample_results"],
            "prefix_sample_results": base["prefix_sample_results"],
        }
        dom = str(instance.get("domain") or getattr(args, "sub_dataset", ""))
        cfg = config or self.default_config(args)
        if dom == "hackernews":
            probe = PROBE_REGISTRY["hackernews_hierarchical"]
            hcfg = probe.default_config(args)
            hcfg.update(
                num_samples=cfg["hierarchy_samples"],
                positions=cfg["hierarchy_positions"],
            )
            out["rl_hierarchy"] = await probe.sample(rank, args, model, instance, hcfg)
        elif dom == "wikipedia_(en)":
            probe = PROBE_REGISTRY["boundary_cloze"]
            for sim in ("embed", "exact"):
                bcfg = probe.default_config(args)
                bcfg.update(
                    num_samples=cfg["boundary_samples"],
                    max_sites=cfg["boundary_sites"],
                    sim=sim,
                    k=1.0,
                    all_positions=False,
                    relative=False,
                )
                out["rl_boundary_" + sim] = await probe.sample(
                    rank, args, model, instance, bcfg
                )
        return out

    def score(self, args, record) -> float:
        raise RuntimeError("rl_policy is dataset-capable; use --inference agentic_score")


PROBE_REGISTRY.register("rl_policy")(RLPolicyProbe())
