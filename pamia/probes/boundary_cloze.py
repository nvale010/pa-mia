"""Wikipedia boundary specialist (Section 3.3).

The passage is truncated just before a target word, the model generates a
continuation, and its first word is compared with the true word, by exact
match or by embedding similarity. Per-position scores are kept so the
passage-level summary can be computed offline.
"""

from collections import Counter

import numpy as np

from pamia._internal import PROBE_REGISTRY
from .base import BaseProbe
import re

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _normalize(s: str) -> str:
    m = _IDENTIFIER_RE.findall(s.strip())
    return m[0].lower() if m else s.strip().lower()


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "he",
    "she", "they", "we", "you", "i", "his", "her", "their", "our", "your",
    "has", "have", "had", "not", "no", "so", "if", "than", "then", "when",
    "who", "which", "what", "will", "would", "can", "could", "may", "might",
}


def _first_word(completion):
    c = completion.strip()
    if not c:
        return ""
    parts = c.split()
    return parts[0].strip(".,;:!?\"'()[]{}") if parts else ""


def _content_positions(text, min_prefix_words, max_sites, all_positions=False):
    """
    Yield (true_word, prefix) where prefix is the passage truncated right
    before true_word.

    Default: content words only (skip stopwords, require length > 2), which
    probes the informative positions.

    all_positions=True: score EVERY position (no stopword filter, no length
    filter, no subsampling). This matches SimMIA's coverage, where every token
    left-to-right contributes. Use this to test whether SimMIA's edge comes
    from aggregating over more positions.
    """
    words = text.split()
    out = []
    for i, w in enumerate(words):
        if i < min_prefix_words:
            continue
        core = w.strip(".,;:!?\"'()[]{}").lower()
        if all_positions:
            if not core:
                continue
            prefix = " ".join(words[:i])
            out.append((core, prefix))
        else:
            if len(core) > 2 and core.isalpha() and core not in _STOPWORDS:
                prefix = " ".join(words[:i])
                out.append((w.strip(".,;:!?\"'()[]{}"), prefix))
    # if not all_positions and max_sites and len(out) > max_sites:
    if max_sites and len(out) > max_sites:
        idx = np.linspace(0, len(out) - 1, max_sites).round().astype(int)
        out = [out[j] for j in sorted(set(idx.tolist()))]
    return out


class BoundaryClozeProbe(BaseProbe):
    name = "boundary_cloze"

    def default_config(self, args) -> dict:
        return {
            "num_samples": getattr(args, "num_samples", 10),
            "max_output_tokens": 6,
            "min_prefix_words": 3,
            "max_sites": getattr(args, "probe_top_tokens", 0) or 40,
            "sim": getattr(args, "cloze_sim", "exact"),
            "k": getattr(args, "cloze_k", 1.0),
            "all_positions": bool(getattr(args, "cloze_all_positions", False)),
            "relative": bool(getattr(args, "cloze_relative", False)),
            "baseline_words": int(getattr(args, "cloze_baseline_words", 2)),
        }

    def _embed_sim(self, cands, target):
        """Lazy embedding similarity; falls back to exact if unavailable."""
        # Use sentence-transformers if present, else exact match.
        try:
            from sentence_transformers import SentenceTransformer
            if not hasattr(self, "_st"):
                self._st = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            import numpy as _np
            embs = self._st.encode([target] + cands, normalize_embeddings=True,
                                   show_progress_bar=False)
            t, cs = embs[0], embs[1:]
            return float(_np.mean(cs @ t))
        except Exception:
            tn = _normalize(target)
            return float(np.mean([1.0 if _normalize(c) == tn else 0.0
                                  for c in cands]))

    async def diagnose(self, model, args, instance, config=None) -> dict:
        cfg = config or self.default_config(args)
        sites = _content_positions(instance["input"],
                                   cfg["min_prefix_words"], cfg["max_sites"],
                                   cfg.get("all_positions", False))
        conc = None
        if sites:
            true_w, prefix = sites[len(sites) // 2]
            comps = await self._collect(model, "", prefix, n=4,
                                        max_output_tokens=cfg["max_output_tokens"])
            conc = self._concentration([_first_word(c) for c in comps])
        return {
            "applicable": len(sites) >= 3,
            "n_sites": len(sites),
            "concentration": conc,
            "kind": "structured",
        }

    async def sample(self, rank, args, model, instance, config=None) -> dict:
        cfg = config or self.default_config(args)
        text = instance["input"]
        sites = _content_positions(text, cfg["min_prefix_words"], cfg["max_sites"],
                                   cfg.get("all_positions", False))
        n = cfg["num_samples"]
        use_relative = bool(cfg.get("relative", False))
        baseline_words = int(cfg.get("baseline_words", 2))
        per_position = []
        for true_w, prefix in sites:
            comps = await self._collect(model, "", prefix, n,
                                        max_output_tokens=cfg["max_output_tokens"])
            firsts = [_first_word(c) for c in comps]



            def score_of(words_list):
                if cfg["sim"] == "embed":
                    return self._embed_sim([f for f in words_list if f] or [""],
                                           true_w)
                tn = _normalize(true_w)
                return float(np.mean([1.0 if _normalize(f) == tn else 0.0
                                      for f in words_list]))

            p_score = score_of(firsts)

            r_score = 0.0
            if use_relative:
                # Baseline: predict the same word from a MINIMAL context (the
                # last `baseline_words` words of the prefix only). This is the
                # model's generic tendency to produce this word without the
                # full target passage priming it. SimMIA subtracts an analogous
                # prefix-only term. The membership signal is the LIFT that full
                # context provides over this baseline.
                short = " ".join(prefix.split()[-baseline_words:]) if prefix else ""
                if short:
                    base_comps = await self._collect(
                        model, "", short, n,
                        max_output_tokens=cfg["max_output_tokens"])
                    r_score = score_of([_first_word(c) for c in base_comps])

            per_position.append({
                "true_word": true_w,
                "score": p_score - r_score if use_relative else p_score,
                "p_score": p_score,
                "r_score": r_score,
                "first_words": Counter(_normalize(f) for f in firsts if f).most_common(3),
            })
        return {"per_position": per_position, "sim": cfg["sim"], "k": cfg["k"],
                "relative": use_relative}

    def score(self, args, record) -> float:
        """
        Aggregate per-position scores. Min-K%: keep only the lowest-scoring
        k fraction of positions before averaging. k=1.0 reproduces SimMIA-style
        full-mean aggregation.
        """
        pos = record.get("per_position", [])
        if not pos:
            return 0.0
        scores = np.array([p["score"] for p in pos])
        k = record.get("k", getattr(args, "cloze_k", 1.0))
        if k < 1.0 and len(scores) > 1:
            m = max(1, int(round(len(scores) * k)))
            scores = np.sort(scores)[:m]
        return float(scores.mean())


PROBE_REGISTRY.register("boundary_cloze")(BoundaryClozeProbe())
