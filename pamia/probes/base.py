"""
Base interface for an agentic domain probe.

A probe has FOUR responsibilities now (the last two enable the closed loop):

  sample(...)         SAMPLING stage. The ONLY place the *target model* is
                      queried for scoring. Reads a per-instance `config` so the
                      agent's examination can parameterize it. Returns raw probe
                      outputs merged into the record.

  score(...)          INFERENCE stage. Deterministic aggregation -> scalar
                      membership score (higher == member). Never sees labels via
                      the loop; stays monotone so AUC is meaningful.

  default_config(...) the probe's baseline knobs (num targets, samples, temps).

  diagnose(...)       CHEAP label-free signal-quality probe on THIS instance.
                      Returns e.g. {applicable, n_sites, concentration}. The
                      controller uses this to decide commit / switch / intensify.
                      CRITICAL: diagnose must NOT use or estimate the membership
                      label. It reports "does this strategy fit this text and is
                      the target responding informatively", not "is this a member".
"""

import re
from typing import List, Tuple


_TOKEN_RE = re.compile(r"\S+")


def tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


class BaseProbe:
    name: str = "base"

    # --- config -------------------------------------------------------------
    def default_config(self, args) -> dict:
        return {
            "num_targets": getattr(args, "probe_top_tokens", 8),
            "num_samples": getattr(args, "num_samples", 10),
        }

    # --- required halves ----------------------------------------------------
    async def sample(self, rank, args, model, instance, config=None) -> dict:
        raise NotImplementedError

    def score(self, args, record) -> float:
        raise NotImplementedError

    # --- cheap label-free signal-quality check (override for real adaptivity)
    async def diagnose(self, model, args, instance, config=None) -> dict:
        """Generic fallback: assume applicable, unknown signal. Probes that can
        cheaply tell whether they fit this text should override this."""
        return {"applicable": True, "n_sites": None, "concentration": None}

    # --- shared helper: collect N samples from any API model wrapper ---------
    @staticmethod
    async def _collect(model, system_prompt, user_message, n, **gen_kwargs) -> List[str]:
        out: List[str] = []
        per_call = min(n, 8)
        for _ in range(n * 3):
            if len(out) >= n:
                break
            res = await model.async_generate(
                system_prompt=system_prompt,
                user_message=user_message,
                num_returns=per_call,
                **gen_kwargs,
            )
            out.extend(res)
        return out[:n]

    # concentration proxy: how peaked is the model's guess distribution at a
    # site (1.0 == all samples agree). Label-free measure of "is this a crisp
    # probe site", NOT a membership estimate.
    @staticmethod
    def _concentration(samples: List[str]) -> float:
        if not samples:
            return 0.0
        from collections import Counter
        top = Counter(s.strip().lower() for s in samples).most_common(1)[0][1]
        return top / len(samples)
