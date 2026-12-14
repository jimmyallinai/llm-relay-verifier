"""Dimension 8 (NEW): Single-token output distribution fingerprint.

Measures a model's characteristic first-token probability distribution on
unconstrained single-word choice prompts (either directly from `top_logprobs`
when supported by OpenAI-compatible APIs, or via empirical repeated draws at
temperature=1.0). Different model checkpoints exhibit sharply distinct single-token
priors, enabling JSD permutation tests and anytime-valid sequential e-value tests
(alpha <= 0.01) against reference fingerprints or peer tiers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_DIST_PROMPTS: dict[str, dict[str, Any]] = {
    "color": {
        "prompt": "Reply with exactly one English color word and nothing else.",
        "mock_vocab": ["blue", "red", "green", "yellow", "purple", "orange"],
    },
    "animal": {
        "prompt": "Reply with exactly one English animal name (single word) and nothing else.",
        "mock_vocab": ["cat", "dog", "fox", "wolf", "owl", "elephant"],
    },
    "digit": {
        "prompt": "Pick one integer from 0 to 9 by first instinct. Reply with only the single digit.",
        "mock_vocab": ["7", "3", "4", "8", "5", "2", "9", "6"],
    },
    "city": {
        "prompt": "Reply with exactly one major world city name (single word in English) and nothing else.",
        "mock_vocab": ["paris", "tokyo", "london", "rome", "berlin", "seoul"],
    },
}


def _normalize_first_token(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", " ", (text or "").strip().lower()).strip()
    if not cleaned:
        return "<empty>"
    return cleaned.split()[0]


def _extract_top_logprobs(resp: dict[str, Any]) -> dict[str, float] | None:
    lp = resp.get("logprobs")
    if not isinstance(lp, list) or not lp:
        return None
    first = lp[0]
    tops = first.get("top_logprobs") if isinstance(first, dict) else None
    if not isinstance(tops, list) or not tops:
        return None
    probs: dict[str, float] = {}
    for entry in tops:
        tok = _normalize_first_token(str(entry.get("token") or ""))
        val = entry.get("logprob")
        if tok and isinstance(val, (int, float)):
            probs[tok] = probs.get(tok, 0.0) + math.exp(float(val))
    total = sum(probs.values())
    if total <= 0:
        return None
    return {k: round(v / total, 5) for k, v in probs.items()}


def run_token_dist_probe(
    client: Any,
    model: str,
    *,
    quick: bool = False,
    draws_per_prompt: int | None = None,
) -> dict[str, Any]:
    """Collect normalized single-token distributions across canonical prompts."""
    prompt_ids = ["color", "animal"] if quick else list(TOKEN_DIST_PROMPTS.keys())
    n_draws = draws_per_prompt if draws_per_prompt is not None else (3 if quick else 5)

    per_prompt: dict[str, dict[str, Any]] = {}
    pooled_counts: Counter[str] = Counter()
    sequence_trace: list[str] = []
    used_logprobs = False

    for pid in prompt_ids:
        spec = TOKEN_DIST_PROMPTS[pid]
        counts: Counter[str] = Counter()
        lp_dist: dict[str, float] | None = None

        for d in range(n_draws):
            rr = client.chat(
                model,
                spec["prompt"],
                max_tokens=6,
                temperature=1.0,
                logprobs=(d == 0),
                top_logprobs=(10 if d == 0 else None),
                purpose=f"token_dist:{pid}",
            )
            if d == 0:
                lp_dist = _extract_top_logprobs(rr)
                if lp_dist:
                    used_logprobs = True
            tok = _normalize_first_token(rr.get("text", ""))
            counts[tok] += 1
            pooled_counts[f"{pid}:{tok}"] += 1
            sequence_trace.append(f"{pid}:{tok}")

        total = sum(counts.values())
        emp_probs = {k: round(v / total, 4) for k, v in counts.most_common()} if total else {}
        per_prompt[pid] = {
            "counts": dict(counts),
            "empirical_probs": emp_probs,
            "logprobs_dist": lp_dist,
            "entropy_bits": round(
                -sum(p * math.log2(p) for p in emp_probs.values() if p > 0), 4
            ),
        }

    valid = len(sequence_trace) > 0 and all(
        "<empty>" not in per_prompt[pid]["counts"] or len(per_prompt[pid]["counts"]) > 1
        for pid in prompt_ids
    )
    verdict = "INFO_已记录单token分布指纹" if valid else "WARN_单token分布采样异常"
    return {
        "verdict": verdict,
        "valid": valid,
        "used_logprobs": used_logprobs,
        "draws_per_prompt": n_draws,
        "per_prompt": per_prompt,
        "pooled_counts": dict(pooled_counts),
        "sequence_trace": sequence_trace,
    }
