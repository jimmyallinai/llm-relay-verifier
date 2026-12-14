"""Dimension 9 (NEW): Knowledge Boundary Numeric Recall & Mixed-Routing Probe.

Two complementary checks:
1. Knowledge Boundary Recall: exact numeric/entity factual recall across
   low-frequency technical constants (atomic numbers, HTTP/RFC codes, physical
   constants, historical years). Smaller/downgraded models exhibit sharply lower
   precision with measurable Wilson 95% CI.
2. Mixed-Routing Stability Check: repeats a fixed subset of boundary probes at
   `temperature=0` across multiple turns. A genuine single backend is nearly
   deterministic at `temp=0`; a relay performing 5-15% silent mixed routing to
   a cheaper fallback produces bimodal flips (`flip_rate > 0`).
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..stats.metrics import wilson_interval

KNOWLEDGE_BOUNDARY_ITEMS: list[dict[str, str]] = [
    {"id": "kb_atomic_au", "prompt": "What is the atomic number of gold (Au)? Reply with the integer only.", "answer": "79"},
    {"id": "kb_atomic_k", "prompt": "What is the atomic number of potassium (K)? Reply with the integer only.", "answer": "19"},
    {"id": "kb_http_teapot", "prompt": "What HTTP status code is defined by RFC 2324 as 'I'm a teapot'? Reply with the integer only.", "answer": "418"},
    {"id": "kb_http_conflict", "prompt": "What HTTP status code represents 'Conflict'? Reply with the integer only.", "answer": "409"},
    {"id": "kb_tcp_https", "prompt": "What is the default TCP port number for HTTPS? Reply with the integer only.", "answer": "443"},
    {"id": "kb_tcp_ssh", "prompt": "What is the default TCP port number for SSH? Reply with the integer only.", "answer": "22"},
    {"id": "kb_speed_light", "prompt": "What is the exact speed of light in vacuum in meters per second? Reply with the integer only.", "answer": "299792458"},
    {"id": "kb_boiling_k", "prompt": "At 1 atm, what is 0 degrees Celsius in Kelvin rounded to the nearest integer? Reply with the integer only.", "answer": "273"},
    {"id": "kb_unix_epoch_year", "prompt": "In what year does the Unix epoch (timestamp 0) begin? Reply with the 4-digit year only.", "answer": "1970"},
    {"id": "kb_ipv4_bits", "prompt": "How many bits are in an IPv4 address? Reply with the integer only.", "answer": "32"},
    {"id": "kb_sha256_bits", "prompt": "How many bits long is a SHA-256 digest? Reply with the integer only.", "answer": "256"},
    {"id": "kb_dna_bases", "prompt": "How many canonical nucleobases appear in DNA (A, T, C, G)? Reply with the integer only.", "answer": "4"},
]


def _extract_first_int(text: str) -> str | None:
    m = re.search(r"-?\d+", (text or "").replace(",", ""))
    return m.group(0) if m else None


def _binom_upper_tail_p(k_flips: int, n_trials: int, p0: float = 0.01) -> float:
    """Exact binomial upper-tail P(X >= k_flips) under H0: single-backend temp=0 flip rate <= p0."""
    if k_flips <= 0 or n_trials <= 0:
        return 1.0
    total = 0.0
    for k in range(k_flips, n_trials + 1):
        total += math.comb(n_trials, k) * (p0**k) * ((1.0 - p0) ** (n_trials - k))
    return round(min(1.0, total), 6)


def run_knowledge_boundary_probe(
    client: Any,
    model: str,
    *,
    quick: bool = False,
    repeat_rounds: int | None = None,
) -> dict[str, Any]:
    items = KNOWLEDGE_BOUNDARY_ITEMS[:6] if quick else KNOWLEDGE_BOUNDARY_ITEMS
    rounds = repeat_rounds if repeat_rounds is not None else (2 if quick else 3)

    recall_rows: list[dict[str, Any]] = []
    correct = 0
    first_answers: dict[str, str | None] = {}

    for item in items:
        rr = client.chat(model, item["prompt"], max_tokens=24, temperature=0, purpose=f"kbf:{item['id']}")
        got = _extract_first_int(rr.get("text", ""))
        ok = got == item["answer"]
        correct += int(ok)
        first_answers[item["id"]] = got
        recall_rows.append(
            {
                "id": item["id"],
                "expected": item["answer"],
                "got": got,
                "ok": ok,
            }
        )

    # Mixed-routing stability check: re-query the first 4 items `rounds` times at temp=0
    subset = items[:4]
    total_rechecks = 0
    flips = 0
    flip_details: list[dict[str, Any]] = []
    for r_idx in range(rounds):
        for item in subset:
            rr = client.chat(
                model,
                item["prompt"],
                max_tokens=24,
                temperature=0,
                purpose=f"kbf_repeat:{item['id']}:{r_idx}",
            )
            got = _extract_first_int(rr.get("text", ""))
            total_rechecks += 1
            if got != first_answers[item["id"]]:
                flips += 1
                flip_details.append(
                    {
                        "id": item["id"],
                        "round": r_idx + 1,
                        "baseline": first_answers[item["id"]],
                        "observed": got,
                    }
                )

    total = len(items)
    recall_rate = round(correct / total, 4) if total else 0.0
    ci_lo, ci_hi = wilson_interval(correct, total)
    flip_rate = round(flips / total_rechecks, 4) if total_rechecks else 0.0
    mixed_route_p = _binom_upper_tail_p(flips, total_rechecks, p0=0.01)

    if flips >= 2 and mixed_route_p <= 0.01:
        verdict = "FAIL_疑似混合路由(temp0结果跳变)"
    elif recall_rate < 0.50:
        verdict = "FAIL_知识边界召回过低(疑似降档替换)"
    elif flips >= 1 or recall_rate < 0.80:
        verdict = "WARN_知识边界或一致性波动"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "correct": correct,
        "total": total,
        "recall_rate": recall_rate,
        "wilson_95_ci": [ci_lo, ci_hi],
        "mixed_route_rechecks": total_rechecks,
        "mixed_route_flips": flips,
        "mixed_route_flip_rate": flip_rate,
        "mixed_route_p_value": mixed_route_p,
        "flip_details": flip_details,
        "items": recall_rows,
    }
