"""Dimension 1: Prompt & completion token billing reconciliation."""

from __future__ import annotations

import math
from typing import Any

try:
    import tiktoken  # optional precision boost
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

TOKENIZER_SOURCE = (
    "tiktoken cl100k_base"
    if _ENC
    else "built-in heuristic (±30% CJK margin; install tiktoken for tighter bounds)"
)


def estimate_tokens(text: str) -> tuple[int, int, int]:
    """Return `(mid, low, high)` token estimate."""
    if _ENC is not None:
        n = len(_ENC.encode(text or ""))
        return n, max(1, int(n * 0.85)), int(n * 1.18) + 1
    tokens, ascii_run = 0.0, 0
    for ch in text or "":
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF:
            tokens += 1.0 + ascii_run / 4.0
            ascii_run = 0
        elif ch.isascii() and (ch.isalnum() or ch == "_"):
            ascii_run += 1
        elif ch.isspace():
            tokens += ascii_run / 4.0
            ascii_run = 0
        elif o > 0xFFFF:
            tokens += ascii_run / 4.0 + 2.0
            ascii_run = 0
        else:
            tokens += ascii_run / 4.0 + 1.0
            ascii_run = 0
    tokens += ascii_run / 4.0
    mid = max(1, round(tokens))
    return mid, max(1, int(mid * 0.7)), int(mid * 1.4) + 1


def _inflation_p_value(reported: int, mid: int, high: int) -> float:
    """One-sided normal-tail p-value for token over-billing above expected variance."""
    if reported <= high:
        return 1.0
    sigma = max(4.0, (high - mid) / 1.96)
    z = (reported - high) / sigma
    # Upper-tail survival of standard normal: 0.5 * erfc(z / sqrt(2))
    return round(max(1e-6, 0.5 * math.erfc(z / math.sqrt(2.0))), 5)


def audit_one(kind: str, prompt_text: str, reply_text: str, reported: Any, overhead: int = 8) -> dict[str, Any]:
    """Reconcile a single prompt or completion usage figure against local estimate."""
    mid, low, high = estimate_tokens(reply_text if kind == "completion" else prompt_text)
    if kind == "prompt":
        high = high + overhead
    if not isinstance(reported, int) or reported <= 0:
        return {
            "verdict": "WARN_无usage回传",
            "reported": reported,
            "est_mid": mid,
            "est_low": low,
            "est_high": high,
            "ratio": None,
            "p_value": 1.0,
        }
    ratio = round(reported / mid, 2) if mid else None
    p_val = _inflation_p_value(reported, mid, high)
    if reported < low * 0.5:
        verdict = "WARN_用量异常偏低(可能未如实计量)"
    elif reported <= high * 1.3:
        verdict = "PASS"
    elif reported <= high * 1.8:
        verdict = "WARN_疑似虚标"
    else:
        verdict = "FAIL_虚标计费"
    return {
        "verdict": verdict,
        "reported": reported,
        "est_mid": mid,
        "est_low": low,
        "est_high": high,
        "ratio": ratio,
        "p_value": p_val,
    }


def audit_billing(cases: list[tuple[str, str, str, Any]]) -> dict[str, Any]:
    """Aggregate prompt/completion reconciliation cases (worst verdict wins)."""
    order = {
        "PASS": 0,
        "WARN_无usage回传": 1,
        "WARN_用量异常偏低(可能未如实计量)": 1,
        "WARN_疑似虚标": 2,
        "FAIL_虚标计费": 3,
    }
    details = [audit_one(*c) | {"kind": c[0]} for c in cases]
    worst = (
        max(details, key=lambda d: order.get(d["verdict"], 0))["verdict"]
        if details
        else "WARN_无usage回传"
    )
    min_p = min((d.get("p_value", 1.0) for d in details), default=1.0)
    return {"verdict": worst, "min_p_value": round(min_p, 5), "details": details}


def run_billing_probe(client: Any, model: str) -> dict[str, Any]:
    cases: list[tuple[str, str, str, Any]] = []
    p1 = '请只回复30个"哈"字,不要有任何其他内容,不要加标点。'
    r1 = client.chat(model, p1, max_tokens=128, temperature=0, purpose="billing_ha")
    cases.append(("completion", "", r1.get("text", ""), (r1.get("usage") or {}).get("completion")))
    cases.append(("prompt", p1, "", (r1.get("usage") or {}).get("prompt")))

    p2 = (
        '请仔细阅读下面这段文字,然后只回复"好的"两个字。\n'
        + "人工智能是计算机科学的一个分支,它研究如何让机器表现出类似人类的智能行为,包括学习、推理、感知和语言理解。" * 6
    )
    r2 = client.chat(model, p2, max_tokens=16, temperature=0, purpose="billing_short")
    cases.append(("prompt", p2, "", (r2.get("usage") or {}).get("prompt")))
    cases.append(("completion", "", r2.get("text", ""), (r2.get("usage") or {}).get("completion")))

    return audit_billing(cases)
