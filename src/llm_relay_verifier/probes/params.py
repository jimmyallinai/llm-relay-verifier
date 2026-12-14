"""Dimensions 4 & 5: Parameter passthrough (temp=0, max_tokens, stop) & SSE streaming."""

from __future__ import annotations

import difflib
from typing import Any

from .billing import estimate_tokens

TEMP0_Q = "用一句话解释什么是机器学习。"


def run_params_and_stream_probe(client: Any, model: str) -> dict[str, Any]:
    # 1. temperature=0 reproducibility (3 draws catch probabilistic mixed routing better than 2)
    draws = [
        client.chat(model, TEMP0_Q, max_tokens=120, temperature=0, purpose="temp0").get("text", "")
        for _ in range(3)
    ]
    sims = [
        difflib.SequenceMatcher(None, draws[i], draws[j]).ratio()
        for i in range(len(draws))
        for j in range(i + 1, len(draws))
    ]
    min_sim = min(sims) if sims else 0.0
    mean_sim = sum(sims) / len(sims) if sims else 0.0
    if min_sim >= 0.85:
        temp0_verdict = "PASS"
    elif min_sim >= 0.40:
        temp0_verdict = "WARN_复现一致性低"
    else:
        temp0_verdict = "FAIL_temp0未生效(两次差异过大)"

    # 2. SSE streaming telemetry
    if hasattr(client, "stream_chat"):
        sm = client.stream_chat(model, "请写一句描写春天的诗,只写诗句本身。", max_tokens=200)
    else:
        sm = {"error": "client does not support streaming"}
    if "error" in sm:
        stream_verdict = "WARN_流式不可用"
    elif sm.get("fake_stream_suspect"):
        stream_verdict = "WARN_疑似假流式(整包返回)"
    else:
        stream_verdict = "PASS"

    # 3. max_tokens truncation
    ms = client.chat(model, "请写一段至少200字的短文,主题是海洋。", max_tokens=5, purpose="maxtok")
    trunc_ok = ms.get("finish") in ("length", "max_tokens") or estimate_tokens(ms.get("text", ""))[0] <= 12
    maxtok_verdict = "PASS" if trunc_ok else "WARN_max_tokens疑似未生效"

    # 4. stop sequence
    st = client.chat(
        model,
        "从1开始逐个输出数字,用逗号分隔,一直数到20。",
        max_tokens=100,
        temperature=0,
        stop="5",
        purpose="stop",
    )
    stop_ok = "5" not in st.get("text", "") and bool(st.get("text"))
    stop_verdict = "PASS" if stop_ok else "WARN_stop序列疑似未生效"

    return {
        "temp0_verdict": temp0_verdict,
        "temp0_texts": draws,
        "temp0_sim": round(min_sim, 3),
        "temp0_mean_sim": round(mean_sim, 3),
        "stream_verdict": stream_verdict,
        "stream": {k: v for k, v in sm.items() if k != "text"} | {"text_head": sm.get("text", "")[:40]},
        "max_tokens_verdict": maxtok_verdict,
        "stop_seq_verdict": stop_verdict,
        "stop_text": st.get("text", ""),
    }
