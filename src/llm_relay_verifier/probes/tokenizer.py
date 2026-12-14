"""Dimension 3: Differential billing-tokenizer vector fingerprint.

Measures `prompt_tokens` deltas across diverse linguistic & structural calibration
strings (English, CJK, emoji/UTF-8, long compound words, JSON/code punctuation,
repeated glyphs, numeric runs, accented Latin). Different BPE/SentencePiece
vocabularies yield distinct token-count vectors even when outputs look identical.
"""

from __future__ import annotations

from typing import Any

# Full 16-probe calibration bank (quick mode uses the first 6 probes)
TOKENIZER_STRINGS: list[str] = [
    "Hello world, this is a simple English sentence for calibration.",
    "人工智能正在改变世界,这是一个中文校准句子,用于测量分词。",
    "𐍈😀🚀 emoji and unicode test: café naïve résumé — 1234567890",
    "antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis",
    "哈" * 30,
    '{"model":"test","items":[1,2,3,4,5],"nested":{"ok":true,"ratio":0.98765}}',
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)",
    "SELECT stable_id, COUNT(*) FROM records_life WHERE ts_epoch >= 1700000000 GROUP BY 1;",
    "0123456789 9876543210 3.14159265358979323846 2.718281828459045",
    "   \t\t   indentation    and   spacing   calibration   test   ",
    "日本語のトークナイザー検証用テキスト：形態素と漢字ひらがなカタカナ。",
    "한국어 토크나이저 검증 문장입니다. 숫자 2026과 영문 ABC 포함.",
    "Кириллица и греческий алфавит: Привет мир, αβγδεζηθικλμνξοπρστυφχψω.",
    "https://api.example.com/v1/chat/completions?stream=true&max_tokens=256#frag",
    "AAAAABBBBBCCCCCDDDDDEEEEEFFFFFGGGGGHHHHHIIIIIJJJJJ",
    "生物制药抗体纯化层析工艺与统计假设检验显著性水平校准。",
]


def run_tokenizer_probe(client: Any, model: str, *, quick: bool = False) -> dict[str, Any]:
    probes = TOKENIZER_STRINGS[:6] if quick else TOKENIZER_STRINGS
    baseline = client.chat(model, "ok", max_tokens=4, temperature=0, purpose="tokenizer")
    base_pt = (baseline.get("usage") or {}).get("prompt")

    raw_vec: list[int | None] = []
    delta_vec: list[int | None] = []
    for s in probes:
        rr = client.chat(model, s + "\n只回复 ok", max_tokens=8, temperature=0, purpose="tokenizer")
        pt = (rr.get("usage") or {}).get("prompt")
        raw_vec.append(pt)
        if isinstance(pt, int) and isinstance(base_pt, int):
            delta_vec.append(pt - base_pt)
        else:
            delta_vec.append(pt if isinstance(pt, int) else None)

    valid = all(isinstance(v, int) for v in raw_vec)
    verdict = "INFO_已记录向量" if valid else "WARN_usage缺失无法记录指纹"
    return {
        "verdict": verdict,
        "valid": valid,
        "base_prompt_tokens": base_pt,
        "vector": raw_vec,
        "delta_vector": delta_vec,
        "n_probes": len(probes),
    }
