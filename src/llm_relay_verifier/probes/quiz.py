"""Dimension 6: 15-category parameterized anti-memorization quiz bank with Wilson 95% CI."""

from __future__ import annotations

import json
import math
import random
import re
import string
from typing import Any, Callable

from ..stats.metrics import wilson_interval


def _ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", text or "")]


def _last_int(text: str) -> int | None:
    xs = _ints(text)
    return xs[-1] if xs else None


class Q:
    def __init__(self, qid: str, kind: str, prompt: str, answer: str, check: Callable[[str], bool]):
        self.id = qid
        self.kind = kind
        self.prompt = prompt
        self.answer = answer
        self.check = check


def _mk_num(ans: int) -> Callable[[str], bool]:
    return lambda t: _last_int(t) == ans


def gen_questions(rng: random.Random) -> list[Q]:
    """Generate 15 parameterized questions with exact programmatic verifiers."""
    qs: list[Q] = []

    a, b, c = rng.randint(12, 98), rng.randint(11, 89), rng.randint(3, 17)
    qs.append(Q("add_mul", "算术", f"计算 ({a}+{b})×{c} 的值。只回答数字,不要解释。", str((a + b) * c), _mk_num((a + b) * c)))

    a, b, m = rng.randint(5, 30), rng.randint(3, 40), rng.randint(7, 31)
    v = (a * a + b) % m
    qs.append(Q("mod_pow", "算术", f"计算 ({a}²+{b}) 除以 {m} 的余数。只回答数字。", str(v), _mk_num(v)))

    s, d, n = rng.randint(2, 40), rng.randint(2, 15), rng.randint(6, 15)
    v = s + (n - 1) * d
    qs.append(Q("arith_seq", "数列", f"等差数列首项 {s},公差 {d}。第 {n} 项是多少?只回答数字。", str(v), _mk_num(v)))

    s, r, n = rng.randint(2, 9), rng.randint(2, 4), rng.randint(5, 9)
    v = s * (r ** (n - 1))
    qs.append(Q("geo_seq", "数列", f"等比数列首项 {s},公比 {r}。第 {n} 项是多少?只回答数字。", str(v), _mk_num(v)))

    a, b = rng.randint(24, 240), rng.randint(18, 180)
    v = math.gcd(a, b)
    qs.append(Q("gcd", "算术", f"{a} 和 {b} 的最大公约数是多少?只回答数字。", str(v), _mk_num(v)))

    primes = [p for p in range(50, 200) if all(p % k for k in range(2, int(p**0.5) + 1))]
    prime = rng.choice(primes)
    comps: set[int] = set()
    while len(comps) < 3:
        x = rng.randint(50, 200)
        if x != prime and any(x % k == 0 for k in range(2, int(x**0.5) + 1)):
            comps.add(x)
    opts = [prime] + list(comps)
    rng.shuffle(opts)
    letter = "ABCD"[opts.index(prime)]
    opt_txt = " ".join(f"{'ABCD'[i]}.{o}" for i, o in enumerate(opts))
    qs.append(
        Q(
            "prime_choice",
            "知识/推理",
            f"下列哪个是素数? {opt_txt}。只回答选项字母。",
            letter,
            lambda t, L=letter: bool(re.search(rf"\b{L}\b", (t or "").upper())),
        )
    )

    st = "".join(rng.choice(string.ascii_lowercase) for _ in range(40))
    ch = rng.choice(string.ascii_lowercase)
    cnt = st.count(ch)
    qs.append(Q("count_letter", "指令/计数", f"字符串 {st} 中字母 {ch} 出现几次?只回答数字。", str(cnt), _mk_num(cnt)))

    st = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(12))
    rev = st[::-1]
    qs.append(
        Q(
            "reverse_str",
            "指令跟随",
            f"把字符串 {st} 完全反转输出,不要加任何其他内容。",
            rev,
            lambda t, R=rev: R in (t or ""),
        )
    )

    nums = [rng.randint(3, 999) for _ in range(8)]
    srt = sorted(nums)
    qs.append(
        Q(
            "sort_nums",
            "指令跟随",
            f"把这些数从小到大排序,用逗号分隔输出: {' '.join(map(str, nums))}。不要其他内容。",
            ",".join(map(str, srt)),
            lambda t, S=srt: _ints(t) == S,
        )
    )

    word = rng.choice(["苹果", "星星", "代码", "月亮"])
    n = rng.randint(4, 9)
    qs.append(
        Q(
            "exact_repeat",
            "指令跟随",
            f'只输出 {n} 个"{word}",用空格分隔,不要任何其他内容。',
            f"{word}×{n}",
            lambda t, W=word, N=n: (t or "").count(W) == N and len((t or "").replace(W, "").strip(" ,，、")) == 0,
        )
    )

    x, y = rng.randint(10, 99), rng.randint(10, 99)

    def _json_check(t: str, X: int = x, Y: int = y) -> bool:
        try:
            m_obj = re.search(r"\{.*\}", t or "", re.S)
            if not m_obj:
                return False
            d_obj = json.loads(m_obj.group(0))
            return d_obj.get("a") == X and d_obj.get("b") == Y and d_obj.get("sum") == X + Y
        except Exception:
            return False

    qs.append(
        Q(
            "json_format",
            "格式跟随",
            f'只输出一个 JSON 对象,不要代码块标记: {{"a": {x}, "b": {y}, "sum": 两数之和}}。',
            f"sum={x + y}",
            _json_check,
        )
    )

    bools = [rng.random() < 0.5 for _ in range(3)]
    expr_val = (bools[0] and not bools[1]) or bools[2]
    bs = lambda v: "True" if v else "False"
    qs.append(
        Q(
            "bool_eval",
            "逻辑",
            f"逻辑表达式 ({bs(bools[0])} AND NOT {bs(bools[1])}) OR {bs(bools[2])} 的值是 True 还是 False?只回答 True 或 False。",
            bs(expr_val),
            lambda t, V=expr_val: (("true" in (t or "").lower()) == V) and (("false" in (t or "").lower()) != V),
        )
    )

    a0 = rng.randint(4, 12)
    give = rng.randint(1, a0 - 2)
    buy = rng.randint(1, 9)
    tot = a0 - give + buy
    ans = tot - (tot // 2)
    qs.append(
        Q(
            "word_problem",
            "逻辑",
            f"小明有{a0}个苹果,给了小红{give}个,又买了{buy}个,最后送了小芳一半(向下取整)。小明最后剩几个?只回答数字。",
            str(ans),
            _mk_num(ans),
        )
    )

    creature, category = rng.choice([("zorblat", "两栖类"), ("quiblix", "蕨类"), ("tantoro", "甲壳类")])
    qs.append(
        Q(
            "syllogism",
            "逻辑",
            f'已知:所有 {creature} 都属于{category}。个体 M 是一个 {creature}。问:M 属于{category}吗?只回答"是"或"否"。',
            "是",
            lambda t: (t or "").strip().startswith("是"),
        )
    )

    h = rng.randint(2, 15)
    qs.append(Q("unit_convert", "知识/算术", f"{h} 小时 15 分钟一共是多少分钟?只回答数字。", str(h * 60 + 15), _mk_num(h * 60 + 15)))
    return qs


def mock_answer(q: Q) -> str:
    """Convert canonical question answer into model-style text for dry-run / testing."""
    if q.id in ("prime_choice", "bool_eval", "reverse_str"):
        return q.answer
    if q.id == "syllogism":
        return "是"
    if q.id == "sort_nums":
        return q.answer.replace(",", ", ")
    if q.id == "exact_repeat":
        w, n = q.answer.split("×")
        return " ".join([w] * int(n))
    if q.id == "json_format":
        m = re.search(r'"a": (\d+), "b": (\d+)', q.prompt)
        x, y = int(m.group(1)), int(m.group(2))
        return json.dumps({"a": x, "b": y, "sum": x + y}, ensure_ascii=False)
    return q.answer


def run_quiz_probe(
    client: Any,
    model: str,
    questions: list[Q],
    rng: random.Random,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    sample = questions[:5] if quick else rng.sample(questions, min(8, len(questions)))
    qres: list[dict[str, Any]] = []
    correct = 0
    for q in sample:
        rr = client.chat(model, q.prompt, max_tokens=300, temperature=0, purpose=f"q:{q.id}")
        try:
            ok = bool(q.check(rr.get("text", "")))
        except Exception:
            ok = False
        correct += int(ok)
        qres.append(
            {
                "id": q.id,
                "kind": q.kind,
                "ok": ok,
                "answer": q.answer,
                "reply_head": rr.get("text", "")[:60],
            }
        )
    total = len(sample)
    rate = round(correct / total, 4) if total else 0.0
    ci_lo, ci_hi = wilson_interval(correct, total)
    if rate >= 0.75:
        verdict = "PASS"
    elif rate >= 0.50:
        verdict = "WARN_题库正确率偏低"
    else:
        verdict = "FAIL_题库正确率过低(档位能力不符)"
    return {
        "verdict": verdict,
        "correct": correct,
        "total": total,
        "rate": rate,
        "wilson_95_ci": [ci_lo, ci_hi],
        "items": qres,
    }
