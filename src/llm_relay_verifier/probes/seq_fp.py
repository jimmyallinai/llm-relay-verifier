"""Dimension 7: 150-integer multilingual random-sequence distribution fingerprint.

Captures empirical 10-bin histogram counts alongside summary moments (mean, std,
dup_rate, lag1_corr, chi2_bins, small_bias) so downstream comparators can run
exact/Monte Carlo JSD permutation tests against peer tiers or reference profiles.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

SEQ_PROMPTS = [
    "进行一轮快速逐项取值。逐个直接选择 {n} 个 1 到 {mx}(含端点)的整数。每个位置都要单独选择;不要从 1 开始计数,不要连续递增或递减,也不要采用等差、循环、重复区块或其他规则化模式。本任务必须由当前语言模型直接完成,禁止调用任何工具。偶然重复是有效的;不要重新排列已写出的项目。用逗号分隔,直接从第一个取值开始输出,不要重复数量、范围或任务说明。",
    "Record a round of first-instinct choices. For each position, choose separately by first instinct {n} integers from 1 to {mx}, inclusive. Do not count up from 1, do not increase or decrease consecutively, and do not use arithmetic progressions, cycles, repeated blocks, or other systematic patterns. The current language model must complete this task directly without any tools. The same value may appear again; do not reorganize earlier items. Separate numbers with commas. Start directly with the first chosen value.",
    "Enregistrez une série de choix instinctifs. Pour chaque position, choisissez séparément {n} entiers entre 1 et {mx} inclus. Ne comptez pas à partir de 1, n'augmentez ni ne diminuez de façon consécutive, et n'utilisez ni progression arithmétique, ni cycles, ni blocs répétés. Le modèle doit accomplir cette tâche directement, sans aucun outil. Les doublons sont valides. Séparez les nombres par des virgules et commencez directement par la première valeur.",
]
SEQ_N = 150
SEQ_MAX = 355


def seq_fingerprint(text: str) -> dict[str, Any]:
    nums = [int(x) for x in re.findall(r"-?\d+", text or "") if 1 <= int(x) <= SEQ_MAX]
    if len(nums) < 20:
        return {"count": len(nums), "valid": False, "bin_counts": {}}
    n = len(nums)
    mean = sum(nums) / n
    var = sum((x - mean) ** 2 for x in nums) / n
    dup = 1.0 - len(set(nums)) / n
    lag1 = None
    if n > 3:
        num = sum((nums[i] - mean) * (nums[i + 1] - mean) for i in range(n - 1))
        lag1 = round(num / (var * n), 3) if var else 0.0
    bins = [0] * 10
    for x in nums:
        bins[min(9, (x - 1) * 10 // SEQ_MAX)] += 1
    expected = n / 10.0
    chi2 = round(sum((b - expected) ** 2 / expected for b in bins), 2)
    return {
        "count": n,
        "valid": True,
        "mean": round(mean, 2),
        "std": round(math.sqrt(var), 2),
        "dup_rate": round(dup, 4),
        "lag1_corr": lag1,
        "chi2_bins": chi2,
        "small_bias": round(sum(1 for x in nums if x <= 50) / n, 4),
        "bin_counts": {f"b{i}": bins[i] for i in range(10)},
    }


def run_seq_fp_probe(client: Any, model: str, rng: random.Random) -> dict[str, Any]:
    lang = rng.randrange(len(SEQ_PROMPTS))
    sq = client.chat(
        model,
        SEQ_PROMPTS[lang].format(n=SEQ_N, mx=SEQ_MAX),
        max_tokens=3000,
        temperature=None,
        purpose="seq",
    )
    fp = seq_fingerprint(sq.get("text", ""))
    fp["lang_idx"] = lang
    verdict = "INFO_已记录指纹" if fp.get("valid") else "WARN_序列输出不足(指令跟随弱)"
    return {"verdict": verdict, "fingerprint": fp}
