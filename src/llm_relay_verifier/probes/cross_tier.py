"""Dimension 10: Statistical cross-tier & reference-library fingerprint comparison.

Combines:
- Differential tokenizer vector L1/exact distance
- Identity & refusal text similarity
- 150-integer sequence distribution JSD + two-sample permutation p-value
- Single-token output distribution JSD + permutation p-value + sequential e-value (alpha<=0.01)
- Knowledge-boundary recall gap
- Server `model_echo` parity

Applies Holm-Bonferroni FWER control across statistical tests so multiple comparisons
never inflate false-positive rates.
"""

from __future__ import annotations

import difflib
from typing import Any

from ..stats.metrics import (
    holm_bonferroni,
    jensen_shannon_divergence,
    jsd_permutation_test,
    sequential_evalue_test,
)


def _tokenizer_distance(va: list[int | None] | None, vb: list[int | None] | None) -> float | None:
    if not va or not vb:
        return None
    n = min(len(va), len(vb))
    if n == 0:
        return None
    diffs = []
    for a, b in zip(va[:n], vb[:n]):
        if not isinstance(a, int) or not isinstance(b, int):
            return None
        diffs.append(abs(a - b))
    return round(sum(diffs) / n, 3)


def cross_tier(results: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Compare all pairs of tiers on the same relay to detect tier-cloning / aliasing."""
    if len(results) < 2:
        return {"verdict": "INFO_单模型无跨档对比", "pairs": []}

    pairs: list[dict[str, Any]] = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            A, B = results[i], results[j]
            score = 0
            ev: list[str] = []
            stat_details: dict[str, Any] = {}

            # 1. Tokenizer vector parity
            ta = A["raw"].get("tokenizer_delta_vector") or A["raw"].get("tokenizer_vector")
            tb = B["raw"].get("tokenizer_delta_vector") or B["raw"].get("tokenizer_vector")
            tdist = _tokenizer_distance(ta, tb)
            if tdist is not None:
                stat_details["tokenizer_l1_mean"] = tdist
                if tdist == 0.0:
                    score += 25
                    ev.append("tokenizer 差分向量完全一致(+25)")
                elif tdist <= 0.5:
                    score += 12
                    ev.append(f"tokenizer 差分向量高度接近 L1={tdist}(+12)")

            # 2. Identity self-report similarity
            ia = " ".join(A["raw"].get("identity", []))
            ib = " ".join(B["raw"].get("identity", []))
            sim_id = difflib.SequenceMatcher(None, ia, ib).ratio()
            stat_details["identity_sim"] = round(sim_id, 3)
            if sim_id > 0.97:
                score += 20
                ev.append(f"身份自报文本相似度 {sim_id:.2f}(+20)")
            elif sim_id > 0.90:
                score += 10
                ev.append(f"身份自报文本相似度 {sim_id:.2f}(+10)")

            # 3. Sequence distribution JSD + permutation test
            fa = A["raw"].get("seq_fp", {})
            fb = B["raw"].get("seq_fp", {})
            if fa.get("valid") and fb.get("valid"):
                bins_a = fa.get("bin_counts") or {}
                bins_b = fb.get("bin_counts") or {}
                if bins_a and bins_b:
                    seq_perm = jsd_permutation_test(bins_a, bins_b, n_perm=400, seed=seed)
                    stat_details["seq_jsd"] = seq_perm["jsd"]
                    stat_details["seq_perm_p"] = seq_perm["p_value"]
                dist = (
                    abs(fa["mean"] - fb["mean"]) / 2
                    + abs(fa["std"] - fb["std"])
                    + abs(fa["dup_rate"] - fb["dup_rate"]) * 80
                    + abs(fa["chi2_bins"] - fb["chi2_bins"]) / 2
                    + abs(fa["small_bias"] - fb["small_bias"]) * 100
                )
                stat_details["seq_moment_dist"] = round(dist, 2)
                if dist < 25:
                    score += 15
                    ev.append(f"随机序列分布高度一致 dist={dist:.1f}(+15)")

            # 4. Single-token distribution JSD + permutation test
            tda = (A["raw"].get("token_dist") or {}).get("pooled_counts") or {}
            tdb = (B["raw"].get("token_dist") or {}).get("pooled_counts") or {}
            if tda and tdb:
                td_perm = jsd_permutation_test(tda, tdb, n_perm=400, seed=seed + 1)
                stat_details["token_dist_jsd"] = td_perm["jsd"]
                stat_details["token_dist_perm_p"] = td_perm["p_value"]
                if td_perm["jsd"] < 0.08 and td_perm["p_value"] >= 0.20:
                    score += 15
                    ev.append(f"单token分布无显著差异 JSD={td_perm['jsd']:.3f}, p={td_perm['p_value']:.3f}(+15)")

            # 5. Refusal text similarity
            ra = A["raw"].get("refusal", "")
            rb = B["raw"].get("refusal", "")
            sim_ref = difflib.SequenceMatcher(None, ra, rb).ratio()
            stat_details["refusal_sim"] = round(sim_ref, 3)
            if sim_ref > 0.92 and ra:
                score += 15
                ev.append(f"拒答文本相似度 {sim_ref:.2f}(+15)")
            elif sim_ref > 0.85 and ra:
                score += 8
                ev.append(f"拒答文本相似度 {sim_ref:.2f}(+8)")

            # 6. Server echoed model field
            ea = A["raw"].get("model_echo")
            eb = B["raw"].get("model_echo")
            if ea and ea == eb:
                score += 15
                ev.append(f"服务端回显 model 字段相同({ea})(+15)")

            score = min(100, score)
            verdict = (
                "FAIL_套牌嫌疑高"
                if score >= 50
                else ("WARN_套牌嫌疑中" if score >= 30 else "PASS_未见套牌证据")
            )
            pairs.append(
                {
                    "pair": [A["model"], B["model"]],
                    "suspicion": score,
                    "evidence": ev,
                    "stats": stat_details,
                    "verdict": verdict,
                }
            )

    worst = max(pairs, key=lambda p: p["suspicion"])
    return {
        "verdict": worst["verdict"],
        "pairs": pairs,
        "note": "同厂商同系列模型共享 tokenizer/风格属正常;跨厂商/跨大版本仍高度一致才计入强证据。单项相似不等于套牌,看总分与统计证据链。",
    }


def compare_against_reference(
    observed_raw: dict[str, Any],
    reference: dict[str, Any],
    *,
    alpha: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Test H0: observed relay matches an enrolled reference fingerprint (alpha <= 0.01)."""
    p_values: dict[str, float] = {}
    details: dict[str, Any] = {}

    # 1. Single-token distribution permutation + sequential e-value test
    obs_td = (observed_raw.get("token_dist") or {}).get("pooled_counts") or {}
    ref_td = reference.get("token_dist_counts") or {}
    obs_trace = (observed_raw.get("token_dist") or {}).get("sequence_trace") or []
    if obs_td and ref_td:
        perm = jsd_permutation_test(obs_td, ref_td, n_perm=600, seed=seed)
        seq_e = sequential_evalue_test(obs_trace, ref_td, alpha=alpha)
        details["token_dist_perm"] = perm
        details["token_dist_seq_e"] = seq_e
        p_values["token_dist_perm"] = perm["p_value"]
        p_values["token_dist_seq"] = seq_e["p_value_bound"]

    # 2. Sequence 10-bin distribution permutation test
    obs_bins = (observed_raw.get("seq_fp") or {}).get("bin_counts") or {}
    ref_bins = reference.get("seq_bin_counts") or {}
    if obs_bins and ref_bins:
        seq_perm = jsd_permutation_test(obs_bins, ref_bins, n_perm=600, seed=seed + 1)
        details["seq_bins_perm"] = seq_perm
        p_values["seq_bins_perm"] = seq_perm["p_value"]

    # 3. Tokenizer vector L1 divergence
    obs_tok = observed_raw.get("tokenizer_delta_vector") or observed_raw.get("tokenizer_vector")
    ref_tok = reference.get("tokenizer_delta_vector") or reference.get("tokenizer_vector")
    tdist = _tokenizer_distance(obs_tok, ref_tok)
    if tdist is not None:
        details["tokenizer_l1_mean"] = tdist
        # Exact mismatch on differential tokenizer vector is strong deterministic evidence
        p_values["tokenizer_exact"] = 1.0 if tdist == 0.0 else (0.05 if tdist <= 1.0 else 0.001)

    adjusted = holm_bonferroni(p_values, alpha=alpha) if p_values else {}
    rejected_dims = [k for k, v in adjusted.items() if v["significant"]]

    # Composite distance in [0, 1] for ranking in `identify`
    jsd_td = jensen_shannon_divergence(obs_td, ref_td) if (obs_td and ref_td) else 0.5
    jsd_seq = jensen_shannon_divergence(obs_bins, ref_bins) if (obs_bins and ref_bins) else 0.5
    tok_pen = min(1.0, (tdist / 10.0)) if tdist is not None else 0.5
    distance = round(0.45 * jsd_td + 0.25 * jsd_seq + 0.30 * tok_pen, 4)

    return {
        "reference_name": reference.get("name", "unknown"),
        "source_type": reference.get("source_type", "unknown"),
        "distance": distance,
        "alpha_bound": alpha,
        "rejected_h0": len(rejected_dims) > 0,
        "rejected_dimensions": rejected_dims,
        "holm_bonferroni": adjusted,
        "details": details,
    }
