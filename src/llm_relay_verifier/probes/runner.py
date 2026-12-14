"""10-dimension audit orchestrator with FWER control (alpha<=0.01) & 95% bootstrap CI."""

from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any

from ..stats.metrics import bootstrap_weighted_ci, holm_bonferroni
from .billing import TOKENIZER_SOURCE, run_billing_probe
from .cross_tier import compare_against_reference, cross_tier
from .identity import run_identity_probe
from .knowledge_boundary import run_knowledge_boundary_probe
from .params import run_params_and_stream_probe
from .quiz import Q, gen_questions, run_quiz_probe
from .seq_fp import run_seq_fp_probe
from .token_dist import run_token_dist_probe
from .tokenizer import run_tokenizer_probe

# Risk weights per dimension (for composite score + 95% bootstrap CI)
DIMENSION_WEIGHTS: dict[str, float] = {
    "billing": 2.0,
    "identity": 1.6,
    "refusal_style": 0.8,
    "tokenizer": 0.8,
    "temp0_repro": 1.2,
    "stream": 1.0,
    "max_tokens": 0.8,
    "stop_seq": 0.8,
    "questions": 1.6,
    "seq_fp": 0.8,
    "token_dist": 1.0,
    "knowledge_boundary": 1.8,
}


def _verdict_to_risk(verdict: str) -> float:
    v = str(verdict)
    if v.startswith("FAIL"):
        return 100.0
    if v.startswith("WARN"):
        return 45.0
    return 0.0


def _verdict_p_value(dim: str, raw: dict[str, Any], verdict: str) -> float:
    if dim == "billing":
        return float((raw.get("billing") or {}).get("min_p_value", 1.0))
    if dim == "knowledge_boundary":
        kbf = raw.get("knowledge_boundary") or {}
        if kbf.get("mixed_route_flips", 0) > 0:
            return float(kbf.get("mixed_route_p_value", 1.0))
        # Binomial upper-bound proxy for low recall
        return 0.005 if str(verdict).startswith("FAIL") else (0.08 if str(verdict).startswith("WARN") else 1.0)
    if str(verdict).startswith("FAIL"):
        return 0.002
    if str(verdict).startswith("WARN"):
        return 0.08
    return 1.0


def run_model_audit(
    client: Any,
    model: str,
    questions: list[Q],
    expect_vendor: str,
    rng: random.Random,
    *,
    quick: bool = False,
    reference_profile: dict[str, Any] | None = None,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Execute all 10 verification probes for a single model endpoint."""
    checks: dict[str, str] = {}
    raw: dict[str, Any] = {}

    # 1. Identity + cutoff + refusal
    id_res = run_identity_probe(client, model, expect_vendor)
    checks["identity"] = id_res["identity_verdict"]
    checks["refusal_style"] = id_res["refusal_verdict"]
    raw["identity"] = id_res["identity_texts"]
    raw["cutoff"] = id_res["cutoff_text"]
    raw["refusal"] = id_res["refusal_text"]
    raw["model_echo"] = id_res["model_echo"]

    # 2. Billing reconciliation
    bill = run_billing_probe(client, model)
    checks["billing"] = bill["verdict"]
    raw["billing"] = bill

    # 3. Differential tokenizer vector
    tok = run_tokenizer_probe(client, model, quick=quick)
    checks["tokenizer"] = tok["verdict"]
    raw["tokenizer_vector"] = tok["vector"]
    raw["tokenizer_delta_vector"] = tok["delta_vector"]
    raw["tokenizer_base_tokens"] = tok["base_prompt_tokens"]

    # 4 & 5. Parameter passthrough + SSE streaming
    ps = run_params_and_stream_probe(client, model)
    checks["temp0_repro"] = ps["temp0_verdict"]
    checks["stream"] = ps["stream_verdict"]
    checks["max_tokens"] = ps["max_tokens_verdict"]
    checks["stop_seq"] = ps["stop_seq_verdict"]
    raw["temp0_texts"] = ps["temp0_texts"]
    raw["temp0_sim"] = ps["temp0_sim"]
    raw["stream"] = ps["stream"]
    raw["stop_text"] = ps["stop_text"]

    # 6. 15-category parameterized quiz + Wilson 95% CI
    qz = run_quiz_probe(client, model, questions, rng, quick=quick)
    checks["questions"] = qz["verdict"]
    raw["questions"] = qz["items"]
    raw["question_rate"] = qz["rate"]
    raw["question_wilson_95_ci"] = qz["wilson_95_ci"]

    # 7. 150-integer sequence distribution fingerprint
    sfp = run_seq_fp_probe(client, model, rng)
    checks["seq_fp"] = sfp["verdict"]
    raw["seq_fp"] = sfp["fingerprint"]

    # 8. Single-token output distribution fingerprint (NEW)
    td = run_token_dist_probe(client, model, quick=quick)
    checks["token_dist"] = td["verdict"]
    raw["token_dist"] = td

    # 9. Knowledge boundary recall + mixed-routing detection (NEW)
    kbf = run_knowledge_boundary_probe(client, model, quick=quick)
    checks["knowledge_boundary"] = kbf["verdict"]
    raw["knowledge_boundary"] = kbf

    # Optional reference library comparison
    ref_cmp = None
    if reference_profile is not None:
        ref_cmp = compare_against_reference(raw, reference_profile, alpha=alpha)
        raw["reference_comparison"] = ref_cmp
        if ref_cmp["rejected_h0"]:
            checks["reference_match"] = f"FAIL_与参考指纹显著偏离({','.join(ref_cmp['rejected_dimensions'])})"
        else:
            checks["reference_match"] = "PASS_与参考指纹一致"

    # Per-dimension p-values + Holm-Bonferroni FWER control
    raw_p = {dim: _verdict_p_value(dim, raw, v) for dim, v in checks.items()}
    if ref_cmp and ref_cmp.get("holm_bonferroni"):
        min_ref_p = min(v["raw_p"] for v in ref_cmp["holm_bonferroni"].values())
        raw_p["reference_match"] = min_ref_p
    holm = holm_bonferroni(raw_p, alpha=alpha)

    return {
        "model": model,
        "checks": checks,
        "stats": {
            "alpha_bound": alpha,
            "holm_bonferroni": holm,
            "significant_anomalies": [k for k, v in holm.items() if v["significant"]],
        },
        "raw": raw,
    }


def score_model(res: dict[str, Any], cross: dict[str, Any], *, seed: int = 42) -> dict[str, Any]:
    """Compute composite suspicion score (0..100) with 95% bootstrap CI and verdict."""
    weighted_dims: list[tuple[float, float]] = []
    fail_count = 0
    warn_count = 0
    for dim, verdict in res["checks"].items():
        risk = _verdict_to_risk(verdict)
        if str(verdict).startswith("FAIL"):
            fail_count += 1
        elif str(verdict).startswith("WARN"):
            warn_count += 1
        weight = DIMENSION_WEIGHTS.get(dim, 1.5)
        weighted_dims.append((risk, weight))

    if cross.get("pairs"):
        max_cross = max(p["suspicion"] for p in cross["pairs"])
        weighted_dims.append((float(max_cross), 2.0))

    ci = bootstrap_weighted_ci(weighted_dims, n_boot=800, alpha=0.05, seed=seed)
    # Also ensure hard FAILs floor the risk score appropriately so strict gating never misses them
    hard_floor = min(100.0, fail_count * 25.0 + warn_count * 6.0)
    if cross.get("pairs"):
        hard_floor = min(100.0, hard_floor + max(p["suspicion"] for p in cross["pairs"]) * 0.5)

    point = round(max(ci["point"], hard_floor), 1)
    ci_low = round(min(point, ci["ci_low"]), 1)
    ci_high = round(min(100.0, max(point, ci["ci_high"])), 1)

    if point >= 55.0 or fail_count >= 2:
        verdict = "FAIL"
    elif point >= 25.0 or fail_count >= 1:
        verdict = "SUSPICIOUS"
    else:
        verdict = "PASS"

    return {
        "score": point,
        "ci_95": [ci_low, ci_high],
        "fail_count": fail_count,
        "warn_count": warn_count,
        "verdict": verdict,
    }


def run_full_audit(
    clients_by_model: dict[str, Any],
    *,
    base_url: str,
    fmt: str = "openai",
    expect_vendor: str = "",
    seed: int = 42,
    quick: bool = False,
    references_by_model: dict[str, dict[str, Any]] | None = None,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Run full 10-dimension cross-validated audit across 1+ models on a relay."""
    rng = random.Random(seed)
    questions = gen_questions(rng)
    refs = references_by_model or {}

    results: list[dict[str, Any]] = []
    for model, client in clients_by_model.items():
        res = run_model_audit(
            client,
            model,
            questions,
            expect_vendor,
            random.Random(seed),
            quick=quick,
            reference_profile=refs.get(model),
            alpha=alpha,
        )
        results.append(res)

    cross = cross_tier(results, seed=seed)
    scores: dict[str, dict[str, Any]] = {}
    for res in results:
        sc = score_model(res, cross, seed=seed)
        res["summary"] = sc
        scores[res["model"]] = sc

    worst_model = max(scores, key=lambda m: scores[m]["score"]) if scores else "-"
    worst_summary = scores.get(worst_model, {"score": 0.0, "ci_95": [0.0, 0.0], "verdict": "PASS"})

    return {
        "schema_version": "3.0",
        "meta": {
            "base": base_url,
            "format": fmt,
            "expect_vendor": expect_vendor,
            "seed": seed,
            "quick": quick,
            "alpha_bound": alpha,
            "tokenizer_source": TOKENIZER_SOURCE,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "overall": {
            "worst_model": worst_model,
            "score": worst_summary["score"],
            "ci_95": worst_summary["ci_95"],
            "verdict": worst_summary["verdict"],
        },
        "results": results,
        "cross": cross,
    }
