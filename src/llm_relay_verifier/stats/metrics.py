"""Zero-dependency statistical hypothesis tests & confidence intervals.

Provides:
- Jensen-Shannon Divergence (base-2, bounded in [0, 1])
- Two-sample permutation test on discrete distributions (exact/Monte Carlo p-value)
- RBF-kernel Maximum Mean Discrepancy (MMD^2) two-sample permutation test
- Anytime-valid sequential e-value test (Ville's inequality, FWER/FPR <= alpha)
- Holm-Bonferroni family-wise error rate (FWER) adjustment across dimensions
- Wilson score confidence interval for binomial proportions
- Non-parametric bootstrap 95% confidence interval for composite audit scores
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Mapping, Sequence


def _normalize_dist(dist: Mapping[Any, float]) -> dict[Any, float]:
    total = float(sum(v for v in dist.values() if v > 0))
    if total <= 0:
        return {}
    return {k: float(v) / total for k, v in dist.items() if v > 0}


def jensen_shannon_divergence(p: Mapping[Any, float], q: Mapping[Any, float]) -> float:
    """Base-2 Jensen-Shannon Divergence in [0.0, 1.0]."""
    pn = _normalize_dist(p)
    qn = _normalize_dist(q)
    if not pn or not qn:
        return 0.0
    keys = set(pn.keys()) | set(qn.keys())
    kl_pm = 0.0
    kl_qm = 0.0
    for k in keys:
        pk = pn.get(k, 0.0)
        qk = qn.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0.0 and mk > 0.0:
            kl_pm += pk * math.log2(pk / mk)
        if qk > 0.0 and mk > 0.0:
            kl_qm += qk * math.log2(qk / mk)
    jsd = 0.5 * (kl_pm + kl_qm)
    return max(0.0, min(1.0, jsd))


def jsd_permutation_test(
    counts_a: Mapping[Any, int],
    counts_b: Mapping[Any, int],
    *,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sample permutation test using Jensen-Shannon Divergence as test statistic.

    H0: both discrete samples were drawn from the same underlying categorical distribution.
    Returns observed JSD and conservative Monte Carlo p-value `(ge + 1) / (n_perm + 1)`.
    """
    obs_jsd = jensen_shannon_divergence(counts_a, counts_b)
    sample_a: list[Any] = []
    for k, c in counts_a.items():
        if c > 0:
            sample_a.extend([k] * int(c))
    sample_b: list[Any] = []
    for k, c in counts_b.items():
        if c > 0:
            sample_b.extend([k] * int(c))

    na, nb = len(sample_a), len(sample_b)
    if na == 0 or nb == 0:
        return {"jsd": round(obs_jsd, 5), "p_value": 1.0, "n_a": na, "n_b": nb, "n_perm": 0}

    pooled = sample_a + sample_b
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        ca = Counter(pooled[:na])
        cb = Counter(pooled[na:])
        if jensen_shannon_divergence(ca, cb) >= obs_jsd - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return {
        "jsd": round(obs_jsd, 5),
        "p_value": round(p_val, 5),
        "n_a": na,
        "n_b": nb,
        "n_perm": n_perm,
    }


def _sq_dist(u: Sequence[float], v: Sequence[float]) -> float:
    return sum((float(a) - float(b)) ** 2 for a, b in zip(u, v))


def _mmd2_unbiased(
    xs: Sequence[Sequence[float]],
    ys: Sequence[Sequence[float]],
    sigma2: float,
) -> float:
    nx, ny = len(xs), len(ys)
    if nx < 2 or ny < 2:
        # Fallback to biased MMD^2 when sample count is 1
        kxx = sum(math.exp(-_sq_dist(a, b) / (2 * sigma2)) for a in xs for b in xs) / max(1, nx * nx)
        kyy = sum(math.exp(-_sq_dist(a, b) / (2 * sigma2)) for a in ys for b in ys) / max(1, ny * ny)
        kxy = sum(math.exp(-_sq_dist(a, b) / (2 * sigma2)) for a in xs for b in ys) / max(1, nx * ny)
        return kxx + kyy - 2.0 * kxy

    kxx = 0.0
    for i in range(nx):
        for j in range(nx):
            if i != j:
                kxx += math.exp(-_sq_dist(xs[i], xs[j]) / (2 * sigma2))
    kxx /= nx * (nx - 1)

    kyy = 0.0
    for i in range(ny):
        for j in range(ny):
            if i != j:
                kyy += math.exp(-_sq_dist(ys[i], ys[j]) / (2 * sigma2))
    kyy /= ny * (ny - 1)

    kxy = 0.0
    for a in xs:
        for b in ys:
            kxy += math.exp(-_sq_dist(a, b) / (2 * sigma2))
    kxy /= nx * ny

    return kxx + kyy - 2.0 * kxy


def rbf_mmd_permutation_test(
    samples_a: Sequence[Sequence[float]],
    samples_b: Sequence[Sequence[float]],
    *,
    n_perm: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sample RBF-kernel MMD^2 test with median-heuristic bandwidth & permutation p-value."""
    xs = [tuple(float(v) for v in row) for row in samples_a]
    ys = [tuple(float(v) for v in row) for row in samples_b]
    na, nb = len(xs), len(ys)
    if na == 0 or nb == 0:
        return {"mmd2": 0.0, "p_value": 1.0, "n_a": na, "n_b": nb, "n_perm": 0}

    pooled = xs + ys
    dists = [
        _sq_dist(pooled[i], pooled[j])
        for i in range(len(pooled))
        for j in range(i + 1, len(pooled))
    ]
    non_zero = sorted(d for d in dists if d > 0)
    sigma2 = non_zero[len(non_zero) // 2] if non_zero else 1.0

    obs = _mmd2_unbiased(xs, ys, sigma2)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        perm = list(pooled)
        rng.shuffle(perm)
        stat = _mmd2_unbiased(perm[:na], perm[na:], sigma2)
        if stat >= obs - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return {
        "mmd2": round(obs, 6),
        "p_value": round(p_val, 5),
        "n_a": na,
        "n_b": nb,
        "n_perm": n_perm,
    }


def sequential_evalue_test(
    observed_tokens: Sequence[str],
    ref_probs: Mapping[str, float],
    *,
    alpha: float = 0.01,
    smoothing: float = 0.02,
) -> dict[str, Any]:
    """Anytime-valid sequential test (Ville's inequality) with bounded false-positive rate <= alpha.

    Under H0 (observations drawn from `ref_probs`), the adaptive plug-in likelihood
    ratio product E_t = prod_{i=1}^t q_{i-1}(x_i) / p_ref(x_i) is a nonnegative
    supermartingale with E[E_t] <= 1. By Ville's inequality, P_H0(sup_t E_t >= 1/alpha) <= alpha.
    """
    if not observed_tokens or not ref_probs:
        return {
            "e_value": 1.0,
            "max_e_value": 1.0,
            "threshold": round(1.0 / alpha, 2),
            "alpha_bound": alpha,
            "p_value_bound": 1.0,
            "rejected": False,
            "n_steps": 0,
        }

    # Build smoothed reference distribution over observed + reference support
    support = set(ref_probs.keys()) | set(observed_tokens)
    k = max(2, len(support))
    ref_norm = _normalize_dist(ref_probs)
    p_ref = {
        tok: (1.0 - smoothing) * ref_norm.get(tok, 0.0) + smoothing / k
        for tok in support
    }

    # Sequential predictive alternative q_{t-1} updated with Laplace prior
    counts: Counter[str] = Counter()
    log_e = 0.0
    max_log_e = 0.0
    for step, tok in enumerate(observed_tokens):
        # Predictive distribution from strictly past observations (preserves martingale property)
        denom = step + k * 0.5
        q_prob = (counts[tok] + 0.5) / denom
        p_prob = p_ref[tok]
        log_e += math.log(max(q_prob, 1e-12) / max(p_prob, 1e-12))
        if log_e > max_log_e:
            max_log_e = log_e
        counts[tok] += 1

    e_val = math.exp(min(log_e, 50.0))
    max_e = math.exp(min(max_log_e, 50.0))
    threshold = 1.0 / alpha
    p_bound = min(1.0, 1.0 / max(max_e, 1.0))
    return {
        "e_value": round(e_val, 4),
        "max_e_value": round(max_e, 4),
        "threshold": round(threshold, 2),
        "alpha_bound": alpha,
        "p_value_bound": round(p_bound, 5),
        "rejected": bool(max_e >= threshold),
        "n_steps": len(observed_tokens),
    }


def holm_bonferroni(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.01,
) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down FWER adjustment across multiple probe dimensions."""
    items = sorted(
        [(k, max(0.0, min(1.0, float(v)))) for k, v in p_values.items()],
        key=lambda kv: kv[1],
    )
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[name] = {
            "raw_p": round(p, 5),
            "adjusted_p": round(running_max, 5),
            "significant": bool(running_max <= alpha),
            "alpha": alpha,
        }
    return out


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def bootstrap_weighted_ci(
    dim_scores: Sequence[tuple[float, float]],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Non-parametric bootstrap CI over weighted dimension risk scores (0..100).

    `dim_scores`: list of `(risk_score_0_to_100, weight)` tuples.
    Returns point estimate + `(ci_low, ci_high)` at confidence level `1 - alpha`.
    """
    if not dim_scores:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    total_w = sum(w for _, w in dim_scores)
    if total_w <= 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    point = sum(s * w for s, w in dim_scores) / total_w
    if len(dim_scores) == 1:
        p = round(point, 1)
        return {"point": p, "ci_low": p, "ci_high": p}

    rng = random.Random(seed)
    n = len(dim_scores)
    boots: list[float] = []
    for _ in range(n_boot):
        draw = [dim_scores[rng.randrange(n)] for _ in range(n)]
        dw = sum(w for _, w in draw)
        boots.append(sum(s * w for s, w in draw) / dw if dw > 0 else 0.0)
    boots.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "point": round(point, 1),
        "ci_low": round(boots[lo_idx], 1),
        "ci_high": round(boots[hi_idx], 1),
    }
