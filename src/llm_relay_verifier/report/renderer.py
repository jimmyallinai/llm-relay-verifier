"""Conclusion-first Markdown, plain-text, and static HTML leaderboard renderers."""

from __future__ import annotations

import html
import json
from typing import Any


def _advice_for_verdict(verdict: str) -> str:
    if verdict == "PASS":
        return "未见明显套牌或虚标证据，可小额试充验证稳定性。"
    if verdict == "SUSPICIOUS":
        return "存在可疑统计偏离或单维告警，仅建议最低档小额测试并复核明细。"
    return "高风险（套牌 / 虚标 / 混合路由嫌疑过高），不建议充值。"


def render_markdown(audit: dict[str, Any]) -> str:
    meta = audit["meta"]
    overall = audit["overall"]
    cross = audit["cross"]
    ci_lo, ci_hi = overall["ci_95"]
    advice = _advice_for_verdict(overall["verdict"])

    lines: list[str] = [
        "# LLM Relay Verification Report (v3.0)",
        "",
        f"**Verdict: `{overall['verdict']}` | Worst Model: `{overall['worst_model']}` | "
        f"Risk Score: `{overall['score']}/100` (95% CI: `[{ci_lo}, {ci_hi}]`)**",
        "",
        f"> {advice}",
        "",
        f"- **Endpoint**: `{meta['base']}` | **Format**: `{meta['format']}` | "
        f"**Expected Vendor**: `{meta.get('expect_vendor') or 'unspecified'}`",
        f"- **Timestamp (UTC)**: `{meta['ts']}` | **FWER Bound**: `alpha <= {meta.get('alpha_bound', 0.01)}` | "
        f"**Seed**: `{meta.get('seed')}`",
        f"- **Token Estimator**: {meta.get('tokenizer_source')}",
        f"- **Cross-Tier Verdict**: `{cross['verdict']}`",
        "",
    ]

    for r in audit["results"]:
        summ = r["summary"]
        holm = (r.get("stats") or {}).get("holm_bonferroni") or {}
        s_lo, s_hi = summ["ci_95"]
        lines += [
            f"## Model: `{r['model']}` — `{summ['verdict']}` ({summ['score']}/100, 95% CI `[{s_lo}, {s_hi}]`)",
            "",
            "| Dimension | Verdict | Raw p-value | Holm-Adj p | Significant (alpha<=0.01) |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for dim, v in r["checks"].items():
            h = holm.get(dim, {})
            rp = h.get("raw_p", "-")
            ap = h.get("adjusted_p", "-")
            sig = "YES" if h.get("significant") else "no"
            lines.append(f"| `{dim}` | {v} | `{rp}` | `{ap}` | `{sig}` |")

        raw = r["raw"]
        kbf = raw.get("knowledge_boundary") or {}
        td = raw.get("token_dist") or {}
        lines += [
            "",
            f"- **Quiz Accuracy**: `{raw.get('question_rate')}` (Wilson 95% CI: `{raw.get('question_wilson_95_ci')}`)",
            f"- **Knowledge Boundary Recall**: `{kbf.get('recall_rate')}` (Wilson 95% CI: `{kbf.get('wilson_95_ci')}`) | "
            f"Mixed-route flips: `{kbf.get('mixed_route_flips', 0)}/{kbf.get('mixed_route_rechecks', 0)}` "
            f"(p=`{kbf.get('mixed_route_p_value', 1.0)}`)",
            f"- **Single-Token Distribution**: `{len(td.get('pooled_counts') or {})}` unique tokens "
            f"(logprobs=`{td.get('used_logprobs', False)}`)",
            f"- **Tokenizer Vector**: `{raw.get('tokenizer_vector')}`",
            f"- **Temp=0 Min Similarity**: `{raw.get('temp0_sim')}` | **Stream**: `{json.dumps(raw.get('stream', {}), ensure_ascii=False)}`",
            f"- **Billing Details**: `{json.dumps((raw.get('billing') or {}).get('details', []), ensure_ascii=False)}`",
            "",
        ]

    if cross.get("pairs"):
        lines += ["## Cross-Tier Cloning Evidence", ""]
        for p in cross["pairs"]:
            lines.append(
                f"- **`{p['pair'][0]}` vs `{p['pair'][1]}`**: suspicion `{p['suspicion']}/100` "
                f"(`{p['verdict']}`) — {'; '.join(p['evidence']) or 'no cloning signals'}"
            )
            if p.get("stats"):
                lines.append(f"  - Stats: `{json.dumps(p['stats'], ensure_ascii=False)}`")
        lines += ["", f"> {cross.get('note', '')}", ""]

    lines += [
        "## Methodology & Limitations",
        "",
        "- Per-dimension p-values are adjusted via Holm-Bonferroni FWER control (`alpha <= 0.01`). Composite risk scores include non-parametric 95% bootstrap confidence intervals.",
        "- Same-family models from the same vendor naturally share tokenizers; cross-tier similarity is strongest when vendors or major model tiers disagree.",
        "- Official reference baselines must be enrolled via `relay-verify enroll` using verified provider keys. No API key is ever written to disk or included in this report.",
    ]
    return "\n".join(lines) + "\n"


def render_text(audit: dict[str, Any]) -> str:
    overall = audit["overall"]
    ci_lo, ci_hi = overall["ci_95"]
    lines = [
        f"Verdict: {overall['verdict']} | Worst: {overall['worst_model']} | "
        f"Score: {overall['score']}/100 (95% CI [{ci_lo}, {ci_hi}])",
    ]
    for r in audit["results"]:
        summ = r["summary"]
        checks_str = "; ".join(f"{k}={v}" for k, v in r["checks"].items())
        lines.append(f"  {r['model']} [{summ['verdict']} {summ['score']}/100]: {checks_str}")
    if audit["cross"].get("pairs"):
        lines.append(f"  Cross-tier: {audit['cross']['verdict']}")
    lines.append(f"Advice: {_advice_for_verdict(overall['verdict'])}")
    return "\n".join(lines)


def render_leaderboard_html(audits: list[dict[str, Any]], *, title: str = "LLM Relay Verification Leaderboard") -> str:
    """Render a self-contained static HTML leaderboard from anonymized audit JSON records."""
    rows_html: list[str] = []
    for idx, a in enumerate(sorted(audits, key=lambda x: x["overall"]["score"]), 1):
        ov = a["overall"]
        meta = a["meta"]
        label = html.escape(str(meta.get("case_label") or meta.get("base") or f"Relay #{idx}"))
        verdict = html.escape(str(ov["verdict"]))
        badge_cls = "pass" if verdict == "PASS" else ("warn" if verdict == "SUSPICIOUS" else "fail")
        ci_lo, ci_hi = ov["ci_95"]
        models = ", ".join(r["model"] for r in a["results"])
        anomalies = []
        for r in a["results"]:
            for k, v in r["checks"].items():
                if str(v).startswith(("FAIL", "WARN")):
                    anomalies.append(f"{r['model']}:{k}")
        anom_txt = html.escape(", ".join(anomalies[:4]) or "None")
        rows_html.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td><strong>{label}</strong><div class='sub'>{html.escape(models)}</div></td>"
            f"<td><span class='badge {badge_cls}'>{verdict}</span></td>"
            f"<td><strong>{ov['score']}</strong> <span class='sub'>[{ci_lo}, {ci_hi}]</span></td>"
            f"<td>{html.escape(str(a['cross'].get('verdict', '-')))}</td>"
            f"<td>{anom_txt}</td>"
            f"</tr>"
        )

    table_rows = "\n".join(rows_html) if rows_html else "<tr><td colspan='6'>No audit records yet.</td></tr>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --border:#30363d; --pass:#238636; --warn:#d29922; --fail:#da3633; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:32px 20px; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  h1 {{ margin:0 0 8px; font-size:26px; }}
  p.lead {{ margin:0 0 24px; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  th, td {{ text-align:left; padding:12px 14px; border-bottom:1px solid var(--border); font-size:14px; }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:700; color:#fff; }}
  .badge.pass {{ background:var(--pass); }}
  .badge.warn {{ background:var(--warn); color:#111; }}
  .badge.fail {{ background:var(--fail); }}
  footer {{ margin-top:20px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <p class="lead">10-dimension cross-validated LLM relay audits (billing, tokenizer, SSE stream, temp=0, 15-category quiz, 150-int sequence, single-token distribution, knowledge boundary + mixed-routing, Holm-Bonferroni FWER &alpha;&le;0.01, 95% bootstrap CI).</p>
  <table>
    <thead>
      <tr><th>#</th><th>Case / Models</th><th>Verdict</th><th>Risk Score (95% CI)</th><th>Cross-Tier</th><th>Flagged Signals</th></tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>
  <footer>Generated by llm-relay-verifier v3.0. All API keys stripped; endpoints anonymized.</footer>
</div>
</body>
</html>
"""
