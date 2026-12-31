# llm-relay-verifier (v3.0)

[![CI](https://github.com/jimmyallinai/llm-relay-verifier/actions/workflows/ci.yml/badge.svg)](https://github.com/jimmyallinai/llm-relay-verifier/actions/workflows/ci.yml)
[![Live Demo Report](https://img.shields.io/badge/Live_Demo_Leaderboard-GitHub_Pages-0891b2)](https://jimmyallinai.github.io/llm-relay-verifier/)

**Paying for Claude / GPT-4o through a third-party LLM API relay? Audit it in 30 seconds before you top up.**  
Catch silent model-swaps (routing flagship calls to a cheap mini model), 2–5× token billing inflation, buffered fake-SSE streaming, and 5–15% probabilistic mixed routing — using **zero runtime dependencies** and statistical bounds (`alpha <= 0.01`, 95% bootstrap CI).

> **中文一句话**：给第三方大模型中转站充值前先跑 30 秒验货——自动抓包**偷换小模型、虚报 Token 倍率、假流式输出、15% 概率掺水混流**。零第三方依赖，自带本地 Web 控制台与静态对比榜单。  
> 👉 **[查看在线示例验货榜单 (GitHub Pages)](https://jimmyallinai.github.io/llm-relay-verifier/)**

### Real CLI Output (`relay-verify demo`)

```text
Synthetic-Relay-A (Honest)                     verdict=PASS       score= 12.5/100 CI=[0.0, 12.5]
Synthetic-Relay-B (15% Mixed Routing)          verdict=SUSPICIOUS score= 31.0/100 CI=[0.0, 32.2]
Synthetic-Relay-C (Billing x5 + Cloned Tiers)  verdict=FAIL       score=100.0/100 CI=[26.3, 100.0]
```

- **Zero runtime dependencies** (Python 3.10+ stdlib only; optional `tiktoken` extra for tighter token bounds).
- **10-dimension cross-validation** instead of single-method heuristics: billing reconciliation, identity/refusal style, 16-probe differential tokenizer vector, parameter passthrough (`temp=0`, `max_tokens`, `stop`), SSE fake-stream telemetry, 15-category parameterized anti-memorization quiz, 150-integer random-sequence fingerprint, **single-token output distribution fingerprint**, **knowledge boundary recall + mixed-routing detector**, and cross-tier / reference-library comparison.
- **Statistical rigor**: Jensen-Shannon Divergence + two-sample permutation $p$-values, RBF-MMD two-sample test, anytime-valid sequential e-value test ($\alpha \le 0.01$ via Ville's inequality), Holm-Bonferroni FWER adjustment, Wilson 95% intervals, and non-parametric 95% bootstrap score CIs.
- **CI-ready `--strict` gate**: exits `2` whenever a relay's overall verdict is `SUSPICIOUS` or `FAIL`.
- **Local Web Console**: `relay-verify web` launches a zero-dependency dashboard at `http://127.0.0.1:8765` (keys live in memory only, never persisted).

---

## 1-Minute Quickstart

```bash
git clone https://github.com/jimmyallinai/llm-relay-verifier.git
cd llm-relay-verifier
pip install -e .

# 1. Offline 3-relay showcase (honest vs 15% mixed-routing vs billing-x5 cloned tiers)
relay-verify demo --out-dir ./demo-out

# 2. Live audit against an OpenAI- or Anthropic-compatible relay (key via env var ONLY)
export TRANSIT_KEY="your-relay-key"
relay-verify audit \
  --base-url https://relay.example.com \
  --model flagship-model --model mini-model \
  --expect-vendor openai \
  --out-dir ./reports \
  --strict

# 3. Launch local Web Console
relay-verify web --host 127.0.0.1 --port 8765
```

---

## 10-Dimension Probe Architecture

| # | Dimension | What It Detects | Statistical Output |
| :-: | :--- | :--- | :--- |
| 1 | **Billing Reconciliation** | Prompt & completion token over-billing (split accounting) | One-sided inflation $p$-value + ratio |
| 2 | **Identity & Refusal Style** | Vendor impersonation, self-denial, safety-template mismatch | Categorical check + cross-tier text similarity |
| 3 | **Differential Tokenizer Vector** | 16-string (6 in `--quick`) multilingual/code/emoji `prompt_tokens` deltas | Exact L1 delta + RBF-MMD comparability |
| 4 | **Parameter Passthrough** | Swallowed `temperature=0` (3 draws), `max_tokens=5`, `stop="5"` | Pairwise min/mean sequence similarity |
| 5 | **SSE Stream Telemetry** | Buffered fake-streaming (chunk count, TTFT, span, first-chunk share) | Structural fake-stream flag |
| 6 | **Parameterized Quiz Bank** | 15 randomized arithmetic/logic/format tasks immune to memorization | Accuracy + **Wilson 95% CI** |
| 7 | **150-Int Sequence Fingerprint** | Multilingual random-integer distribution moments & 10-bin histogram | **JSD + permutation $p$-value** |
| 8 | **Single-Token Distribution** | First-token choice priors (`top_logprobs` or empirical draws) | **JSD + permutation $p$ + sequential e-value ($\alpha \le 0.01$)** |
| 9 | **Knowledge Boundary + Mixed Routing** | Exact technical numeric recall + repeated `temp=0` bimodal flip check | **Wilson 95% CI + exact binomial flip $p$-value** |
| 10 | **Cross-Tier & Reference Match** | Tier-cloning/aliasing & divergence from enrolled official baselines | **Holm-Bonferroni FWER ($\alpha \le 0.01$) + 95% bootstrap CI** |

---

## Reference Fingerprint Library (`enroll` / `identify` / `library`)

Collection logic (`src/llm_relay_verifier/library/store.py`) is separated from JSON fingerprint data (`data/fingerprints/`).

> **Zero-fabrication policy**: Official provider fingerprints are **not** fabricated or hardcoded. Enroll baselines directly from trusted official endpoints with your own key:

```bash
export TRANSIT_KEY="your-official-key"
relay-verify enroll --name gpt-4o-official --base-url https://api.openai.com --model gpt-4o --vendor OpenAI
relay-verify library list
relay-verify identify --audit-json ./reports/audit_20261215.json
```

---

## Generating Anonymized Case-Study Leaderboards

Audit any set of relays into `./audits/` (with anonymized labels in `meta.case_label`), then render a static self-contained HTML leaderboard:

```bash
relay-verify report --dir ./audits --html ./leaderboard.html
```

---

## CI Gating (`--strict`)

```yaml
- name: Verify LLM relay integrity
  env:
    TRANSIT_KEY: ${{ secrets.RELAY_API_KEY }}
  run: |
    relay-verify audit \
      --base-url https://relay.example.com \
      --model gpt-4o \
      --expect-vendor openai \
      --quick --strict
```

Exit codes: `0` = `PASS`, `1` = runtime/CLI error, `2` = `--strict` gate failed (`SUSPICIOUS` or `FAIL`).

---

## Development & Verification

```bash
pip install -e . pytest
pytest -v
python scripts/prepublish_scan.py
```

Legacy v1 (`probe_v1.py`, `README_v1.md`) and v2 compatibility shim (`probe.py`) remain preserved. MIT License.
