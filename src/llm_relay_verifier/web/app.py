"""Local Web Console (`127.0.0.1:8765`, Python stdlib ThreadingHTTPServer).

Paste `base_url` + `api_key` + `models` (or select offline Mock Demo mode) to run
a live 10-dimension audit and download `report.md` or `audit.json`. API keys are
used strictly in-memory for the active request and are never written to disk.
"""

from __future__ import annotations

import json
import random
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..client import MockClient, make_client
from ..probes.quiz import gen_questions, mock_answer
from ..probes.runner import run_full_audit
from ..report.renderer import render_markdown

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>llm-relay-verifier v3 — Local Audit Console</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --border:#30363d; --accent:#58a6ff; --pass:#238636; --warn:#d29922; --fail:#da3633; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:28px 20px; }
  .wrap { max-width:980px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:24px; }
  p.sub { margin:0 0 20px; color:var(--muted); font-size:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:5px; }
  input, select { width:100%; padding:9px 11px; border-radius:6px; border:1px solid var(--border); background:#0d1117; color:var(--fg); font-size:14px; }
  .row { display:flex; gap:12px; align-items:center; margin-top:14px; flex-wrap:wrap; }
  button { background:var(--accent); color:#0d1117; border:none; border-radius:6px; padding:10px 18px; font-weight:700; cursor:pointer; font-size:14px; }
  button.secondary { background:#21262d; color:var(--fg); border:1px solid var(--border); }
  button:disabled { opacity:.5; cursor:wait; }
  .badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; color:#fff; }
  .badge.PASS { background:var(--pass); }
  .badge.SUSPICIOUS { background:var(--warn); color:#111; }
  .badge.FAIL { background:var(--fail); }
  table { width:100%; border-collapse:collapse; margin-top:12px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); font-size:13px; }
  th { color:var(--muted); }
  pre { background:#0d1117; padding:12px; border-radius:6px; overflow:auto; font-size:12px; border:1px solid var(--border); max-height:360px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>llm-relay-verifier v3 — Local Audit Console</h1>
  <p class="sub">10-dimension cross-validated relay verifier (Holm-Bonferroni &alpha;&le;0.01 + 95% bootstrap CI). Keys stay in memory only and are never saved.</p>

  <div class="card">
    <div class="grid">
      <div>
        <label>Mode</label>
        <select id="mode">
          <option value="live">Live Relay (OpenAI / Anthropic)</option>
          <option value="mock_honest">Offline Demo: Honest Relay</option>
          <option value="mock_cheat">Offline Demo: Cheating / Cloned Relay</option>
          <option value="mock_mixed">Offline Demo: 15% Mixed-Routing Relay</option>
        </select>
      </div>
      <div>
        <label>API Format</label>
        <select id="fmt">
          <option value="openai">openai</option>
          <option value="anthropic">anthropic</option>
          <option value="auto">auto</option>
        </select>
      </div>
      <div>
        <label>Base URL (live mode)</label>
        <input id="base_url" placeholder="https://relay.example.com" />
      </div>
      <div>
        <label>API Key (in-memory only, never persisted)</label>
        <input id="api_key" type="password" placeholder="sk-..." />
      </div>
      <div>
        <label>Models (comma-separated, 2+ enables cross-tier cloning check)</label>
        <input id="models" value="tier-high,tier-low" />
      </div>
      <div>
        <label>Expected Vendor (optional)</label>
        <input id="vendor" value="OpenAI" placeholder="openai / anthropic / google" />
      </div>
    </div>
    <div class="row">
      <label style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer;">
        <input id="quick" type="checkbox" checked style="width:auto;" /> Quick mode (fewer probes, lower cost)
      </label>
      <button id="runBtn" onclick="runAudit()">Run 10-Dim Audit</button>
      <button id="dlMd" class="secondary" onclick="downloadFile('report.md', lastMd)" disabled>Download report.md</button>
      <button id="dlJson" class="secondary" onclick="downloadFile('audit.json', lastJson)" disabled>Download audit.json</button>
      <span id="status" style="color:var(--muted);font-size:13px;"></span>
    </div>
  </div>

  <div id="output" style="display:none;" class="card">
    <div id="summary"></div>
    <div id="tables"></div>
    <h3 style="margin-top:18px;font-size:15px;">Markdown Report Preview</h3>
    <pre id="mdPreview"></pre>
  </div>
</div>
<script>
let lastMd = "", lastJson = "";
function downloadFile(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type: "text/plain;charset=utf-8"}));
  a.download = name;
  a.click();
}
async function runAudit() {
  const btn = document.getElementById("runBtn");
  const st = document.getElementById("status");
  btn.disabled = true; st.textContent = "Running probes...";
  try {
    const models = document.getElementById("models").value.split(",").map(s => s.trim()).filter(Boolean);
    const resp = await fetch("/api/audit", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        mode: document.getElementById("mode").value,
        format: document.getElementById("fmt").value,
        base_url: document.getElementById("base_url").value.trim(),
        api_key: document.getElementById("api_key").value,
        models: models.length ? models : ["tier-high", "tier-low"],
        expect_vendor: document.getElementById("vendor").value.trim(),
        quick: document.getElementById("quick").checked
      })
    });
    const data = await resp.json();
    if (!resp.ok) { st.textContent = "Error: " + (data.error || resp.status); return; }
    lastMd = data.markdown;
    lastJson = JSON.stringify(data.audit, null, 2);
    document.getElementById("dlMd").disabled = false;
    document.getElementById("dlJson").disabled = false;
    const ov = data.audit.overall;
    document.getElementById("summary").innerHTML =
      `<div><span class="badge ${ov.verdict}">${ov.verdict}</span> ` +
      `<strong style="margin-left:8px;">Worst: ${ov.worst_model} — Risk ${ov.score}/100</strong> ` +
      `<span style="color:var(--muted);">95% CI [${ov.ci_95[0]}, ${ov.ci_95[1]}] | Cross-tier: ${data.audit.cross.verdict}</span></div>`;
    let html = "";
    for (const r of data.audit.results) {
      const holm = (r.stats && r.stats.holm_bonferroni) || {};
      html += `<h3 style="margin:16px 0 6px;font-size:15px;">${r.model} (${r.summary.verdict} ${r.summary.score}/100)</h3><table><tr><th>Dimension</th><th>Verdict</th><th>Raw p</th><th>Holm-Adj p</th></tr>`;
      for (const [k, v] of Object.entries(r.checks)) {
        const h = holm[k] || {};
        html += `<tr><td>${k}</td><td>${v}</td><td>${h.raw_p ?? "-"}</td><td>${h.adjusted_p ?? "-"}</td></tr>`;
      }
      html += "</table>";
    }
    document.getElementById("tables").innerHTML = html;
    document.getElementById("mdPreview").textContent = lastMd;
    document.getElementById("output").style.display = "block";
    st.textContent = "Done.";
  } catch (e) {
    st.textContent = "Error: " + e;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


def _execute_api_audit(body: dict[str, Any]) -> dict[str, Any]:
    mode = str(body.get("mode") or "live")
    models = [str(m).strip() for m in (body.get("models") or ["tier-high", "tier-low"]) if str(m).strip()]
    fmt = str(body.get("format") or "openai")
    vendor = str(body.get("expect_vendor") or "")
    quick = bool(body.get("quick", True))
    seed = int(body.get("seed", 42))

    if mode.startswith("mock_"):
        mock_mode = {"mock_honest": "honest", "mock_cheat": "cheat", "mock_mixed": "mixed_route"}.get(mode, "honest")
        qs = gen_questions(random.Random(seed))
        answers = {q.prompt: mock_answer(q) for q in qs}
        clients = {m: MockClient(mock_mode, answers=answers, vendor=vendor or "OpenAI", seed=seed) for m in models}
        base_label = f"(local-mock:{mock_mode})"
    else:
        base_url = str(body.get("base_url") or "").strip()
        api_key = str(body.get("api_key") or "").strip()
        if not base_url or not api_key:
            raise ValueError("base_url and api_key are required in live mode")
        clients = {m: make_client(fmt, base_url, api_key, m) for m in models}
        base_label = base_url

    audit = run_full_audit(
        clients,
        base_url=base_label,
        fmt=fmt,
        expect_vendor=vendor,
        seed=seed,
        quick=quick,
    )
    return {"audit": audit, "markdown": render_markdown(audit)}


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "version": "3.0.0"})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/audit":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                result = _execute_api_audit(body)
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_web(host: str = "127.0.0.1", port: int = 8765) -> int:
    srv = create_server(host, port)
    print(f"llm-relay-verifier Web Console listening on http://{host}:{port} (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
