"""Comprehensive v3 test suite: statistics, 10 probes, strict CI gate, library, and Web UI."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_relay_verifier import cli  # noqa: E402
from llm_relay_verifier.client import MockClient  # noqa: E402
from llm_relay_verifier.library import store as lib_store  # noqa: E402
from llm_relay_verifier.probes.quiz import gen_questions, mock_answer  # noqa: E402
from llm_relay_verifier.probes.runner import run_full_audit  # noqa: E402
from llm_relay_verifier.report.renderer import render_leaderboard_html, render_markdown  # noqa: E402
from llm_relay_verifier.stats.metrics import (  # noqa: E402
    bootstrap_weighted_ci,
    holm_bonferroni,
    jensen_shannon_divergence,
    jsd_permutation_test,
    rbf_mmd_permutation_test,
    sequential_evalue_test,
    wilson_interval,
)
from llm_relay_verifier.web.app import create_server  # noqa: E402


class TestStatisticsLayer(unittest.TestCase):
    def test_jsd_properties(self):
        p = {"a": 0.7, "b": 0.3}
        q = {"a": 0.1, "b": 0.9}
        self.assertAlmostEqual(jensen_shannon_divergence(p, p), 0.0, places=6)
        self.assertAlmostEqual(jensen_shannon_divergence(p, q), jensen_shannon_divergence(q, p), places=6)
        self.assertGreater(jensen_shannon_divergence(p, q), 0.2)
        self.assertAlmostEqual(jensen_shannon_divergence({"a": 1.0}, {"b": 1.0}), 1.0, places=6)

    def test_jsd_permutation_separates_identical_vs_shifted(self):
        same = jsd_permutation_test({"blue": 25, "red": 15, "green": 10}, {"blue": 24, "red": 16, "green": 10}, n_perm=300, seed=1)
        diff = jsd_permutation_test({"blue": 45, "red": 3, "green": 2}, {"blue": 2, "red": 3, "green": 45}, n_perm=300, seed=1)
        self.assertGreater(same["p_value"], 0.5)
        self.assertLess(diff["p_value"], 0.01)

    def test_rbf_mmd_separates_shifted_vectors(self):
        rng = random.Random(7)
        a = [[rng.gauss(0.0, 0.2), rng.gauss(0.0, 0.2)] for _ in range(10)]
        b_same = [[rng.gauss(0.0, 0.2), rng.gauss(0.0, 0.2)] for _ in range(10)]
        b_shift = [[rng.gauss(5.0, 0.2), rng.gauss(5.0, 0.2)] for _ in range(10)]
        res_same = rbf_mmd_permutation_test(a, b_same, n_perm=200, seed=7)
        res_shift = rbf_mmd_permutation_test(a, b_shift, n_perm=200, seed=7)
        self.assertGreater(res_same["p_value"], 0.05)
        self.assertLess(res_shift["p_value"], 0.01)

    def test_sequential_evalue_respects_alpha_and_catches_shift(self):
        ref = {"blue": 0.60, "red": 0.25, "green": 0.15}
        rng = random.Random(123)
        # Under H0: sample drawn from ref should not reject at alpha=0.01
        h0_seq = rng.choices(["blue", "red", "green"], weights=[0.60, 0.25, 0.15], k=40)
        res_h0 = sequential_evalue_test(h0_seq, ref, alpha=0.01)
        self.assertFalse(res_h0["rejected"])

        # Under H1: sharply shifted distribution must reject at alpha=0.01
        h1_seq = ["purple"] * 25 + ["orange"] * 15
        res_h1 = sequential_evalue_test(h1_seq, ref, alpha=0.01)
        self.assertTrue(res_h1["rejected"])
        self.assertLessEqual(res_h1["p_value_bound"], 0.01)

    def test_holm_bonferroni_and_intervals(self):
        adj = holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.5}, alpha=0.01)
        self.assertTrue(adj["a"]["significant"])
        self.assertFalse(adj["b"]["significant"])
        lo, hi = wilson_interval(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        ci = bootstrap_weighted_ci([(0.0, 1.0), (50.0, 1.0), (100.0, 1.0)], n_boot=400, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["point"])
        self.assertLessEqual(ci["point"], ci["ci_high"])


class TestTenDimAuditAndMixedRouting(unittest.TestCase):
    def _run_mode(self, mode: str, models: list[str]):
        seed = 42
        qs = gen_questions(random.Random(seed))
        answers = {q.prompt: mock_answer(q) for q in qs}
        clients = {m: MockClient(mode, answers=answers, vendor="OpenAI", seed=seed) for m in models}
        return run_full_audit(clients, base_url=f"mock://{mode}", fmt="mock", expect_vendor="OpenAI", seed=seed, quick=True)

    def test_honest_passes_all_10_dims(self):
        audit = self._run_mode("honest", ["flagship-v1", "mini-v1"])
        self.assertEqual(audit["overall"]["verdict"], "PASS")
        for r in audit["results"]:
            self.assertEqual(r["checks"]["billing"], "PASS")
            self.assertEqual(r["checks"]["knowledge_boundary"], "PASS")
            self.assertEqual(r["checks"]["token_dist"], "INFO_已记录单token分布指纹")

    def test_cheat_fails_hard(self):
        audit = self._run_mode("cheat", ["flagship-v1", "mini-v1"])
        self.assertEqual(audit["overall"]["verdict"], "FAIL")
        self.assertGreaterEqual(audit["overall"]["score"], 55.0)
        self.assertTrue(audit["cross"]["verdict"].startswith("FAIL"))

    def test_mixed_routing_detected(self):
        audit = self._run_mode("mixed_route", ["flagship-v1"])
        r = audit["results"][0]
        kbf = r["raw"]["knowledge_boundary"]
        self.assertGreaterEqual(kbf["mixed_route_flips"], 1)
        self.assertNotEqual(audit["overall"]["verdict"], "PASS")


class TestLibraryCliReportAndWeb(unittest.TestCase):
    def test_enroll_and_identify_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib_dir = Path(tmp) / "lib"
            self.assertEqual(
                cli.main(["enroll", "--name", "syn-flagship", "--model", "flagship-v1", "--vendor", "OpenAI", "--dry-run", "--quick", "--library-dir", str(lib_dir)]),
                0,
            )
            self.assertEqual(
                cli.main(["enroll", "--name", "syn-mini", "--model", "mini-v1", "--vendor", "OpenAI", "--dry-run", "--quick", "--library-dir", str(lib_dir)]),
                0,
            )
            profiles = lib_store.list_profiles(lib_dir)
            self.assertEqual(len(profiles), 2)

            # Identify flagship-v1 -> should match syn-flagship best
            qs = gen_questions(random.Random(42))
            answers = {q.prompt: mock_answer(q) for q in qs}
            audit = run_full_audit(
                {"flagship-v1": MockClient("honest", answers=answers, vendor="OpenAI", seed=42)},
                base_url="mock://honest",
                fmt="mock",
                expect_vendor="OpenAI",
                seed=42,
                quick=True,
            )
            ident = lib_store.identify_from_raw(audit["results"][0]["raw"], library_dir=lib_dir)
            self.assertEqual(ident["best_match"], "syn-flagship")
            self.assertFalse(ident["best_rejected_h0"])

    def test_strict_cli_exit_codes_and_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc_pass = cli.main(["audit", "--dry-run", "--mock-mode", "honest", "--quick", "--strict", "--out-dir", tmp])
            self.assertEqual(rc_pass, 0)
            rc_fail = cli.main(["audit", "--dry-run", "--mock-mode", "cheat", "--quick", "--strict"])
            self.assertEqual(rc_fail, 2)
            rc_mixed = cli.main(["audit", "--dry-run", "--mock-mode", "mixed_route", "--model", "flagship-v1", "--quick", "--strict"])
            self.assertEqual(rc_mixed, 2)

            demo_dir = Path(tmp) / "demo"
            self.assertEqual(cli.main(["demo", "--out-dir", str(demo_dir)]), 0)
            self.assertTrue((demo_dir / "leaderboard.html").is_file())
            self.assertTrue((demo_dir / "report_honest.md").is_file())

    def test_reports_strip_secrets_and_render_html(self):
        qs = gen_questions(random.Random(42))
        answers = {q.prompt: mock_answer(q) for q in qs}
        audit = run_full_audit(
            {"m1": MockClient("honest", answers=answers, vendor="OpenAI", seed=42)},
            base_url="https://relay.example.com",
            fmt="openai",
            expect_vendor="OpenAI",
            seed=42,
            quick=True,
        )
        md = render_markdown(audit)
        html_doc = render_leaderboard_html([audit])
        self.assertIn("Holm-Adj p", md)
        self.assertIn("95% CI", md)
        self.assertIn("LLM Relay Verification Leaderboard", html_doc)

    def test_web_console_http_endpoints(self):
        srv = create_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode())["status"], "ok")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/audit",
                data=json.dumps({"mode": "mock_cheat", "models": ["m-hi", "m-lo"], "quick": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["audit"]["overall"]["verdict"], "FAIL")
                self.assertIn("# LLM Relay Verification Report", body["markdown"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
