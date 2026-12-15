"""Unified CLI for llm-relay-verifier v3 (`relay-verify` / `llm-relay-verifier`).

Subcommands:
  relay-verify audit    --base-url URL --model M1 [--model M2] [--strict] [--quick] [--out-dir DIR]
  relay-verify enroll   --name PROFILE --base-url URL --model M [--vendor V] [--library-dir DIR]
  relay-verify identify (--audit-json FILE | --base-url URL --model M) [--library-dir DIR]
  relay-verify library  list | show NAME [--library-dir DIR]
  relay-verify report   --input FILE | --dir DIR [--md OUT.md] [--html OUT.html]
  relay-verify web      [--host 127.0.0.1] [--port 8765]
  relay-verify demo     [--out-dir ./demo-out] [--strict]

Exit codes:
  0 = PASS (or non-strict run completed)
  1 = CLI/runtime error
  2 = `--strict` CI gate failed (overall verdict is SUSPICIOUS or FAIL)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .client import MockClient, make_client
from .library import store as lib_store
from .probes.quiz import gen_questions, mock_answer
from .probes.runner import run_full_audit, run_model_audit
from .report.renderer import render_leaderboard_html, render_markdown, render_text
from .web.app import serve_web


def _get_api_key(env_name: str = "TRANSIT_KEY") -> str:
    key = os.environ.get(env_name) or os.environ.get("OPENAI_API_KEY") or ""
    if not key:
        raise SystemExit(
            f"Missing API key: export {env_name}='<key>' (keys are never accepted via CLI flags or saved to disk)."
        )
    return key


def _cmd_audit(args: argparse.Namespace) -> int:
    seed = args.seed if args.seed is not None else random.randrange(10**9)
    models = args.model or ["mock-high", "mock-low"]

    if args.dry_run:
        qs = gen_questions(random.Random(seed))
        answers = {q.prompt: mock_answer(q) for q in qs}
        mode = args.mock_mode
        clients = {
            m: MockClient(mode, answers=answers, vendor=args.expect_vendor or "OpenAI", seed=seed)
            for m in models
        }
        base_label = f"(dry-run:{mode})"
    else:
        if not args.base_url:
            raise SystemExit("--base-url is required (or pass --dry-run)")
        if not args.model:
            raise SystemExit("at least one --model is required")
        key = _get_api_key()
        clients = {m: make_client(args.format, args.base_url, key, m) for m in models}
        base_label = args.base_url

    refs_by_model: dict[str, dict[str, Any]] = {}
    if args.reference:
        prof = lib_store.load_profile(args.reference, library_dir=args.library_dir)
        for m in models:
            refs_by_model[m] = prof

    audit = run_full_audit(
        clients,
        base_url=base_label,
        fmt=args.format,
        expect_vendor=args.expect_vendor,
        seed=seed,
        quick=args.quick,
        references_by_model=refs_by_model,
        alpha=args.alpha,
    )

    md = render_markdown(audit)
    txt = render_text(audit)
    print(txt)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_path = out_dir / f"report_{stamp}.md"
        txt_path = out_dir / f"report_{stamp}.txt"
        json_path = out_dir / f"audit_{stamp}.json"
        md_path.write_text(md, encoding="utf-8")
        txt_path.write_text(txt + "\n", encoding="utf-8")
        json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved: {md_path} | {json_path}")

    if args.strict and audit["overall"]["verdict"] != "PASS":
        return 2
    return 0


def _cmd_enroll(args: argparse.Namespace) -> int:
    seed = args.seed
    if args.dry_run:
        qs = gen_questions(random.Random(seed))
        answers = {q.prompt: mock_answer(q) for q in qs}
        client = MockClient("honest", answers=answers, vendor=args.vendor or "OpenAI", seed=seed)
        source_type = "synthetic"
    else:
        if not args.base_url:
            raise SystemExit("--base-url is required (or pass --dry-run)")
        key = _get_api_key()
        client = make_client(args.format, args.base_url, key, args.model)
        source_type = "official"

    profile, path = lib_store.enroll_profile(
        client,
        name=args.name,
        model=args.model,
        vendor=args.vendor,
        source_type=source_type,
        quick=args.quick,
        seed=seed,
        library_dir=args.library_dir,
    )
    print(f"Enrolled '{profile['name']}' ({source_type}) -> {path}")
    return 0


def _cmd_identify(args: argparse.Namespace) -> int:
    if args.audit_json:
        data = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
        res_list = data.get("results") or []
        if not res_list:
            raise SystemExit("audit JSON has no results")
        raw = res_list[0]["raw"]
    else:
        seed = args.seed
        qs = gen_questions(random.Random(seed))
        if args.dry_run:
            answers = {q.prompt: mock_answer(q) for q in qs}
            client = MockClient(args.mock_mode, answers=answers, seed=seed)
        else:
            if not args.base_url or not args.model:
                raise SystemExit("provide --audit-json OR (--base-url and --model)")
            key = _get_api_key()
            client = make_client(args.format, args.base_url, key, args.model)
        audit_one = run_model_audit(client, args.model or "mock-high", qs, "", random.Random(seed), quick=args.quick)
        raw = audit_one["raw"]

    ident = lib_store.identify_from_raw(raw, library_dir=args.library_dir, alpha=args.alpha)
    print(json.dumps(ident, ensure_ascii=False, indent=2))
    return 0


def _cmd_library(args: argparse.Namespace) -> int:
    if args.lib_action == "list":
        profiles = lib_store.list_profiles(args.library_dir)
        if not profiles:
            print("No reference profiles enrolled yet. Run `relay-verify enroll ...`.")
            return 0
        for p in profiles:
            print(f"{p['name']:<24} type={p['source_type']:<10} vendor={p['vendor']:<10} model={p['model_id']}")
        return 0
    if args.lib_action == "show":
        if not args.name:
            raise SystemExit("profile name is required for `library show`")
        prof = lib_store.load_profile(args.name, library_dir=args.library_dir)
        print(json.dumps(prof, ensure_ascii=False, indent=2))
        return 0
    return 1


def _cmd_report(args: argparse.Namespace) -> int:
    audits: list[dict[str, Any]] = []
    if args.input:
        audits.append(json.loads(Path(args.input).read_text(encoding="utf-8")))
    elif args.dir:
        for p in sorted(Path(args.dir).glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "overall" in data and "results" in data:
                audits.append(data)
    else:
        raise SystemExit("provide --input <audit.json> or --dir <folder>")

    if not audits:
        raise SystemExit("no valid audit JSON files found")

    if args.md:
        Path(args.md).write_text(render_markdown(audits[0]), encoding="utf-8")
        print(f"Wrote Markdown report -> {args.md}")
    if args.html:
        Path(args.html).write_text(render_leaderboard_html(audits), encoding="utf-8")
        print(f"Wrote HTML leaderboard ({len(audits)} case(s)) -> {args.html}")
    if not args.md and not args.html:
        print(render_markdown(audits[0]))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    qs = gen_questions(random.Random(seed))
    answers = {q.prompt: mock_answer(q) for q in qs}

    scenarios = [
        ("Synthetic-Relay-A (Honest)", "honest", ["flagship-v1", "mini-v1"]),
        ("Synthetic-Relay-B (15% Mixed Routing)", "mixed_route", ["flagship-v1"]),
        ("Synthetic-Relay-C (Billing x5 + Cloned Tiers)", "cheat", ["flagship-v1", "mini-v1"]),
    ]
    audits: list[dict[str, Any]] = []
    for label, mode, models in scenarios:
        clients = {m: MockClient(mode, answers=answers, vendor="OpenAI", seed=seed) for m in models}
        audit = run_full_audit(
            clients,
            base_url=f"synthetic://{mode}",
            fmt="mock",
            expect_vendor="OpenAI",
            seed=seed,
            quick=True,
        )
        audit["meta"]["case_label"] = label
        audits.append(audit)
        slug = mode
        (out_dir / f"audit_{slug}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"report_{slug}.md").write_text(render_markdown(audit), encoding="utf-8")

    lb_path = out_dir / "leaderboard.html"
    lb_path.write_text(render_leaderboard_html(audits, title="Synthetic Demo Relay Leaderboard"), encoding="utf-8")

    for a in audits:
        ov = a["overall"]
        print(f"{a['meta']['case_label']:<46} verdict={ov['verdict']:<10} score={ov['score']:>5}/100 CI={ov['ci_95']}")
    print(f"\nDemo artifacts saved under {out_dir.resolve()} (leaderboard: {lb_path.name})")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="relay-verify", description="llm-relay-verifier v3.0")
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="run 10-dimension cross-validated audit")
    p_audit.add_argument("--base-url", default="")
    p_audit.add_argument("--model", action="append", default=[])
    p_audit.add_argument("--expect-vendor", default="")
    p_audit.add_argument("--format", choices=["openai", "anthropic", "auto"], default="openai")
    p_audit.add_argument("--seed", type=int, default=None)
    p_audit.add_argument("--alpha", type=float, default=0.01, help="FWER alpha bound (default 0.01)")
    p_audit.add_argument("--quick", action="store_true")
    p_audit.add_argument("--dry-run", action="store_true")
    p_audit.add_argument("--mock-mode", choices=["honest", "cheat", "mixed_route"], default="honest")
    p_audit.add_argument("--reference", default="", help="optional enrolled reference profile name")
    p_audit.add_argument("--library-dir", default=None)
    p_audit.add_argument("--out-dir", default="", help="directory to save report.md/.txt/.json")
    p_audit.add_argument("--strict", action="store_true", help="exit 2 if overall verdict != PASS (CI gate)")

    # enroll
    p_enroll = sub.add_parser("enroll", help="enroll a trusted/official model reference fingerprint")
    p_enroll.add_argument("--name", required=True)
    p_enroll.add_argument("--base-url", default="")
    p_enroll.add_argument("--model", required=True)
    p_enroll.add_argument("--vendor", default="")
    p_enroll.add_argument("--format", choices=["openai", "anthropic", "auto"], default="openai")
    p_enroll.add_argument("--quick", action="store_true")
    p_enroll.add_argument("--dry-run", action="store_true")
    p_enroll.add_argument("--seed", type=int, default=42)
    p_enroll.add_argument("--library-dir", default=None)

    # identify
    p_ident = sub.add_parser("identify", help="match an audited or live model against enrolled reference fingerprints")
    p_ident.add_argument("--audit-json", default="")
    p_ident.add_argument("--base-url", default="")
    p_ident.add_argument("--model", default="")
    p_ident.add_argument("--format", choices=["openai", "anthropic", "auto"], default="openai")
    p_ident.add_argument("--alpha", type=float, default=0.01)
    p_ident.add_argument("--quick", action="store_true")
    p_ident.add_argument("--dry-run", action="store_true")
    p_ident.add_argument("--mock-mode", choices=["honest", "cheat", "mixed_route"], default="honest")
    p_ident.add_argument("--seed", type=int, default=42)
    p_ident.add_argument("--library-dir", default=None)

    # library
    p_lib = sub.add_parser("library", help="inspect enrolled reference fingerprints")
    p_lib.add_argument("lib_action", choices=["list", "show"])
    p_lib.add_argument("name", nargs="?", default="")
    p_lib.add_argument("--library-dir", default=None)

    # report
    p_rep = sub.add_parser("report", help="render Markdown report or HTML leaderboard from audit JSON(s)")
    p_rep.add_argument("--input", default="")
    p_rep.add_argument("--dir", default="")
    p_rep.add_argument("--md", default="")
    p_rep.add_argument("--html", default="")

    # web
    p_web = sub.add_parser("web", help="start local Web Console (default 127.0.0.1:8765)")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)

    # demo
    p_demo = sub.add_parser("demo", help="run offline synthetic 3-relay showcase (honest vs mixed vs cheat)")
    p_demo.add_argument("--out-dir", default="./demo-out")
    p_demo.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    dispatch = {
        "audit": _cmd_audit,
        "enroll": _cmd_enroll,
        "identify": _cmd_identify,
        "library": _cmd_library,
        "report": _cmd_report,
        "web": lambda a: serve_web(a.host, a.port),
        "demo": _cmd_demo,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
