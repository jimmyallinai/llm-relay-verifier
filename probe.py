#!/usr/bin/env python3
"""Backwards-compatible entry shim for llm-relay-verifier v3.

All modular implementation now lives under `src/llm_relay_verifier/`.
Prefer the installed CLI (`relay-verify audit ...`) for new workflows.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from llm_relay_verifier.cli import main as _cli_main  # noqa: E402
from llm_relay_verifier.client import AnthropicClient, MockClient, OpenAIClient, make_client  # noqa: E402
from llm_relay_verifier.probes.billing import (  # noqa: E402
    TOKENIZER_SOURCE,
    audit_billing,
    audit_one,
    estimate_tokens,
)
from llm_relay_verifier.probes.cross_tier import cross_tier  # noqa: E402
from llm_relay_verifier.probes.quiz import Q, gen_questions, mock_answer as _mock_answer  # noqa: E402
from llm_relay_verifier.probes.runner import run_model_audit as run_model  # noqa: E402
from llm_relay_verifier.probes.seq_fp import SEQ_MAX, SEQ_N, SEQ_PROMPTS, seq_fingerprint  # noqa: E402
from llm_relay_verifier.probes.tokenizer import TOKENIZER_STRINGS  # noqa: E402

__all__ = [
    "AnthropicClient",
    "MockClient",
    "OpenAIClient",
    "Q",
    "SEQ_MAX",
    "SEQ_N",
    "SEQ_PROMPTS",
    "TOKENIZER_SOURCE",
    "TOKENIZER_STRINGS",
    "_mock_answer",
    "audit_billing",
    "audit_one",
    "cross_tier",
    "estimate_tokens",
    "gen_questions",
    "main",
    "make_client",
    "run_model",
    "seq_fingerprint",
]


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Map legacy `probe.py --dry-run` style invocations onto `relay-verify audit`
    known_cmds = {"audit", "enroll", "identify", "library", "report", "web", "demo"}
    if not raw_argv or raw_argv[0] not in known_cmds:
        raw_argv = ["audit"] + raw_argv
    return _cli_main(raw_argv)


if __name__ == "__main__":
    sys.exit(main())
