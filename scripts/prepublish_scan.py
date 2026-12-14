#!/usr/bin/env python3
"""Pre-publish privacy & credential leak scanner for llm-relay-verifier."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,})\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\")),
    ("personal_gmail", re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)),
]

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "build", "dist", "llm_relay_verifier.egg-info"}
SELF_REL = Path("scripts/prepublish_scan.py")


def main() -> int:
    hits = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or path.is_dir() or rel == SELF_REL:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, rx in PATTERNS:
                if rx.search(line):
                    print(f"HIT [{name}] {rel}:{lineno}: {line.strip()[:120]}")
                    hits += 1
    if hits == 0:
        print("prepublish scan: clean (0 hits)")
        return 0
    print(f"prepublish scan: FAILED ({hits} hit(s))")
    return 1


if __name__ == "__main__":
    sys.exit(main())
