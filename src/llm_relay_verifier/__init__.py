"""llm-relay-verifier v3 — 10-dimension statistical LLM relay auditor."""

__version__ = "3.0.0"

from .probes.runner import run_full_audit, run_model_audit

__all__ = ["__version__", "run_full_audit", "run_model_audit"]
