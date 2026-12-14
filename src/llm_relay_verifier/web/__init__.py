"""Zero-dependency local Web Console for llm-relay-verifier."""

from .app import create_server, serve_web

__all__ = ["create_server", "serve_web"]
