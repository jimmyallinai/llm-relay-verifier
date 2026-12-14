# Reference Fingerprint Library

Collection code (`src/llm_relay_verifier/library/store.py`) is kept strictly separate from fingerprint data files here.

- `synthetic/` — Offline deterministic profiles generated from `MockClient` for CI, unit tests, and `relay-verify demo`. Clearly labeled `"source_type": "synthetic"`.
- `official/` — Real reference profiles enrolled against trusted/official provider endpoints using your own API key:

```bash
export TRANSIT_KEY="your-official-api-key"
relay-verify enroll --name gpt-4o-official --base-url https://api.openai.com --model gpt-4o --vendor OpenAI
relay-verify library list
```

> **Zero-fabrication policy**: This repository intentionally ships **no fabricated "official" provider fingerprints**. Enroll real baselines from verified official endpoints before running production `identify` checks.
