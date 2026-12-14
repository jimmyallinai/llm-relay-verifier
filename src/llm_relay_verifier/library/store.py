"""Fingerprint reference library management: enroll, list, load, identify.

Collection logic lives here; fingerprint data files live separately as JSON under
`data/fingerprints/` (or a user-supplied `--library-dir`). Official provider
fingerprints must be enrolled using real keys via `relay-verify enroll` — never
fabricated.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..probes.cross_tier import compare_against_reference
from ..probes.knowledge_boundary import run_knowledge_boundary_probe
from ..probes.seq_fp import run_seq_fp_probe
from ..probes.token_dist import run_token_dist_probe
from ..probes.tokenizer import run_tokenizer_probe

DEFAULT_LIBRARY_DIR = Path(__file__).resolve().parents[3] / "data" / "fingerprints"


def list_profiles(library_dir: Path | str | None = None) -> list[dict[str, Any]]:
    root = Path(library_dir) if library_dir else DEFAULT_LIBRARY_DIR
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("name"):
            out.append(
                {
                    "name": data["name"],
                    "vendor": data.get("vendor", ""),
                    "model_id": data.get("model_id", ""),
                    "source_type": data.get("source_type", "unknown"),
                    "enrolled_at": data.get("enrolled_at", ""),
                    "path": str(p),
                }
            )
    return out


def load_profile(name: str, library_dir: Path | str | None = None) -> dict[str, Any]:
    root = Path(library_dir) if library_dir else DEFAULT_LIBRARY_DIR
    candidates = [
        root / f"{name}.json",
        root / "synthetic" / f"{name}.json",
        root / "official" / f"{name}.json",
    ]
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    for p in root.rglob("*.json") if root.exists() else []:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("name") == name:
                return data
        except Exception:
            continue
    raise FileNotFoundError(f"fingerprint profile '{name}' not found in {root}")


def save_profile(profile: dict[str, Any], library_dir: Path | str | None = None) -> Path:
    root = Path(library_dir) if library_dir else DEFAULT_LIBRARY_DIR
    sub = "synthetic" if profile.get("source_type") == "synthetic" else "official"
    target_dir = root / sub
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(profile["name"]))
    path = target_dir / f"{safe_name}.json"
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def enroll_profile(
    client: Any,
    *,
    name: str,
    model: str,
    vendor: str = "",
    source_type: str = "official",
    quick: bool = False,
    seed: int = 42,
    library_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Collect a clean reference fingerprint from a trusted endpoint and save as JSON."""
    rng = random.Random(seed)
    tok = run_tokenizer_probe(client, model, quick=quick)
    seq = run_seq_fp_probe(client, model, rng)
    td = run_token_dist_probe(client, model, quick=quick)
    kbf = run_knowledge_boundary_probe(client, model, quick=quick, repeat_rounds=1)

    profile: dict[str, Any] = {
        "schema_version": "3.0",
        "name": name,
        "vendor": vendor,
        "model_id": model,
        "source_type": source_type,
        "enrolled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokenizer_vector": tok["vector"],
        "tokenizer_delta_vector": tok["delta_vector"],
        "seq_bin_counts": (seq["fingerprint"].get("bin_counts") or {}),
        "seq_moments": {
            k: v for k, v in seq["fingerprint"].items() if k not in ("bin_counts",)
        },
        "token_dist_counts": td["pooled_counts"],
        "token_dist_per_prompt": td["per_prompt"],
        "kbf_recall_rate": kbf["recall_rate"],
    }
    path = save_profile(profile, library_dir=library_dir)
    return profile, path


def identify_from_raw(
    observed_raw: dict[str, Any],
    *,
    library_dir: Path | str | None = None,
    alpha: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Rank all enrolled reference profiles against an observed model fingerprint."""
    entries = list_profiles(library_dir)
    matches: list[dict[str, Any]] = []
    for entry in entries:
        ref = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
        cmp_res = compare_against_reference(observed_raw, ref, alpha=alpha, seed=seed)
        matches.append(cmp_res)
    matches.sort(key=lambda m: (m["rejected_h0"], m["distance"]))
    best = matches[0] if matches else None
    return {
        "best_match": best["reference_name"] if best else None,
        "best_distance": best["distance"] if best else None,
        "best_rejected_h0": best["rejected_h0"] if best else None,
        "alpha_bound": alpha,
        "candidates": matches,
    }
