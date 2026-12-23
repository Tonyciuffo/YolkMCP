"""Confined surgical JSON file I/O operations for YolkMCP.

Confined to project_root via io_manager.resolve_path, with read-only master template
inspection via TEMPLATES_DIR, dot-notation extraction, schema summarization, and deep merge.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yolkmcp.core.io_manager import resolve_path, resolve_project_root
from yolkmcp.core.load_config import TEMPLATES_DIR, get_user_templates_dir


def write_json_file(path: str | Path, data: dict, project_root: str | Path) -> Path:
    """Write a dictionary as formatted JSON inside project_root (confined by resolve_path)."""
    p = resolve_path(path, project_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def read_json_file(path: str | Path, project_root: str | Path) -> dict:
    """Read and parse a JSON file strictly inside project_root (confined by resolve_path)."""
    p = resolve_path(path, project_root)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


def read_json_or_template(path: str | Path, project_root: str | Path) -> dict:
    """Read a JSON file inside project_root, or read-only from .opencode/templates/ or TEMPLATES_DIR."""
    raw = str(path or "").strip()
    if not raw:
        raise FileNotFoundError("File path is empty.")

    p_raw = Path(raw)
    srv_roots: list[Path] = []
    user_tmpl = get_user_templates_dir()
    if user_tmpl is not None:
        srv_roots.append(user_tmpl.resolve())
    bundled_root = TEMPLATES_DIR.resolve()
    if bundled_root not in srv_roots:
        srv_roots.append(bundled_root)

    if p_raw.is_absolute():
        resolved_abs = p_raw.resolve()
        for root_dir in srv_roots:
            if resolved_abs.is_relative_to(root_dir):
                if not resolved_abs.is_file():
                    raise FileNotFoundError(f"Template not found: {path}")
                return json.loads(resolved_abs.read_text(encoding="utf-8"))
        return read_json_file(path, project_root)

    resolved = resolve_path(raw, project_root)
    if resolved.is_file():
        return json.loads(resolved.read_text(encoding="utf-8"))

    # Optional read-only template lookup for relative template names (e.g. "seed_template.json" or "templates/seed_template.json")
    rel = raw
    for prefix in ("templates/", "templates\\"):
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
            break

    proj_tmpl_dir = (resolve_project_root(project_root) / ".opencode" / "templates").resolve()
    cand_proj = (proj_tmpl_dir / rel).resolve()
    if cand_proj.is_relative_to(proj_tmpl_dir) and cand_proj.is_file():
        return json.loads(cand_proj.read_text(encoding="utf-8"))

    for root_dir in srv_roots:
        cand_srv = (root_dir / rel).resolve()
        if cand_srv.is_relative_to(root_dir) and cand_srv.is_file():
            return json.loads(cand_srv.read_text(encoding="utf-8"))

    raise FileNotFoundError(f"File not found: {path}")


def _resolve_dot_path(obj: Any, dotted: str) -> tuple[bool, Any]:
    """Walk dot-separated keys inside nested dicts."""
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def extract_json_keys(data: dict, keys: str) -> dict:
    """Extract comma-separated top-level or dot-notation keys from a JSON dict.

    Supports bare bulk lookup (e.g. 'pose' or 'prompt' resolves via data['bulk']).
    Reports absent keys under '_missing'.
    """
    requested = [k.strip() for k in (keys or "").split(",") if k.strip()]
    if not requested:
        return dict(data) if isinstance(data, dict) else {}

    out: dict[str, Any] = {}
    missing: list[str] = []

    for req in requested:
        found, val = _resolve_dot_path(data, req)
        if not found and "." not in req and isinstance(data, dict):
            bulk = data.get("bulk")
            if isinstance(bulk, dict) and req in bulk:
                found, val = True, bulk[req]

        if found:
            out[req] = val
        else:
            missing.append(req)

    if missing:
        out["_missing"] = missing
    return out


def _summarize_value(val: Any) -> Any:
    if isinstance(val, dict):
        if not val:
            return "{}"
        return {k: _summarize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return f"list({len(val)})"
    if isinstance(val, str):
        return f"str({len(val)})"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if val is None:
        return "null"
    return type(val).__name__


def summarize_json_schema(data: dict) -> dict:
    """Return a lightweight recursive key-structure map without dumping heavy values."""
    if not isinstance(data, dict):
        return {"_type": _summarize_value(data)}
    return {k: _summarize_value(v) for k, v in data.items()}


def _apply_deep_patch(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge patch into target, expanding dot-notation keys into nested dicts."""
    for raw_key, val in patch.items():
        if isinstance(raw_key, str) and "." in raw_key and raw_key not in target:
            parts = [seg for seg in raw_key.split(".") if seg]
            if not parts:
                continue
            cur: dict[str, Any] = target
            for seg in parts[:-1]:
                nxt = cur.get(seg)
                if not isinstance(nxt, dict):
                    nxt = {}
                    cur[seg] = nxt
                cur = nxt
            leaf = parts[-1]
            if isinstance(cur.get(leaf), dict) and isinstance(val, dict):
                _apply_deep_patch(cur[leaf], val)
            elif isinstance(val, dict):
                cur[leaf] = _apply_deep_patch({}, val)
            else:
                cur[leaf] = val
        else:
            if isinstance(target.get(raw_key), dict) and isinstance(val, dict):
                _apply_deep_patch(target[raw_key], val)
            elif isinstance(val, dict):
                target[raw_key] = _apply_deep_patch({}, val)
            else:
                target[raw_key] = val
    return target


def merge_json_file(path: str | Path, patch: dict, project_root: str | Path) -> Path:
    """Read existing JSON (or {} if absent), apply recursive + dot-notation patch, and write back."""
    if not isinstance(patch, dict):
        raise ValueError("patch must be a dictionary.")
    p = resolve_path(path, project_root)
    existing: dict[str, Any] = {}
    if p.is_file():
        raw = p.read_text(encoding="utf-8").strip()
        if raw:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError(f"Cannot merge into non-object JSON file: {path}")
            existing = loaded
    merged = _apply_deep_patch(existing, patch)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
