"""Central I/O Manager for YolkMCP (SSoT for Path Confinement, Templates, Workflows, and Sidecars).

Owns:
- Project root resolution and path confinement (never writes outside project_root or to protected server dirs).
- Structured .seed JSON sidecar read/write/lineage propagation backed by templates/seed_template.json.
- Generic template/workflow lookup across project overrides, user config overrides, pack data dirs, and Core defaults.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from yolkmcp.core.install_paths import get_pack_data_dirs, get_protected_server_dirs
from yolkmcp.core.source_utils import SOURCE_PATH_OR_BASE64, classify_source
from yolkmcp.core.load_config import (
    TEMPLATES_DIR,
    WORKFLOWS_DIR,
    get_user_templates_dir,
    get_user_workflows_dir,
)

_DEFAULT_SEED_TOP_KEYS = (
    "file",
    "tool",
    "engine",
    "seed",
    "resolution",
    "prediction_id",
    "cost",
    "width",
    "height",
    "frames",
    "fps",
    "workflow",
    "references",
    "params",
    "lineage",
    "qa",
    "bulk",
)
_DEFAULT_SEED_BULK_KEYS = ("prompt", "biometrics")
_LINEAGE_KEYS = frozenset({"grid_seed", "grid_source", "previous_seed"})
_ZERO_OMIT_KEYS = frozenset({"width", "height", "frames", "fps"})


@lru_cache(maxsize=1)
def _load_seed_template_keys() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Load canonical key ordering for .seed sidecars from templates/seed_template.json."""
    tmpl_path = TEMPLATES_DIR / "seed_template.json"
    try:
        raw = json.loads(tmpl_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            top_keys = tuple(raw.keys())
            bulk_section = raw.get("bulk")
            bulk_keys = (
                tuple(bulk_section.keys())
                if isinstance(bulk_section, dict) and bulk_section
                else _DEFAULT_SEED_BULK_KEYS
            )
            return top_keys, bulk_keys
    except Exception:
        pass
    return _DEFAULT_SEED_TOP_KEYS, _DEFAULT_SEED_BULK_KEYS


# ==========================================
# 1. PATH UTILITIES (SSoT)
# ==========================================
def resolve_project_root(project_root: str | Path) -> Path:
    """Resolve project root. REQUIRES explicit project_root.

    No CWD fallback — prevents accidental writes to server directory.
    """
    if not project_root:
        raise ValueError(
            "project_root is required. Pass explicit project_root parameter. "
            "Server must not use CWD (prevents accidental writes to server directory)."
        )
    return Path(project_root).resolve()


def read_project_env_key(project_root: str | Path, key_name: str) -> str:
    """Read key_name strictly from {resolve_project_root(project_root)}/.env, or '' if absent.

    Ignores blank and '#' comment lines, strips optional matching outer quotes, and never
    falls back to server/.env or process environment.
    """
    root = resolve_project_root(project_root)
    key = (key_name or "").strip()
    if not key:
        return ""
    env_path = root / ".env"
    if not env_path.is_file():
        return ""
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name.startswith("export "):
            name = name[7:].strip()
        if name == key:
            val = value.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            return val.strip()
    return ""


def resolve_path(path: str | Path, project_root: str | Path, is_file: bool = False) -> Path:
    """Resolve a path to absolute. If relative, resolve from project_root.

    SSoT for all path resolution in the server.
    Enforces: path must resolve inside project_root, never inside server directory.
    When is_file is True, also verifies that the target exists on disk as a file.
    """
    p = Path(path)
    if p.is_absolute():
        resolved = p.resolve()
    else:
        root = resolve_project_root(project_root)
        resolved = (root / p).resolve()

    # GUARD: never resolve inside server package, editable repo, user config, or model cache dirs
    for protected in get_protected_server_dirs():
        if resolved.is_relative_to(protected):
            raise ValueError(
                f"Path resolves inside server directory ({protected}). "
                "Server must not write to its own directory."
            )

    # Containment: must be inside project_root
    project_root_path = resolve_project_root(project_root)
    try:
        resolved.relative_to(project_root_path)
    except ValueError:
        raise ValueError(f"Path resolves outside project_root ({project_root_path})")

    if is_file and not resolved.is_file():
        raise FileNotFoundError(f"File not found: {resolved}")

    return resolved


def split_paths(value: list[str] | str | None) -> list[str]:
    """Parse comma-separated string or sequence of paths/URIs without splitting inside data: URIs."""
    if not value:
        return []
    if not isinstance(value, str):
        return [str(item).strip() for item in value if str(item).strip()]
    if "data:" not in value.lower():
        return [item.strip() for item in value.split(",") if item.strip()]
    parts = value.split(",")
    parsed: list[str] = []
    idx = 0
    while idx < len(parts):
        chunk = parts[idx].strip()
        if chunk.lower().startswith("data:") and idx + 1 < len(parts):
            parsed.append(f"{chunk},{parts[idx + 1].strip()}")
            idx += 2
        else:
            if chunk:
                parsed.append(chunk)
            idx += 1
    return parsed


def normalize_posix(path: str | Path | None) -> str:
    """Convert any path to forward-slash string. Use for HTML src attributes."""
    if path is None or not str(path).strip():
        return ""
    return Path(path).as_posix()


def normalize_reference_paths(
    references: list[str] | tuple[str, ...],
    project_root: str | Path,
) -> list[str]:
    """Normalize media references for .seed provenance: relative POSIX paths or http(s) URLs (omits data: URIs)."""
    root = Path(project_root).resolve()
    out: list[str] = []
    for ref in references:
        raw = (ref or "").strip()
        if not raw or raw.lower().startswith("data:"):
            continue
        if raw.lower().startswith(("http://", "https://")):
            out.append(raw)
            continue
        try:
            resolved = resolve_path(raw, root)
            out.append(normalize_posix(resolved.relative_to(root)))
        except Exception:
            if len(raw) < 260 and "\n" not in raw:
                out.append(normalize_posix(raw))
    return out


# ==========================================
# 2. SIDECAR UTILITIES (SSoT)
# ==========================================
def sidecar_path(media_path: str | Path) -> Path:
    """Return the canonical .seed sidecar path for a media file."""
    p = Path(media_path)
    if p.suffix == ".seed":
        return p
    return p.with_suffix(".seed")


def read_seed_sidecar(media_path: str | Path) -> dict[str, Any]:
    """Read {stem}.seed as a structured JSON dict, returning {} if absent or invalid."""
    sc = sidecar_path(media_path)
    if not sc.is_file():
        return {}
    try:
        raw = sc.read_text(encoding="utf-8").strip()
    except Exception:
        return {}
    if not raw or not raw.startswith("{"):
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        return {}
    return {}


def get_sidecar_bulk(meta: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    """Read a heavy field from meta['bulk'][key] in a structured .seed dict."""
    if not isinstance(meta, dict):
        return default
    bulk = meta.get("bulk")
    if isinstance(bulk, dict) and key in bulk:
        return bulk[key]
    return default


def read_seed_value(media_path: str | Path) -> str:
    """Return the seed as a string for Markdown synchronization, or '' if absent."""
    data = read_seed_sidecar(media_path)
    val = data.get("seed")
    return str(val) if val is not None else ""


def _is_empty_template_value(key: str, val: Any) -> bool:
    """Return True when a template-declared key holds an empty default placeholder."""
    if val is None:
        return True
    if key in ("seed", "cost"):
        return False
    if key in _ZERO_OMIT_KEYS:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and val == 0
    return val == "" or val == {} or val == []


def _merge_qa_mapping(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Deep-merge lightweight QA sections (`image`, `pose`, `faces`, `video`) into `dst`."""
    for sub, val in src.items():
        if isinstance(val, dict):
            cleaned = {k: v for k, v in val.items() if v is not None}
            if not cleaned:
                continue
            existing_sub = dst.get(sub)
            if isinstance(existing_sub, dict):
                existing_sub.update(cleaned)
            else:
                dst[sub] = cleaned
        elif val is not None:
            dst[sub] = val


def _ingest_sidecar_mapping(
    mapping: dict[str, Any],
    top: dict[str, Any],
    lineage: dict[str, Any],
    qa: dict[str, Any],
    bulk: dict[str, Any],
    bulk_keys_set: frozenset[str],
    *,
    skip_qa: bool = False,
) -> None:
    """Route keys from a sidecar or extra dict into top / lineage / qa / bulk buckets."""
    for k, v in mapping.items():
        if k == "bulk" and isinstance(v, dict):
            bulk.update(v)
        elif k == "lineage" and isinstance(v, dict):
            lineage.update(v)
        elif k == "qa" and isinstance(v, dict):
            if not skip_qa:
                _merge_qa_mapping(qa, v)
        elif k in bulk_keys_set:
            bulk[k] = v
        elif k in _LINEAGE_KEYS:
            lineage[k] = v
        else:
            top[k] = v


def write_seed_sidecar_json(
    media_path: str | Path,
    seed: int | None = None,
    *,
    engine: str = "",
    tool: str = "",
    cost: float | None = None,
    prediction_id: str = "",
    extra: dict[str, Any] | None = None,
    reset_qa: bool = False,
) -> Path | None:
    """Create or merge fields into the unified structured JSON .seed sidecar next to media_path."""
    p = Path(media_path)
    sc = sidecar_path(p)
    existing = read_seed_sidecar(p)
    if not existing and seed is None and not extra and not prediction_id and cost is None and not engine:
        return None

    top_keys, bulk_keys = _load_seed_template_keys()
    top_keys_set = frozenset(top_keys)
    bulk_keys_set = frozenset(bulk_keys)

    top: dict[str, Any] = {}
    lineage: dict[str, Any] = {}
    qa: dict[str, Any] = {}
    bulk: dict[str, Any] = {}

    if existing:
        _ingest_sidecar_mapping(existing, top, lineage, qa, bulk, bulk_keys_set, skip_qa=reset_qa)

    top["file"] = p.name if p.suffix != ".seed" else p.with_suffix("").name
    if seed is not None:
        top["seed"] = int(seed)
    if engine:
        top["engine"] = engine
    if tool:
        top["tool"] = tool
    if cost is not None:
        top["cost"] = round(float(cost), 6)
    if prediction_id:
        top["prediction_id"] = prediction_id
    if extra:
        _ingest_sidecar_mapping(extra, top, lineage, qa, bulk, bulk_keys_set)

    w_val = top.get("width")
    h_val = top.get("height")
    if (
        isinstance(w_val, (int, float))
        and not isinstance(w_val, bool)
        and isinstance(h_val, (int, float))
        and not isinstance(h_val, bool)
        and int(w_val) > 0
        and int(h_val) > 0
    ):
        top["resolution"] = f"{int(w_val)}x{int(h_val)}"

    ordered: dict[str, Any] = {}
    for k in top_keys:
        if k in ("lineage", "qa", "bulk") or k not in top:
            continue
        val = top[k]
        if _is_empty_template_value(k, val):
            continue
        ordered[k] = val

    for k, val in top.items():
        if k in top_keys_set or k in ("lineage", "qa", "bulk"):
            continue
        ordered[k] = val

    clean_lineage = {k: v for k, v in lineage.items() if v is not None and v != ""}
    if clean_lineage:
        ordered["lineage"] = clean_lineage

    clean_qa = {k: v for k, v in qa.items() if v is not None and v != {} and v != ""}
    if clean_qa:
        ordered["qa"] = clean_qa

    clean_bulk: dict[str, Any] = {}
    for bk in bulk_keys:
        if bk not in bulk:
            continue
        bval = bulk[bk]
        if bval is None or bval == "" or bval == {} or bval == []:
            continue
        clean_bulk[bk] = bval
    for bk, bval in bulk.items():
        if bk in bulk_keys_set:
            continue
        if bval is None or bval == "" or bval == {} or bval == []:
            continue
        clean_bulk[bk] = bval
    if clean_bulk:
        ordered["bulk"] = clean_bulk

    sc.parent.mkdir(parents=True, exist_ok=True)
    sc.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    return sc


def record_sidecar_qa(
    source_path: str | Path,
    project_root: str | Path,
    section: str,
    payload: dict[str, Any],
) -> Path | None:
    """Merge a lightweight QA verdict into an already-existing `wip/*.seed` sidecar.

    Never creates new sidecars and never writes outside `{project_root}/wip/`.
    """
    if not section or not isinstance(payload, dict):
        return None
    clean_payload = {k: v for k, v in payload.items() if v is not None}
    if not clean_payload:
        return None
    raw_src = str(source_path or "").strip()
    if not raw_src or classify_source(raw_src) != SOURCE_PATH_OR_BASE64:
        return None
    try:
        root = resolve_project_root(project_root)
        resolved = resolve_path(raw_src, root, is_file=True)
    except (FileNotFoundError, ValueError):
        return None
    wip_dir = (root / "wip").resolve()
    if not resolved.is_relative_to(wip_dir):
        return None
    if not sidecar_path(resolved).is_file():
        return None
    return write_seed_sidecar_json(resolved, extra={"qa": {section: clean_payload}})


def copy_seed_sidecar(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    tool: str = "",
    engine: str = "",
    cost: float | None = 0.0,
    extra: dict[str, Any] | None = None,
    lineage_prefix: str = "",
    project_root: str | Path | None = None,
) -> Path | None:
    """Propagate seed provenance from source_path to destination_path sidecar.

    Skips ephemeral destinations under ``tmp/`` and returns ``None``.
    Always propagates ``src_meta.get("seed")`` when present. When ``lineage_prefix`` is
    non-empty and ``source_path`` carries a seed, records ``{lineage_prefix}_seed`` and
    ``{lineage_prefix}_source`` inside ``lineage``. When ``destination_path`` previously
    held a different seed, preserves it under ``lineage.previous_seed``.
    """
    dest_p = Path(destination_path)
    if project_root is not None:
        try:
            rel_parts = dest_p.resolve().relative_to(Path(project_root).resolve()).parts
            if rel_parts and rel_parts[0].lower() == "tmp":
                return None
        except ValueError:
            pass
    elif dest_p.parent.name.lower() == "tmp":
        return None

    src_meta = read_seed_sidecar(source_path)
    src_seed = src_meta.get("seed")
    extra_copy: dict[str, Any] = dict(extra) if extra else {}
    lineage: dict[str, Any] = {}
    if isinstance(extra_copy.get("lineage"), dict):
        lineage.update(extra_copy.pop("lineage"))

    if lineage_prefix and src_seed is not None:
        lineage.setdefault(f"{lineage_prefix}_seed", src_seed)
        lineage.setdefault(f"{lineage_prefix}_source", Path(source_path).name)

    existing = read_seed_sidecar(destination_path)
    existing_seed = existing.get("seed")
    if existing_seed is not None and src_seed is not None and existing_seed != src_seed:
        lineage.setdefault("previous_seed", existing_seed)

    if lineage:
        extra_copy["lineage"] = lineage

    eng = engine or src_meta.get("engine", "pillow")
    return write_seed_sidecar_json(
        destination_path,
        seed=src_seed,
        engine=eng,
        tool=tool,
        cost=cost,
        extra=extra_copy or None,
    )


# SSoT Canonical aliases for unified sidecar operations
read_sidecar = read_seed_sidecar
write_sidecar = write_seed_sidecar_json
copy_sidecar = copy_seed_sidecar


# ==========================================
# 3. TEMPLATE UTILITIES
# ==========================================
def _template_roots() -> tuple[Path, ...]:
    """Return ordered read-only template roots: user override, pack data dirs, then Core bundled."""
    roots: list[Path] = []
    user_dir = get_user_templates_dir()
    if user_dir is not None:
        roots.append(user_dir.resolve())
    for pack_data in get_pack_data_dirs():
        pack_tpl = (pack_data / "templates").resolve()
        if pack_tpl.is_dir() and pack_tpl not in roots:
            roots.append(pack_tpl)
    bundled = TEMPLATES_DIR.resolve()
    if bundled not in roots:
        roots.append(bundled)
    return tuple(roots)


def _workflow_roots() -> tuple[Path, ...]:
    """Return ordered read-only workflow roots: user override, pack data dirs, then Core bundled."""
    roots: list[Path] = []
    user_dir = get_user_workflows_dir()
    if user_dir is not None:
        roots.append(user_dir.resolve())
    for pack_data in get_pack_data_dirs():
        pack_wf = (pack_data / "workflows").resolve()
        if pack_wf.is_dir() and pack_wf not in roots:
            roots.append(pack_wf)
    bundled = WORKFLOWS_DIR.resolve()
    if bundled not in roots:
        roots.append(bundled)
    return tuple(roots)


def resolve_template_path(
    template_path: str,
    project_root: str | Path | None = None,
) -> Path:
    """Resolve a template file path: .opencode/templates/ -> user paths.templates -> bundled -> project_root."""
    raw = (template_path or "").strip()
    if not raw:
        raise FileNotFoundError("Template path is empty.")

    p = Path(raw)
    srv_roots = _template_roots()

    if p.is_absolute():
        resolved_abs = p.resolve()
        for root_dir in srv_roots:
            if resolved_abs.is_relative_to(root_dir):
                if resolved_abs.is_file():
                    return resolved_abs
                raise FileNotFoundError(f"Template not found: {template_path}")
        if project_root is not None:
            return resolve_path(raw, project_root, is_file=True)
        raise FileNotFoundError(f"Template not found: {template_path}")

    if project_root is not None:
        proj_tmpl_dir = (resolve_project_root(project_root) / ".opencode" / "templates").resolve()
        cand_proj = (proj_tmpl_dir / p).resolve()
        if cand_proj.is_relative_to(proj_tmpl_dir) and cand_proj.is_file():
            return cand_proj

    for root_dir in srv_roots:
        cand_srv = (root_dir / p).resolve()
        if cand_srv.is_relative_to(root_dir) and cand_srv.is_file():
            return cand_srv

    if project_root is not None:
        return resolve_path(raw, project_root, is_file=True)

    raise FileNotFoundError(f"Template not found: {template_path}")


def read_template(filename: str, project_root: str | Path | None = None) -> str:
    """Read a template file (.opencode/templates/ -> user paths.templates -> pack data -> bundled)."""
    path: Path | None = None
    if project_root is not None:
        proj_tmpl_dir = (resolve_project_root(project_root) / ".opencode" / "templates").resolve()
        cand_proj = (proj_tmpl_dir / filename).resolve()
        if cand_proj.is_relative_to(proj_tmpl_dir) and cand_proj.is_file():
            path = cand_proj

    if path is None:
        for root_dir in _template_roots():
            cand = (root_dir / filename).resolve()
            if cand.is_relative_to(root_dir) and cand.is_file():
                path = cand
                break

    if path is None:
        return f"[Template not found: {TEMPLATES_DIR / filename}]"

    return path.read_text(encoding="utf-8")


def discover_enhancer_templates(
    project_root: str | Path | None = None,
    suffix: str = "_promptEnhancer.md",
    templates_dir: Path | None = None,
) -> dict[str, Path]:
    """Discover `*_promptEnhancer.md` profiles (bundled -> pack data -> user paths.templates -> .opencode/templates/)."""
    found: dict[str, Path] = {}
    search_dirs: list[Path] = []
    if templates_dir is not None:
        search_dirs.append(Path(templates_dir))
    else:
        search_dirs.append(TEMPLATES_DIR)
        for pack_data in get_pack_data_dirs():
            pack_tpl = pack_data / "templates"
            if pack_tpl.is_dir():
                search_dirs.append(pack_tpl)
        user_dir = get_user_templates_dir()
        if user_dir is not None and user_dir.is_dir():
            search_dirs.append(user_dir)
    if project_root:
        proj_dir = resolve_project_root(project_root) / ".opencode" / "templates"
        if proj_dir.is_dir():
            search_dirs.append(proj_dir)

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob(f"*{suffix}")):
            found[p.name[:-len(suffix)].lower()] = p
    return found


def resolve_workflow_path(
    filename: str,
    *,
    project_root: str | Path | None = None,
    workflows_dir: Path | None = None,
) -> Path:
    """Resolve a workflow JSON file symmetrically to templates.

    Precedence:
    1. Explicit `workflows_dir` argument (when provided).
    2. `{project_root}/.opencode/workflows/` (per-project override).
    3. User `paths.workflows` from `config.yaml` (per-machine override).
    4. Optional pack `data_dir/workflows/` (e.g., `yolkmcp-studio`).
    5. Core bundled `WORKFLOWS_DIR`.
    """
    if workflows_dir is not None:
        base = Path(workflows_dir).resolve()
        cand = (base / filename).resolve()
        if cand.is_relative_to(base) and cand.is_file():
            return cand
        raise FileNotFoundError(f"workflow template not found: {base / filename}")

    if project_root is not None:
        proj_wf_dir = (resolve_project_root(project_root) / ".opencode" / "workflows").resolve()
        cand_proj = (proj_wf_dir / filename).resolve()
        if cand_proj.is_relative_to(proj_wf_dir) and cand_proj.is_file():
            return cand_proj

    for root_dir in _workflow_roots():
        cand = (root_dir / filename).resolve()
        if cand.is_relative_to(root_dir) and cand.is_file():
            return cand

    raise FileNotFoundError(f"workflow template not found: {WORKFLOWS_DIR.resolve() / filename}")


def resolve_template_text(
    template_path: str,
    project_root: str | Path | None = None,
) -> str:
    """Resolve and read a template (.opencode/templates/ -> user -> pack data -> bundled -> project_root)."""
    resolved = resolve_template_path(template_path, project_root=project_root)
    return resolved.read_text(encoding="utf-8")
