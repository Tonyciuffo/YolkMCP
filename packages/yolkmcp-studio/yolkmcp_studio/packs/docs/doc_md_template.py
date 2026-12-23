"""Agnostic Markdown (.md) template initializer, AssetSheet validator, and registry appendix."""
from __future__ import annotations

import json
import re

from yolkmcp_studio.core.asset_checker import AssetSheet, normalize_asset_name
from yolkmcp_studio.core.asset_registry import ASSET_REGISTRY, asset_filename, get_asset_config, view_manifest
from yolkmcp.core.errors import tool_error
from yolkmcp_studio.core.sheet_io import init_sheet_from_template, sheet_md_path
from yolkmcp.core.io_manager import (
    normalize_posix,
    resolve_project_root,
)
from yolkmcp.core.mcp_instance import mcp

_SHEETED_TYPES = tuple(k for k, v in ASSET_REGISTRY.items() if v.get("md_template"))
_SCENE_HEADER_RE = re.compile(r"^##\s+Scene\s+(\d+)\b", re.MULTILINE)


@mcp.tool()
def doc_md_template(
    asset_type: str,
    name: str,
    project_root: str,
    reference_image: str = "",
    template_path: str = "",
) -> str:
    """Initialize or validate the canonical Markdown (.md) exchange template and return its registry JSON.

    Creates wip/{type}_{name}_sheet.md (or sb_{name}_storyboard.md) when absent; when already on disk
    (sheet_existed=True), runs AssetSheet.diff()/issues() and returns extracted verbatim view/scene prompts.

    Args:
        asset_type: Templated type ('char', 'loc', 'prop', 'sb').
        name: Asset identifier in snake_case.
        project_root: Project root path. REQUIRED.
        reference_image: Optional reference path pre-filled on init.
        template_path: Optional custom MD template path.
    """
    try:
        project_root_path = resolve_project_root(project_root)
    except ValueError as e:
        return tool_error(str(e))

    asset_key = (asset_type or "").strip().lower()
    try:
        cfg = get_asset_config(asset_key)
    except KeyError as e:
        return tool_error(str(e.args[0] if e.args else e))

    if not cfg.get("md_template"):
        valid = ", ".join(_SHEETED_TYPES)
        return tool_error(
            f"asset_type '{asset_key}' is sheetless and has no Markdown template. Valid templated types: {valid}"
        )

    try:
        clean_name = normalize_asset_name(name, field="name")
    except ValueError as e:
        return tool_error(str(e))

    md_path = sheet_md_path(project_root_path, asset_key, clean_name)
    sheet_existed = md_path.is_file()

    try:
        init_sheet_from_template(
            project_root_path,
            asset_key,
            clean_name,
            reference_image=reference_image,
            template_path=template_path,
        )
    except (FileNotFoundError, ValueError) as e:
        return tool_error(str(e))

    sheet = AssetSheet.load(project_root_path, asset_key, clean_name) if sheet_existed else None

    sizes = cfg.get("view_sizes", {})
    views_payload = []
    for m in view_manifest(asset_key):
        entry: dict = {
            "view": m["name"],
            "label": m["label"],
            "filename": f"wip/{asset_filename(asset_key, m['name'], clean_name)}",
            "size": list(sizes[m["name"]]) if m["name"] in sizes else None,
        }
        if sheet is not None:
            entry["prompt"] = sheet.view_prompt(m["name"])
        views_payload.append(entry)

    turntable_cfg = cfg.get("turntable", {})
    turntable_payload = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in turntable_cfg.items()
    }

    payload: dict = {
        "status": "success",
        "asset_type": asset_key,
        "name": clean_name,
        "sheet_path": normalize_posix(md_path.relative_to(project_root_path)),
        "sheet_existed": sheet_existed,
        "anchor_view": cfg.get("anchor_view", ""),
        "subject_view": cfg.get("subject_view", ""),
        "views": views_payload,
        "turntable": turntable_payload,
        "scaffolds": list(cfg.get("scaffolds", [])),
    }
    if cfg.get("study_views"):
        payload["study_views"] = [
            {
                "view": sv,
                "filename": f"wip/{asset_filename(asset_key, sv, clean_name)}",
                "size": list(sizes[sv]) if sv in sizes else None,
            }
            for sv in cfg["study_views"]
        ]
    if asset_key == "sb" and "scene" in sizes:
        payload["scene_size"] = list(sizes["scene"])

    if sheet is not None:
        diff_info = sheet.diff()
        payload["sheet_check"] = {
            "compiled_fields": diff_info["compiled_fields"],
            "total_fields": diff_info["total_fields"],
            "compiled_ratio": round(diff_info["compiled_ratio"], 3),
            "uncompiled_fields": diff_info["uncompiled_fields"],
            "missing_labels": diff_info["missing_labels"],
            "issues": sheet.issues(),
        }
        if asset_key == "sb":
            scene_nums = sorted({int(m.group(1)) for m in _SCENE_HEADER_RE.finditer(sheet.text)})
            payload["scenes"] = [
                {
                    "view": f"scene_{n}",
                    "filename": f"wip/{asset_filename('sb', f'scene_{n}', clean_name)}",
                    "prompt": sheet.view_prompt(f"scene_{n}"),
                }
                for n in scene_nums
            ]

    return json.dumps(payload, ensure_ascii=False, indent=2)
