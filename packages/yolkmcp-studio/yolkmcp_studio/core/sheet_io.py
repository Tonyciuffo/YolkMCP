"""CGI asset naming, Markdown sheet initialization, and media/seed sync for YolkMCP Studio."""
from __future__ import annotations

from pathlib import Path
import re

from yolkmcp.core.io_manager import (
    normalize_posix,
    read_seed_value,
    read_template,
    resolve_path,
    resolve_project_root,
    resolve_template_text,
)
from yolkmcp_studio.core.asset_registry import (
    ASSET_REGISTRY,
    asset_filename,
    get_asset_config,
    render_view_blocks_md,
)


_SEED_LINE_BODY = r"\*Seed:(?:\*\s*(?P<after>.*?)|\s+(?P<inside>.*?)\*)"
_SEED_LINE_RE = re.compile(rf"^{_SEED_LINE_BODY}$")


def parse_seed_line(line: str) -> str | None:
    """Extract seed value from `*Seed:* value` or `*Seed: value*`, or None when not a seed line."""
    m = _SEED_LINE_RE.match(line)
    if not m:
        return None
    val = m.group("after") if m.group("after") is not None else m.group("inside")
    return val.strip()


def build_path(name: str, view: str, asset_type: str, project_root: str | Path) -> str:
    """Construct destination path inside wip/ from structured asset parameters."""
    from yolkmcp_studio.core.asset_checker import normalize_asset_name

    clean_name = normalize_asset_name(name, field="name")
    clean_view = normalize_asset_name(view, field="view") if (view or "").strip() else ""
    rel = f"wip/{asset_filename(asset_type, clean_view, clean_name)}"
    return str(resolve_path(rel, project_root))


def read_sheet_template(filename: str, project_root: str | Path | None = None) -> str:
    """Read a sheet template and expand `{{view_blocks}}` from `ASSET_REGISTRY`."""
    content = read_template(filename, project_root=project_root)
    if content.startswith("[Template not found:"):
        return content
    for asset_type, cfg in ASSET_REGISTRY.items():
        if cfg.get("md_template") == filename:
            return content.replace("{{view_blocks}}", render_view_blocks_md(asset_type))
    return content


def resolve_sheet_template_text(
    template_path: str,
    project_root: str | Path | None = None,
    asset_type: str = "",
) -> str:
    """Resolve and read a sheet template, expanding `{{view_blocks}}` when `asset_type` is set."""
    content = resolve_template_text(template_path, project_root=project_root)
    if asset_type:
        content = content.replace("{{view_blocks}}", render_view_blocks_md(asset_type))
    return content


def sheet_md_path(project_root: str | Path, asset_type: str, name: str) -> Path:
    """Return the canonical WIP Markdown path for an asset sheet or storyboard."""
    from yolkmcp_studio.core.asset_checker import normalize_asset_name

    clean_name = normalize_asset_name(name, field="name")
    root = resolve_project_root(project_root)
    if asset_type == "sb":
        return root / "wip" / f"sb_{clean_name}_storyboard.md"
    return root / "wip" / f"{asset_type}_{clean_name}_sheet.md"


def init_sheet_from_template(
    project_root: str | Path,
    asset_type: str,
    name: str,
    reference_image: str = "",
    template_path: str = "",
) -> Path:
    """Materialize the SSoT or custom Markdown template into `wip/` if it does not exist yet."""
    from yolkmcp_studio.core.asset_checker import normalize_asset_name

    clean_name = normalize_asset_name(name, field="name")
    md_path = sheet_md_path(project_root, asset_type, clean_name)
    root = md_path.parent.parent
    if not root.exists():
        return md_path

    clean_template_path = (template_path or "").strip()
    if clean_template_path:
        content = resolve_sheet_template_text(
            clean_template_path, project_root=root, asset_type=asset_type
        )
        if md_path.is_file():
            return md_path
    else:
        if md_path.is_file():
            return md_path
        cfg = get_asset_config(asset_type)
        template_name = cfg.get("md_template", "")
        if not template_name:
            return md_path
        content = read_sheet_template(template_name, project_root=root)

    content = re.sub(r"^#\s+.+$", f"# {clean_name}", content, count=1, flags=re.MULTILINE)
    if asset_type == "sb":
        content = re.sub(
            r"^-\s+\*\*Project:\*\*\s*$",
            f"- **Project:** {clean_name}",
            content,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        content = re.sub(
            r"^-\s+\*\*Name:\*\*\s*$",
            f"- **Name:** {clean_name}",
            content,
            count=1,
            flags=re.MULTILINE,
        )
    if reference_image:
        ref_str = normalize_posix(reference_image)
        content = re.sub(
            r"^-\s+\*\*Reference Image:\*\*[ \t]*$",
            lambda m: f"- **Reference Image:** {ref_str}",
            content,
            count=1,
            flags=re.MULTILINE,
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(content, encoding="utf-8")
    return md_path


def sync_sheet_media_md(
    project_root: str | Path, asset_type: str, name: str
) -> bool:
    """Deterministically update empty image tags and seeds in wip/{type}_{name}_sheet.md."""
    from yolkmcp_studio.core.asset_checker import normalize_asset_name

    root = resolve_project_root(project_root)
    clean_name = normalize_asset_name(name, field="name")
    md_path = sheet_md_path(root, asset_type, clean_name)

    if not md_path.is_file():
        return False

    content = md_path.read_text(encoding="utf-8")
    original = content

    try:
        cfg = get_asset_config(asset_type)
    except KeyError:
        return False

    if asset_type in ("char", "loc", "prop"):
        blocks = cfg.get("prompt_blocks", [])
        for _sec, views in blocks:
            for view, m_label, _b_label in views:
                img_path = None
                if asset_type in ("char", "prop"):
                    stk = root / "wip" / asset_filename("stk", view, clean_name)
                    if stk.is_file():
                        img_path = stk
                if img_path is None:
                    raw = root / "wip" / asset_filename(asset_type, view, clean_name)
                    if raw.is_file():
                        img_path = raw

                if not img_path:
                    continue

                raw_render = root / "wip" / asset_filename(asset_type, view, clean_name)
                seed_val = read_seed_value(raw_render) or read_seed_value(img_path)

                norm_path = normalize_posix(img_path.relative_to(root))

                empty_tag = f"![{m_label}]()"
                filled_tag = f"![{m_label}]({norm_path})"
                if empty_tag in content:
                    content = content.replace(empty_tag, filled_tag, 1)
                elif img_path.name.startswith("stk_"):
                    raw_pattern = rf"!\[{re.escape(m_label)}\]\([^)]*?\b{re.escape(asset_type)}_{re.escape(clean_name)}_.*?\b\.png\)"
                    content = re.sub(raw_pattern, filled_tag, content)

                if seed_val:
                    seed_pat = rf"(!\[{re.escape(m_label)}\]\([^\)]+\)\s*\n)\*Seed:(?:\*[^\n]*|\s+[^\n]*\*)"
                    content = re.sub(seed_pat, rf"\g<1>*Seed:* {seed_val}", content)

    elif asset_type == "sb":
        scene_matches = re.finditer(r"##\s+Scene\s+(\d+)", content)
        for sm in scene_matches:
            scene_num = int(sm.group(1))
            img_file = root / "wip" / asset_filename("sb", f"scene_{scene_num}", clean_name)
            if not img_file.is_file():
                continue
            seed_val = read_seed_value(img_file)
            norm_path = normalize_posix(img_file.relative_to(root))

            scene_block_pat = rf"(##\s+Scene\s+{scene_num}\b[\s\S]*?)(!\[[^\]]*\]\(\))([\s\S]*?(?=##\s+Scene|\Z))"
            m_block = re.search(scene_block_pat, content)
            if m_block:
                pre, tag, post = m_block.groups()
                new_tag = f"![Scene {scene_num}]({norm_path})"
                content = content.replace(pre + tag + post, pre + new_tag + post, 1)

            if seed_val:
                seed_pat = rf"(!\[Scene\s+{scene_num}\]\([^\)]+\)\s*\n)\*Seed:(?:\*[^\n]*|\s+[^\n]*\*)"
                content = re.sub(seed_pat, rf"\g<1>*Seed:* {seed_val}", content)

    if content != original:
        md_path.write_text(content, encoding="utf-8")
        return True
    return False
