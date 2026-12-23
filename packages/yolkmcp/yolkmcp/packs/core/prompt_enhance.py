from __future__ import annotations

from pathlib import Path

from yolkmcp.core.errors import tool_error
from yolkmcp.core.io_manager import discover_enhancer_templates, resolve_template_text
from yolkmcp.core.mcp_instance import mcp

_ENHANCER_SUFFIX = "_promptEnhancer.md"
TEMPLATES_DIR: Path | None = None


def _discover_enhancer_templates(project_root: str | Path | None = None) -> dict[str, Path]:
    """Discover *_promptEnhancer.md profiles (.opencode/templates/ -> user -> bundled)."""
    return discover_enhancer_templates(
        project_root=project_root,
        suffix=_ENHANCER_SUFFIX,
        templates_dir=TEMPLATES_DIR,
    )


@mcp.tool()
def prompt_enhance(
    prompt: str,
    target: str = "flux3",
    aspect_ratio: str = "",
    expand: bool = False,
    template_path: str = "",
    project_root: str = "",
) -> str:
    """Compile model-specific prompt formatting or expansion spec from project or server templates.

    Discovers `*_promptEnhancer.md` in `{project_root}/.opencode/templates/` first, then server `templates/`.

    Args:
        prompt: Draft prompt to format (`expand=False`) or short concept to expand (`expand=True`).
        target: Profile ('flux3', 'krea2', 'ltx25', 'minimaxh3', 'seedance25', 'image').
        aspect_ratio: Optional ratio/size hint (e.g. '1024:1024', '16:9').
        expand: False formats strictly to target grammar without inflating length or inventing details; True expands short concepts.
        template_path: Custom enhancer template path (overrides target).
        project_root: Optional project root for project-local templates.
    """
    if not prompt or not prompt.strip():
        return tool_error("prompt must not be empty.")

    proj_arg = project_root.strip() or None

    if template_path and template_path.strip():
        try:
            rules = resolve_template_text(
                template_path.strip(),
                project_root=proj_arg,
            ).strip()
        except (FileNotFoundError, ValueError) as e:
            return tool_error(str(e))
        profile_label = Path(template_path.strip()).stem
    else:
        discovered = _discover_enhancer_templates(proj_arg)
        key = target.strip().lower()
        if key not in discovered:
            valid = ", ".join(sorted(discovered.keys()))
            return tool_error(f"Unknown target '{target}'. Valid targets: {valid}")
        rules = discovered[key].read_text(encoding="utf-8").strip()
        profile_label = key

    if expand:
        mode_line = (
            "MODE: EXPAND (expand=True) — Upsample the short input concept into one complete, "
            "concrete production prompt following this target's structure and expanded word range "
            "while preserving every explicit constraint."
        )
        input_heading = "### Input Concept to Expand"
    else:
        mode_line = (
            "MODE: FORMAT ONLY (expand=False) — Reformat and order the input strictly into this "
            "target's syntax, field/tag structure, and generative voice without inflating word "
            "count or inventing unstated subjects, facial traits, wardrobe, props, camera moves, "
            "or setting details. Preserve compact length (e.g. ~50–60 word sheet prompts)."
        )
        input_heading = "### Input Prompt to Format"

    canvas_line = f"TARGET CANVAS: {aspect_ratio.strip()}\n" if aspect_ratio and aspect_ratio.strip() else ""
    return (
        f"### Prompt Enhancer Specification (`{profile_label}`)\n"
        f"{mode_line}\n\n"
        f"{rules}\n\n"
        f"---\n"
        f"{input_heading}\n"
        f"{canvas_line}{prompt.strip()}\n"
    )
