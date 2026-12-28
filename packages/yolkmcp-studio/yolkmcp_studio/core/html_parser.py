"""
HTML builders for character sheets, locations, props, and storyboards.

Parses the Markdown the templates emit and produces styled HTML using templates.
Internal infrastructure in yolkmcp_studio.core/ — consumed by yolkmcp_studio.packs/docs/doc_md_to_html.py
and kept out of packs/ so pack directories contain only @mcp.tool() modules.
"""

import re
import unicodedata
from pathlib import Path
from yolkmcp.core.io_manager import normalize_posix
from yolkmcp_studio.core.asset_registry import get_asset_config, view_manifest
from yolkmcp_studio.core.asset_checker import parse_field_line
from yolkmcp_studio.core.image_io import extract_dominant_palette, optimize_raster_for_pdf
from yolkmcp.core.source_utils import is_remote_source, is_uri_source


# ==========================================
# VIEW LABEL -> VIEW NAME MAPPING
# ==========================================
def _get_view_label_to_name_map(asset_type: str) -> dict:
    """Map manifest_label (e.g., 'Front 3/4 Left (45°)', 'In-Use') -> view_name (e.g., 'front_l', 'in_use').
    Used by parser to resolve explicit alt text in ![ViewLabel]() to registry slot keys.
    """
    if not asset_type:
        return {}
    return {m['label']: m['name'] for m in view_manifest(asset_type)}


# ==========================================
# GENERIC SECTION ROUTER
# ==========================================
def _route_section(section_name: str, sections_config: dict, target_left: list, target_right: list) -> tuple[list | None, list]:
    """Route a section to left or right panel based on config.

    Returns: (current_target, updated_fields)
    """
    right = sections_config.get('right', set())
    prompt = sections_config.get('prompt', set())
    skip = sections_config.get('skip', set())

    if section_name in skip or section_name in prompt:
        return None, []
    elif section_name in right:
        target_right.append(f'<div class="section-title">{section_name}</div>')
        return target_right, []
    else:
        target_left.append(f'<div class="section-title">{section_name}</div>')
        return target_left, []


def _flush_fields_to_target(current_fields: list, target: list):
    """Flush accumulated field divs to a target panel."""
    if current_fields and target is not None:
        for label, value in current_fields:
            target.append(f'<div class="data-row"><span class="field-label">{label}:</span> <span class="field-value">{value}</span></div>')


# ==========================================
# MARKDOWN PARSERS
# ==========================================
def _seed_value(line: str) -> str | None:
    """Read the seed recorded on the line under a media reference.

    The seed is the value a render was produced from, so the parser binds it to the image
    above and the sheet prints it beside that image. The line belongs to the reference, not
    to the text that follows it, which is why it stands alone.

        "*Seed:* 810001"  -> "810001"
        "*Seed:* -1"      -> "-1"
        "*Seed:*"         -> ""      the tag is written, its value not recorded yet
        "Seed: 810001"    -> None

    The tag carries a value or carries none, and the line is a seed line in both cases; the
    sheets write the tag before a render fills it, so an unfilled view reads as a seed line
    with nothing on it. "" says that, and None says the line is not a seed line at all -
    which the caller reads as prose, a prompt written under the image by hand.

    The sheets show '-' for a view that records no seed, which the caller applies.
    """
    m = re.match(r'^\*Seed:\*\s*(.*?)$', line)
    return m.group(1).strip() if m else None


def parse_asset_sheet(md_text: str, sections_config: dict) -> dict:
    """
    Parse a character sheet (or similar asset type) in the markdown the templates emit:
    - ## Section headers
    - - **Field:** value entries
    - ![alt](path) images, each followed on its own line by *Seed:* value
    Returns {text_left, text_right, images}.
    text_left/text_right contain section-title divs and data-table blocks.
    """
    sections_left = []
    sections_right = []
    images = []
    current_target = None
    current_section = None
    current_fields = []
    prompt_queue = []

    lines = md_text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Skip YAML frontmatter (if present)
        if i == 0 and line == '---':
            i += 1
            while i < len(lines) and lines[i].strip() != '---':
                i += 1
            i += 1
            continue

        # Skip empty lines
        if not line:
            i += 1
            continue

        # Skip horizontal rules
        if line == '---':
            i += 1
            continue

        # Section header: ## Section Name
        section_match = re.match(r'^##\s+(.+?)$', line)
        if section_match:
            _flush_fields_to_target(current_fields, current_target)
            current_section = section_match.group(1).strip()
            current_target, current_fields = _route_section(
                current_section, sections_config, sections_left, sections_right
            )
            i += 1
            continue

        # Image: ![alt](path)
        img_match = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line)
        if img_match:
            alt = img_match.group(1).strip()
            path = img_match.group(2).strip()
            filename = Path(path).name
            prompt_text = ''
            seed = '-'

            # Check if there's a pending prompt from a field
            if prompt_queue:
                prompt_text = prompt_queue.pop(0)

            # Check next lines for prompt text and seed (`*Seed:* value`)
            j = i + 1
            if j < len(lines):
                next_line = lines[j].strip()
                seed_val = _seed_value(next_line)
                if seed_val is not None:
                    seed = seed_val or '-'
                    j += 1
                    if j < len(lines):
                        next_line = lines[j].strip()
                        if next_line and not next_line.startswith(('-', '#', '![')):
                            prompt_text = next_line
                            j += 1
                elif next_line and not next_line.startswith(('-', '#', '![')):
                    # Plain text prompt
                    prompt_text = next_line
                    j += 1
                    if j < len(lines):
                        seed_val = _seed_value(lines[j].strip())
                        if seed_val is not None:
                            seed = seed_val or '-'
                            j += 1

            images.append({
                'filename': filename,
                'description': alt,
                'declared_view': alt,  # explicit view label from ![ViewLabel]()
                'prompt': prompt_text,
                'seed': seed,
                'full_path': path,
            })
            i = j
            continue

        # Field: - **Label:** value
        parsed_field = parse_field_line(line)
        if parsed_field:
            label, value = parsed_field
            prompt = sections_config.get('prompt', set())
            if current_section in prompt:
                prompt_queue.append(value)
            elif current_target is not None:
                current_fields.append((label, value))
            i += 1
            continue

        i += 1

    _flush_fields_to_target(current_fields, current_target)

    return {
        'text_left': ''.join(sections_left),
        'text_right': ''.join(sections_right),
        'images': images,
    }


def parse_storyboard(md_text: str) -> dict:
    """
    Parse a storyboard in the Markdown the storyboard template emits:
    - # Title
    - ## Scene N headers
    - - **Field:** value entries
    - ![alt](path) images, each followed on its own line by *Seed:* value
    Returns {title, scenes: [{number, subjects, location, camera, description, props, dialogue, image_path, seed}]}.
    """
    scenes = []
    current_scene = None
    title = "Untitled"

    lines = md_text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Skip YAML frontmatter (if present)
        if i == 0 and line == '---':
            i += 1
            while i < len(lines) and lines[i].strip() != '---':
                i += 1
            i += 1
            continue

        # Skip empty lines
        if not line:
            i += 1
            continue

        # Title from first H1
        h1_match = re.match(r'^#\s+(.+?)$', line)
        if h1_match and title == "Untitled":
            title = h1_match.group(1).strip()
            i += 1
            continue

        # Scene header: ## Scene N (strict — no title, per template SSoT)
        scene_match = re.match(r'^##\s+Scene\s+(\d+)$', line)
        if scene_match:
            scene_num = int(scene_match.group(1))
            current_scene = {
                'number': scene_num,
                'subjects': '',
                'location': '',
                'camera': '',
                'description': '',
                'props': '',
                'dialogue': '',
                'image_path': '',
                'seed': '-',
            }
            scenes.append(current_scene)
            i += 1
            continue

        # Per-scene fields: - **Field:** value
        if current_scene:
            parsed_field = parse_field_line(line)
            if parsed_field:
                raw_label = parsed_field[0].strip().lower()
                label = raw_label.replace(' ', '_')
                value = parsed_field[1].strip()

                # Subjects: the templates emit "Subjects:". "Subjects (N):" is also read, since a document may\n                # carry it; the sheets always print it back as "Subjects:".
                if raw_label.startswith('subject'):
                    val_strip = re.sub(r'^(?:subjects?\s*\(\s*\d+\s*\):?|\(?\s*\d+\s*\)?\s*[-—:]?)\s*', '', value, flags=re.IGNORECASE).strip()
                    current_scene['subjects'] = val_strip if val_strip else value
                    i += 1
                    continue

                if label in current_scene:
                    current_scene[label] = value
                elif raw_label in current_scene:
                    current_scene[raw_label] = value
                i += 1
                continue

        # Image: ![alt](path)
        img_match = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line)
        if img_match and current_scene:
            path = img_match.group(2).strip()
            current_scene['image_path'] = path
            seed = '-'
            if i + 1 < len(lines):
                seed_val = _seed_value(lines[i + 1].strip())
                if seed_val is not None:
                    seed = seed_val or '-'
                    i += 1
            current_scene['seed'] = seed
            i += 1
            continue

        i += 1

    return {'title': title, 'scenes': scenes}


# ==========================================
# GENERIC PARSER + SLOT MAP BUILDER
# ==========================================
def _build_slot_maps_from_config(slot_map: dict) -> tuple[dict, dict]:
    """Build image_slots and prompt_slots from a registry slot_map config."""
    image_slots = dict(slot_map)
    prompt_slots = {}
    for view, slot in slot_map.items():
        prompt_slots[view] = f'prompt_{slot.removeprefix("img_")}'
    return image_slots, prompt_slots


# ==========================================
# HTML BUILDERS
# ==========================================
def _props_row(props: str) -> str:
    """The props line of a scene, or nothing when the scene declares no props.

    The placeholder sits at the end of the camera row's line, and the fragment carries its
    own leading newline and indent. Empty output therefore collapses cleanly: a board
    written without props renders byte-for-byte as it did before props existed, with no
    empty label and no stray blank line left behind.
    """
    props = (props or '').strip()
    if not props:
        return ''
    return (f'\n                        <div class="scene-meta">'
            f'<span class="field-label">Props:</span> {props}</div>')


_IMG_TAG_RE = re.compile(r'<img\b[^>]*>', re.IGNORECASE)
_IMG_SRC_RE = re.compile(r'\bsrc\s*=\s*"([^"]*)"', re.IGNORECASE)
_IMG_WIDTH_RE = re.compile(r'\bwidth\s*=\s*"[\d.]+"', re.IGNORECASE)
_IMG_HEIGHT_RE = re.compile(r'\bheight\s*=\s*"[\d.]+"', re.IGNORECASE)
_IMG_DIM_RE = re.compile(r'\b(width|height)\s*=\s*"([\d.]+)"', re.IGNORECASE)


def _source_size(src: str, project_root: Path | None = None) -> tuple[int, int] | None:
    """Intrinsic pixel size of a local image, or None when it cannot be read."""
    if not src or is_remote_source(src):
        return None
    candidates = [Path(src)]
    if project_root is not None and not Path(src).is_absolute():
        candidates.append(Path(project_root) / src)
    from PIL import Image
    for candidate in candidates:
        try:
            with Image.open(candidate) as image:
                return image.size
        except Exception:
            continue
    return None


def _letterbox_images(html: str, project_root: Path | None = None) -> str:
    """Draw every <img> at its own aspect, capped to the frame the template declared.

    xhtml2pdf, the PDF backend, ignores object-fit, so an image is stretched to fill the
    width/height its tag declares. Storyboard renders are 16:9 and the vignette frame is
    16:9, so the normal case is untouched; the distortion shows on an off-aspect source
    dropped into a scene slot. The declared width/height stay the single source of truth
    for the frame - only the drawn size is recomputed from the source ratio. The result is
    capped at the frame, so a fitted box can only ever shrink and cannot push a page over.
    An unreadable or missing image is left exactly as the template wrote it.
    """
    def fit(match: re.Match) -> str:
        tag = match.group(0)
        declared = {key.lower(): float(value) for key, value in _IMG_DIM_RE.findall(tag)}
        if 'width' not in declared or 'height' not in declared:
            return tag
        src_match = _IMG_SRC_RE.search(tag)
        size = _source_size(src_match.group(1) if src_match else '', project_root=project_root)
        if not size:
            return tag
        src_w, src_h = size
        if src_w <= 0 or src_h <= 0:
            return tag
        scale = min(declared['width'] / src_w, declared['height'] / src_h)
        if scale >= 1:
            return tag
        tag = _IMG_WIDTH_RE.sub(f'width="{round(src_w * scale)}"', tag, count=1)
        tag = _IMG_HEIGHT_RE.sub(f'height="{round(src_h * scale)}"', tag, count=1)
        return tag

    return _IMG_TAG_RE.sub(fit, html)


def build_storyboard_html(md_text: str, template_content: str, project_root: Path | None = None) -> str:
    """
    Build HTML from parsed storyboard markdown and template.
    Images are referenced by file path (not embedded).

    Pagination: 6 scene slots per page, matching the template's six vignettes. **6 is a slot
    count, not a page guarantee** — the page count follows the content. A 16:9 scene draws at
    95.25pt tall (a 226x127 frame at 96dpi), so six images alone need 571.5pt against 549.92pt
    of usable height on A4 landscape: the template's own geometry does not fit six, before any
    text. Short field values therefore give one page; full-length Subjects/Location/Camera/
    Props/Description/Dialogue measured 3 per page, and the board runs to two pages. Fitting
    six needs both a shorter frame and condensed field values — a content decision, not a
    parser one, so the constant is left at the template's slot count.

    Single page uses template as-is; multi-page clones template per page.
    """
    parsed = parse_storyboard(md_text)
    title = parsed['title']
    scenes = parsed['scenes']

    # Extract global metadata from MD
    project_match = re.search(r'^-\s+\*\*Project:\*\*\s*(.+?)$', md_text, re.MULTILINE)
    genre_match = re.search(r'^-\s+\*\*Genre:\*\*\s*(.+?)$', md_text, re.MULTILINE)
    total_match = re.search(r'^-\s+\*\*Scenes:\*\*\s*(\d+)', md_text, re.MULTILINE)

    project = project_match.group(1).strip() if project_match else ''
    genre = genre_match.group(1).strip() if genre_match else ''
    total = total_match.group(1).strip() if total_match else str(len(scenes))

    # Split scenes into pages of 6 — the template's vignette count, see the docstring
    scenes_per_page = 6
    pages = []
    for page_start in range(0, len(scenes), scenes_per_page):
        pages.append(scenes[page_start:page_start + scenes_per_page])

    total_pages = len(pages) if pages else 1

    # Build each page using the template, then concatenate with page breaks
    html_parts = []

    for page_idx, page_scenes in enumerate(pages):
        page_num = page_idx + 1
        scene_start_num = page_idx * scenes_per_page  # 0, 6, 12, ...

        # Start with a fresh copy of the template for this page
        page_html = template_content

        # Title only on first page
        page_html = page_html.replace('{{title}}', title if page_idx == 0 else '')

        # Fill the 6 scene slots for this page
        for i, scene in enumerate(page_scenes, 1):
            page_html = page_html.replace('{{img_' + str(i) + '}}', normalize_posix(scene['image_path']))

            page_html = page_html.replace('{{subjects_' + str(i) + '}}', scene['subjects'])
            page_html = page_html.replace('{{location_' + str(i) + '}}', scene['location'])
            page_html = page_html.replace('{{camera_' + str(i) + '}}', scene['camera'])
            page_html = page_html.replace('{{desc_' + str(i) + '}}', scene['description'])
            page_html = page_html.replace('{{scene_num_' + str(i) + '}}', str(scene_start_num + i))
            page_html = page_html.replace('{{dialogue_' + str(i) + '}}', scene['dialogue'])
            page_html = page_html.replace('{{seed_' + str(i) + '}}', scene['seed'])
            # Props are optional: the whole row is emitted only when the scene has them,
            # so a board written without props produces exactly the same HTML as before.
            page_html = page_html.replace(
                '{{props_row_' + str(i) + '}}', _props_row(scene['props']))

        # Clear any unused slots for this page (e.g., if page has < 6 scenes)
        for i in range(len(page_scenes) + 1, 7):
            page_html = re.sub(
                rf'<td>\s*<div class="vignette">(?:(?!<div class="vignette">)[\s\S])*?Scene \{{{{scene_num_{i}\}}}}(?:(?!<div class="vignette">)[\s\S])*?</div>\s*</div>\s*</td>',
                '<td><div class="vignette" style="visibility: hidden;"></div></td>',
                page_html,
            )
            page_html = page_html.replace('{{img_' + str(i) + '}}', '')
            page_html = page_html.replace('{{scene_num_' + str(i) + '}}', '')
            page_html = page_html.replace('{{subjects_' + str(i) + '}}', '')
            page_html = page_html.replace('{{location_' + str(i) + '}}', '')
            page_html = page_html.replace('{{camera_' + str(i) + '}}', '')
            page_html = page_html.replace('{{desc_' + str(i) + '}}', '')
            page_html = page_html.replace('{{dialogue_' + str(i) + '}}', '')
            page_html = page_html.replace('{{seed_' + str(i) + '}}', '')
            page_html = page_html.replace('{{props_row_' + str(i) + '}}', '')

        # Global metadata (same on all pages)
        page_html = page_html.replace('{{project}}', project)
        page_html = page_html.replace('{{genre}}', genre)
        page_html = page_html.replace('{{total}}', total)
        page_html = page_html.replace('{{page}}', str(page_num))
        page_html = page_html.replace('{{total_pages}}', str(total_pages))

        html_parts.append(page_html)

    # Join pages with page-break divs (except after last page)
    html = '\n<div class="page-break"></div>\n'.join(html_parts)
    return _letterbox_images(html, project_root=project_root)


def match_images_to_slots(
    images: list[dict], view_to_slot: dict, view_to_prompt: dict, asset_type: str = ""
) -> tuple[dict, dict, list[str], list[str]]:
    """Assign sheet images to template slots, and report the two ways that can go wrong.

    Single owner of the "which view is this file" rule, so the builder and the warning pass
    cannot drift apart. Returns (image_slots, prompt_slots, unmatched, collisions).

    Priority:
    1. Explicit `declared_view` from ![ViewLabel]() alt text (new, preferred)
    2. Fallback: regex match on filename (legacy)
    """
    image_slots: dict[str, str] = {}
    prompt_slots: dict[str, str] = {}
    unmatched: list[str] = []
    collisions: list[str] = []

    # Map manifest_label -> view_name for explicit alt text resolution
    label_to_name = _get_view_label_to_name_map(asset_type)

    # Sort views by descending length so more specific views match first (fallback only)
    sorted_views = sorted(view_to_slot.items(), key=lambda item: len(item[0]), reverse=True)

    for img in images:
        filename = img['filename']
        declared_view = img.get('declared_view', '').strip()

        # Try explicit declared_view first (new path)
        if declared_view and declared_view in label_to_name:
            view_name = label_to_name[declared_view]
            slot_name = view_to_slot.get(view_name)
            if slot_name:
                if slot_name in image_slots:
                    collisions.append(f"{declared_view} ({filename})")
                image_slots[slot_name] = normalize_posix(img['full_path'])
                prompt_label = img['prompt'] if img['prompt'] else img['description']
                prompt_slots[view_to_prompt[view_name]] = f"{prompt_label} — Seed: {img['seed']}"
                continue
            # else: declared_view in label_to_name but not in view_to_slot (shouldn't happen)

        # Fallback: legacy regex match on filename
        stem = Path(filename).stem.lower().replace('-', '_')
        matched_view = None
        for view_name, slot_name in sorted_views:
            v_norm = view_name.lower().replace('-', '_')
            if re.search(rf"(?:^|_){re.escape(v_norm)}(?:_v\d+)?$", stem):
                matched_view = (view_name, slot_name)
                break

        if matched_view:
            view_name, slot_name = matched_view
            if slot_name in image_slots:
                collisions.append(f"{view_name} ({filename})")
            image_slots[slot_name] = normalize_posix(img['full_path'])
            prompt_label = img['prompt'] if img['prompt'] else img['description']
            prompt_slots[view_to_prompt[view_name]] = f"{prompt_label} — Seed: {img['seed']}"
        else:
            unmatched.append(filename)

    return image_slots, prompt_slots, unmatched, collisions


def _render_palette_html(colors: list[str]) -> str:
    """Render dominant palette swatches as an xhtml2pdf-safe table (no flexbox/grid)."""
    if not colors:
        return ""
    swatches = "".join(
        f'<td class="palette-swatch" style="background-color: {color};" height="22">&nbsp;</td>'
        for color in colors
    )
    labels = "".join(
        f'<td class="palette-hex">{color}</td>'
        for color in colors
    )
    return (
        '<div class="section-title">Color Palette</div>'
        f'<table class="palette-table"><tr>{swatches}</tr><tr>{labels}</tr></table>'
    )


def build_asset_html(
    md_text: str,
    template_content: str,
    asset_type: str,
    project_root: Path | None = None,
) -> str:
    """
    Build HTML from parsed asset sheet markdown and template (char, loc, prop).
    Slot map and section routing come from the asset registry.
    """
    cfg = get_asset_config(asset_type)

    # 1. Extract title from first H1
    h1_match = re.search(r'^#\s+(.+?)$', md_text, re.MULTILINE)
    title = h1_match.group(1).strip() if h1_match else "Untitled"

    # 2. Parse asset sheet
    parsed = parse_asset_sheet(md_text, cfg['sections'])

    # 3. Map images to HTML slots
    view_to_slot, view_to_prompt = _build_slot_maps_from_config(cfg['slot_map'])
    image_slots, prompt_slots, _unmatched, _collisions = match_images_to_slots(
        parsed['images'], view_to_slot, view_to_prompt, asset_type
    )

    # 4. Replace placeholders (all registry slots; empty if not filled)
    html = template_content
    html = html.replace('{{title}}', title)
    html = html.replace('{{text_left}}', parsed['text_left'])
    html = html.replace('{{text_right}}', parsed['text_right'])

    for slot in view_to_slot.values():
        html = html.replace('{{' + slot + '}}', image_slots.get(slot, ''))
    for slot in view_to_prompt.values():
        html = html.replace('{{' + slot + '}}', prompt_slots.get(slot, ''))

    if not view_to_slot:
        for idx, img in enumerate(parsed['images'], start=1):
            html = html.replace(f"{{{{img_{idx}}}}}", normalize_posix(img['full_path']))
            prompt_label = img['prompt'] if img['prompt'] else img['description']
            prompt_val = f"{prompt_label} — Seed: {img['seed']}" if img.get('seed') else prompt_label
            html = html.replace(f"{{{{prompt_{idx}}}}}", prompt_val)

    if '{{palette_html}}' in template_content:
        candidates: list[str] = []
        anchor_view = cfg.get('anchor_view')
        if anchor_view and anchor_view in view_to_slot:
            anchor_slot = view_to_slot[anchor_view]
            if anchor_slot in image_slots:
                candidates.append(image_slots[anchor_slot])
        for raw in image_slots.values():
            if raw not in candidates:
                candidates.append(raw)

        palette_colors: list[str] = []
        for raw in candidates:
            if not raw or is_uri_source(raw):
                continue
            if project_root is not None:
                resolved = _resolve_local_ref(raw, Path(project_root), project_root=project_root)
            else:
                p = Path(raw)
                if not p.is_absolute():
                    continue
                resolved = p
            if resolved.is_file():
                palette_colors = extract_dominant_palette(resolved, count=5)
                if palette_colors:
                    break
        html = html.replace('{{palette_html}}', _render_palette_html(palette_colors))

    return html


# ==========================================
# POST-GENERATION VALIDATION (warnings)
# ==========================================
def collect_generation_warnings(md_text: str, html: str, asset_type: str) -> list[str]:
    """Structural checks after a build: silent failures become explicit warnings.

    Covers: unfilled placeholders, unmatched image slots (empty src),
    and storyboard content gaps (headers/required fields/global metadata).
    """
    warnings: list[str] = []

    leftover = sorted(set(re.findall(r'\{\{[A-Za-z_0-9]+\}\}', html)))
    if leftover:
        warnings.append(f"unfilled placeholders: {', '.join(leftover)}")

    if '<img src=""' in html:
        warnings.append("empty <img src> — image slots not matched")

    if asset_type in ("char", "loc", "prop"):
        # Re-run the matching over the same markdown. The empty-src check above cannot see
        # an image that matched nothing while every slot was already filled, nor a second
        # image silently replacing the first: both leave the HTML looking complete.
        cfg = get_asset_config(asset_type)
        view_to_slot, view_to_prompt = _build_slot_maps_from_config(cfg['slot_map'])
        _images, _prompts, unmatched, collisions = match_images_to_slots(
            parse_asset_sheet(md_text, cfg['sections'])['images'], view_to_slot, view_to_prompt, asset_type
        )
        if unmatched:
            warnings.append(
                f"image file matches no view and was not placed: {', '.join(unmatched)}"
            )
        if collisions:
            warnings.append(
                f"more than one image on the same view, last one wins: {', '.join(collisions)}"
            )

    if asset_type == "sb":
        scenes = parse_storyboard(md_text)['scenes']
        if not scenes:
            warnings.append("no scenes parsed (headers must be exactly '## Scene N', no title)")
        for sc in scenes:
            missing = [k for k in ('subjects', 'location', 'camera', 'description') if not sc[k]]
            if missing:
                warnings.append(f"scene {sc['number']}: missing {', '.join(missing)}")
            if not sc.get('image_path'):
                warnings.append(f"scene {sc['number']}: missing image tag")
        for field in ('Project', 'Genre', 'Scenes'):
            if not re.search(r'^-\s+\*\*' + field + r':\*\*\s*\S', md_text, re.MULTILINE):
                warnings.append(f"missing global field: {field}")

    return warnings


# ==========================================
# DISPATCHER
# ==========================================
def build_html(
    md_text: str,
    template_path: str,
    asset_type: str = "char",
    project_root: Path | None = None,
) -> str:
    """
    Build HTML from parsed markdown and template.

    Dispatches to the correct builder based on asset_type:
    - "char", "loc", "prop" → build_asset_html (registry-driven)
    - "sb" → build_storyboard_html
    - any type with no html_template ("img", "vid") → passthrough, no template processing

    The sheetless branch reads the registry rather than a list of type names, so a new
    type with no sheet needs no change here. Unknown asset_type raises KeyError.
    """
    if not get_asset_config(asset_type).get("html_template") and not Path(template_path).is_file():
        return md_text

    with open(template_path, 'r', encoding='utf-8') as f:
        template_content = f.read()

    if asset_type == "sb" or (asset_type != "img" and '{{img_1}}' in template_content and '{{scene_num_1}}' in template_content):
        return build_storyboard_html(md_text, template_content, project_root=project_root)
    return build_asset_html(md_text, template_content, asset_type, project_root=project_root)


# ==========================================
# PDF PREFLIGHT HELPERS (HTML -> PDF)
# ==========================================
def _resolve_local_ref(raw: str, html_dir: Path, project_root: Path | None = None) -> Path:
    """Resolve a local src/href path against html_dir, falling back to project_root."""
    p = Path(raw)
    primary = p.resolve() if p.is_absolute() else (html_dir / raw).resolve()
    if primary.is_file() or project_root is None or (p.is_absolute() and not raw.startswith("/")):
        return primary
    rel = raw.lstrip("/\\")
    if rel:
        fallback = (Path(project_root) / rel).resolve()
        if fallback.is_file():
            return fallback
    return primary


def resolve_html_paths(
    html_content: str,
    html_dir: Path,
    project_root: Path | None = None,
    optimize_dir: Path | None = None,
    optimized_cache: dict[Path, Path] | None = None,
) -> str:
    """Rewrite relative src/href paths to absolute file:// URLs for xhtml2pdf."""
    cache = optimized_cache if optimized_cache is not None else {}

    def resolve(match):
        attr = match.group(1)
        raw = match.group(2)
        if is_uri_source(raw):
            return match.group(0)
        target = _resolve_local_ref(raw, html_dir, project_root=project_root)
        if optimize_dir is not None and attr.lower() == "src" and target.is_file():
            if target not in cache:
                cache[target] = optimize_raster_for_pdf(target, optimize_dir)
            target = cache[target]
        return f'{attr}="{target.as_uri()}"'

    return re.sub(r'(src|href)="([^"]+)"', resolve, html_content)


def find_missing_html_images(
    html_content: str,
    html_dir: Path,
    project_root: Path | None = None,
) -> list[str]:
    """Return display names/relpaths for <img> tags whose local target file does not exist."""
    missing: list[str] = []
    for m in re.finditer(r'<img[^>]+src="([^"]+)"', html_content):
        raw = m.group(1)
        if is_uri_source(raw):
            continue
        target = _resolve_local_ref(raw, html_dir, project_root=project_root)
        if not target.is_file():
            p = Path(raw)
            label = p.name if p.is_absolute() else (Path(raw.lstrip("/\\")).as_posix() or p.name)
            missing.append(label)
    return missing


UNICODE_TYPOGRAPHY_MAP = {
    "\u2014": " - ",  # em-dash
    "\u2013": "-",    # en-dash
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2026": "...",  # ellipsis
    "\u2022": "*",    # bullet
}


def sanitize_pdf_text(html_content: str) -> str:
    """Preflight sanitization for characters unsupported by standard PDF Type-1 fonts."""
    sanitized = []
    for ch in html_content:
        if ch in UNICODE_TYPOGRAPHY_MAP:
            sanitized.append(UNICODE_TYPOGRAPHY_MAP[ch])
            continue
        try:
            ch.encode("latin-1")
            sanitized.append(ch)
        except UnicodeEncodeError:
            decomposed = unicodedata.normalize("NFKD", ch)
            filtered = "".join(c for c in decomposed if not unicodedata.combining(c))
            try:
                filtered.encode("latin-1")
                sanitized.append(filtered)
            except UnicodeEncodeError:
                sanitized.append("?")
    return "".join(sanitized)
