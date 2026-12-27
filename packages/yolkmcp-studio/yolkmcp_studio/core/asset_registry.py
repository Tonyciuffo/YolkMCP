"""Asset Type Registry — structured SSoT for asset types, views, blocks, sizes, and scaffolds.

Each asset type defines:
- md_template: MD template filename
- html_template: HTML template filename
- slot_map: {view_name: html_slot} mapping (HTML pagination axis)
- prompt_blocks: ordered [(section, [(view, manifest_label, bullet_label)])]
- sections: {right, skip, prompt} sets for MD routing
- views: ordered list of presentation view names (derived from prompt_blocks)
- study_views: optional ordered list of 360° turnaround study view names (may overlap views)
- anchor_view: primary identity anchor view
- subject_view: view used when this asset appears inside another asset (e.g. storyboards)
- view_sizes: {view_name: (width, height)} default render dimensions (presentation + study views)
- turntable: pure kinematic turnaround metadata (no prompt prose)
- scaffolds: relative paths under templates/ for optional human-editable prompt scaffolds
"""

from __future__ import annotations

from pathlib import Path
import re


# ==========================================
# PALETTE & BACKGROUND DEFINITIONS (SSoT)
# ==========================================
NAMED_BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "grey": (128, 128, 128),
    "studio": (136, 136, 136),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "sky": (174, 200, 224),
}
NEUTRAL_BACKGROUND: tuple[int, int, int] = (128, 128, 128)


# ==========================================
# SLOT SYNTAX
# ==========================================
TEMPLATE_PROMPT_SLOT = '[Insert view prompt]'

# ==========================================
# TURNAROUND DIAGONALS (SSoT)
# ==========================================
TURNAROUND_DIAGONALS = ('front_l', 'rear_l', 'rear_r', 'front_r')
TURNAROUND_DIAGONAL_ANGLES = [45, 135, 225, 315]


def _views(*rows):
    """View rows for a prompt block: (view, manifest_label, bullet_label)."""
    return list(rows)


# ==========================================
# CHARACTER
# ==========================================
CHARACTER_VIEW_TO_SLOT = {
    'face_expressive': 'img_mid_left',
    'hero_pose': 'img_mid_right',
    'face_front_l': 'img_bot_1',
    'gear_detail': 'img_bot_2',
    'body_front_l': 'img_bot_3',
    'body_rear_r': 'img_bot_4',
}

CHARACTER_PROMPT_BLOCKS = [
    ('Showcase - Prompt', _views(
        ('face_expressive', 'Expressive Close-Up', 'Expressive close-up portrait'),
        ('hero_pose', 'Hero Pose', 'Full-body hero pose'),
        ('gear_detail', 'Outfit & Gear Detail', 'Outfit and equipment detail'),
    )),
    ('Study Reference - Prompt', _views(
        ('face_front_l', 'Face 3/4 Left (45°)', 'Face 3/4 left studio anchor'),
        ('body_front_l', 'Body 3/4 Left (45°)', 'Body 3/4 left studio anchor'),
        ('body_rear_r', 'Body Rear 3/4 Right (225°)', 'Body rear 3/4 right studio reference'),
    )),
]

CHARACTER_SECTIONS = {
    'right': {'Face', 'Hair', 'Body', 'Outfit'},
    'skip': {'Generated Images', 'Renders', 'Documents', 'Generated Assets', 'Turntable'},
}

CHARACTER_ANCHOR_VIEW = 'face_front_l'
CHARACTER_SUBJECT_VIEW = 'body_front_l'
CHARACTER_STUDY_VIEWS = (
    [f'face_{d}' for d in TURNAROUND_DIAGONALS]
    + [f'body_{d}' for d in TURNAROUND_DIAGONALS]
)

_CHAR_FACE_SIZE = (1024, 1024)
_CHAR_BODY_SIZE = (768, 1280)

CHARACTER_VIEW_SIZES = {
    'face_expressive': _CHAR_FACE_SIZE,
    'hero_pose': _CHAR_BODY_SIZE,
    'gear_detail': _CHAR_FACE_SIZE,
    **{f'face_{d}': _CHAR_FACE_SIZE for d in TURNAROUND_DIAGONALS},
    **{f'body_{d}': _CHAR_BODY_SIZE for d in TURNAROUND_DIAGONALS},
    'face_grid': (_CHAR_FACE_SIZE[0] * 2, _CHAR_FACE_SIZE[1] * 2),
    'body_grid': (_CHAR_BODY_SIZE[0] * 2, _CHAR_BODY_SIZE[1] * 2),
}

CHARACTER_TURNTABLE = {
    'tool': 'render_video_comfyui_ltx25_keyframes',
    'workflow': 'keyframes_ltx_2.5.json',
    'views': [f'body_{d}' for d in TURNAROUND_DIAGONALS],
    'start_deg': 45.0,
    'angles': list(TURNAROUND_DIAGONAL_ANGLES),
    'size': (768, 1280),
    'duration': 8,
    'frame_rate': 24,
    'loop': True,
    'view': 'body_turntable',
}


# ==========================================
# LOCATION
# ==========================================
LOCATION_VIEW_TO_SLOT = {
    'wide': 'img_mid_left',
    'detail_1': 'img_bot_1',
    'detail_2': 'img_bot_2',
    'overhead': 'img_bot_3',
}

LOCATION_PROMPT_BLOCKS = [
    ('Wide Shot - Prompt', _views(('wide', 'Wide', 'Wide view'))),
    ('Detail 1 - Prompt', _views(('detail_1', 'Detail 1', 'Detail 1'))),
    ('Detail 2 - Prompt', _views(('detail_2', 'Detail 2', 'Detail 2'))),
    ('Overhead - Prompt', _views(('overhead', 'Overhead', 'Overhead'))),
]

LOCATION_SECTIONS = {
    'right': {'Atmosphere', 'Materials & Surfaces'},
    'skip': {'Generated Images'},
}

LOCATION_ANCHOR_VIEW = 'wide'
LOCATION_SUBJECT_VIEW = 'wide'

LOCATION_VIEW_SIZES = {
    'wide': (1920, 1080),
    'detail_1': (1024, 1024),
    'detail_2': (1024, 1024),
    'overhead': (1024, 1024),
}


# ==========================================
# PROP
# ==========================================
PROP_VIEW_TO_SLOT = {
    'front_l': 'img_mid_left',
    'rear_r': 'img_bot_1',
    'detail': 'img_bot_2',
    'in_use': 'img_bot_3',
}

PROP_PROMPT_BLOCKS = [
    ('Front 3/4 Left - Prompt', _views(('front_l', 'Front 3/4 Left (45°)', 'Front 3/4 left studio view'))),
    ('Rear 3/4 Right - Prompt', _views(('rear_r', 'Rear 3/4 Right (225°)', 'Rear 3/4 right studio view'))),
    ('Detail - Prompt', _views(('detail', 'Detail', 'Macro detail view'))),
    ('In-Use - Prompt', _views(('in_use', 'In-Use', 'Contextual in-use view'))),
]

PROP_SECTIONS = {
    'right': {'Materials', 'Condition'},
    'skip': {'Generated Images', 'Turntable'},
}

PROP_ANCHOR_VIEW = 'front_l'
PROP_SUBJECT_VIEW = 'front_l'
PROP_STUDY_VIEWS = list(TURNAROUND_DIAGONALS)

_PROP_CELL_SIZE = (1024, 1024)

PROP_VIEW_SIZES = {
    **{
        view: _PROP_CELL_SIZE
        for view, _, _ in (row for _s, views in PROP_PROMPT_BLOCKS for row in views)
    },
    **{view: _PROP_CELL_SIZE for view in PROP_STUDY_VIEWS},
    'grid': (_PROP_CELL_SIZE[0] * 2, _PROP_CELL_SIZE[1] * 2),
    'prop_grid': (_PROP_CELL_SIZE[0] * 2, _PROP_CELL_SIZE[1] * 2),
}

PROP_TURNTABLE = {
    'tool': 'render_video_comfyui_ltx25_keyframes',
    'workflow': 'keyframes_ltx_2.5.json',
    'views': list(TURNAROUND_DIAGONALS),
    'start_deg': 45.0,
    'angles': list(TURNAROUND_DIAGONAL_ANGLES),
    'size': PROP_VIEW_SIZES['front_l'],
    'duration': 8,
    'frame_rate': 24,
    'loop': True,
    'view': 'prop_turntable',
}


# ==========================================
# VIDEO FORMATS (SSoT — 32-px multiples)
# ==========================================
_VIDEO_TURNTABLE_SIZES = {
    CHARACTER_TURNTABLE['view']: CHARACTER_TURNTABLE['size'],
    'face_turntable': CHARACTER_VIEW_SIZES['face_front_l'],
    PROP_TURNTABLE['view']: PROP_TURNTABLE['size'],
}

_VIDEO_BASE_SIZES = {
    'default': (1280, 704),
    'landscape': (1280, 704),
    'portrait': (768, 1280),
    'square': (1024, 1024),
    **_VIDEO_TURNTABLE_SIZES,
}

VIDEO_VIEW_SIZES = {
    **_VIDEO_BASE_SIZES,
    **{f'{view}_draft': size for view, size in _VIDEO_BASE_SIZES.items()},
}


# ==========================================
# STORYBOARD & GENERIC IMAGE
# ==========================================
STORYBOARD_PROMPT_BLOCKS = []
IMAGE_PROMPT_BLOCKS = []


# ==========================================
# DERIVATION
# ==========================================
def flatten_views(blocks: list) -> list:
    """Flatten prompt_blocks into the ordered list of view names."""
    return [row[0] for _section, views in blocks for row in views]


def prompt_sections(blocks: list) -> set:
    """The set of prompt section names implied by prompt_blocks."""
    return {section for section, _ in blocks}


# ==========================================
# REGISTRY
# ==========================================
ASSET_REGISTRY = {
    'char': {
        'extension': 'png',
        'md_template': 'character_template.md',
        'html_template': 'character_sheet.html',
        'slot_map': CHARACTER_VIEW_TO_SLOT,
        'prompt_blocks': CHARACTER_PROMPT_BLOCKS,
        'sections': {**CHARACTER_SECTIONS, 'prompt': prompt_sections(CHARACTER_PROMPT_BLOCKS)},
        'views': flatten_views(CHARACTER_PROMPT_BLOCKS),
        'study_views': CHARACTER_STUDY_VIEWS,
        'anchor_view': CHARACTER_ANCHOR_VIEW,
        'subject_view': CHARACTER_SUBJECT_VIEW,
        'view_sizes': CHARACTER_VIEW_SIZES,
        'turntable': CHARACTER_TURNTABLE,
        'scaffolds': ['scaffolds/char_views.md', 'scaffolds/multiview_grid.md', 'scaffolds/turntable.md'],
    },
    'loc': {
        'extension': 'png',
        'md_template': 'location_template.md',
        'html_template': 'location_sheet.html',
        'slot_map': LOCATION_VIEW_TO_SLOT,
        'prompt_blocks': LOCATION_PROMPT_BLOCKS,
        'sections': {**LOCATION_SECTIONS, 'prompt': prompt_sections(LOCATION_PROMPT_BLOCKS)},
        'views': flatten_views(LOCATION_PROMPT_BLOCKS),
        'anchor_view': LOCATION_ANCHOR_VIEW,
        'subject_view': LOCATION_SUBJECT_VIEW,
        'view_sizes': LOCATION_VIEW_SIZES,
        'scaffolds': ['scaffolds/loc_views.md'],
    },
    'prop': {
        'extension': 'png',
        'md_template': 'prop_template.md',
        'html_template': 'prop_sheet.html',
        'slot_map': PROP_VIEW_TO_SLOT,
        'prompt_blocks': PROP_PROMPT_BLOCKS,
        'sections': {**PROP_SECTIONS, 'prompt': prompt_sections(PROP_PROMPT_BLOCKS)},
        'views': flatten_views(PROP_PROMPT_BLOCKS),
        'study_views': PROP_STUDY_VIEWS,
        'anchor_view': PROP_ANCHOR_VIEW,
        'subject_view': PROP_SUBJECT_VIEW,
        'view_sizes': PROP_VIEW_SIZES,
        'turntable': PROP_TURNTABLE,
        'scaffolds': ['scaffolds/prop_views.md', 'scaffolds/multiview_grid.md', 'scaffolds/turntable.md'],
    },
    'sb': {
        'extension': 'png',
        'md_template': 'storyboard_template.md',
        'html_template': 'storyboard_template.html',
        'slot_map': {},
        'prompt_blocks': STORYBOARD_PROMPT_BLOCKS,
        'sections': {},
        'views': flatten_views(STORYBOARD_PROMPT_BLOCKS),
        'view_sizes': {'scene': (1280, 720)},
        'scaffolds': [],
    },
    'img': {
        'extension': 'png',
        'md_template': '',
        'html_template': '',
        'slot_map': {},
        'prompt_blocks': IMAGE_PROMPT_BLOCKS,
        'sections': {},
        'views': flatten_views(IMAGE_PROMPT_BLOCKS),
    },
    'stk': {
        'extension': 'png',
        'alpha': True,
        'derivation': 'remBG',
        'md_template': '',
        'html_template': '',
        'slot_map': {},
        'prompt_blocks': [],
        'sections': {},
        'views': [],
    },
    'vid': {
        'extension': 'mp4',
        'md_template': '',
        'html_template': '',
        'slot_map': {},
        'prompt_blocks': [],
        'sections': {},
        'views': [],
        'view_sizes': VIDEO_VIEW_SIZES,
    },
}


def get_asset_config(asset_type: str) -> dict:
    """Get configuration for an asset type ('char', 'loc', 'prop', 'sb', 'img', 'stk', 'vid')."""
    if asset_type not in ASSET_REGISTRY:
        valid = ', '.join(ASSET_REGISTRY.keys())
        raise KeyError(f"Unknown asset_type '{asset_type}'. Valid types: {valid}")
    return ASSET_REGISTRY[asset_type]


def resolve_registry_size(
    asset_type: str, view: str, width: int = 0, height: int = 0
) -> tuple[int, int]:
    """Explicit positive size wins; 0 falls back to registry view_sizes (view -> base of *_draft -> scene -> default -> 1024x1024)."""
    if width > 0 and height > 0:
        return width, height
    sizes = get_asset_config(asset_type).get("view_sizes", {})
    base_view = view[:-6] if view.endswith("_draft") else ""
    default_w, default_h = (
        sizes.get(view)
        or (sizes.get(base_view) if base_view else None)
        or sizes.get("scene")
        or sizes.get("default")
        or (1024, 1024)
    )
    return (width if width > 0 else default_w), (height if height > 0 else default_h)


# ==========================================
# NAMING
# ==========================================
def asset_filename(asset_type: str, view: str = '', name: str = '{name}') -> str:
    """Render output filename (no directory) — the single naming convention."""
    name = re.sub(r'[/\\]', '_', name)
    view = re.sub(r'[/\\]', '_', view) if view else ''
    prefix = f"{asset_type}_"
    if name.startswith(prefix) and name != '{name}':
        name = name[len(prefix):]
    ext = ASSET_REGISTRY.get(asset_type, {}).get('extension', 'png')
    return f"{asset_type}_{name}_{view}.{ext}" if view else f"{asset_type}_{name}.{ext}"


def parse_asset_filename(stem_or_filename: str) -> tuple[str, str, str]:
    """Reverse-parse an asset filename or stem into (asset_type, name, view)."""
    stem = (
        Path(stem_or_filename).stem
        if ('.' in stem_or_filename or '/' in stem_or_filename or '\\' in stem_or_filename)
        else stem_or_filename
    )

    for pfx in ("char", "prop", "loc", "sb", "stk", "vid", "img"):
        lead = f"{pfx}_"
        if stem.startswith(lead):
            remainder = stem[len(lead):]
            check_cfgs = (
                (ASSET_REGISTRY.get("char", {}), ASSET_REGISTRY.get("prop", {}))
                if pfx == "stk"
                else (ASSET_REGISTRY.get(pfx, {}),)
            )
            known_views: set[str] = set()
            for check_cfg in check_cfgs:
                known_views.update(check_cfg.get("views", []))
                known_views.update(check_cfg.get("study_views", []))
                turntable = check_cfg.get("turntable", {})
                if isinstance(turntable, dict):
                    if "view" in turntable:
                        known_views.add(turntable["view"])
                    known_views.update(turntable.get("views", []))
            known_views.update({
                "sheet", "grid", "face_grid", "body_grid", "prop_grid",
                "ref", "face_ref", "body_ref",
                "turntable", "face_turntable", "body_turntable", "prop_turntable",
            })
            if pfx == "stk":
                known_views.update({"body_front", "face_front", "body_profile", "face_profile"})

            for v in sorted(known_views, key=len, reverse=True):
                v_lead = f"_{v}"
                if remainder.endswith(v_lead):
                    matched_view = v
                    name = remainder[:-len(v_lead)]
                    return pfx, name, matched_view

            return pfx, remainder, ""

    return "img", stem, ""


# ==========================================
# VIEW MANIFEST
# ==========================================
def view_manifest(asset_type: str) -> list:
    """Ordered [{name, label, bullet_label, filename}] from the registry."""
    return [
        {
            'name': view,
            'label': manifest_label,
            'bullet_label': bullet_label,
            'filename': asset_filename(asset_type, view),
        }
        for _section, views in get_asset_config(asset_type)['prompt_blocks']
        for view, manifest_label, bullet_label in views
    ]


def render_view_blocks_md(asset_type: str) -> str:
    """Render prompt sections of an MD template with clean TEMPLATE_PROMPT_SLOT placeholders."""
    cfg = get_asset_config(asset_type)
    blocks = cfg['prompt_blocks']
    if not blocks:
        return ''
    sections = []
    for section, views in blocks:
        lines = [f"## {section}"]
        lines += [
            f"- **{bullet_label}:** {TEMPLATE_PROMPT_SLOT}"
            for _view, _manifest_label, bullet_label in views
        ]
        for _view, manifest_label, _bullet_label in views:
            lines += ["", f"![{manifest_label}]()", "*Seed:*"]
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
