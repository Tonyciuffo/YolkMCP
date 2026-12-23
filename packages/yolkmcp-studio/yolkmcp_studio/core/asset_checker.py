"""Asset Checker — field grammar, slot validation, and sheet conformity checks.

`asset_registry` declares the contract (views, prompt labels, sizes) and the MD templates
declare the keys and their format. This module provides:
- Shared field grammar (`parse_field_line`) for Markdown sheet readers.
- Prompt slot guard (`find_unresolved_slots`, `check_prompt`) and identifier sanitizer (`normalize_asset_name`).
- `AssetSheet` for Markdown template conformity (`diff`, `issues`) and field inspection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path

from yolkmcp_studio.core.asset_registry import get_asset_config
from yolkmcp.core.io_manager import resolve_path
from yolkmcp_studio.core.sheet_io import read_sheet_template as read_template, sheet_md_path


# ==========================================
# FIELD GRAMMAR
# ==========================================
_FIELD_LINE = re.compile(
    r"^\s*(?:[-*+]\s+(?:\*\*)?|\*\*)"
    r"(?P<label>[^:*\n]+?)"
    r"\s*(?:\*\*)?\s*:\s*(?:\*\*)?"
    r"[ \t]*(?P<value>.*?)\s*$"
)


def parse_field_line(line: str) -> tuple[str, str] | None:
    """Split a sheet line into (label, value), or None when the line is not a field."""
    m = _FIELD_LINE.match(line)
    if not m:
        return None
    label = m.group("label").strip()
    if not label:
        return None
    return label, m.group("value").strip()


# ==========================================
# VALUES & SLOTS
# ==========================================
_EMPTY_VALUES = {"", "-", "none", "n/a", "na", "null", "tbd", "todo"}
_MD_LINK = re.compile(r"^!?\[[^\]]*\]\(\s*([^)\s]+)\s*\)$")

_UNRESOLVED_SLOT = re.compile(
    r"\[insert[^\]]*\]"
    r"|\{\{[^}]*\}\}"
    r"|\{turntable_prompt\}",
    re.IGNORECASE,
)


def find_unresolved_slots(text: str) -> list[str]:
    """Every template placeholder slot still standing in `text`, as written."""
    return [m.group(0).strip(" ,;") for m in _UNRESOLVED_SLOT.finditer(text or "")]


def clean_value(value: str) -> str:
    """Normalize a field value: unwrap code, quotes and Markdown links; blank placeholders."""
    val = (value or "").strip()
    m = _MD_LINK.match(val)
    if m:
        val = m.group(1)
    val = val.strip().strip("`'\"").strip()
    if val.lower() in _EMPTY_VALUES:
        return ""
    if (val.startswith("<") and val.endswith(">")) or (val.startswith("{") and val.endswith("}")) or find_unresolved_slots(val):
        return ""
    return val


# ==========================================
# REFERENCE IMAGE
# ==========================================
REFERENCE_LABEL = "Reference Image"
REFERENCE_ALIASES = (
    "reference image",
    "source reference",
    "visual reference",
    "image reference",
    "reference",
)


# ==========================================
# DOCUMENT
# ==========================================
@dataclass
class AssetSheet:
    """An asset document read against its registry entry and its template."""

    asset_type: str
    name: str
    text: str
    path: Path | None = None
    project_root: Path | None = None
    fields: list[tuple[str, str]] = dc_field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.fields:
            self.fields = [
                parsed for parsed in (parse_field_line(line) for line in self.text.splitlines())
                if parsed
            ]

    @classmethod
    def load(cls, project_root: str | Path, asset_type: str, name: str) -> "AssetSheet | None":
        """Read `wip/{type}_{name}_sheet.md` (or the storyboard), None when it is absent."""
        path = sheet_md_path(project_root, asset_type, name)
        if not path.is_file():
            return None
        return cls(
            asset_type=asset_type,
            name=name,
            text=path.read_text(encoding="utf-8"),
            path=path,
            project_root=Path(project_root).resolve(),
        )

    def labelled(self, *labels: str) -> tuple[str, str] | None:
        """First (label, raw value) whose label equals one of `labels`, in `labels` order."""
        wanted = [lab.lower() for lab in labels]
        for target in wanted:
            for label, value in self.fields:
                if label.lower() == target:
                    return label, value
        return None

    def field(self, *labels: str) -> str:
        """Cleaned value of the first matching label, or ''."""
        hit = self.labelled(*labels)
        return clean_value(hit[1]) if hit else ""

    @property
    def reference_image(self) -> str:
        """The declared reference image path, or '' when absent, a placeholder, or a text note."""
        valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        for alias in REFERENCE_ALIASES:
            val = self.field(alias)
            if not val:
                continue
            clean_ref = val.strip().strip("'\"`")
            if not clean_ref or "\n" in clean_ref or "\r" in clean_ref or len(clean_ref) > 260:
                continue
            if clean_ref.startswith(("data:image/", "http://", "https://")):
                if " " not in clean_ref:
                    return clean_ref
                continue
            suffix = Path(clean_ref).suffix.lower()
            if suffix in valid_exts:
                if " " in clean_ref:
                    if any(c in clean_ref for c in ",;:!?()") or len(clean_ref.split()) > 3:
                        continue
                return clean_ref
        return ""

    def _view_labels(self, view: str) -> list[str]:
        labels = []
        cfg = get_asset_config(self.asset_type)
        for _section, views in cfg.get("prompt_blocks", []):
            for v, manifest_label, bullet_label in views:
                if v == view:
                    labels.extend([bullet_label, manifest_label, v])
        return labels

    def view_prompt(self, view: str) -> str:
        """The prompt written for `view` in this sheet, or '' when absent or still a slot."""
        if self.asset_type == "sb":
            return self._scene_prompt(view)

        labels = self._view_labels(view)
        if labels:
            hit = self.labelled(*labels)
            if hit:
                val = hit[1].strip()
                if val and not find_unresolved_slots(val):
                    return val
        return ""

    def _scene_prompt(self, view: str) -> str:
        m_num = re.search(r"(\d+)", view or "")
        if not m_num:
            return ""
        scene_num = int(m_num.group(1))
        m_scene = re.search(
            rf"##\s+Scene\s+{scene_num}\b[\s\S]*?(?=##\s+Scene\s+\d+|$)", self.text
        )
        if not m_scene:
            return ""
        scene = AssetSheet("sb", self.name, m_scene.group(0))
        for label in ("Image Prompt", "Description"):
            hit = scene.labelled(label)
            if hit:
                val = hit[1].strip()
                if val and not find_unresolved_slots(val):
                    return val
        return ""

    def template_labels(self) -> list[str]:
        """The field labels the asset's MD template declares, in template order."""
        template = get_asset_config(self.asset_type).get("md_template", "")
        if not template:
            return []
        seen, labels = set(), []
        for line in read_template(template, project_root=self.project_root).splitlines():
            parsed = parse_field_line(line)
            if parsed and parsed[0].lower() not in seen:
                seen.add(parsed[0].lower())
                labels.append(parsed[0])
        return labels

    def diff(self) -> dict:
        """Deterministic comparison of sheet fields against the virgin template."""
        try:
            cfg = get_asset_config(self.asset_type)
        except KeyError:
            return {
                "total_fields": 0,
                "compiled_fields": 0,
                "uncompiled_fields": [],
                "missing_labels": [],
                "compiled_ratio": 1.0,
            }

        template_name = cfg.get("md_template", "")
        if not template_name:
            return {
                "total_fields": 0,
                "compiled_fields": 0,
                "uncompiled_fields": [],
                "missing_labels": [],
                "compiled_ratio": 1.0,
            }

        try:
            raw_template = read_template(template_name, project_root=self.project_root)
        except Exception:
            return {
                "total_fields": 0,
                "compiled_fields": 0,
                "uncompiled_fields": [],
                "missing_labels": [],
                "compiled_ratio": 1.0,
            }

        template_fields: list[tuple[str, str]] = []
        seen_labels = set()
        for line in raw_template.splitlines():
            parsed = parse_field_line(line)
            if parsed and parsed[0].lower() not in seen_labels:
                seen_labels.add(parsed[0].lower())
                template_fields.append((parsed[0], parsed[1].strip()))

        sheet_field_map = {label.lower(): value.strip() for label, value in self.fields}

        missing_labels: list[str] = []
        uncompiled_fields: list[str] = []
        compiled_fields = 0
        total_fields = 0

        for tmpl_label, tmpl_default in template_fields:
            tmpl_lower = tmpl_label.lower()
            total_fields += 1
            if tmpl_lower == REFERENCE_LABEL.lower():
                ref_val = ""
                found_alias = False
                for alias in REFERENCE_ALIASES:
                    if alias in sheet_field_map:
                        found_alias = True
                        ref_val = sheet_field_map[alias]
                        break
                if not found_alias:
                    missing_labels.append(tmpl_label)
                    uncompiled_fields.append(tmpl_label)
                elif not ref_val or ref_val == tmpl_default or find_unresolved_slots(ref_val):
                    uncompiled_fields.append(tmpl_label)
                else:
                    compiled_fields += 1
                continue

            if tmpl_lower not in sheet_field_map:
                missing_labels.append(tmpl_label)
                uncompiled_fields.append(tmpl_label)
            else:
                sheet_val = sheet_field_map[tmpl_lower]
                if not sheet_val or sheet_val == tmpl_default or find_unresolved_slots(sheet_val):
                    uncompiled_fields.append(tmpl_label)
                else:
                    compiled_fields += 1

        compiled_ratio = compiled_fields / total_fields if total_fields else 1.0

        return {
            "total_fields": total_fields,
            "compiled_fields": compiled_fields,
            "uncompiled_fields": uncompiled_fields,
            "missing_labels": missing_labels,
            "compiled_ratio": compiled_ratio,
        }

    def issues(self) -> list[str]:
        """What this sheet misses or misnames against its template and registry entry."""
        found: list[str] = []
        present = {label.lower() for label, _ in self.fields}
        ref_hit = next(
            (hit for hit in (self.labelled(a) for a in REFERENCE_ALIASES) if hit and clean_value(hit[1])),
            None,
        )

        for label in self.template_labels():
            low = label.lower()
            if low in present:
                continue
            if low == REFERENCE_LABEL.lower() and ref_hit:
                continue
            if self._view_labels_for(label):
                continue
            found.append(f"missing field '{label}' (declared by the template)")

        if ref_hit and ref_hit[0].lower() != REFERENCE_LABEL.lower():
            found.append(
                f"reference image declared as '{ref_hit[0]}'; read as '{REFERENCE_LABEL}' "
                f"-> {clean_value(ref_hit[1])}"
            )
        ref = self.reference_image
        if ref and self.project_root is not None:
            try:
                if not resolve_path(ref, self.project_root).is_file():
                    found.append(f"reference image not found: {ref}")
            except ValueError as e:
                found.append(f"reference image path rejected: {ref} ({e})")

        if self.asset_type != "sb":
            cfg = get_asset_config(self.asset_type)
            for _section, views in cfg.get("prompt_blocks", []):
                for view, _manifest_label, bullet_label in views:
                    if not self.view_prompt(view):
                        found.append(f"prompt for view '{view}' is empty or a slot (bullet '{bullet_label}')")
        return found

    def _view_labels_for(self, label: str) -> bool:
        low = label.lower()
        cfg = get_asset_config(self.asset_type)
        return any(
            low in (b.lower(), m.lower())
            for _s, views in cfg.get("prompt_blocks", [])
            for _v, m, b in views
        )


# ==========================================
# IDENTIFIER & PROMPT PREFLIGHT
# ==========================================
def normalize_asset_name(value: str, field: str = "name") -> str:
    """Validate and normalize an asset or view identifier into safe lowercase snake_case.

    Rejects empty values, path separators, drive colons, and traversal tokens so callers
    never smuggle file paths where an identifier is expected.
    """
    raw = value if isinstance(value, str) else ""
    stripped = raw.strip()
    if not stripped or any(tok in stripped for tok in ("/", "\\", ":", "..")):
        raise ValueError(
            f"Invalid {field} {value!r}: pass a snake_case identifier "
            f"(e.g. 'elena' or 'elena_di_sparta'), not a file path."
        )
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", stripped.lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not cleaned.strip("-"):
        raise ValueError(
            f"Invalid {field} {value!r}: pass a snake_case identifier "
            f"(e.g. 'elena' or 'elena_di_sparta'), not a file path."
        )
    return cleaned


def check_prompt(prompt: str) -> str | None:
    """Reason the prompt cannot be sent, or None. Slots are text the engine would paint."""
    slots = find_unresolved_slots(prompt)
    if slots:
        listed = "; ".join(f"'{s}'" for s in slots[:4])
        return (
            f"prompt contains unresolved slot(s): {listed}. "
            f"Replace each slot with explicit prompt text."
        )
    return None
