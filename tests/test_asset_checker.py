"""Tests for yolkmcp_studio.core.asset_checker — field grammar, slot validation, and sheet conformity checks."""
from __future__ import annotations

from pathlib import Path
import pytest

from yolkmcp_studio.core import asset_checker
from yolkmcp_studio.core.asset_checker import (
    AssetSheet,
    check_prompt,
    clean_value,
    find_unresolved_slots,
    normalize_asset_name,
    parse_field_line,
)
from yolkmcp_studio.core.asset_registry import get_asset_config
from yolkmcp_studio.core.sheet_io import read_sheet_template as read_template


class TestFieldGrammar:
    def test_canonical_bullet_bold(self):
        assert parse_field_line("- **Reference Image:** input/Eve.jpg") == ("Reference Image", "input/Eve.jpg")

    def test_colon_outside_bold(self):
        assert parse_field_line("- **Source Reference**: input/Eve.jpg") == ("Source Reference", "input/Eve.jpg")

    def test_star_bullet(self):
        assert parse_field_line("* **Visual Reference:** input/Eve.jpg") == ("Visual Reference", "input/Eve.jpg")

    def test_no_bold_bullet(self):
        assert parse_field_line("- Reference: input/Eve.jpg") == ("Reference", "input/Eve.jpg")

    def test_no_bullet_bold(self):
        assert parse_field_line("**Reference Image:** input/Eve.jpg") == ("Reference Image", "input/Eve.jpg")

    def test_non_fields_return_none(self):
        assert parse_field_line("*Seed:* 12345") is None
        assert parse_field_line("Just plain prose text.") is None
        assert parse_field_line("") is None
        assert parse_field_line("## Section Header") is None


class TestCleanValue:
    def test_strips_backticks_and_quotes(self):
        assert clean_value("`input/Eve.jpg`") == "input/Eve.jpg"
        assert clean_value('"input/Eve.jpg"') == "input/Eve.jpg"
        assert clean_value("'input/Eve.jpg'") == "input/Eve.jpg"

    def test_extracts_markdown_links(self):
        assert clean_value("[Eve](input/Eve.jpg)") == "input/Eve.jpg"
        assert clean_value("![Portrait](wip/char_Eve_face_34_l.png)") == "wip/char_Eve_face_34_l.png"

    def test_blanks_placeholders_and_empty(self):
        for raw in ("", "-", "none", "N/A", "null", "TBD", "[Insert view prompt]", "<slot>", "{{seed}}"):
            assert clean_value(raw) == ""

    def test_preserves_bracketed_prompts(self):
        prompt = "[Three-quarter left studio portrait, calm expression, 85mm lens, neutral backdrop]"
        assert clean_value(prompt) == prompt


def _write_compiled_sheet(tmp_path: Path, asset_type: str, name: str) -> Path:
    cfg = get_asset_config(asset_type)
    raw = read_template(cfg["md_template"], project_root=tmp_path)

    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / f"{name}_ref.png").write_bytes(b"png")

    out_lines: list[str] = []
    for line in raw.splitlines():
        parsed = parse_field_line(line)
        if parsed:
            label, _val = parsed
            low = label.lower()
            if low == "reference image":
                out_lines.append(f"- **Reference Image:** input/{name}_ref.png")
            elif low == "name":
                out_lines.append(f"- **Name:** {name}")
            else:
                out_lines.append(f"- **{label}:** Compiled {label} specification")
        else:
            out_lines.append(line)

    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    sheet_path = wip / f"{asset_type}_{name}_sheet.md"
    sheet_path.write_text("\n".join(out_lines), encoding="utf-8")
    return sheet_path


class TestAssetSheet:
    def test_extracts_reference_image_strict_label_and_ignores_prose_notes(self, tmp_path):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True)
        sheet_path = wip / "char_eve_sheet.md"
        sheet_path.write_text(
            "# Eve\n\n## Profile\n- **Name:** Eve\n- **Reference Image:** `input/Eve.jpg`\n",
            encoding="utf-8",
        )
        sheet = AssetSheet.load(tmp_path, "char", "eve")
        assert sheet is not None
        assert sheet.reference_image == "input/Eve.jpg"

        # Non-canonical alias is ignored (strict Reference Image label contract)
        alias_path = wip / "char_eve_alias_sheet.md"
        alias_path.write_text(
            "# Eve\n\n## Profile\n- **Name:** Eve\n- **Source Reference:** `input/Eve.jpg`\n",
            encoding="utf-8",
        )
        alias_sheet = AssetSheet.load(tmp_path, "char", "eve_alias")
        assert alias_sheet is not None
        assert alias_sheet.reference_image == ""

        # Descriptive prose in Reference Image is ignored (returns '')
        prop_path = wip / "prop_teapot_sheet.md"
        prop_path.write_text(
            "# Teapot\n\n- **Reference Image:** nessuna (T2I). Forma e materiali derivano dalla scheda.\n",
            encoding="utf-8",
        )
        prop_sheet = AssetSheet.load(tmp_path, "prop", "teapot")
        assert prop_sheet is not None
        assert prop_sheet.reference_image == ""

    def test_extracts_view_prompt_and_ignores_unresolved_slots(self, tmp_path):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True)
        sheet_path = wip / "char_eve_sheet.md"
        sheet_path.write_text(
            "# Eve\n\n## Study Reference - Prompt\n"
            "- **Face 3/4 left studio anchor:** Studio portrait 85mm lens\n"
            "- **Body 3/4 left studio anchor:** [Insert view prompt]\n",
            encoding="utf-8",
        )
        sheet = AssetSheet.load(tmp_path, "char", "eve")
        assert sheet is not None
        assert sheet.view_prompt("face_front_l") == "Studio portrait 85mm lens"
        assert sheet.view_prompt("body_front_l") == ""
        assert sheet.view_prompt("nonexistent") == ""
        assert AssetSheet.load(tmp_path, "char", "ghost") is None

    def test_extracts_storyboard_scene_prompt(self, tmp_path):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True)
        sb_path = wip / "sb_chase_storyboard.md"
        sb_path.write_text(
            "# chase\n\n## Scene 1\n- **Image Prompt:** Wide shot of neon alley in rain\n\n"
            "## Scene 2\n- **Description:** Rooftop leap at dusk\n",
            encoding="utf-8",
        )
        sheet = AssetSheet.load(tmp_path, "sb", "chase")
        assert sheet is not None
        assert sheet.view_prompt("scene_1") == "Wide shot of neon alley in rain"
        assert sheet.view_prompt("scene_2") == "Rooftop leap at dusk"
        assert sheet.view_prompt("scene_3") == ""

    def test_detects_issues_and_missing_fields(self, tmp_path):
        wip = tmp_path / "wip"
        wip.mkdir(parents=True)
        sheet_path = wip / "char_eve_sheet.md"
        sheet_path.write_text(
            "# Eve\n\n## Profile\n- **Name:** Eve\n- **Source Reference:** `input/Eve.jpg`\n",
            encoding="utf-8",
        )
        sheet = AssetSheet.load(tmp_path, "char", "eve")
        assert sheet is not None
        issues = sheet.issues()
        assert any("missing field 'Reference Image'" in iss for iss in issues)
        assert any("prompt for view 'face_front_l'" in iss for iss in issues)

        missing_ref_path = wip / "char_eva_sheet.md"
        missing_ref_path.write_text(
            "# Eva\n\n## Profile\n- **Name:** Eva\n- **Reference Image:** `input/Eva.jpg`\n",
            encoding="utf-8",
        )
        eva_sheet = AssetSheet.load(tmp_path, "char", "eva")
        assert eva_sheet is not None
        assert any("reference image not found" in iss for iss in eva_sheet.issues())

    def test_sheet_templates_declare_canonical_reference_image_label(self):
        from yolkmcp.core.io_manager import resolve_template_path

        for tmpl in ("character_template.md", "location_template.md", "prop_template.md"):
            text = resolve_template_path(tmpl).read_text(encoding="utf-8")
            assert "- **Reference Image:**" in text, f"{tmpl} missing canonical '- **Reference Image:**' field"

    @pytest.mark.parametrize("asset_type", ("char", "loc", "prop"))
    def test_fully_compiled_sheet_has_zero_issues_and_full_diff_ratio(self, tmp_path, asset_type):
        _write_compiled_sheet(tmp_path, asset_type, "alpha")
        sheet = AssetSheet.load(tmp_path, asset_type, "alpha")
        assert sheet is not None
        assert sheet.issues() == []

        diff = sheet.diff()
        assert diff["total_fields"] > 0
        assert diff["uncompiled_fields"] == []
        assert diff["missing_labels"] == []
        assert diff["compiled_ratio"] == 1.0


class TestPromptPreflightAndCleanup:
    def test_check_prompt_catches_unresolved_slots(self):
        for bad in (
            "Subject: [Insert view prompt]",
            "Subject: [Insert optimized view prompt]",
            "Style {{palette}} lighting",
            "Orbit {turntable_prompt} steady",
        ):
            assert find_unresolved_slots(bad)
            err = check_prompt(bad)
            assert err is not None
            assert "unresolved slot" in err

        assert find_unresolved_slots("Photorealistic portrait, 85mm lens, golden hour lighting") == []
        assert check_prompt("Photorealistic portrait, 85mm lens, golden hour lighting") is None

    def test_removed_legacy_helpers_are_absent(self):
        for removed in (
            "resolve_turntable_prompt",
            "resolve_render_references",
            "extract_reference_image_from_md",
            "extract_view_prompt_from_md",
        ):
            assert not hasattr(asset_checker, removed), f"Removed helper {removed!r} must not return"


class TestNormalizeAssetName:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Elena di Sparta", "elena_di_sparta"),
            ("  Hero   Knight  ", "hero_knight"),
            ("Magic-Sword_v2", "magic-sword_v2"),
            ("Face 3 4", "face_3_4"),
            ("Dr. Jekyll & Mr. Hyde", "dr_jekyll_mr_hyde"),
        ],
    )
    def test_normalizes_valid_identifiers(self, raw, expected):
        assert normalize_asset_name(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "---",
            "...",
            "../evil",
            "a/b",
            r"a\b",
            r"D:\AI\wip\face_embeddings",
            "C:hero",
            "foo..bar",
        ],
    )
    def test_rejects_paths_separators_colons_and_empty(self, bad):
        with pytest.raises(ValueError, match="not a file path"):
            normalize_asset_name(bad, field="name")
