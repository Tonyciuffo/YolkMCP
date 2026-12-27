"""Asset registry: view names, labels, filenames, kinematics, and scaffolds are declared once.

The MD templates must not repeat what the registry already knows — a view name written
in a template is a second SSoT that silently drifts when the registry changes.
"""
from __future__ import annotations

import json
import pytest

from yolkmcp_studio.core import asset_registry
from yolkmcp_studio.core.asset_registry import (
    ASSET_REGISTRY,
    CHARACTER_ANCHOR_VIEW,
    CHARACTER_PROMPT_BLOCKS,
    CHARACTER_STUDY_VIEWS,
    CHARACTER_TURNTABLE,
    PROP_PROMPT_BLOCKS,
    PROP_STUDY_VIEWS,
    PROP_TURNTABLE,
    TEMPLATE_PROMPT_SLOT,
    TURNAROUND_DIAGONAL_ANGLES,
    TURNAROUND_DIAGONALS,
    asset_filename,
    get_asset_config,
    parse_asset_filename,
    render_view_blocks_md,
    resolve_registry_size,
    view_manifest,
    VIDEO_VIEW_SIZES,
)
from yolkmcp_studio.core.sheet_io import read_sheet_template as read_template
from yolkmcp_studio import STUDIO_TEMPLATES_DIR as TEMPLATES_DIR

FIXED_VIEW_TYPES = ("char", "loc", "prop")


class TestViewManifest:
    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_manifest_matches_views_order(self, asset_type):
        manifest = view_manifest(asset_type)
        assert [m["name"] for m in manifest] == get_asset_config(asset_type)["views"]

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_every_view_has_an_html_slot(self, asset_type):
        """A view with no slot silently drops out of the paginated sheet."""
        slot_map = get_asset_config(asset_type)["slot_map"]
        for m in view_manifest(asset_type):
            assert m["name"] in slot_map, f"{asset_type}/{m['name']} has no HTML slot"

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_labels_present_and_unique(self, asset_type):
        manifest = view_manifest(asset_type)
        assert all(m["label"] and m["bullet_label"] for m in manifest)
        assert len({m["name"] for m in manifest}) == len(manifest)
        assert len({m["bullet_label"] for m in manifest}) == len(manifest)

    @pytest.mark.parametrize("asset_type", ("sb", "img", "stk", "vid"))
    def test_dynamic_types_have_no_fixed_views(self, asset_type):
        assert view_manifest(asset_type) == []
        assert render_view_blocks_md(asset_type) == ""

    def test_prompt_sections_derived_from_blocks(self):
        for asset_type, cfg in ASSET_REGISTRY.items():
            declared = {s for s, _ in cfg["prompt_blocks"]}
            assert cfg["sections"].get("prompt", set()) == declared, asset_type


class TestAssetFilename:
    def test_convention(self):
        assert asset_filename("char", "face_34_l") == "char_{name}_face_34_l.png"
        assert asset_filename("img") == "img_{name}.png"
        assert asset_filename("sb", "scene_1") == "sb_{name}_scene_1.png"

    def test_extension_comes_from_the_registry(self):
        """A non-png type declares its own; the render tools must not special-case it."""
        assert asset_filename("vid") == "vid_{name}.mp4"
        assert asset_filename("vid", "opening") == "vid_{name}_opening.mp4"
        for asset_type in ("char", "loc", "prop", "sb", "img", "stk", "vid"):
            declared = get_asset_config(asset_type)["extension"]
            assert asset_filename(asset_type).endswith(f".{declared}"), asset_type

    def test_unknown_type_falls_back_to_png(self):
        assert asset_filename("bogus") == "bogus_{name}.png"

    def test_strips_path_separators(self):
        assert asset_filename("char", "a/../../b", name="../../x") == "char_.._.._x_a_.._.._b.png"

    def test_build_path_matches_convention(self, tmp_path):
        from pathlib import Path
        from yolkmcp_studio.packs.comfyui.comfyui_image_render import build_path

        assert build_path("ada", "face_34_l", "char", str(tmp_path)) == str(
            Path(tmp_path) / "wip" / "char_ada_face_34_l.png"
        )


class TestSubjectView:
    """The view an asset uses when it appears inside another one."""

    def test_declared_values(self):
        assert get_asset_config("char")["subject_view"] == "body_front_l"
        assert get_asset_config("loc")["subject_view"] == "wide"
        assert get_asset_config("prop")["subject_view"] == "front_l"

    def test_a_character_subject_is_not_its_anchor(self):
        cfg = get_asset_config("char")
        assert cfg["subject_view"] != cfg["anchor_view"]
        assert cfg["subject_view"] in cfg["views"]

    def test_types_nothing_references_declare_no_subject_view(self):
        for asset_type in ("sb", "img", "stk", "vid"):
            assert not get_asset_config(asset_type).get("subject_view")

    def test_every_type_that_anchors_also_declares_a_subject(self):
        for asset_type, cfg in ASSET_REGISTRY.items():
            if cfg.get("anchor_view"):
                assert cfg.get("subject_view"), (
                    f"{asset_type} declares an anchor_view but no subject_view"
                )

    def test_doc_md_template_exposes_subject_view(self, tmp_path):
        from yolkmcp_studio.packs.docs.doc_md_template import doc_md_template

        for asset_type in ("char", "loc", "prop"):
            cfg = get_asset_config(asset_type)
            payload = json.loads(
                doc_md_template(asset_type=asset_type, name="demo", project_root=str(tmp_path))
            )
            assert payload["subject_view"] == cfg["subject_view"]
            assert payload["anchor_view"] == cfg["anchor_view"]


class TestStickerType:
    def test_the_key_is_the_prefix(self):
        assert asset_filename("stk", "body_34_l") == "stk_{name}_body_34_l.png"
        assert asset_filename("stk") == "stk_{name}.png"

    def test_the_cut_out_tool_writes_it_and_the_compose_tool_is_prefix_agnostic(self):
        from yolkmcp_studio.packs.media2d import image_compose as compose_mod
        from yolkmcp_studio.packs.comfyui.comfyui_removebg import ASSET_TYPE as CUTOUT

        assert CUTOUT == "stk"
        assert not hasattr(compose_mod, "ASSET_TYPE")

    def test_only_a_sticker_declares_alpha(self):
        bearing = {t for t, c in ASSET_REGISTRY.items() if c.get("alpha")}
        assert bearing == {"stk"}
        assert ASSET_REGISTRY["stk"]["derivation"] == "remBG"

    def test_it_carries_no_sheet_and_no_views(self):
        cfg = get_asset_config("stk")
        assert cfg["md_template"] == "" and cfg["html_template"] == ""
        assert cfg["prompt_blocks"] == [] and cfg["views"] == []
        assert view_manifest("stk") == []


class TestTemplatesUseRegistry:
    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_template_has_no_view_tokens_left(self, asset_type):
        rendered = read_template(get_asset_config(asset_type)["md_template"])
        assert "{{" not in rendered and "}}" not in rendered

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_template_hardcodes_no_view_names(self, asset_type):
        raw = (TEMPLATES_DIR / get_asset_config(asset_type)["md_template"]).read_text(encoding="utf-8")
        assert "{name}_" not in raw, "template repeats the filename convention"
        for m in view_manifest(asset_type):
            assert m["filename"] not in raw
            assert f"- **{m['bullet_label']}:**" not in raw
            assert f"## {m['bullet_label']}" not in raw

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_bullets_precede_images_and_emit_clean_empty_slots(self, asset_type):
        """render_view_blocks_md emits clean TEMPLATE_PROMPT_SLOT placeholders and bullets precede images."""
        assert TEMPLATE_PROMPT_SLOT == "[Insert view prompt]"
        blocks = get_asset_config(asset_type)["prompt_blocks"]
        rendered = render_view_blocks_md(asset_type)
        for section, views in blocks:
            chunk = rendered.partition(f"## {section}")[2].split("\n## ", 1)[0]
            for _view, manifest_label, bullet_label in views:
                expected_bullet = f"- **{bullet_label}:** {TEMPLATE_PROMPT_SLOT}"
                assert expected_bullet in chunk
                tag = f"![{manifest_label}]()"
                assert chunk.index(expected_bullet) < chunk.index(tag)
                chunk = chunk.split(expected_bullet, 1)[1]
            assert chunk.count("*Seed:*") == len(views)


class TestV4RegistryCleanupAndScaffolds:
    """V4.1 stripped prompt prose out of asset_registry.py into templates/scaffolds/*.md."""

    def test_removed_legacy_symbols_absent_from_asset_registry(self):
        removed = (
            "CHARACTER_VIEW_PROMPT_SCAFFOLDS",
            "CHARACTER_CANVASES",
            "PROP_CANVASES",
            "CHARACTER_STRIPE_REFINER_SCAFFOLD",
            "TURNTABLE_PROMPT_SCAFFOLD",
            "CHARACTER_TURNTABLE_BLOCKS",
            "PROP_TURNTABLE_BLOCKS",
            "BACKEND_CONFIG",
            "stripe_refiner_prompt",
            "compose_turntable_prompt",
            "canvas_for_view",
            "recipe_for_asset",
            "recipe_prompt_slot",
            "RECIPE_PROMPT_SLOT_SUFFIX",
            "render_turntable_blocks_md",
            "render_view_manifest_md",
            "subject_view",
        )
        for sym in removed:
            assert not hasattr(asset_registry, sym), f"Legacy symbol {sym!r} must stay removed"

    def test_turntable_kinematics_are_pure_metadata_with_8s_24fps(self):
        assert TURNAROUND_DIAGONALS == ("front_l", "rear_l", "rear_r", "front_r")
        assert TURNAROUND_DIAGONAL_ANGLES == [45, 135, 225, 315]
        assert CHARACTER_TURNTABLE == {
            "tool": "render_video_comfyui_ltx25_keyframes",
            "workflow": "keyframes_ltx_2.5.json",
            "views": ["body_front_l", "body_rear_l", "body_rear_r", "body_front_r"],
            "start_deg": 45.0,
            "angles": [45, 135, 225, 315],
            "size": (768, 1280),
            "duration": 8,
            "frame_rate": 24,
            "loop": True,
            "view": "body_turntable",
        }
        assert PROP_TURNTABLE == {
            "tool": "render_video_comfyui_ltx25_keyframes",
            "workflow": "keyframes_ltx_2.5.json",
            "views": ["front_l", "rear_l", "rear_r", "front_r"],
            "start_deg": 45.0,
            "angles": [45, 135, 225, 315],
            "size": (1024, 1024),
            "duration": 8,
            "frame_rate": 24,
            "loop": True,
            "view": "prop_turntable",
        }
        assert get_asset_config("char")["turntable"] is CHARACTER_TURNTABLE
        assert get_asset_config("prop")["turntable"] is PROP_TURNTABLE
        assert "turntable" not in get_asset_config("loc")
        assert "prompt_scaffold" not in CHARACTER_TURNTABLE
        assert "prompt_scaffold" not in PROP_TURNTABLE

    def test_study_views_cover_4_diagonals_with_declared_sizes(self):
        assert CHARACTER_ANCHOR_VIEW == "face_front_l"
        assert CHARACTER_STUDY_VIEWS == [
            "face_front_l", "face_rear_l", "face_rear_r", "face_front_r",
            "body_front_l", "body_rear_l", "body_rear_r", "body_front_r",
        ]
        assert PROP_STUDY_VIEWS == ["front_l", "rear_l", "rear_r", "front_r"]

        char_cfg = get_asset_config("char")
        prop_cfg = get_asset_config("prop")
        assert char_cfg["study_views"] is CHARACTER_STUDY_VIEWS
        assert prop_cfg["study_views"] is PROP_STUDY_VIEWS
        assert "study_views" not in get_asset_config("loc")
        assert "study_views" not in get_asset_config("sb")

        for asset_type in ("char", "prop"):
            cfg = get_asset_config(asset_type)
            for sv in cfg["study_views"]:
                assert sv in cfg["view_sizes"], f"{asset_type}/{sv} missing view_sizes entry"
            assert cfg["anchor_view"] in cfg["study_views"]
            assert cfg["subject_view"] in cfg["study_views"]
            assert set(cfg["turntable"]["views"]).issubset(cfg["study_views"])

    def test_all_declared_scaffolds_exist_on_disk_and_stay_pure_prompts(self):
        assert ASSET_REGISTRY["char"]["scaffolds"] == [
            "scaffolds/char_views.md",
            "scaffolds/multiview_grid.md",
            "scaffolds/turntable.md",
        ]
        assert ASSET_REGISTRY["prop"]["scaffolds"] == [
            "scaffolds/prop_views.md",
            "scaffolds/multiview_grid.md",
            "scaffolds/turntable.md",
        ]
        assert ASSET_REGISTRY["loc"]["scaffolds"] == [
            "scaffolds/loc_views.md",
        ]
        assert ASSET_REGISTRY["sb"]["scaffolds"] == []
        for legacy in ("char_grid.md", "prop_grid.md", "turnaround_grid.md"):
            assert not (TEMPLATES_DIR / "scaffolds" / legacy).exists()

        for asset_type, cfg in ASSET_REGISTRY.items():
            for rel in cfg.get("scaffolds", []):
                p = TEMPLATES_DIR / rel
                assert p.is_file(), f"Missing scaffold file for {asset_type}: {p}"
                txt = p.read_text(encoding="utf-8")
                assert txt.strip(), f"Empty scaffold file: {p}"
                for forbidden in ("1024x1024", "768x1280", "2048x2048", "1536x2560", "canvas_slice", "canvas_compose"):
                    assert forbidden not in txt, f"{rel} must stay pure prompts (found {forbidden!r})"

        # Key optical & spatial cues preserved inside the 5 pure-prompt scaffolds
        char_views = (TEMPLATES_DIR / "scaffolds" / "char_views.md").read_text(encoding="utf-8")
        assert "natural eye catchlights, matching iris color, calm focused gaze" in char_views
        assert "(45° turntable angle)" in char_views
        assert "(225° turntable angle)" in char_views
        for showcase in ("face_expressive", "hero_pose", "gear_detail"):
            assert f"## {showcase}" in char_views

        prop_views = (TEMPLATES_DIR / "scaffolds" / "prop_views.md").read_text(encoding="utf-8")
        for pv in ("front_l", "rear_r", "detail", "in_use"):
            assert f"## {pv}" in prop_views

        loc_views = (TEMPLATES_DIR / "scaffolds" / "loc_views.md").read_text(encoding="utf-8")
        for lv in ("wide", "detail_1", "detail_2", "overhead"):
            assert f"## {lv}" in loc_views

        mv_grid = (TEMPLATES_DIR / "scaffolds" / "multiview_grid.md").read_text(encoding="utf-8")
        assert "Top-Left panel → Top-Right panel → Bottom-Left panel → Bottom-Right panel" in mv_grid
        assert "do not render any text or panel labels" in mv_grid
        assert "fixed soft studio key light from camera-left" in mv_grid
        for section in ("char_face_2x2", "char_body_2x2", "prop_2x2", "stripe_3x1"):
            assert f"## {section}" in mv_grid

        turntable_md = (TEMPLATES_DIR / "scaffolds" / "turntable.md").read_text(encoding="utf-8")
        assert "locked-off" in turntable_md.lower()
        assert "Kinematic Reference" not in turntable_md

    def test_character_prompt_block_manifest_labels(self):
        labels_by_view = {
            view: manifest_label
            for _section, rows in CHARACTER_PROMPT_BLOCKS
            for view, manifest_label, _bullet in rows
        }
        assert labels_by_view == {
            "face_expressive": "Expressive Close-Up",
            "hero_pose": "Hero Pose",
            "gear_detail": "Outfit & Gear Detail",
            "face_front_l": "Face 3/4 Left (45°)",
            "body_front_l": "Body 3/4 Left (45°)",
            "body_rear_r": "Body Rear 3/4 Right (225°)",
        }

    def test_prop_prompt_block_manifest_labels(self):
        labels_by_view = {
            view: manifest_label
            for _section, rows in PROP_PROMPT_BLOCKS
            for view, manifest_label, _bullet in rows
        }
        assert labels_by_view == {
            "front_l": "Front 3/4 Left (45°)",
            "rear_r": "Rear 3/4 Right (225°)",
            "detail": "Detail",
            "in_use": "In-Use",
        }

    def test_prompt_enhancer_templates_discovered_dynamically_on_server(self):
        from yolkmcp.packs.core.prompt_enhance import _discover_enhancer_templates

        discovered = _discover_enhancer_templates()
        assert {"flux3", "image", "krea2", "ltx25"}.issubset(discovered.keys())
        for key, path in discovered.items():
            assert path.is_file(), f"Missing enhancer template for {key}: {path}"

    def test_ltx25_prompt_enhancer_does_not_force_camera_movement(self):
        from yolkmcp.packs.core.prompt_enhance import prompt_enhance

        res = prompt_enhance("Static studio portrait turnaround", target="ltx25")
        assert "### Prompt Enhancer Specification (`ltx25`)" in res
        assert "locked-off static tripod camera" in res
        assert "paired with one explicit, continuous camera movement" not in res


def _seed_tag_from_emitter(asset_type: str) -> str:
    lines = render_view_blocks_md(asset_type).splitlines()
    image_index = next(i for i, line in enumerate(lines) if line.startswith("!["))
    return next(line.strip() for line in lines[image_index + 1:] if line.strip())


class TestSeedTagCoupling:
    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_sheet_parser_reads_the_tag_the_registry_writes(self, asset_type):
        from yolkmcp_studio.core.html_parser import parse_asset_sheet

        tag = _seed_tag_from_emitter(asset_type)
        md = (
            "# Test Sheet\n\n"
            "## Identity\n"
            "- **Name:** Ada\n\n"
            f"![Img](output/test_{asset_type}_face_34_l.png)\n"
            f"{tag} 810001\n"
        )
        parsed = parse_asset_sheet(md, get_asset_config(asset_type)["sections"])
        assert [image["seed"] for image in parsed["images"]] == ["810001"]

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_storyboard_parser_reads_the_tag_the_registry_writes(self, asset_type):
        from yolkmcp_studio.core.html_parser import parse_storyboard

        tag = _seed_tag_from_emitter(asset_type)
        md = (
            "# Test Storyboard\n\n"
            "- **Project:** Test\n- **Genre:** Sci-Fi\n- **Scenes:** 1\n\n"
            "## Scene 1\n"
            "- **Subjects:**\n- **Name:** Ada\n"
            "- **Location:** Base\n- **Camera:** Wide\n- **Description:** Dusk\n"
            f"![Img](output/scene_1.png)\n{tag} 810001\n"
        )
        assert [scene["seed"] for scene in parse_storyboard(md)["scenes"]] == ["810001"]

    def test_every_asset_type_writes_the_same_seed_tag(self):
        tags = {_seed_tag_from_emitter(t) for t in FIXED_VIEW_TYPES}
        assert len(tags) == 1, f"the registry writes more than one seed tag: {sorted(tags)}"

    @pytest.mark.parametrize("asset_type", FIXED_VIEW_TYPES)
    def test_a_view_awaiting_its_seed_keeps_the_prompt_it_declared(self, asset_type):
        from yolkmcp_studio.core.html_parser import parse_asset_sheet

        prompt = "a woman in chiaroscuro, front light"
        first_label = get_asset_config(asset_type)["prompt_blocks"][0][1][0][1]
        md = (
            render_view_blocks_md(asset_type)
            .replace(f"![{first_label}]()", f"![{first_label}](output/test_anchor.png)")
            .replace(TEMPLATE_PROMPT_SLOT, prompt, 1)
        )
        images = parse_asset_sheet(md, get_asset_config(asset_type)["sections"])["images"]
        assert images, "a filled path should still parse as an image"
        assert images[0]["prompt"] == prompt
        assert images[0]["seed"] == "-"

    def test_a_view_awaiting_its_seed_reads_as_no_seed(self):
        from yolkmcp_studio.core.html_parser import parse_storyboard

        tag = _seed_tag_from_emitter("char")
        md = (
            "# Test Storyboard\n\n"
            "- **Project:** Test\n- **Genre:** Sci-Fi\n- **Scenes:** 1\n\n"
            "## Scene 1\n"
            "- **Subjects:**\n- **Name:** Ada\n"
            "- **Location:** Base\n- **Camera:** Wide\n- **Description:** Dusk\n"
            f"![Img](output/scene_1.png)\n{tag}\n"
        )
        assert [scene["seed"] for scene in parse_storyboard(md)["scenes"]] == ["-"]

    def test_a_prompt_written_under_the_image_still_reaches_it(self):
        from yolkmcp_studio.core.html_parser import parse_asset_sheet

        tag = _seed_tag_from_emitter("char")
        md = (
            "# Test Sheet\n\n"
            "## Study Reference - Prompt\n"
            "- **Face 3/4 left studio anchor:** a woman in chiaroscuro\n\n"
            "![Img](output/char_ada_face_front_l.png)\n"
            "a woman in chiaroscuro, front light\n"
            f"{tag} 810001\n"
        )
        image = parse_asset_sheet(md, get_asset_config("char")["sections"])["images"][0]
        assert image["seed"] == "810001"
        assert image["prompt"] == "a woman in chiaroscuro, front light"


class TestParseAssetFilename:
    def test_character_views_parsed_correctly(self):
        assert parse_asset_filename("char_hero_face_front_l.png") == ("char", "hero", "face_front_l")
        assert parse_asset_filename("char_hero_face_expressive.png") == ("char", "hero", "face_expressive")
        assert parse_asset_filename("char_hero_hero_pose.png") == ("char", "hero", "hero_pose")
        assert parse_asset_filename("char_hero_gear_detail.png") == ("char", "hero", "gear_detail")
        assert parse_asset_filename("char_hero_face_rear_l.png") == ("char", "hero", "face_rear_l")
        assert parse_asset_filename("stk_hero_body_front.png") == ("stk", "hero", "body_front")
        assert parse_asset_filename("char_hero_sheet.md") == ("char", "hero", "sheet")

    def test_compound_asset_name_with_underscores(self):
        assert parse_asset_filename("char_gummy_knight_face_ref.png") == ("char", "gummy_knight", "face_ref")
        assert parse_asset_filename("stk_gummy_knight_body_rear_r.png") == ("stk", "gummy_knight", "body_rear_r")
        assert parse_asset_filename("stk_gummy_knight_body_front_r.png") == ("stk", "gummy_knight", "body_front_r")

    def test_location_and_prop_views(self):
        assert parse_asset_filename("loc_greenhouse.png") == ("loc", "greenhouse", "")
        assert parse_asset_filename("prop_magic_sword_front_l.png") == ("prop", "magic_sword", "front_l")
        assert parse_asset_filename("prop_magic_sword_rear_l.png") == ("prop", "magic_sword", "rear_l")
        assert parse_asset_filename("prop_magic_sword_rear_r.png") == ("prop", "magic_sword", "rear_r")
        assert parse_asset_filename("prop_magic_sword_front_r.png") == ("prop", "magic_sword", "front_r")
        assert parse_asset_filename("prop_magic_sword_detail.png") == ("prop", "magic_sword", "detail")
        assert parse_asset_filename("prop_magic_sword_in_use.png") == ("prop", "magic_sword", "in_use")
        assert parse_asset_filename("stk_sword_rear_l.png") == ("stk", "sword", "rear_l")
        assert parse_asset_filename("stk_magic_sword_front_r.png") == ("stk", "magic_sword", "front_r")
        assert parse_asset_filename("stk_magic_sword_in_use.png") == ("stk", "magic_sword", "in_use")

    def test_generic_and_unknown_fallback(self):
        assert parse_asset_filename("sample_photo.jpg") == ("img", "sample_photo", "")
        assert parse_asset_filename("img_background_scene.png") == ("img", "background_scene", "")


class TestResolveRegistrySizeAndVideoFormats:
    def test_2x2_grids_derived_algebraically_from_cell_views(self):
        char_sizes = get_asset_config("char")["view_sizes"]
        prop_sizes = get_asset_config("prop")["view_sizes"]
        fw, fh = char_sizes["face_front_l"]
        bw, bh = char_sizes["body_front_l"]
        pw, ph = prop_sizes["front_l"]
        assert char_sizes["face_grid"] == (fw * 2, fh * 2)
        assert char_sizes["body_grid"] == (bw * 2, bh * 2)
        assert prop_sizes["grid"] == (pw * 2, ph * 2)
        assert prop_sizes["prop_grid"] == (pw * 2, ph * 2)

    def test_video_registry_formats_and_turntable_draft_symmetry(self):
        vid_sizes = get_asset_config("vid")["view_sizes"]
        assert vid_sizes is VIDEO_VIEW_SIZES
        assert vid_sizes["default"] == (1280, 704)
        assert vid_sizes["default_draft"] == (1280, 704)
        assert vid_sizes["landscape"] == (1280, 704)
        assert vid_sizes["landscape_draft"] == (1280, 704)
        assert vid_sizes["portrait"] == (768, 1280)
        assert vid_sizes["portrait_draft"] == (768, 1280)
        assert vid_sizes["square"] == (1024, 1024)
        assert vid_sizes["square_draft"] == (1024, 1024)
        assert vid_sizes["body_turntable"] == CHARACTER_TURNTABLE["size"]
        assert vid_sizes["body_turntable_draft"] == CHARACTER_TURNTABLE["size"]
        assert vid_sizes["prop_turntable"] == PROP_TURNTABLE["size"]
        assert vid_sizes["prop_turntable_draft"] == PROP_TURNTABLE["size"]
        assert vid_sizes["face_turntable"] == get_asset_config("char")["view_sizes"]["face_front_l"]
        assert vid_sizes["face_turntable_draft"] == vid_sizes["face_turntable"]

    def test_resolve_registry_size_shared_for_images_grids_and_video(self):
        assert resolve_registry_size("char", "face_front_l", 0, 0) == (1024, 1024)
        assert resolve_registry_size("char", "body_front_l", 0, 0) == (768, 1280)
        assert resolve_registry_size("char", "hero_pose_draft", 0, 0) == (768, 1280)
        assert resolve_registry_size("char", "face_grid", 0, 0) == (2048, 2048)
        assert resolve_registry_size("char", "body_grid", 0, 0) == (1536, 2560)
        assert resolve_registry_size("prop", "grid", 0, 0) == (2048, 2048)
        assert resolve_registry_size("prop", "prop_grid", 0, 0) == (2048, 2048)
        assert resolve_registry_size("sb", "scene_3", 0, 0) == (1280, 720)
        assert resolve_registry_size("vid", "", 0, 0) == (1280, 704)
        assert resolve_registry_size("vid", "body_turntable", 0, 0) == (768, 1280)
        assert resolve_registry_size("vid", "body_turntable_draft", 0, 0) == (768, 1280)
        assert resolve_registry_size("vid", "prop_turntable", 0, 0) == (1024, 1024)
        assert resolve_registry_size("vid", "portrait", 0, 0) == (768, 1280)
        assert resolve_registry_size("vid", "portrait_draft", 0, 0) == (768, 1280)
        assert resolve_registry_size("vid", "square_draft", 0, 0) == (1024, 1024)
        assert resolve_registry_size("vid", "body_turntable", 640, 384) == (640, 384)
