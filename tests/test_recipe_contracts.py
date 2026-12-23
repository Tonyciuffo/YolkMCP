"""Recipe & template guardian contracts — covering doc_md_template, doc_md_to_html, and prompt_enhance.

Every test here is domain-agnostic: it uses tmp_path and generic asset names only.
"""
from __future__ import annotations

import json
import pytest

from yolkmcp_studio.core.asset_registry import TEMPLATE_PROMPT_SLOT, get_asset_config
from yolkmcp_studio import STUDIO_TEMPLATES_DIR as TEMPLATES_DIR
from yolkmcp.packs.core import prompt_enhance as pe_mod
from yolkmcp_studio.packs.docs.doc_md_template import doc_md_template
from yolkmcp_studio.packs.docs.doc_md_to_html import doc_md_to_html
from yolkmcp.packs.core.prompt_enhance import prompt_enhance


class TestDocMdTemplateContracts:
    """doc_md_template initializes Markdown templates and runs AssetSheet diff/issues/prompt extraction on re-check."""

    @pytest.mark.parametrize(
        "asset_type,expected_rel,expected_anchor,expected_subject,has_turntable",
        [
            ("char", "wip/char_hero_sheet.md", "face_front_l", "body_front_l", True),
            ("loc", "wip/loc_hero_sheet.md", "wide", "wide", False),
            ("prop", "wip/prop_hero_sheet.md", "front_l", "front_l", True),
            ("sb", "wip/sb_hero_storyboard.md", "", "", False),
        ],
    )
    def test_initializes_sheet_and_returns_compact_appendix(
        self, tmp_path, asset_type, expected_rel, expected_anchor, expected_subject, has_turntable
    ):
        raw_out = doc_md_template(
            asset_type=asset_type,
            name="hero",
            project_root=str(tmp_path),
            reference_image=r"input\hero_ref.png",
        )
        assert not raw_out.startswith("Error:"), raw_out
        payload = json.loads(raw_out)

        assert payload["status"] == "success"
        assert payload["asset_type"] == asset_type
        assert payload["name"] == "hero"
        assert payload["sheet_path"] == expected_rel
        assert payload["sheet_existed"] is False
        assert payload["anchor_view"] == expected_anchor
        assert payload["subject_view"] == expected_subject

        cfg = get_asset_config(asset_type)
        assert [v["view"] for v in payload["views"]] == cfg["views"]
        for v_entry in payload["views"]:
            expected_size = cfg["view_sizes"].get(v_entry["view"])
            assert v_entry["size"] == (list(expected_size) if expected_size else None)
            assert v_entry["filename"].startswith(f"wip/{asset_type}_hero_")

        if has_turntable:
            tt = payload["turntable"]
            assert tt["duration"] == 8
            assert tt["frame_rate"] == 24
            assert tt["loop"] is True
            assert tt["start_deg"] == 45.0
            assert tt["angles"] == [45, 135, 225, 315]
            assert len(tt["views"]) == 4
        else:
            assert payload["turntable"] == {}

        expected_study_views = cfg.get("study_views")
        if expected_study_views:
            assert "study_views" in payload
            assert [v["view"] for v in payload["study_views"]] == expected_study_views
            for sv_entry in payload["study_views"]:
                expected_size = cfg["view_sizes"].get(sv_entry["view"])
                assert sv_entry["size"] == (list(expected_size) if expected_size else None)
                assert sv_entry["filename"] == f"wip/{asset_type}_hero_{sv_entry['view']}.png"
        else:
            assert "study_views" not in payload

        if asset_type == "sb":
            assert payload["scene_size"] == [1280, 720]
        else:
            assert "scene_size" not in payload

        # Every declared scaffold exists on disk under TEMPLATES_DIR
        assert payload["scaffolds"] == list(cfg.get("scaffolds", []))
        for rel_scaffold in payload["scaffolds"]:
            scaffold_file = TEMPLATES_DIR / rel_scaffold
            assert scaffold_file.is_file(), f"Missing scaffold file: {scaffold_file}"

        # Materialized sheet on disk
        sheet_file = tmp_path / expected_rel
        assert sheet_file.is_file()
        md_text = sheet_file.read_text(encoding="utf-8")
        assert md_text.startswith("# hero\n")
        if asset_type == "sb":
            assert "- **Project:** hero" in md_text
        else:
            assert "- **Name:** hero" in md_text
            assert "- **Reference Image:** input/hero_ref.png" in md_text
            assert TEMPLATE_PROMPT_SLOT in md_text
        assert "{{" not in md_text and "}}" not in md_text

    def test_existing_sheet_is_never_overwritten_and_runs_asset_sheet_check(self, tmp_path):
        first = json.loads(
            doc_md_template(asset_type="char", name="hero", project_root=str(tmp_path))
        )
        assert first["sheet_existed"] is False
        assert "sheet_check" not in first

        sheet_file = tmp_path / "wip" / "char_hero_sheet.md"
        sentinel = "# hero\n\n- **Name:** hero\n- **Custom Note:** KEEP_ME_INTACT\n"
        sheet_file.write_text(sentinel, encoding="utf-8")

        second = json.loads(
            doc_md_template(
                asset_type="char",
                name="hero",
                project_root=str(tmp_path),
                reference_image="input/new_ref.png",
            )
        )
        assert second["sheet_existed"] is True
        assert sheet_file.read_text(encoding="utf-8") == sentinel
        assert "sheet_check" in second
        chk = second["sheet_check"]
        assert chk["total_fields"] > 0
        assert chk["missing_labels"]
        assert chk["issues"]

    def test_recheck_extracts_verbatim_compiled_prompts_for_sheet_and_storyboard(self, tmp_path):
        doc_md_template(asset_type="prop", name="lantern", project_root=str(tmp_path))
        prop_md = tmp_path / "wip" / "prop_lantern_sheet.md"
        text = prop_md.read_text(encoding="utf-8")
        text = text.replace(
            f"- **Front 3/4 left studio view:** {TEMPLATE_PROMPT_SLOT}",
            "- **Front 3/4 left studio view:** Weathered brass lantern at 45° front-left studio angle.",
        )
        text = text.replace(
            f"- **Rear 3/4 right studio view:** {TEMPLATE_PROMPT_SLOT}",
            "- **Rear 3/4 right studio view:** Brass lantern rear clasp at 225° rear-right studio angle.",
        )
        prop_md.write_text(text, encoding="utf-8")

        recheck = json.loads(
            doc_md_template(asset_type="prop", name="lantern", project_root=str(tmp_path))
        )
        assert recheck["sheet_existed"] is True
        prompts_by_view = {v["view"]: v["prompt"] for v in recheck["views"]}
        assert prompts_by_view["front_l"] == "Weathered brass lantern at 45° front-left studio angle."
        assert prompts_by_view["rear_r"] == "Brass lantern rear clasp at 225° rear-right studio angle."
        assert prompts_by_view["detail"] == ""
        assert recheck["sheet_check"]["missing_labels"] == []
        assert any("detail" in iss for iss in recheck["sheet_check"]["issues"])

        doc_md_template(asset_type="sb", name="chase", project_root=str(tmp_path))
        sb_md = tmp_path / "wip" / "sb_chase_storyboard.md"
        sb_text = sb_md.read_text(encoding="utf-8").replace(
            "[Insert optimized scene prompt]",
            "Stone courtyard at dusk. Wide 24mm establishing shot.",
            1,
        )
        sb_md.write_text(sb_text, encoding="utf-8")
        sb_check = json.loads(
            doc_md_template(asset_type="sb", name="chase", project_root=str(tmp_path))
        )
        assert sb_check["sheet_existed"] is True
        assert sb_check["scenes"][0]["view"] == "scene_1"
        assert sb_check["scenes"][0]["prompt"] == "Stone courtyard at dusk. Wide 24mm establishing shot."
        assert sb_check["scenes"][1]["prompt"] == ""

    def test_opencode_templates_override_precedence_over_server_templates(self, tmp_path):
        override = tmp_path / ".opencode" / "templates" / "character_template.md"
        override.parent.mkdir(parents=True, exist_ok=True)
        override.write_text(
            "# Override Title\n- **Name:**\n- **Reference Image:**\n\nSTUDIO_V4_OVERRIDE\n\n{{view_blocks}}\n",
            encoding="utf-8",
        )

        out = json.loads(
            doc_md_template(
                asset_type="char",
                name="Elena di Sparta",
                project_root=str(tmp_path),
                reference_image="input/elena.png",
            )
        )
        assert out["name"] == "elena_di_sparta"
        assert out["sheet_path"] == "wip/char_elena_di_sparta_sheet.md"

        content = (tmp_path / out["sheet_path"]).read_text(encoding="utf-8")
        assert content.startswith("# elena_di_sparta\n")
        assert "- **Name:** elena_di_sparta" in content
        assert "- **Reference Image:** input/elena.png" in content
        assert "STUDIO_V4_OVERRIDE" in content
        assert TEMPLATE_PROMPT_SLOT in content
        assert "{{view_blocks}}" not in content

    def test_explicit_template_path_server_project_and_errors(self, tmp_path):
        # 1. Server TEMPLATES_DIR template via explicit template_path
        proj_srv = tmp_path / "srv"
        proj_srv.mkdir()
        out_srv = json.loads(
            doc_md_template(
                asset_type="prop",
                name="lantern",
                project_root=str(proj_srv),
                template_path="prop_template.md",
            )
        )
        assert out_srv["status"] == "success"
        assert (proj_srv / "wip" / "prop_lantern_sheet.md").is_file()

        # 2. Project-local confined template_path
        proj_loc = tmp_path / "loc"
        custom_tpl = proj_loc / "custom" / "loc_custom.md"
        custom_tpl.parent.mkdir(parents=True)
        custom_tpl.write_text(
            "# Custom Loc\n- **Name:**\nCUSTOM_MARKER\n{{view_blocks}}\n",
            encoding="utf-8",
        )
        out_loc = json.loads(
            doc_md_template(
                asset_type="loc",
                name="tower",
                project_root=str(proj_loc),
                template_path="custom/loc_custom.md",
            )
        )
        assert out_loc["status"] == "success"
        text = (proj_loc / "wip" / "loc_tower_sheet.md").read_text(encoding="utf-8")
        assert text.startswith("# tower\n")
        assert "CUSTOM_MARKER" in text
        assert "{{view_blocks}}" not in text

        # 3. Missing and escaping template_path return Error:
        err_missing = doc_md_template(
            asset_type="loc",
            name="miss",
            project_root=str(proj_loc),
            template_path="custom/nope.md",
        )
        assert err_missing.startswith("Error:")

        outside = tmp_path / "outside.md"
        outside.write_text("# Secret", encoding="utf-8")
        err_escape = doc_md_template(
            asset_type="loc",
            name="esc",
            project_root=str(proj_loc),
            template_path="../outside.md",
        )
        assert err_escape.startswith("Error:")

    @pytest.mark.parametrize("bad_type", ("img", "stk", "vid", "bogus", ""))
    def test_rejects_sheetless_and_unknown_asset_types(self, tmp_path, bad_type):
        res = doc_md_template(asset_type=bad_type, name="hero", project_root=str(tmp_path))
        assert res.startswith("Error:")
        if bad_type in ("img", "stk", "vid"):
            assert "sheetless" in res.lower()
        assert not (tmp_path / "wip").exists()

    @pytest.mark.parametrize("bad_name", [r"D:\AI\wip\elena", "../escape", "a/b", "", "   "])
    def test_rejects_invalid_and_path_like_names(self, tmp_path, bad_name):
        res = doc_md_template(asset_type="char", name=bad_name, project_root=str(tmp_path))
        assert res.startswith("Error:")
        assert "not a file path" in res

    def test_requires_project_root(self):
        res = doc_md_template(asset_type="char", name="hero", project_root="")
        assert res.startswith("Error:")
        assert "project_root is required" in res


class TestSheetlessRefused:
    """Sheetless types (vid, img, stk) must return a clear error from doc_md_to_html."""

    @pytest.mark.parametrize("sheetless", ("vid", "img", "stk"))
    def test_sheetless_types_refused(self, tmp_path, sheetless):
        src = tmp_path / "test.md"
        src.write_text("# Test\n\nSome content", encoding="utf-8")

        result = doc_md_to_html(
            source_path="test.md",
            project_root=str(tmp_path),
            asset_type=sheetless,
        )
        assert result.startswith("Error:")
        assert "sheetless" in result.lower()


class TestPromptEnhancePrecedenceAndDiscovery:
    """prompt_enhance prefers {project_root}/.opencode/templates/*_promptEnhancer.md before TEMPLATES_DIR."""

    def test_builtin_discovery_and_aspect_ratio_injection(self):
        res_flux = prompt_enhance("A brass astrolabe", target="flux3", aspect_ratio="16:9")
        assert "### Prompt Enhancer Specification (`flux3`)" in res_flux
        assert "TARGET CANVAS: 16:9\nA brass astrolabe" in res_flux

        res_sd = prompt_enhance("@Image1 follows @Video1", target="seedance25", aspect_ratio="16:9")
        assert "### Prompt Enhancer Specification (`seedance25`)" in res_sd
        assert "Seedance 2.5" in res_sd
        assert "@ImageN" in res_sd
        assert "TARGET CANVAS: 16:9\n@Image1 follows @Video1" in res_sd

        res_mm = prompt_enhance("<Picture 1> enters <Picture 2>", target="minimaxh3", aspect_ratio="16:9")
        assert "### Prompt Enhancer Specification (`minimaxh3`)" in res_mm
        assert "MiniMax H3" in res_mm
        assert "integrated_multimodal_description" in res_mm
        assert "<Picture N>" in res_mm

        err_unknown = prompt_enhance("Rainy alley", target="nonexistent")
        assert err_unknown.startswith("Error: Unknown target 'nonexistent'")
        assert "seedance25" in err_unknown
        assert "minimaxh3" in err_unknown

    def test_opencode_templates_override_existing_and_discover_project_targets(self, tmp_path):
        proj_tpl_dir = tmp_path / ".opencode" / "templates"
        proj_tpl_dir.mkdir(parents=True, exist_ok=True)
        (proj_tpl_dir / "Flux3_promptEnhancer.md").write_text(
            "PROJECT_FLUX3_OVERRIDE_RULES", encoding="utf-8"
        )
        (proj_tpl_dir / "Noir_promptEnhancer.md").write_text(
            "HIGH_CONTRAST_NOIR_RULES", encoding="utf-8"
        )

        # Override takes precedence over server TEMPLATES_DIR when project_root is provided
        res_override = prompt_enhance("Rainy alley", target="flux3", project_root=str(tmp_path))
        assert "### Prompt Enhancer Specification (`flux3`)" in res_override
        assert "PROJECT_FLUX3_OVERRIDE_RULES" in res_override
        assert "TARGET CANVAS:" not in res_override

        # Project-only enhancer profile is dynamically discovered
        res_noir = prompt_enhance("Rainy alley", target="noir", project_root=str(tmp_path))
        assert "### Prompt Enhancer Specification (`noir`)" in res_noir
        assert "HIGH_CONTRAST_NOIR_RULES" in res_noir

        # Without project_root, server TEMPLATES_DIR remains untouched
        res_server = prompt_enhance("Rainy alley", target="flux3")
        assert "PROJECT_FLUX3_OVERRIDE_RULES" not in res_server
        assert prompt_enhance("Rainy alley", target="noir").startswith("Error: Unknown target 'noir'")

    def test_dynamic_discovery_with_custom_server_dir(self, tmp_path, monkeypatch):
        fake_tpl_dir = tmp_path / "server_tpls"
        fake_tpl_dir.mkdir()
        cinema_path = fake_tpl_dir / "Cinema_promptEnhancer.md"
        cinema_path.write_text("ANAMORPHIC_RULES", encoding="utf-8")
        monkeypatch.setattr(pe_mod, "TEMPLATES_DIR", fake_tpl_dir)

        discovered = pe_mod._discover_enhancer_templates()
        assert discovered == {"cinema": cinema_path}
        res_dyn = prompt_enhance("Rainy alley", target="cinema")
        assert "### Prompt Enhancer Specification (`cinema`)" in res_dyn
        assert "ANAMORPHIC_RULES" in res_dyn

        err_unknown = prompt_enhance("Rainy alley", target="nonexistent")
        assert err_unknown.startswith("Error: Unknown target 'nonexistent'")
        assert "cinema" in err_unknown

    def test_template_path_precedence_confinement_and_errors(self, tmp_path):
        # 1. Server TEMPLATES_DIR template_path without project_root
        res_srv = prompt_enhance(
            "Studio portrait", template_path="Flux3_promptEnhancer.md", aspect_ratio="1024:1024"
        )
        assert "### Prompt Enhancer Specification (`Flux3_promptEnhancer`)" in res_srv
        assert "TARGET CANVAS: 1024:1024" in res_srv

        # 2. .opencode/templates/ wins over TEMPLATES_DIR for explicit template_path too
        proj = tmp_path / "proj"
        oc_tpl = proj / ".opencode" / "templates" / "Flux3_promptEnhancer.md"
        oc_tpl.parent.mkdir(parents=True)
        oc_tpl.write_text("OPENCODE_EXPLICIT_OVERRIDE", encoding="utf-8")
        res_oc = prompt_enhance(
            "Studio portrait", template_path="Flux3_promptEnhancer.md", project_root=str(proj)
        )
        assert "OPENCODE_EXPLICIT_OVERRIDE" in res_oc

        # 3. Project-local confined template_path
        custom_md = proj / "prompts" / "my_style.md"
        custom_md.parent.mkdir(parents=True)
        custom_md.write_text("RULE: Warm chiaroscuro tungsten lighting.", encoding="utf-8")
        res_proj = prompt_enhance(
            "Inventor at workbench",
            template_path="prompts/my_style.md",
            project_root=str(proj),
        )
        assert "### Prompt Enhancer Specification (`my_style`)" in res_proj
        assert "RULE: Warm chiaroscuro tungsten lighting." in res_proj

        # 4. Error paths: empty prompt, missing template, escaped template
        assert prompt_enhance("   ").startswith("Error:")
        assert prompt_enhance(
            "x", template_path="prompts/missing.md", project_root=str(proj)
        ).startswith("Error:")
        outside = tmp_path / "secret.md"
        outside.write_text("SECRET", encoding="utf-8")
        assert prompt_enhance(
            "x", template_path="../secret.md", project_root=str(proj)
        ).startswith("Error:")
        assert prompt_enhance("x", template_path="../server.py").startswith("Error:")

    @pytest.mark.parametrize("target", ("flux3", "krea2", "image", "ltx25", "minimaxh3", "seedance25"))
    def test_expand_false_default_vs_expand_true_across_all_builtin_targets(self, target):
        res_fmt = prompt_enhance("Compact subject draft", target=target)
        assert f"### Prompt Enhancer Specification (`{target}`)" in res_fmt
        assert "MODE: FORMAT ONLY (expand=False)" in res_fmt
        assert "### Input Prompt to Format" in res_fmt
        assert "### Input Concept to Expand" not in res_fmt
        assert "FORMAT ONLY (expand=False)" in res_fmt
        assert "EXPAND (expand=True)" in res_fmt

        res_exp = prompt_enhance("Short idea", target=target, expand=True)
        assert f"### Prompt Enhancer Specification (`{target}`)" in res_exp
        assert "MODE: EXPAND (expand=True)" in res_exp
        assert "### Input Concept to Expand" in res_exp
        assert "### Input Prompt to Format" not in res_exp

    @pytest.mark.parametrize("target,filename", (("flux3", "Flux3_promptEnhancer.md"), ("krea2", "Krea2_promptEnhancer.md")))
    def test_flux3_and_krea2_enhancers_respect_r2i_identity_rule_and_dual_mode(self, target, filename):
        text = (TEMPLATES_DIR / filename).read_text(encoding="utf-8")
        assert "FORMAT ONLY (expand=False)" in text
        assert "EXPAND (expand=True)" in text
        assert "no visual reference" in text
        assert "do not re-describe facial features, ethnicity, skin tone or hair" in text
        res = prompt_enhance("45-degree portrait restage", target=target)
        assert "do not re-describe facial features, ethnicity, skin tone or hair" in res
