"""Unit tests for yolkmcp.core.io_manager and structured .seed sidecars."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import pytest

from yolkmcp_studio.core.biometrics import _canonical_frontmatter
from yolkmcp_studio.core.sheet_io import (
    build_path,
    init_sheet_from_template,
    read_sheet_template as read_template,
    resolve_sheet_template_text,
    sync_sheet_media_md,
)
from yolkmcp.core.io_manager import (
    copy_seed_sidecar,
    get_sidecar_bulk,
    normalize_posix,
    read_seed_sidecar,
    read_seed_value,
    resolve_path,
    resolve_project_root,
    resolve_template_path,
    resolve_template_text,
    sidecar_path,
    split_paths,
    write_seed_sidecar_json,
)
from yolkmcp.core.json_io import read_json_file, write_json_file
from yolkmcp.core.load_config import TEMPLATES_DIR as CORE_TEMPLATES_DIR
from yolkmcp_studio import STUDIO_TEMPLATES_DIR as TEMPLATES_DIR
from yolkmcp.core.install_paths import DEFAULT_CONFIG_PATH, PACKAGE_ROOT


def test_resolve_project_root_requires_value():
    with pytest.raises(ValueError, match="project_root is required"):
        resolve_project_root("")


def test_resolve_project_root_valid(tmp_path):
    root = resolve_project_root(str(tmp_path))
    assert root == tmp_path.resolve()


def test_build_path_confinement(tmp_path):
    dest = build_path("subject", "face_34_l", "char", tmp_path)
    assert normalize_posix(dest) == normalize_posix(tmp_path / "wip" / "char_subject_face_34_l.png")


def test_resolve_path_and_build_path_forbid_server_root_and_escape(tmp_path, monkeypatch):
    """Confinement forbids writing inside SERVER_ROOT, escaping project_root, or falling back to CWD."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="project_root is required"):
        resolve_project_root("")

    with pytest.raises(ValueError, match="server directory"):
        resolve_path("wip/out.png", PACKAGE_ROOT)
    with pytest.raises(ValueError, match="server directory"):
        build_path("hero", "face_34_l", "char", PACKAGE_ROOT)
    with pytest.raises(ValueError, match="server directory"):
        resolve_path(DEFAULT_CONFIG_PATH, tmp_path)
    with pytest.raises(ValueError, match="outside project_root"):
        resolve_path("../outside.png", tmp_path)


def test_sync_sheet_media_md(tmp_path):
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)

    sheet_md = """# Character: Subject
## Study Reference - Prompt
- **Face 3/4 left studio anchor:** Heroic face 3/4 portrait.
![Face 3/4 Left (45°)]()
*Seed:*
"""
    sheet_file = wip / "char_subject_sheet.md"
    sheet_file.write_text(sheet_md, encoding="utf-8")

    img_file = wip / "char_subject_face_front_l.png"
    img_file.write_bytes(b"dummy_png")
    write_seed_sidecar_json(img_file, 987654, engine="comfyui")

    modified = sync_sheet_media_md(project_root=tmp_path, asset_type="char", name="subject")
    assert modified is True

    updated_text = sheet_file.read_text(encoding="utf-8")
    assert "![Face 3/4 Left (45°)](wip/char_subject_face_front_l.png)" in updated_text
    assert normalize_posix(tmp_path) not in updated_text
    assert "*Seed:* 987654" in updated_text


def test_sync_storyboard_relative_path_and_letterbox_with_project_root(tmp_path):
    """Storyboard sync writes project-relative wip/... paths and build_html letterboxes them via project_root."""
    from PIL import Image
    from yolkmcp_studio.core.html_parser import build_html

    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    init_sheet_from_template(tmp_path, "sb", "pilot")
    sb_md = wip / "sb_pilot_storyboard.md"
    # Replace placeholder scene with one valid scene block
    sb_md.write_text(
        "# Pilot\n- **Project:** Demo\n- **Genre:** Drama\n- **Scenes:** 1\n\n"
        "## Scene 1\n- **Subjects:** Elena\n- **Location:** Hall\n- **Camera:** Medium\n"
        "- **Description:** Standing\n- **Dialogue:** None\n\n![Scene 1]()\n*Seed:*\n",
        encoding="utf-8",
    )
    # 1:1 square image in a 226x127 (16:9) vignette slot -> letterboxed width=127, height=127
    img = wip / "sb_pilot_scene_1.png"
    Image.new("RGB", (600, 600), (128, 128, 128)).save(img)
    write_seed_sidecar_json(img, 12345, engine="comfyui")

    assert sync_sheet_media_md(tmp_path, "sb", "pilot") is True
    md_text = sb_md.read_text(encoding="utf-8")
    assert "![Scene 1](wip/sb_pilot_scene_1.png)" in md_text
    assert normalize_posix(tmp_path) not in md_text

    html = build_html(md_text, str(TEMPLATES_DIR / "storyboard_template.html"), "sb", project_root=tmp_path)
    assert 'src="wip/sb_pilot_scene_1.png"' in html
    assert 'width="127"' in html and 'height="127"' in html


def test_seed_template_canonical_key_order_and_frontmatter_symmetry():
    """templates/seed_template.json declares canonical top-level & bulk order and aligns 1:1 with frontmatter metadata."""
    tmpl_path = CORE_TEMPLATES_DIR / "seed_template.json"
    assert tmpl_path.is_file()
    raw = json.loads(tmpl_path.read_text(encoding="utf-8"))

    expected_top = [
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
    ]
    assert list(raw.keys()) == expected_top
    assert list(raw["bulk"].keys()) == ["prompt", "biometrics"]

    # 1:1 symmetry with 00-frontmatter.json -> metadata keys
    fm_meta_keys = list(_canonical_frontmatter("hero")["metadata"].keys())
    assert fm_meta_keys == ["engine", "seed", "resolution", "prediction_id", "cost"]
    assert expected_top[2:7] == fm_meta_keys


def test_seed_sidecar_json_operations_ordering_resolution_lineage_and_bulk(tmp_path):
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    img_file = wip / "char_subject_face_34_l.png"
    img_file.write_bytes(b"dummy_png")

    sc = write_seed_sidecar_json(
        img_file,
        810001,
        engine="comfyui",
        tool="render_image_comfyui_flux3",
        cost=0.0,
        prediction_id="pred-abc",
        extra={
            "width": 768,
            "height": 1280,
            "workflow": {"file": "a2i_flux3.json", "sha256": "0123456789ab"},
            "references": ["input/ref.png"],
            "params": {"steps": 16},
            "custom_extra": "kept",
            "grid_seed": 777777,
            "grid_source": "char_subject_face_grid.png",
            "prompt": "Studio portrait 85mm",
            "qa": {"image": {"luma": 118.2, "std": 46.1}},
            "biometrics": {"vector": [1.0, 0.0]},
        },
    )
    assert sc is not None and sc.is_file()
    assert read_seed_value(img_file) == "810001"

    data = read_seed_sidecar(img_file)
    keys = list(data.keys())
    assert keys == [
        "file",
        "tool",
        "engine",
        "seed",
        "resolution",
        "prediction_id",
        "cost",
        "width",
        "height",
        "workflow",
        "references",
        "params",
        "custom_extra",
        "lineage",
        "qa",
        "bulk",
    ]
    assert keys[-1] == "bulk"
    assert data["resolution"] == "768x1280"
    assert data["lineage"] == {
        "grid_seed": 777777,
        "grid_source": "char_subject_face_grid.png",
    }
    assert data["qa"] == {"image": {"luma": 118.2, "std": 46.1}}
    assert list(data["bulk"].keys()) == ["prompt", "biometrics"]
    assert data["bulk"]["prompt"] == "Studio portrait 85mm"
    assert get_sidecar_bulk(data, "prompt") == "Studio portrait 85mm"
    assert data["lineage"]["grid_seed"] == 777777

    # Deep-merge preserves sibling qa sections and merges within a section
    write_seed_sidecar_json(
        img_file,
        extra={
            "qa": {
                "image": {"sharpness": 123.4},
                "pose": {"estimated_turntable_deg": 45.0, "delta_deg": 0.0},
            }
        },
    )
    merged = read_seed_sidecar(img_file)
    assert merged["qa"]["image"] == {"luma": 118.2, "std": 46.1, "sharpness": 123.4}
    assert merged["qa"]["pose"] == {"estimated_turntable_deg": 45.0, "delta_deg": 0.0}

    # reset_qa=True clears prior qa sections cleanly
    write_seed_sidecar_json(img_file, 810002, extra={"qa": {"image": {"luma": 90.0, "std": 30.0}}}, reset_qa=True)
    reset_data = read_seed_sidecar(img_file)
    assert reset_data["qa"] == {"image": {"luma": 90.0, "std": 30.0}}

    # record_sidecar_qa writes only to existing wip/*.seed (never creates sidecars or touches input/tmp/URLs)
    from yolkmcp.core.io_manager import record_sidecar_qa, sidecar_path

    assert record_sidecar_qa(img_file, tmp_path, "faces", {"cosine": 0.81, "reference": "elena"}) is not None
    assert read_seed_sidecar(img_file)["qa"]["faces"] == {"cosine": 0.81, "reference": "elena"}

    no_sc = wip / "untracked.png"
    no_sc.write_bytes(b"x")
    assert record_sidecar_qa(no_sc, tmp_path, "image", {"luma": 10.0}) is None
    assert not sidecar_path(no_sc).exists()

    inp = tmp_path / "input"
    inp.mkdir(parents=True, exist_ok=True)
    inp_img = inp / "ref.png"
    inp_img.write_bytes(b"x")
    write_seed_sidecar_json(inp_img, 123)
    assert record_sidecar_qa(inp_img, tmp_path, "image", {"luma": 10.0}) is None
    assert "qa" not in read_seed_sidecar(inp_img)

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_img = tmp_dir / "scratch.png"
    tmp_img.write_bytes(b"x")
    write_seed_sidecar_json(tmp_img, 123)
    assert record_sidecar_qa(tmp_img, tmp_path, "image", {"luma": 10.0}) is None
    assert record_sidecar_qa("https://example.com/a.png", tmp_path, "image", {"luma": 10.0}) is None

    # Negative seed preserved
    img_neg = wip / "char_subject_body_34_l.png"
    img_neg.write_bytes(b"dummy_png")
    write_seed_sidecar_json(img_neg, -1, engine="comfyui")
    assert read_seed_value(img_neg) == "-1"
    assert read_seed_sidecar(img_neg)["seed"] == -1


def test_write_seed_sidecar_allows_both_wip_and_input_dirs(tmp_path):
    """V4.1 removes the rigid input/ write veto so assets move freely between wip/ and input/."""
    input_dir = tmp_path / "input"
    nested = input_dir / "refs"
    nested.mkdir(parents=True, exist_ok=True)
    ref1 = input_dir / "hero.png"
    ref2 = nested / "prop.png"
    ref1.write_bytes(b"png")
    ref2.write_bytes(b"png")

    sc1 = write_seed_sidecar_json(ref1, seed=42, engine="comfyui")
    sc2 = write_seed_sidecar_json(ref2, seed=99, extra={"width": 64, "height": 64})
    assert sc1 == input_dir / "hero.seed" and sc1.is_file()
    assert sc2 == nested / "prop.seed" and sc2.is_file()
    assert read_seed_sidecar(ref1)["seed"] == 42
    assert read_seed_sidecar(ref2)["resolution"] == "64x64"


def test_json_io_confined(tmp_path):
    data = {"status": "in_progress", "step": 1, "seed": 42}
    json_path = "logs/test_asset.json"

    written = write_json_file(json_path, data, project_root=tmp_path)
    assert written.is_file()
    assert written == tmp_path / "logs" / "test_asset.json"

    read_data = read_json_file(json_path, project_root=tmp_path)
    assert read_data == data


def test_json_io_tools_return_convention(tmp_path):
    """MCP tools io_write_json (operational text) and io_read_json (formatted JSON str) both return str and tool_error."""
    from yolkmcp.packs.core.io_json import io_read_json, io_write_json

    payload = {"asset_id": "char_eve", "status": "WIP", "seed": 42}
    write_out = io_write_json("logs/char_eve.json", payload, project_root=str(tmp_path))
    assert isinstance(write_out, str)
    assert write_out.startswith("JSON written to:")

    read_out = io_read_json("logs/char_eve.json", project_root=str(tmp_path))
    assert isinstance(read_out, str)
    assert json.loads(read_out) == payload

    err_read = io_read_json("logs/missing.json", project_root=str(tmp_path))
    assert isinstance(err_read, str)
    assert err_read.startswith("Error: io_read_json failed:")

    err_escape = io_read_json("../outside.json", project_root=str(tmp_path))
    assert isinstance(err_escape, str)
    assert err_escape.startswith("Error: io_read_json failed:")

    err_write = io_write_json("../outside.json", payload, project_root=str(tmp_path))
    assert isinstance(err_write, str)
    assert err_write.startswith("Error: io_write_json failed:")


def test_init_sheet_from_template(tmp_path):
    sheet = init_sheet_from_template(tmp_path, "char", "eve")
    assert sheet.is_file()
    assert sheet == tmp_path / "wip" / "char_eve_sheet.md"

    content = sheet.read_text(encoding="utf-8")
    assert "# eve" in content
    assert "- **Name:** eve" in content
    assert "[Insert view prompt]" in content
    assert "Describe the character by filling" not in content


def test_sync_prop_stickers(tmp_path):
    """sync_sheet_media_md prefers stk_ over prop_, falls back to prop_ when stk_ absent, and refreshes seeds."""
    wip = tmp_path / "wip"
    wip.mkdir(parents=True, exist_ok=True)

    init_sheet_from_template(tmp_path, "prop", "teapot")
    sheet_path = wip / "prop_teapot_sheet.md"

    for view in ("front_l", "rear_r", "detail", "in_use"):
        p = wip / f"prop_teapot_{view}.png"
        p.write_bytes(b"raw_png")
        write_seed_sidecar_json(p, 4200, engine="comfyui")

    for view in ("front_l", "rear_r", "detail"):
        (wip / f"stk_teapot_{view}.png").write_bytes(b"stk_png")

    content = sheet_path.read_text(encoding="utf-8")
    content = content.replace(
        "![Front 3/4 Left (45°)]()",
        f"![Front 3/4 Left (45°)]({(wip / 'prop_teapot_front_l.png').as_posix()})",
    )
    sheet_path.write_text(content, encoding="utf-8")

    synced = sync_sheet_media_md(str(tmp_path), "prop", "teapot")
    assert synced is True

    updated = sheet_path.read_text(encoding="utf-8")
    assert "stk_teapot_front_l.png" in updated
    assert "stk_teapot_rear_r.png" in updated
    assert "stk_teapot_detail.png" in updated
    assert "prop_teapot_in_use.png" in updated
    assert "stk_teapot_in_use.png" not in updated

    updated_stale = updated.replace("*Seed:* 4200", "*Seed:* 99999999")
    sheet_path.write_text(updated_stale, encoding="utf-8")
    assert "*Seed:* 99999999" in sheet_path.read_text(encoding="utf-8")

    write_seed_sidecar_json(wip / "prop_teapot_front_l.png", 777777, engine="comfyui")
    synced2 = sync_sheet_media_md(str(tmp_path), "prop", "teapot")
    assert synced2 is True
    fresh_content = sheet_path.read_text(encoding="utf-8")
    assert "*Seed:* 777777" in fresh_content
    assert "*Seed:* 99999999" not in fresh_content

    # Whole-line italic `*Seed: <val>*` is also matched and canonicalized back to `*Seed:* <val>`
    italic_stale = fresh_content.replace("*Seed:* 777777", "*Seed: 99999999*", 1)
    sheet_path.write_text(italic_stale, encoding="utf-8")
    assert "*Seed: 99999999*" in sheet_path.read_text(encoding="utf-8")
    synced3 = sync_sheet_media_md(str(tmp_path), "prop", "teapot")
    assert synced3 is True
    canon_content = sheet_path.read_text(encoding="utf-8")
    assert "*Seed:* 777777" in canon_content
    assert "*Seed: 99999999*" not in canon_content


def test_split_paths():
    assert split_paths(None) == []
    assert split_paths("") == []
    assert split_paths("a.png, b.png, c.png") == ["a.png", "b.png", "c.png"]
    assert split_paths(["a.png", "  b.png  "]) == ["a.png", "b.png"]


def test_resolve_path_is_file(tmp_path):
    root = tmp_path.resolve()
    f = root / "sample.txt"
    with pytest.raises(FileNotFoundError):
        resolve_path("sample.txt", root, is_file=True)

    f.write_text("hello", encoding="utf-8")
    res = resolve_path("sample.txt", root, is_file=True)
    assert res == f


def test_copy_seed_sidecar(tmp_path):
    root = tmp_path.resolve()
    src = root / "src.png"
    src.write_bytes(b"data")
    dest = root / "dest.png"
    dest.write_bytes(b"data")

    write_seed_sidecar_json(src, seed=42, engine="comfyui")
    copy_seed_sidecar(src, dest, tool="test_tool")

    meta = read_seed_sidecar(dest)
    assert meta["seed"] == 42
    assert meta["engine"] == "comfyui"
    assert meta["tool"] == "test_tool"


def test_copy_seed_sidecar_propagates_authoritative_seed_and_records_lineage(tmp_path):
    """copy_seed_sidecar propagates src_seed and stores grid_seed, grid_source, and previous_seed under lineage."""
    assert "preserve_own_seed" not in inspect.signature(copy_seed_sidecar).parameters

    root = tmp_path.resolve()
    grid = root / "wip" / "char_hero_face_grid.png"
    grid.parent.mkdir(parents=True, exist_ok=True)
    grid.write_bytes(b"grid")
    dest = root / "wip" / "char_hero_face_back.png"
    dest.write_bytes(b"view")

    write_seed_sidecar_json(grid, seed=999999, engine="comfyui", tool="render_image_comfyui_flux3")
    write_seed_sidecar_json(
        dest, seed=777111, engine="atlascloud", tool="render_image_comfyui_krea2", cost=0.12
    )

    copy_seed_sidecar(
        grid,
        dest,
        tool="canvas_slice",
        engine="comfyui",
        cost=0.0,
        extra={"custom": "kept"},
        lineage_prefix="grid",
    )

    meta = read_seed_sidecar(dest)
    assert meta["seed"] == 999999
    assert meta["engine"] == "comfyui"
    assert meta["tool"] == "canvas_slice"
    assert meta["cost"] == 0.0
    assert meta["custom"] == "kept"
    assert meta["lineage"] == {
        "grid_seed": 999999,
        "grid_source": "char_hero_face_grid.png",
        "previous_seed": 777111,
    }


def test_copy_seed_sidecar_omits_previous_seed_when_absent_or_identical(tmp_path):
    """When destination has no prior seed or already has the same seed, lineage.previous_seed is omitted."""
    root = tmp_path.resolve()
    wip = root / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    grid = wip / "char_hero_face_grid.png"
    grid.write_bytes(b"grid")
    write_seed_sidecar_json(grid, seed=999999, engine="comfyui", tool="render_image_comfyui_flux3")

    fresh = wip / "char_hero_face_34_l.png"
    fresh.write_bytes(b"fresh")
    copy_seed_sidecar(grid, fresh, tool="canvas_slice", lineage_prefix="grid")
    fresh_meta = read_seed_sidecar(fresh)
    assert fresh_meta["seed"] == 999999
    assert fresh_meta["lineage"] == {
        "grid_seed": 999999,
        "grid_source": "char_hero_face_grid.png",
    }
    assert "previous_seed" not in fresh_meta["lineage"]

    copy_seed_sidecar(grid, fresh, tool="canvas_slice", lineage_prefix="grid")
    same_meta = read_seed_sidecar(fresh)
    assert same_meta["seed"] == 999999
    assert "previous_seed" not in same_meta["lineage"]


def test_copy_seed_sidecar_skips_ephemeral_tmp_destinations(tmp_path):
    """copy_seed_sidecar returns None and writes no .seed for destinations under tmp/."""
    root = tmp_path.resolve()
    wip = root / "wip"
    wip.mkdir(parents=True, exist_ok=True)
    src = wip / "char_hero_front.png"
    src.write_bytes(b"src")
    write_seed_sidecar_json(src, seed=424242, engine="comfyui", tool="render_image_comfyui_flux3")

    tmp_flat = root / "tmp" / "scratch.png"
    tmp_nested = root / "tmp" / "sub" / "scratch.png"
    assert copy_seed_sidecar(src, tmp_flat, tool="image_transform", project_root=root) is None
    assert copy_seed_sidecar(src, tmp_nested, tool="image_compose", project_root=root) is None
    assert not tmp_flat.with_suffix(".seed").exists()
    assert not tmp_nested.with_suffix(".seed").exists()

    wip_dest = wip / "char_hero_crop.png"
    sc = copy_seed_sidecar(src, wip_dest, tool="image_transform", project_root=root)
    assert sc is not None and sc.is_file()
    assert read_seed_sidecar(wip_dest)["seed"] == 424242


def test_template_lookup_prefers_opencode_templates_before_server_dir(tmp_path):
    """Template lookup checks {project_root}/.opencode/templates/ BEFORE server TEMPLATES_DIR."""
    override = tmp_path / ".opencode" / "templates" / "character_template.md"
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(
        "# Studio Override\n- **Name:**\n- **Reference Image:**\n\nOPENCODE_OVERRIDE_MARKER\n\n{{view_blocks}}\n",
        encoding="utf-8",
    )

    assert resolve_template_path("character_template.md", project_root=tmp_path) == override.resolve()

    rendered = read_template("character_template.md", project_root=tmp_path)
    assert "OPENCODE_OVERRIDE_MARKER" in rendered
    assert "{{view_blocks}}" not in rendered
    assert "Face 3/4 Left (45°)" in rendered

    resolved_txt = resolve_sheet_template_text("character_template.md", project_root=tmp_path, asset_type="char")
    assert "OPENCODE_OVERRIDE_MARKER" in resolved_txt
    assert "{{view_blocks}}" not in resolved_txt

    sheet = init_sheet_from_template(tmp_path, "char", "nova", reference_image="input/nova.png")
    sheet_text = sheet.read_text(encoding="utf-8")
    assert sheet_text.startswith("# nova\n")
    assert "OPENCODE_OVERRIDE_MARKER" in sheet_text
    assert "- **Reference Image:** input/nova.png" in sheet_text

    # Without project_root (or when absent from .opencode/templates), server TEMPLATES_DIR is used
    assert resolve_template_path("location_template.md", project_root=tmp_path) == (
        TEMPLATES_DIR / "location_template.md"
    ).resolve()


def test_resolve_template_text_from_templates_dir():
    """Templates inside TEMPLATES_DIR resolve by name or absolute path and expand registry macros."""
    text = resolve_sheet_template_text("character_template.md", asset_type="char")
    assert "{{view_blocks}}" not in text
    assert "Face 3/4 Left (45°)" in text
    assert "## Showcase - Prompt" in text
    assert "## Study Reference - Prompt" in text

    abs_text = resolve_sheet_template_text(str(TEMPLATES_DIR / "character_template.md"), asset_type="char")
    assert abs_text == text

    raw_text = resolve_template_text("character_template.md")
    assert "{{view_blocks}}" in raw_text


def test_resolve_template_text_and_init_sheet_custom_project_template(tmp_path):
    """Custom templates inside project_root expand view macros and pre-populate sheet fields."""
    custom_tpl = tmp_path / "custom" / "char_custom.md"
    custom_tpl.parent.mkdir(parents=True, exist_ok=True)
    custom_tpl.write_text(
        "# Template Header\n"
        "- **Name:**\n"
        "- **Reference Image:**\n\n"
        "Custom Studio Marker\n\n"
        "{{view_blocks}}\n",
        encoding="utf-8",
    )

    resolved = resolve_sheet_template_text("custom/char_custom.md", project_root=tmp_path, asset_type="char")
    assert "Custom Studio Marker" in resolved
    assert "{{view_blocks}}" not in resolved
    assert "Face 3/4 Left (45°)" in resolved
    assert "## Showcase - Prompt" in resolved
    assert "## Study Reference - Prompt" in resolved

    sheet = init_sheet_from_template(
        tmp_path,
        "char",
        "Aria",
        reference_image="input/aria_ref.png",
        template_path="custom/char_custom.md",
    )
    assert sheet == tmp_path / "wip" / "char_aria_sheet.md"
    assert sheet.is_file()
    content = sheet.read_text(encoding="utf-8")
    assert content.startswith("# aria\n")
    assert "- **Name:** aria" in content
    assert "- **Reference Image:** input/aria_ref.png" in content
    assert "Custom Studio Marker" in content
    assert "{{view_blocks}}" not in content
    assert "Face 3/4 Left (45°)" in content

    builtin_sheet = init_sheet_from_template(
        tmp_path,
        "char",
        "nova",
        template_path="character_template.md",
    )
    assert builtin_sheet.is_file()
    assert "# nova" in builtin_sheet.read_text(encoding="utf-8")


def test_resolve_template_text_and_init_sheet_reject_traversal_and_missing(tmp_path):
    """Path traversal escaping TEMPLATES_DIR or project_root and missing templates raise errors."""
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("# Secret", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        resolve_template_text("", project_root=project)

    with pytest.raises(FileNotFoundError):
        resolve_template_text("../config.default.yaml")

    with pytest.raises(ValueError, match="outside project_root"):
        resolve_template_text("../secret.md", project_root=project)
    with pytest.raises(ValueError, match="outside project_root"):
        resolve_template_text(str(outside), project_root=project)
    with pytest.raises(ValueError, match="server directory"):
        resolve_template_text(str(DEFAULT_CONFIG_PATH), project_root=project)
    with pytest.raises(ValueError, match="outside project_root"):
        init_sheet_from_template(project, "char", "aria", template_path="../secret.md")

    with pytest.raises(FileNotFoundError):
        resolve_template_text("custom/does_not_exist.md", project_root=project)
    with pytest.raises(FileNotFoundError):
        init_sheet_from_template(project, "char", "aria", template_path="custom/does_not_exist.md")
