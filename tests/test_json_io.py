"""Unit tests for surgical JSON I/O (yolkmcp.core.json_io and yolkmcp.packs.core.io_json)."""
from __future__ import annotations

import json
import pytest

from yolkmcp.core.json_io import (
    extract_json_keys,
    merge_json_file,
    read_json_file,
    read_json_or_template,
    summarize_json_schema,
    write_json_file,
)
from yolkmcp.core.load_config import TEMPLATES_DIR
from yolkmcp.core.install_paths import DEFAULT_CONFIG_PATH
from yolkmcp.packs.core.io_json import io_read_json, io_write_json


class TestIoReadJsonSurgical:
    def test_reads_master_seed_template_readonly_and_respects_opencode_override(self, tmp_path):
        # 1. Server master template by bare name or templates/ prefix
        for ref in ("seed_template.json", "templates/seed_template.json", str(TEMPLATES_DIR / "seed_template.json")):
            out = io_read_json(ref, project_root=str(tmp_path))
            data = json.loads(out)
            assert list(data.keys()) == [
                "file", "tool", "engine", "seed", "resolution", "prediction_id",
                "cost", "width", "height", "frames", "fps", "workflow",
                "references", "params", "lineage", "bulk",
            ]
            assert list(data["bulk"].keys()) == ["prompt", "boxes", "pose", "biometrics"]

        # 2. .opencode/templates/ overrides server TEMPLATES_DIR on read-only lookup
        proj_tmpl = tmp_path / ".opencode" / "templates" / "seed_template.json"
        proj_tmpl.parent.mkdir(parents=True, exist_ok=True)
        proj_tmpl.write_text(json.dumps({"custom_override": True, "seed": -1}), encoding="utf-8")

        overridden = json.loads(io_read_json("seed_template.json", project_root=str(tmp_path)))
        assert overridden == {"custom_override": True, "seed": -1}

        # 3. Local project file at exact path takes priority over template lookup
        local_file = tmp_path / "seed_template.json"
        local_file.write_text(json.dumps({"local_wins": True}), encoding="utf-8")
        local_data = json.loads(io_read_json("seed_template.json", project_root=str(tmp_path)))
        assert local_data == {"local_wins": True}

        # 4. Writing to server TEMPLATES_DIR is still strictly forbidden
        err_srv = io_write_json(
            str(TEMPLATES_DIR / "seed_template.json"),
            {"hacked": True},
            project_root=str(tmp_path),
        )
        assert err_srv.startswith("Error: io_write_json failed:")

    def test_extracts_dot_notation_keys_and_reports_missing(self, tmp_path):
        seed_payload = {
            "file": "char_hero_body_34_l.png",
            "tool": "render_image_comfyui_flux3",
            "engine": "comfyui",
            "seed": 424242,
            "resolution": "768x1280",
            "lineage": {"grid_seed": 111111, "grid_source": "char_hero_body_grid.png"},
            "bulk": {
                "prompt": "Full-body portrait at 60 degrees",
                "pose": {"orientation": "three_quarter", "estimated_turntable_deg": 60.0},
                "biometrics": {"vector": [0.1] * 128},
            },
        }
        write_json_file("wip/char_hero_body_34_l.seed", seed_payload, tmp_path)

        out = json.loads(
            io_read_json(
                "wip/char_hero_body_34_l.seed",
                project_root=str(tmp_path),
                keys="engine, seed, resolution, lineage.grid_seed, bulk.pose, nonexistent.key",
            )
        )
        assert out == {
            "engine": "comfyui",
            "seed": 424242,
            "resolution": "768x1280",
            "lineage.grid_seed": 111111,
            "bulk.pose": {"orientation": "three_quarter", "estimated_turntable_deg": 60.0},
            "_missing": ["nonexistent.key"],
        }

        # Bare bulk fallback ('pose', 'prompt') reads from bulk transparently
        bare = json.loads(
            io_read_json(
                "wip/char_hero_body_34_l.seed",
                project_root=str(tmp_path),
                keys="pose,prompt",
            )
        )
        assert bare["pose"] == seed_payload["bulk"]["pose"]
        assert bare["prompt"] == seed_payload["bulk"]["prompt"]
        assert "_missing" not in bare

    def test_list_keys_schema_summary_without_heavy_payload(self, tmp_path):
        heavy = {
            "engine": "comfyui",
            "seed": 42,
            "cost": 0.0,
            "approved": True,
            "human_review": None,
            "empty_obj": {},
            "references": ["input/a.png", "input/b.png"],
            "bulk": {
                "prompt": "A" * 500,
                "biometrics": {"vector": [0.25] * 128},
            },
        }
        write_json_file("wip/heavy.seed", heavy, tmp_path)

        schema = json.loads(
            io_read_json("wip/heavy.seed", project_root=str(tmp_path), list_keys=True)
        )
        assert schema == {
            "engine": "str(7)",
            "seed": "int",
            "cost": "float",
            "approved": "bool",
            "human_review": "null",
            "empty_obj": "{}",
            "references": "list(2)",
            "bulk": {
                "prompt": "str(500)",
                "biometrics": {"vector": "list(128)"},
            },
        }

        # Combined keys + list_keys summarizes only the requested slice
        sub_schema = json.loads(
            io_read_json(
                "wip/heavy.seed",
                project_root=str(tmp_path),
                keys="engine,bulk.biometrics",
                list_keys=True,
            )
        )
        assert sub_schema == {
            "engine": "str(7)",
            "bulk.biometrics": {"vector": "list(128)"},
        }

    def test_confinement_and_error_paths(self, tmp_path):
        assert io_read_json("", project_root=str(tmp_path)).startswith("Error: io_read_json failed:")
        assert io_read_json("missing.json", project_root=str(tmp_path)).startswith("Error: io_read_json failed:")
        assert io_read_json("../outside.json", project_root=str(tmp_path)).startswith("Error: io_read_json failed:")
        assert io_read_json(
            str(DEFAULT_CONFIG_PATH), project_root=str(tmp_path)
        ).startswith("Error: io_read_json failed:")

        with pytest.raises(FileNotFoundError):
            read_json_or_template(str(TEMPLATES_DIR / "does_not_exist.json"), tmp_path)
        assert summarize_json_schema([1, 2, 3]) == {"_type": "list(3)"}
        assert extract_json_keys({"a": 1}, "") == {"a": 1}


class TestIoWriteJsonMerge:
    def test_merge_creates_file_if_absent_and_expands_dot_notation(self, tmp_path):
        msg = io_write_json(
            "logs/char_aria.json",
            {
                "asset_id": "char_aria",
                "metadata.engine": "comfyui",
                "metadata.seed": 777,
                "lineage.grid_seed": 555,
            },
            project_root=str(tmp_path),
            merge=True,
        )
        assert msg.startswith("JSON merged into:")
        saved = read_json_file("logs/char_aria.json", tmp_path)
        assert saved == {
            "asset_id": "char_aria",
            "metadata": {"engine": "comfyui", "seed": 777},
            "lineage": {"grid_seed": 555},
        }

    def test_merge_deep_updates_nested_and_dot_keys_without_clobbering_siblings(self, tmp_path):
        initial = {
            "asset_id": "char_elena",
            "status": "WIP",
            "metadata": {
                "engine": "comfyui",
                "seed": 100,
                "resolution": "1024x1024",
                "cost": 0.0,
            },
            "views": {"face_34_l": "wip/char_elena_face_34_l.png"},
        }
        write_json_file("logs/char_elena.json", initial, tmp_path)

        msg = io_write_json(
            "logs/char_elena.json",
            {
                "status": "APPROVED",
                "metadata.seed": 2026,
                "metadata": {"prediction_id": "pred-9"},
                "views.body_34_l": "wip/char_elena_body_34_l.png",
            },
            project_root=str(tmp_path),
            merge=True,
        )
        assert msg.startswith("JSON merged into:")
        updated = read_json_file("logs/char_elena.json", tmp_path)
        assert updated == {
            "asset_id": "char_elena",
            "status": "APPROVED",
            "metadata": {
                "engine": "comfyui",
                "seed": 2026,
                "resolution": "1024x1024",
                "cost": 0.0,
                "prediction_id": "pred-9",
            },
            "views": {
                "face_34_l": "wip/char_elena_face_34_l.png",
                "body_34_l": "wip/char_elena_body_34_l.png",
            },
        }

    def test_default_merge_false_overwrites_entire_object(self, tmp_path):
        write_json_file("logs/state.json", {"a": 1, "b": 2}, tmp_path)
        msg = io_write_json("logs/state.json", {"c": 3}, project_root=str(tmp_path), merge=False)
        assert msg.startswith("JSON written to:")
        assert read_json_file("logs/state.json", tmp_path) == {"c": 3}

    def test_merge_rejects_non_object_file_and_outside_confinement(self, tmp_path):
        arr_file = tmp_path / "logs" / "list.json"
        arr_file.parent.mkdir(parents=True, exist_ok=True)
        arr_file.write_text("[1, 2, 3]", encoding="utf-8")

        err = io_write_json("logs/list.json", {"a": 1}, project_root=str(tmp_path), merge=True)
        assert err.startswith("Error: io_write_json failed:")
        assert "non-object" in err

        with pytest.raises(ValueError, match="dictionary"):
            merge_json_file("logs/x.json", ["not", "dict"], tmp_path)  # type: ignore[arg-type]

        err_escape = io_write_json("../escape.json", {"a": 1}, project_root=str(tmp_path), merge=True)
        assert err_escape.startswith("Error: io_write_json failed:")

    def test_merge_replaces_lists_rather_than_appending(self, tmp_path):
        write_json_file(
            "logs/state.json",
            {"status": "REVIEW", "audit_trail": [{"version": 1, "action": "REVIEW"}]},
            tmp_path,
        )
        msg = io_write_json(
            "logs/state.json",
            {"status": "APPROVED", "audit_trail": [{"version": 2, "action": "APPROVED"}]},
            project_root=str(tmp_path),
            merge=True,
        )
        assert msg.startswith("JSON merged into:")
        saved = read_json_file("logs/state.json", tmp_path)
        assert saved == {"status": "APPROVED", "audit_trail": [{"version": 2, "action": "APPROVED"}]}
        assert "lists replace" in (io_write_json.__doc__ or "").lower()
