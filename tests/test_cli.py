"""Unit and subprocess tests for the YolkMCP CLI (`yolkmcp serve | init | packs`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import yaml

from yolkmcp import cli
from yolkmcp.core import load_config


class TestCliInit:
    def test_init_creates_commented_opt_in_config_and_refuses_overwrite(self, tmp_path, capsys):
        cfg_path = tmp_path / "user" / "config.yaml"
        rc = cli.main(["init", "--config", str(cfg_path)])
        assert rc == 0
        assert cfg_path.is_file()

        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert parsed["packs"]["enabled"] in (None, [])
        assert parsed["comfyui"]["base_url"] == "http://127.0.0.1:8188"
        out = capsys.readouterr().out
        assert "Strict opt-in active" in out

        # Second init without --force must refuse cleanly
        rc2 = cli.main(["init", "--config", str(cfg_path)])
        assert rc2 == 1
        assert "--force" in capsys.readouterr().err

        # With --force + --enable-installed it overwrites and enables installed packs
        rc3 = cli.main(["init", "--config", str(cfg_path), "--force", "--enable-installed"])
        assert rc3 == 0
        parsed3 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert set(parsed3["packs"]["enabled"]) == {
            "media2d", "comfyui", "cloud", "video", "vision", "docs"
        }


class TestCliPacks:
    def test_packs_json_reflects_config_and_cli_override(self, tmp_path, capsys):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("packs:\n  enabled:\n    - docs\n", encoding="utf-8")

        rc = cli.main(["packs", "--config", str(cfg_path), "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        by_name = {p["name"]: p for p in payload["packs"]}
        assert by_name["core"]["enabled"] is True
        assert by_name["docs"]["enabled"] is True
        assert by_name["cloud"]["enabled"] is False
        assert payload["config_source"] == str(cfg_path.resolve())

        rc2 = cli.main(["packs", "--config", str(cfg_path), "--packs", "all", "--json"])
        assert rc2 == 0
        payload2 = json.loads(capsys.readouterr().out)
        assert all(p["enabled"] for p in payload2["packs"])
        load_config.reset_config()

    def test_python_m_yolkmcp_packs_works_in_subprocess(self, tmp_path):
        env = {**os.environ}
        env.pop("YOLKMCP_PACKS", None)
        proc = subprocess.run(
            [sys.executable, "-m", "yolkmcp", "packs", "--json"],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        names = [p["name"] for p in data["packs"]]
        assert names[0] == "core"
        assert set(names[1:]) == {"media2d", "comfyui", "cloud", "video", "vision", "docs"}


class TestCliServe:
    def test_serve_strict_exits_1_on_unknown_pack(self, tmp_path):
        proc = subprocess.run(
            [sys.executable, "-m", "yolkmcp", "serve", "--strict", "--packs", "bogus_pack"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 1
        assert "bogus_pack" in proc.stderr
