"""Unit and isolation tests for YolkMCP packs, lazy config, overrides, and model cache."""
from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolkmcp.core import io_manager, load_config, model_cache, install_paths as paths
from yolkmcp_studio.core import cloud_engine, comfyui_engine
from yolkmcp.pack_registry import (
    BUILTIN_PACKS,
    PackSpec,
    discover_external_packs,
    missing_dependencies,
    parse_pack_selection,
    resolve_enabled_packs,
)
from yolkmcp.server import load_packs


class TestLazyConfigPrecedence:
    def test_falls_back_to_bundled_defaults_without_user_config(self):
        cfg = load_config.get_config()
        assert cfg["comfyui"]["base_url"] == "http://127.0.0.1:8188"
        assert cfg["packs"]["enabled"] in (None, [])
        assert load_config.get_config_source() == paths.DEFAULT_CONFIG_PATH.resolve()

    def test_partial_user_config_deep_merges_over_defaults(self, tmp_path, monkeypatch):
        user_cfg = tmp_path / "config.yaml"
        user_cfg.write_text(
            "packs:\n  enabled:\n    - docs\ncomfyui:\n  base_url: 'http://10.0.0.5:8188'\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(load_config, "get_user_config_path", lambda: user_cfg)
        load_config.reset_config()

        cfg = load_config.get_config()
        assert cfg["comfyui"]["base_url"] == "http://10.0.0.5:8188"
        assert cfg["comfyui"]["timeout"]["image"]["poll_interval"] == 5
        assert cfg["atlascloud"]["api_key_env"] == "ATLASCLOUD_API_KEY"
        assert cfg["packs"]["enabled"] == ["docs"]
        assert load_config.get_config_source() == user_cfg.resolve()

    def test_explicit_configure_and_env_precedence_with_no_cwd_fallback(self, tmp_path, monkeypatch):
        cwd_cfg = tmp_path / "config.yaml"
        cwd_cfg.write_text("comfyui:\n  base_url: 'http://cwd.invalid'\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        load_config.reset_config()
        # CWD/config.yaml must NEVER be read implicitly
        assert load_config.get_config()["comfyui"]["base_url"] == "http://127.0.0.1:8188"

        env_cfg = tmp_path / "env_cfg.yaml"
        env_cfg.write_text("comfyui:\n  base_url: 'http://env.local:8188'\n", encoding="utf-8")
        monkeypatch.setenv("YOLKMCP_CONFIG", str(env_cfg))
        load_config.reset_config()
        assert load_config.get_config()["comfyui"]["base_url"] == "http://env.local:8188"

        cli_cfg = tmp_path / "cli_cfg.yaml"
        cli_cfg.write_text("comfyui:\n  base_url: 'http://cli.local:8188'\n", encoding="utf-8")
        load_config.configure(cli_cfg)
        assert load_config.get_config()["comfyui"]["base_url"] == "http://cli.local:8188"

    def test_missing_explicit_or_env_config_raises_loudly(self, tmp_path, monkeypatch):
        monkeypatch.setenv("YOLKMCP_CONFIG", str(tmp_path / "missing.yaml"))
        load_config.reset_config()
        with pytest.raises(FileNotFoundError, match="YOLKMCP_CONFIG"):
            load_config.get_config()

        monkeypatch.delenv("YOLKMCP_CONFIG", raising=False)
        with pytest.raises(FileNotFoundError):
            load_config.configure(tmp_path / "nope.yaml")

    def test_editable_server_root_config_takes_precedence_over_user_config(self, tmp_path, monkeypatch):
        server_cfg = tmp_path / "server_root" / "config.yaml"
        user_cfg = tmp_path / "user_cfg" / "config.yaml"
        server_cfg.parent.mkdir()
        user_cfg.parent.mkdir()
        server_cfg.write_text("comfyui:\n  base_url: 'http://server.local:8188'\n", encoding="utf-8")
        user_cfg.write_text("comfyui:\n  base_url: 'http://user.local:8188'\n", encoding="utf-8")

        monkeypatch.setattr(load_config, "get_server_config_path", lambda: server_cfg)
        monkeypatch.setattr(load_config, "get_user_config_path", lambda: user_cfg)
        load_config.reset_config()
        assert load_config.get_config()["comfyui"]["base_url"] == "http://server.local:8188"
        assert load_config.get_config_source() == server_cfg.resolve()

        # When installed wheel (get_server_config_path() is None), falls back to OS user config
        monkeypatch.setattr(load_config, "get_server_config_path", lambda: None)
        load_config.reset_config()
        assert load_config.get_config()["comfyui"]["base_url"] == "http://user.local:8188"
        assert load_config.get_config_source() == user_cfg.resolve()


class TestSymmetricResourceOverrides:
    def test_workflow_precedence_project_over_user_over_bundled(self, tmp_path, monkeypatch):
        project = tmp_path / "proj"
        project.mkdir()
        user_wf = tmp_path / "user_wf"
        user_wf.mkdir()

        # 1. Bundled fallback
        p_bundled = io_manager.resolve_workflow_path("a2i_flux3.json", project_root=project)
        assert p_bundled == (load_config.WORKFLOWS_DIR / "a2i_flux3.json").resolve() or "yolkmcp_studio" in str(p_bundled)

        # 2. User paths.workflows overrides bundled
        (user_wf / "a2i_flux3.json").write_text('{"1": {"class_type": "UserOverride"}}', encoding="utf-8")
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(f"paths:\n  workflows: {json.dumps(str(user_wf))}\n", encoding="utf-8")
        load_config.configure(cfg_file)
        assert comfyui_engine.load_workflow("a2i_flux3.json", project_root=project)["1"]["class_type"] == "UserOverride"

        # 3. Project .opencode/workflows/ overrides user paths.workflows
        proj_wf = project / ".opencode" / "workflows"
        proj_wf.mkdir(parents=True)
        (proj_wf / "a2i_flux3.json").write_text('{"1": {"class_type": "ProjectOverride"}}', encoding="utf-8")
        assert comfyui_engine.load_workflow("a2i_flux3.json", project_root=project)["1"]["class_type"] == "ProjectOverride"

    def test_user_templates_dir_override_sits_between_project_and_bundled(self, tmp_path):
        project = tmp_path / "proj"
        project.mkdir()
        user_tpl = tmp_path / "user_tpl"
        user_tpl.mkdir()
        (user_tpl / "Custom_promptEnhancer.md").write_text("USER_ENHANCER", encoding="utf-8")

        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(f"paths:\n  templates: {json.dumps(str(user_tpl))}\n", encoding="utf-8")
        load_config.configure(cfg_file)

        found = io_manager.discover_enhancer_templates(project_root=project)
        assert "custom" in found
        assert found["custom"].read_text(encoding="utf-8") == "USER_ENHANCER"

        proj_tpl = project / ".opencode" / "templates"
        proj_tpl.mkdir(parents=True)
        (proj_tpl / "Custom_promptEnhancer.md").write_text("PROJECT_ENHANCER", encoding="utf-8")
        found2 = io_manager.discover_enhancer_templates(project_root=project)
        assert found2["custom"].read_text(encoding="utf-8") == "PROJECT_ENHANCER"


class TestModelCacheAndProtectedDirs:
    def test_model_dir_lives_outside_package_root_and_honors_overrides(self, tmp_path, monkeypatch):
        monkeypatch.delenv("YOLKMCP_CACHE_DIR", raising=False)
        default_dir = model_cache.get_model_dir()
        assert not default_dir.resolve().is_relative_to(paths.PACKAGE_ROOT.resolve())

        cfg_models = tmp_path / "cfg_models"
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(f"paths:\n  models: {json.dumps(str(cfg_models))}\n", encoding="utf-8")
        load_config.configure(cfg_file)
        assert model_cache.get_model_dir() == cfg_models.resolve()

        env_cache = tmp_path / "env_cache"
        monkeypatch.setenv("YOLKMCP_CACHE_DIR", str(env_cache))
        assert model_cache.get_model_dir() == (env_cache / "models").resolve()

    def test_confinement_blocks_user_config_and_cache_dirs(self, tmp_path, monkeypatch):
        fake_cfg_dir = tmp_path / "user_cfg"
        fake_cache_dir = tmp_path / "user_cache"
        fake_cfg_dir.mkdir()
        fake_cache_dir.mkdir()
        monkeypatch.setattr(paths, "get_user_config_dir", lambda: fake_cfg_dir)
        monkeypatch.setattr(paths, "get_user_cache_dir", lambda: fake_cache_dir)

        with pytest.raises(ValueError, match="server directory"):
            io_manager.resolve_path(fake_cfg_dir / "config.yaml", tmp_path)
        with pytest.raises(ValueError, match="server directory"):
            io_manager.resolve_path(fake_cache_dir / "models" / "a.onnx", tmp_path)


class TestPackSelectionAndExternalEntryPoints:
    def test_pack_selection_precedence_and_parsing(self, monkeypatch):
        assert parse_pack_selection(None) == []
        assert parse_pack_selection([]) == []
        assert parse_pack_selection("none") == []
        assert parse_pack_selection("core") == []
        assert parse_pack_selection("docs, cloud, docs") == ["docs", "cloud"]
        assert parse_pack_selection("all", available_names=("media2d", "comfyui", "cloud", "video", "vision", "docs")) == [
            "media2d", "comfyui", "cloud", "video", "vision", "docs"
        ]

        cfg = {"packs": {"enabled": ["docs"]}}
        assert resolve_enabled_packs(cfg) == ["docs"]
        monkeypatch.setenv("YOLKMCP_PACKS", "cloud,video")
        assert resolve_enabled_packs(cfg) == ["cloud", "video"]
        assert resolve_enabled_packs(cfg, cli_packs="vision") == ["vision"]

    def test_external_entry_point_is_strict_opt_in_and_cannot_override_builtin(self, monkeypatch):
        registered = []

        def fake_register(mcp_srv):
            registered.append(mcp_srv)

        fake_eps = [
            SimpleNamespace(name="blender", load=lambda: fake_register),
            SimpleNamespace(name="core", load=lambda: fake_register),  # reserved name!
        ]
        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda group=None: fake_eps if group == "yolkmcp.packs" else [],
        )

        ext, errs = discover_external_packs()
        assert "blender" in ext
        assert "core" not in ext
        assert any("core" in name for name, _ in errs)

        # Strict opt-in: without enabling 'blender', register() is NOT called
        assert load_packs([], include_core=False) == []
        assert registered == []

        # Explicitly enabled -> register() IS called
        assert load_packs(["blender"], include_core=False) == []
        assert len(registered) == 1

    def test_missing_dependency_reports_actionable_install_hint(self, monkeypatch):
        spec = PackSpec(
            name="vision",
            description="test",
            requires=("definitely_not_installed_pkg_xyz",),
            extra="vision",
            install_package="yolkmcp-studio",
        )
        assert missing_dependencies(spec) == ["definitely_not_installed_pkg_xyz"]
        monkeypatch.setitem(BUILTIN_PACKS, "vision", spec)
        try:
            failures = load_packs(["vision"], include_core=False)
        finally:
            pass
        assert len(failures) == 1
        assert failures[0][0] == "vision"
        assert 'pip install "yolkmcp-studio[vision]"' in failures[0][1]

    @pytest.mark.parametrize(
        "pack_name,expected_count,forbidden",
        [
            ("docs", 8, ("cv2", "numpy", "mediapipe", "xhtml2pdf", "pypdfium2")),
            ("cloud", 6, ("cv2", "numpy", "mediapipe", "xhtml2pdf", "pypdfium2")),
        ],
    )
    def test_lightweight_packs_do_not_pull_opencv_or_numpy_at_startup(
        self, tmp_path, pack_name, expected_count, forbidden
    ):
        probe = (
            "import asyncio, json, sys\n"
            "from yolkmcp.core.mcp_instance import mcp\n"
            "from yolkmcp.server import load_packs\n"
            f"failures = load_packs({pack_name!r})\n"
            "tools = asyncio.run(mcp.list_tools())\n"
            f"forbidden = {forbidden!r}\n"
            "loaded = [p for p in forbidden if any(m == p or m.startswith(p + '.') for m in sys.modules)]\n"
            "print(json.dumps({'failures': failures, 'count': len(tools), 'loaded': loaded}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"pack {pack_name} probe failed:\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["failures"] == []
        assert payload["count"] == expected_count
        assert payload["loaded"] == [], f"Pack '{pack_name}' eagerly pulled forbidden deps: {payload['loaded']}"


class TestCloudCv2Degradation:
    def test_extract_last_frame_degrades_gracefully_without_cv2_or_ffmpeg(self, tmp_path, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def block_cv2(name, *args, **kwargs):
            if name == "cv2" or name.startswith("cv2."):
                raise ImportError("simulated missing cv2")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_cv2)
        monkeypatch.setattr("shutil.which", lambda _cmd: None)

        vid = tmp_path / "dummy.mp4"
        vid.write_bytes(b"not a real mp4")
        out = tmp_path / "last.png"
        assert cloud_engine._extract_last_frame_from_video(vid, out) is False
        assert not out.exists()


class TestOpenCoreSplitBoundaries:
    def test_studio_package_root_is_protected_from_project_writes(self):
        from yolkmcp_studio import STUDIO_PACKAGE_ROOT

        protected = {p.resolve() for p in paths.get_protected_server_dirs()}
        assert STUDIO_PACKAGE_ROOT.resolve() in protected
        with pytest.raises(ValueError, match="server directory"):
            io_manager.resolve_path("x.txt", STUDIO_PACKAGE_ROOT)

    def test_prompt_enhance_core_only_vs_studio_data_dir(self, monkeypatch):
        from yolkmcp.packs.core.prompt_enhance import prompt_enhance
        from yolkmcp_studio import STUDIO_DATA_DIR

        # Pure Core: no pack data dirs registered
        monkeypatch.setattr(paths, "get_pack_data_dirs", lambda: ())
        core_out = prompt_enhance(prompt="red knight", target="image")
        assert core_out and not core_out.startswith("Error:"), core_out

        # With Studio data dir registered, target="flux3" resolves Flux3_promptEnhancer.md
        monkeypatch.setattr(paths, "get_pack_data_dirs", lambda: (STUDIO_DATA_DIR,))
        assert (STUDIO_DATA_DIR / "templates" / "Flux3_promptEnhancer.md").is_file()
        studio_out = prompt_enhance(prompt="red knight", target="flux3")
        assert studio_out and not studio_out.startswith("Error:"), studio_out
        assert "flux" in studio_out.lower()

