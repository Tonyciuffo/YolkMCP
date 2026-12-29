"""YolkMCP startup, layering, and pack-loading contracts.

Verifies:
- Every file-touching tool declares `project_root` as required in its MCP schema.
- Strict downward DAG: `yolkmcp.core` never imports `yolkmcp.packs`.
- Every non-__init__ module under `yolkmcp/packs/<pack>/` defines at least one `@mcp.tool()`
  and is registered 1:1 in `pack_registry.CORE_PACK` / `BUILTIN_PACKS`.
- Strict opt-in: default startup registers only the 3 Core tools without loading PIL/cv2/numpy
  or any optional heavy library; `--packs all` registers all 32 tools while keeping
  `xhtml2pdf`, `pypdfium2`, and `mediapipe` deferred.
- `run_server(strict=True)` fails fast (`exit 1`) on unknown/broken/missing-dep packs.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from yolkmcp.core.install_paths import DEFAULT_CONFIG_PATH, PACKAGE_ROOT
from yolkmcp_studio import STUDIO_PACKAGE_ROOT

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE = PACKAGE_ROOT / "core"
PACKS = PACKAGE_ROOT / "packs"
STUDIO_CORE = STUDIO_PACKAGE_ROOT / "core"
STUDIO_PACKS = STUDIO_PACKAGE_ROOT / "packs"

# Tools with no filesystem or project input at all (server-state only).
NO_PROJECT_ROOT = {"comfyui_status", "comfyui_history"}

# Tools where project_root is deliberately optional because server-bundled templates work
# without a project directory, while custom project-local templates still confine via project_root.
OPTIONAL_PROJECT_ROOT = {"prompt_enhance"}


def _iter_pack_tool_files() -> list[Path]:
    return [
        p
        for base in (PACKS, STUDIO_PACKS)
        for p in sorted(base.glob("*/*.py"))
        if p.name != "__init__.py"
    ]


def _tool_schemas():
    from yolkmcp.core.mcp_instance import mcp
    from yolkmcp.server import load_packs

    assert load_packs("all") == []
    return {t.name: (t.input_schema or {}) for t in asyncio.run(mcp.list_tools())}


class TestProjectRootIsRequired:
    """project_root is documented REQUIRED, enforced by a guard, and pinned on MCP schemas."""

    def test_every_tool_declaring_it_marks_it_required(self):
        schemas = _tool_schemas()
        optional = {
            name
            for name, schema in schemas.items()
            if "project_root" in schema.get("properties", {})
            and "project_root" not in schema.get("required", [])
        }
        assert optional == OPTIONAL_PROJECT_ROOT, (
            f"unexpected optional project_root set: {sorted(optional)} "
            f"(expected {sorted(OPTIONAL_PROJECT_ROOT)})"
        )

    def test_exact_set_of_tools_without_project_root(self):
        schemas = _tool_schemas()
        actual_none = {
            name
            for name, schema in schemas.items()
            if "project_root" not in schema.get("properties", {})
        }
        assert actual_none == NO_PROJECT_ROOT, (
            f"unexpected no-project_root set: {sorted(actual_none)} "
            f"(expected {sorted(NO_PROJECT_ROOT)})"
        )

    def test_history_does_not_reintroduce_the_unused_parameter(self):
        schemas = _tool_schemas()
        assert "project_root" not in schemas["comfyui_history"].get("properties", {})

    def test_the_guard_still_exists_for_direct_calls(self):
        from yolkmcp.core.io_manager import resolve_project_root

        with pytest.raises(ValueError):
            resolve_project_root("")

    def test_zero_empty_prompt_magic_across_all_render_tools(self):
        schemas = _tool_schemas()
        prompt_render_tools = {
            name
            for name, schema in schemas.items()
            if name.startswith("render_") and "prompt" in schema.get("properties", {})
        }
        assert prompt_render_tools == {
            "render_image_comfyui_flux3",
            "render_image_comfyui_inpaint",
            "render_image_comfyui_krea2",
            "render_video_comfyui_ltx25_a2v",
            "render_video_comfyui_ltx25_keyframes",
            "render_video_comfyui_minimax_a2v",
            "render_video_comfyui_minimax_keyframes",
            "render_video_cloud_minimax",
            "render_video_cloud_seedance_r2v",
        }
        for name in sorted(prompt_render_tools):
            assert "prompt" in schemas[name].get("required", []), (
                f"{name} must mark prompt as required (zero prompt='' magic)"
            )

        for pack_rel in (
            "comfyui/comfyui_image_render.py",
            "comfyui/comfyui_inpaint.py",
            "comfyui/comfyui_video_render.py",
            "cloud/cloud_video_render.py",
            "comfyui/comfyui_removebg.py",
        ):
            src = (STUDIO_PACKS / pack_rel).read_text(encoding="utf-8")
            assert "AssetSheet" not in src, f"{pack_rel} must not auto-read Markdown asset sheets"

    def test_video_render_tools_reject_empty_or_unresolved_prompt_before_dispatch(self, tmp_path):
        from yolkmcp_studio.packs.cloud.cloud_video_render import (
            render_video_cloud_minimax,
            render_video_cloud_seedance_r2v,
        )
        from yolkmcp_studio.packs.comfyui.comfyui_video_render import (
            render_video_comfyui_ltx25_a2v,
            render_video_comfyui_ltx25_keyframes,
            render_video_comfyui_minimax_a2v,
            render_video_comfyui_minimax_keyframes,
        )

        root = str(tmp_path)
        for bad in ("", "   ", "cinematic shot [Insert view prompt]"):
            err_a2v = render_video_comfyui_ltx25_a2v(prompt=bad, name="hero", project_root=root)
            err_kf = render_video_comfyui_ltx25_keyframes(
                prompt=bad, name="hero", references=["wip/a.png", "wip/b.png"], project_root=root
            )
            err_mma = render_video_comfyui_minimax_a2v(prompt=bad, name="hero", project_root=root)
            err_mmk = render_video_comfyui_minimax_keyframes(
                prompt=bad, name="hero", references=["wip/a.png", "wip/b.png"], project_root=root
            )
            err_mm = render_video_cloud_minimax(prompt=bad, name="hero", project_root=root)
            err_sd = render_video_cloud_seedance_r2v(
                prompt=bad, name="hero", references="wip/ref.png", project_root=root
            )
            assert err_a2v.startswith("Error:"), f"a2v accepted bad prompt {bad!r}: {err_a2v}"
            assert err_kf.startswith("Error:"), f"keyframes accepted bad prompt {bad!r}: {err_kf}"
            assert err_mma.startswith("Error:"), f"minimax_a2v accepted bad prompt {bad!r}: {err_mma}"
            assert err_mmk.startswith("Error:"), f"minimax_kf accepted bad prompt {bad!r}: {err_mmk}"
            assert err_mm.startswith("Error:"), f"minimax accepted bad prompt {bad!r}: {err_mm}"
            assert err_sd.startswith("Error:"), f"seedance accepted bad prompt {bad!r}: {err_sd}"


class TestCorePackSplit:
    """yolkmcp.core holds shared engine/library modules; yolkmcp.packs holds only @mcp.tool() dispatchers."""

    def test_html_parser_lives_in_core_and_every_pack_module_defines_a_tool(self):
        assert (STUDIO_CORE / "html_parser.py").is_file()
        assert not any(PACKS.rglob("html_parser.py"))

        tool_files = _iter_pack_tool_files()
        assert tool_files, "expected tool modules under yolkmcp/packs/<pack>/"
        non_tool_modules = []
        for path in tool_files:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            has_tool = any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(ast.unparse(d).startswith("mcp.tool") for d in node.decorator_list)
                for node in tree.body
            )
            if not has_tool:
                non_tool_modules.append(path.relative_to(PACKS).as_posix())
        assert non_tool_modules == [], (
            f"packs/ contains module(s) defining no @mcp.tool(): {non_tool_modules}"
        )

    def test_pack_registry_matches_disk_layout_1_to_1(self):
        """Every pack module on disk is declared in CORE_PACK or STUDIO_PACKS (zero orphans)."""
        from yolkmcp.pack_registry import CORE_PACK
        from yolkmcp_studio.pack_specs import STUDIO_PACKS

        declared = set(CORE_PACK.modules)
        for spec in STUDIO_PACKS.values():
            declared.update(spec.modules)

        on_disk = {
            f"{'yolkmcp' if p.is_relative_to(PACKAGE_ROOT) else 'yolkmcp_studio'}.packs.{p.parent.name}.{p.stem}"
            for p in _iter_pack_tool_files()
        }
        assert declared == on_disk, (
            f"pack_registry drift: declared-only={sorted(declared - on_disk)}, "
            f"disk-only={sorted(on_disk - declared)}"
        )

    def test_core_never_imports_from_packs(self):
        offenders = []
        for path in sorted(CORE.glob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.match(r"\s*(from|import)\s+(yolkmcp\.packs|yolkmcp_studio)\b", line):
                    offenders.append(f"core/{path.name}:{number}")
        for path in sorted(STUDIO_CORE.glob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.match(r"\s*(from|import)\s+(yolkmcp\.packs|yolkmcp_studio\.packs)\b", line):
                    offenders.append(f"studio_core/{path.name}:{number}")
        assert not offenders, f"core imports packs/studio: {offenders}"

    def test_asset_registry_stays_in_studio_core(self):
        assert (STUDIO_CORE / "asset_registry.py").is_file()
        assert not (CORE / "asset_registry.py").exists()
        assert not any(STUDIO_PACKS.rglob("asset_registry.py"))
        assert "asset_registry" not in (CORE / "io_manager.py").read_text(encoding="utf-8")

    def test_cloud_layering_and_provider_contract_symmetry(self):
        from yolkmcp_studio.core import cloud_engine
        from yolkmcp_studio.core.cloud_client import CloudProviderError

        cloud_client_src = (STUDIO_CORE / "cloud_client.py").read_text(encoding="utf-8")
        tree = ast.parse(cloud_client_src)
        client_imports = {
            n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
        }
        assert not any(
            m.startswith((
                "yolkmcp.packs",
                "yolkmcp_studio.core.cloud_engine",
                "yolkmcp_studio.core.atlascloud_client",
                "yolkmcp_studio.core.higgsfield_client",
            ))
            for m in client_imports
        ), f"cloud_client.py must stay Layer-0 acyclic, found {sorted(client_imports)}"

        concrete_clients = tuple(mod.__name__.split(".")[-1] for mod in cloud_engine.PROVIDERS.values())
        for tool_path in sorted((STUDIO_PACKS / "cloud").glob("cloud_*.py")):
            src = tool_path.read_text(encoding="utf-8")
            for cname in concrete_clients:
                assert cname not in src, f"{tool_path.name} must dispatch via cloud_engine, not import {cname}"

        required_attrs = (
            "ENGINE_NAME", "PROVIDER_LABEL", "ProviderError", "api_key",
            "submit", "poll", "wait", "download", "status",
            "build_minimax_request", "build_seedance_request",
        )
        for key, mod in cloud_engine.PROVIDERS.items():
            assert mod.__name__.endswith("_client"), f"provider {key!r} module must end with '_client'"
            assert issubclass(mod.ProviderError, CloudProviderError), (
                f"{mod.__name__}.ProviderError must subclass CloudProviderError"
            )
            missing = [a for a in required_attrs if not hasattr(mod, a)]
            assert not missing, f"{mod.__name__} missing symmetric provider interface: {missing}"

    def test_zero_new_silent_except_swallowers(self):
        expected_silent_pass = {
            "core/cloud_engine.py": 1,
            "core/comfyui_client.py": 1,
            "core/io_manager.py": 1,
            "packs/docs/doc_html_to_pdf.py": 1,
            "packs/docs/doc_md_to_html.py": 1,
        }
        bare_excepts = []
        silent_pass: dict[str, int] = {}
        for path in [*sorted(CORE.glob("*.py")), *sorted(STUDIO_CORE.glob("*.py")), *_iter_pack_tool_files()]:
            owner_root = PACKAGE_ROOT if path.is_relative_to(PACKAGE_ROOT) else STUDIO_PACKAGE_ROOT
            rel = path.relative_to(owner_root).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                if node.type is None:
                    bare_excepts.append(f"{rel}:{node.lineno}")
                elif (
                    isinstance(node.type, ast.Name)
                    and node.type.id in ("Exception", "BaseException")
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Pass)
                ):
                    silent_pass[rel] = silent_pass.get(rel, 0) + 1
        assert not bare_excepts, f"bare except: forbidden: {bare_excepts}"
        assert silent_pass == expected_silent_pass, (
            f"silent `except Exception: pass` sites drifted: got {silent_pass}, expected {expected_silent_pass}"
        )

    def test_server_stays_project_and_machine_agnostic(self):
        banned_re = re.compile(r"(?<![A-Za-z])[CDZ]:\\(?:AI|Users|Projects|Temp)|\b(?:Ufi|Edvidge|Renato)\b")
        print_hits = []
        leak_hits = []
        for path in [*sorted(CORE.glob("*.py")), *sorted(STUDIO_CORE.glob("*.py")), *_iter_pack_tool_files()]:
            owner_root = PACKAGE_ROOT if path.is_relative_to(PACKAGE_ROOT) else STUDIO_PACKAGE_ROOT
            rel = path.relative_to(owner_root).as_posix()
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                    print_hits.append(f"{rel}:{node.lineno}")
            for m in banned_re.finditer(src):
                leak_hits.append(f"{rel}: {m.group(0)!r}")
        assert not print_hits, f"debug print() found in server modules: {print_hits}"
        assert not leak_hits, f"machine/project leak found in server modules: {leak_hits}"


class TestPackLoadingAndStartup:
    def test_load_all_packs_returns_empty_failures(self):
        from yolkmcp.server import load_packs

        assert load_packs("all") == []

    def test_core_only_startup_loads_3_tools_and_zero_heavy_deps(self, tmp_path):
        """Strict opt-in default loads only 3 Core tools without importing PIL/numpy/cv2/pdf/mediapipe."""
        probe = (
            "import asyncio, json, sys\n"
            "from yolkmcp.core import load_config\n"
            "from yolkmcp.core.mcp_instance import mcp\n"
            "from yolkmcp.server import load_packs\n"
            "failures = load_packs()\n"
            "tools = sorted(t.name for t in asyncio.run(mcp.list_tools()))\n"
            "heavy = ('PIL', 'numpy', 'cv2', 'xhtml2pdf', 'pypdfium2', 'mediapipe', 'yolkmcp_studio')\n"
            "loaded = [p for p in heavy if any(m == p or m.startswith(p + '.') for m in sys.modules)]\n"
            "print(json.dumps({'failures': failures, 'tools': tools, 'loaded': loaded}))\n"
        )
        cfg_file = tmp_path / "empty_cfg.yaml"
        cfg_file.write_text("packs:\n  enabled: []\n", encoding="utf-8")
        env = {**os.environ, "YOLKMCP_CONFIG": str(cfg_file)}
        env.pop("YOLKMCP_PACKS", None)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"core startup probe failed:\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["failures"] == []
        assert payload["tools"] == ["io_read_json", "io_write_json", "prompt_enhance"]
        assert payload["loaded"] == [], f"Heavy deps eagerly imported by Core: {payload['loaded']}"

    def test_all_packs_startup_defers_heavy_dependencies_and_registers_all_tools(self, tmp_path):
        """Clean subprocess startup with `--packs all` registers 32 tools and defers xhtml2pdf/pypdfium2/mediapipe."""
        from tests.test_surface import EXPECTED_TOOLS

        probe = (
            "import asyncio, json, sys\n"
            "from yolkmcp.core.mcp_instance import mcp\n"
            "from yolkmcp.server import load_packs\n"
            "failures = load_packs('all')\n"
            "tools = asyncio.run(mcp.list_tools())\n"
            "deferred = ('xhtml2pdf', 'pypdfium2', 'mediapipe')\n"
            "loaded = [\n"
            "    pkg for pkg in deferred\n"
            "    if any(mod == pkg or mod.startswith(pkg + '.') for mod in sys.modules)\n"
            "]\n"
            "print(json.dumps({'failures': failures, 'tool_count': len(tools), 'loaded': loaded}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"startup probe failed:\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["failures"] == []
        assert payload["tool_count"] == EXPECTED_TOOLS
        assert payload["loaded"] == [], (
            f"Heavy dependencies eagerly imported at startup: {payload['loaded']}"
        )

    def test_strict_refuses_to_start_on_unknown_pack(self, monkeypatch):
        from yolkmcp import server

        ran = []
        monkeypatch.setattr(server.mcp, "run", lambda: ran.append(True))

        with pytest.raises(SystemExit) as exc:
            server.run_server(strict=True, packs="nonexistent_pack")
        assert exc.value.code == 1
        assert ran == []

        # Non-strict mode logs warning and starts anyway
        server.run_server(strict=False, packs="nonexistent_pack")
        assert ran == [True]


class TestConfigShippable:
    def test_no_absolute_machine_path_in_default_config(self):
        text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
        live = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        joined = "\n".join(live)
        assert ': "D:' not in joined and ': "C:' not in joined

    def test_required_config_keys_and_strict_opt_in(self):
        cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        assert "base_url" in cfg["comfyui"]
        assert "output_dir" not in cfg["comfyui"]
        assert cfg["packs"]["enabled"] in (None, [])

    def test_unload_after_render_policy_is_valid(self):
        from yolkmcp_studio.core.comfyui_client import VALID_UNLOAD_POLICIES

        cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        assert cfg["comfyui"]["unload_after_render"] in VALID_UNLOAD_POLICIES


class TestOpenCodeConfig:
    """opencode.json contract for OpenCode v2.x (dev config)."""

    def test_opencode_json_valid_and_schema_2(self):
        config_path = REPO_ROOT / "opencode.json"
        assert config_path.is_file(), "opencode.json must be present in repo root"
        data = json.loads(config_path.read_text(encoding="utf-8"))

        assert "providers" in data, "OpenCode requires 'providers' (plural)"
        assert "provider" not in data, "Deprecated 'provider' (singular) must not be present"
        compaction = data.get("compaction", {})
        assert compaction.get("auto") is True
        assert str(compaction.get("buffer", "")).endswith("%")

        local_srv = data.get("providers", {}).get("local_server", {})
        assert local_srv.get("package") == "@opencode/ai/providers/openai-compatible"
        settings = local_srv.get("settings", {})
        assert settings.get("endpoint") == "chatCompletions"
        assert "http://127.0.0.1:8080/v1" in settings.get("baseURL", "")

        local_model = local_srv.get("models", {}).get("local", {})
        caps = local_model.get("capabilities", {})
        assert caps.get("tools") is True
        assert caps.get("temperature") is True
        assert "tool_call" not in local_model
        assert "temperature" not in local_model
        assert local_model.get("modelID") == "auto"

        instructions = data.get("instructions", [])
        assert any(".opencode/rules/01-principles.md" in item for item in instructions)
        assert any(".opencode/rules/02-practices.md" in item for item in instructions)
        assert any(".opencode/rules/03-development.md" in item for item in instructions)
        assert not any(".ai-core" in item for item in instructions)
        assert not any("orchestrator.md" in item.lower() for item in instructions)

        mcp_srv = data.get("mcp", {}).get("servers", {}).get("YolkMCP", {})
        assert mcp_srv.get("disabled") is False
        assert mcp_srv.get("timeout", {}).get("execution") == 2700000
        cmd = mcp_srv.get("command", [])
        assert any("yolkmcp" in arg.lower() for arg in cmd)
        assert "serve" in cmd
        assert "--strict" in cmd
