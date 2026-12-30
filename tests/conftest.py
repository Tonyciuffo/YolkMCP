from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

from yolkmcp.core import load_config, install_paths as paths
from yolkmcp_studio.core import comfyui_client

_REAL_FREE_MEMORY = comfyui_client.free_memory
_REAL_PEER_RELEASE_VRAM = comfyui_client.peer_release_vram
_REAL_PEER_RESTORE_VRAM = comfyui_client.peer_restore_vram


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path_factory):
    """Isolate tests from any machine-level server/user config.yaml or env overrides."""
    nonexistent = tmp_path_factory.mktemp("yolkmcp_cfg") / "config.yaml"
    monkeypatch.delenv("YOLKMCP_CONFIG", raising=False)
    monkeypatch.delenv("YOLKMCP_PACKS", raising=False)
    monkeypatch.setattr(load_config, "get_server_config_path", lambda: None)
    monkeypatch.setattr(paths, "get_server_config_path", lambda: None)
    monkeypatch.setattr(load_config, "get_user_config_path", lambda: nonexistent)
    monkeypatch.setattr(paths, "get_user_config_path", lambda: nonexistent)
    load_config.reset_config()
    yield
    load_config.reset_config()


@pytest.fixture(autouse=True)
def comfyui_health(monkeypatch):
    """Health gate and memory-unload endpoint are offline-stubbed by default.

    Tests never need (or send live HTTP requests to) a running ComfyUI instance:
    - Override health-down with
      monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False).
    - Override unload assertions with a spy on comfyui_client.free_memory.
    - Dedicated free_memory() unit tests restore the real function via the
      `real_comfyui_free_memory` fixture alongside mocked urllib.request.urlopen.
    """
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "free_memory", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        comfyui_client,
        "peer_release_vram",
        lambda *args, **kwargs: {"unloaded": False, "slot_saved": False},
    )
    monkeypatch.setattr(comfyui_client, "peer_restore_vram", lambda *args, **kwargs: False)


@pytest.fixture
def real_comfyui_free_memory(comfyui_health, monkeypatch):
    """Restore real comfyui_client.free_memory for HTTP-mocked unit tests."""
    monkeypatch.setattr(comfyui_client, "free_memory", _REAL_FREE_MEMORY)
    return _REAL_FREE_MEMORY


@pytest.fixture
def real_comfyui_peer_handoff(comfyui_health, monkeypatch):
    """Restore real peer LLM VRAM handoff helpers for HTTP-mocked unit tests."""
    monkeypatch.setattr(comfyui_client, "peer_release_vram", _REAL_PEER_RELEASE_VRAM)
    monkeypatch.setattr(comfyui_client, "peer_restore_vram", _REAL_PEER_RESTORE_VRAM)
    return _REAL_PEER_RELEASE_VRAM, _REAL_PEER_RESTORE_VRAM
