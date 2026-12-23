"""YolkMCP Studio — CGI, media, ComfyUI, cloud, vision, and document packs (Elastic License 2.0)."""
from __future__ import annotations

from pathlib import Path

__version__ = "4.1.0"

STUDIO_PACKAGE_ROOT = Path(__file__).resolve().parent
STUDIO_DATA_DIR = STUDIO_PACKAGE_ROOT / "data"
STUDIO_TEMPLATES_DIR = STUDIO_DATA_DIR / "templates"
STUDIO_WORKFLOWS_DIR = STUDIO_DATA_DIR / "workflows"
