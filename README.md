# YolkMCP

Standalone MCP server for general-purpose AAA CGI and media production. Exposes 32 atomic tools (ComfyUI image/inpaint/video renders, multi-provider cloud video generation via AtlasCloud and Higgsfield, deterministic 2D/canvas/ffmpeg utilities, sheet initialization and HTML/PDF builders, read-only telemetry, pairwise comparisons, and surgical JSON I/O) via the Model Context Protocol (MCP).

**Stack:** OpenCode (Single-Orchestrator + on-demand Skills) + YolkMCP (atomic MCP server) + ComfyUI / AtlasCloud / Higgsfield (visual and video execution)

---

## System Architecture & Execution DAG

YolkMCP separates **creative orchestration** (project workspace `.opencode/` + on-demand Skills) from **atomic execution** (`packages/yolkmcp/` Core + `packages/yolkmcp-studio/` domain packs → render engines & confined disk state) along a strict downward DAG:

```text
OpenCode Orchestrator + on-demand Skills ({project_root}/.opencode/)
        │  MCP (stdio) via `yolkmcp serve`
        ▼
packages/yolkmcp/yolkmcp/                Core MCP framework (Apache-2.0 · 3 tools)
packages/yolkmcp-studio/yolkmcp_studio/  CGI/media packs (Elastic-2.0 · 6 extras · 29 tools)
        │  strictly downward calls (never reverse)
        ▼
Render Backends                              Confined Project Workspace ({project_root}/)
• Local ComfyUI (data/workflows/*.json)      • input/  (source references & promoted assets)
• AtlasCloud / Higgsfield (project .env)     • wip/    (outputs, .md sheets, structured .seed sidecars)
                                             • logs/   (lightweight provenance pointers)
```

- **Strict SoC & policy-agnostic server:** Tools measure and execute explicit caller requests without hidden recipe logic or regulatory/policy framework bias. Creative production workflows live in project `.opencode/skills/`, while project governance lives exclusively in client workspace rules and templates.
- **Open-Core Monorepo Layout (flat two-package architecture):**
  - `packages/yolkmcp/yolkmcp/` — Core package (`Apache-2.0`, deps: `mcp`, `pyyaml`):
    - `cli.py` & `__main__.py` — CLI entry points: `yolkmcp serve`, `yolkmcp init`, `yolkmcp packs`
    - `pack_registry.py` & `server.py` — Pack SSoT (`core` + `yolkmcp.packs` `entry_points`) and runtime loader
    - `core/` — `install_paths.py`, `load_config.py`, `io_manager.py`, `json_io.py`, `source_utils.py`, `model_cache.py`, `errors.py`, `mcp_instance.py` (never imports `yolkmcp.packs` or `yolkmcp_studio`)
    - `packs/core/` — 3 base tools (`io_read_json`, `io_write_json`, `prompt_enhance`)
    - `data/` — Bundled `config.default.yaml`, `templates/seed_template.json`, and `templates/image_promptEnhancer.md`
  - `packages/yolkmcp-studio/yolkmcp_studio/` — CGI/media suite (`LicenseRef-Elastic-2.0`, depends on `yolkmcp>=4.1.0`):
    - `pack_specs.py` — Declares the 6 Studio packs exposed via `[project.entry-points."yolkmcp.packs"]`
    - `core/` — Domain SSoT (`asset_registry.py`, `asset_checker.py`, `sheet_io.py`), image/compositing/grid/bbox, ComfyUI/cloud engines & clients, biometrics, pose, video, and HTML sheet builders
    - `packs/` — 6 physical pack subdirectories (`media2d`, `comfyui`, `cloud`, `video`, `vision`, `docs`) totaling `29` `@mcp.tool()` endpoints
    - `data/` — Studio `templates/` (incl. `scaffolds/` and model `*_promptEnhancer.md` profiles) and `workflows/` (`8` active ComfyUI API-format JSON graphs; `_backup/` and `_drafts/` excluded from the package)
  - `LICENSE`, `packages/yolkmcp/LICENSE` (**Apache-2.0**), `packages/yolkmcp-studio/LICENSE` (**Elastic License 2.0**), `NOTICE`, `packages/yolkmcp/NOTICE`, `THIRD_PARTY_NOTICES.md` — Dual licensing and third-party attributions
  - `docs/` — Deep-dive system design and empirical benchmarks

For internal module boundaries, SSoT hierarchy, path confinement, and extension checklists, see **[docs/architecture.md](docs/architecture.md)**.
For empirical model calibrations (FLUX 3, Krea2, remBG, SFace, 2×2 turnaround grids, LTX-2.5, MiniMax H3, pose & BT.709), see **[docs/calibrations.md](docs/calibrations.md)**.

---

## Quick Setup & Modular Packs

`packages/yolkmcp/pyproject.toml` and `packages/yolkmcp-studio/pyproject.toml` are the SSoTs for dependencies and optional extras (1:1 with the 6 Studio packs).

```bash
git clone <repo_url> && cd YolkMCP
python -m venv .venv

# Windows: .venv\Scripts\activate   |   macOS / Linux: source .venv/bin/activate

# Install Core only (Apache-2.0: mcp + pyyaml, 3 tools)
pip install ./packages/yolkmcp

# Or install Studio with all extras (Elastic-2.0: 29 tools + Core)
pip install ./packages/yolkmcp "./packages/yolkmcp-studio[all]"

# Editable dev install from this monorepo
pip install -e ./packages/yolkmcp -e "./packages/yolkmcp-studio[all,dev]"

# Initialize per-user config.yaml outside site-packages (optional: --enable-installed)
yolkmcp init

# Inspect packs, dependency readiness, and active config source
yolkmcp packs

# Start MCP server over stdio (strict opt-in: only Core unless enabled in config.yaml or --packs)
yolkmcp serve --strict --packs all
```

### Modular Packs & Optional Extras

| Pack / Extra | Tools | Optional Dependencies | Notes |
|---|---:|---|---|
| `core` (always active) | 3 | `mcp`, `pyyaml` | `io_read_json`, `io_write_json`, `prompt_enhance` |
| `[media2d]` | 6 | `pillow`, `numpy`, `opencv-python` | `canvas_*`, `image_*`, `analyze_image`, `compare_images` |
| `[comfyui]` | 10 | `yolkmcp[media2d]` | `comfyui_*`, `render_image_comfyui_*`, `render_video_comfyui_*` |
| `[cloud]` | 3 | `pillow` | `cloud_status`, `render_video_cloud_*` (works without `cv2`) |
| `[video]` | 3 | `opencv-python`, `numpy`, `pillow` | `analyze_video`, `video_conform`, `video_extract_frames` (`ffmpeg` on PATH) |
| `[vision]` | 2 | `opencv-python`, `numpy`, `pillow`, `mediapipe` | `compare_faces`, `analyze_pose` (weights cached in OS cache dir) |
| `[docs]` | 5 | `pillow`, `xhtml2pdf`, `pypdfium2` | `doc_*`, `analyze_pdf` |
| Custom external pack | N | Declared by external package | Discovered via `[project.entry-points."yolkmcp.packs"]`, strict opt-in |

- **Config precedence:** `--config` → `YOLKMCP_CONFIG` → `{repo_root}/config.yaml` (editable checkout) → OS user config (`%APPDATA%\yolkmcp\config.yaml` or `~/.config/yolkmcp/config.yaml`) → bundled `config.default.yaml`.
- **Resource override symmetry:** both `templates/` and `workflows/` resolve `{project_root}/.opencode/{templates,workflows}/` → user `paths.{templates,workflows}` → bundled `yolkmcp/data/{templates,workflows}/`.
- **Vision model cache:** weights download atomically to `%LOCALAPPDATA%\yolkmcp\models` (Windows) or `~/.cache/yolkmcp/models` (macOS/Linux), overridable via `YOLKMCP_CACHE_DIR` or `paths.models`.

### Client Registration (`opencode.json` — OpenCode v2.x)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local_server/local",
  "compaction": {
    "auto": true,
    "buffer": "20%"
  },
  "experimental": {
    "image_generate": false
  },
  "permissions": [
    { "action": "execute", "resource": "*", "effect": "deny" }
  ],
  "providers": {
    "local_server": {
      "name": "Llama.cpp Standalone",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "Dummy",
        "endpoint": "chatCompletions",
        "timeout": false,
        "headerTimeout": 300000,
        "chunkTimeout": 300000
      },
      "models": {
        "local": {
          "modelID": "auto",
          "name": "Preloaded",
          "capabilities": { "input": ["text", "image"], "tools": true, "temperature": true },
          "limit": { "context": 49152, "output": 6144 }
        }
      }
    }
  },
  "instructions": [
    "./.opencode/rules/01-principles.md",
    "./.opencode/rules/02-practices.md",
    "./.opencode/orchestrator.md"
  ],
  "mcp": {
    "servers": {
      "YolkMCP": {
        "type": "local",
        "protocol": "2026-07-28",
        "command": [
          "yolkmcp",
          "serve",
          "--strict",
          "--packs",
          "all"
        ],
        "disabled": false,
        "timeout": {
          "startup": 30000,
          "catalog": 30000,
          "execution": 2700000
        }
      }
    }
  }
}
```

### Surface Budget & Context Sizing

`tests/test_surface.py` meters the full MCP surface (`cl100k_base`): **32 tools · 226 parameters · 4,509 docstring tokens** (ceiling `8,192`) · **9,541 full-schema wire tokens** (`FULL_SCHEMA_TOKEN_CEILING = 9,600`), while guarding `packages/*/packs/<pack>/*.py` as thin dispatchers (`<= 3` helpers and `<= min(400, 90 + 90 * n_tools)` lines) and enforcing a policy-agnostic server.

| Tool Module Group | Tools | Parameters | Docstring Ceiling |
|---|---:|---:|---:|
| `comfyui_image_render.py` | 2 | 24 | ≤ 2,000 |
| `comfyui_video_render.py` | 4 | 49 | ≤ 1,000 |
| `cloud_video_render.py` | 2 | 26 | ≤ 1,000 |
| Other `23` tool modules (`io_json.py` = 2; remaining `22` = 1 each) | 24 | 126 | — |
| **Total (`4,509` measured)** | **32** | **226** | **≤ 8,192** |

> **Context Size Note:** Set model context (`max_seq_len` / `truncation_length`) to at least **32,768** (32k), or **65,536** (64k) for multi-turn storyboard generation and revisions.

**Cloud Credentials (Project-Scoped Billing):** Store `ATLASCLOUD_API_KEY=<key>` and/or `HIGGSFIELD_API_KEY=<KEY_ID>:<KEY_SECRET>` in each project's `{project_root}/.env` (gitignored). `atlascloud_client.py` and `higgsfield_client.py` read them strictly via `read_project_env_key` with no fallback to `YolkMCP/.env` or the OS environment, isolating billing per project. Never commit API keys to `config.yaml`.

---

## MCP Tools (32 Tools · 9 Functional Groups)

Every file-touching tool requires an explicit `project_root` and confines local reads and writes inside `project_root` (both `wip/` and `input/` are writable for promoted assets and sidecars; writes inside protected server/package/config/cache directories are refused). Only server-status tools (`comfyui_status`, `comfyui_history`) omit `project_root`, while `prompt_enhance` accepts an optional `project_root` for `.opencode/templates/` lookup and project-confined custom templates.

**Return Convention:** Every tool annotates `-> str` and formats failures via `tool_error()` (`"Error: ..."`):
- **18 plain-text / Markdown tools** (`render_image_*`, `render_video_*`, `canvas_*`, `image_*`, `doc_md_to_html`, `doc_html_to_pdf`, `prompt_enhance`, `io_write_json`): return operational confirmations, rendered HTML, or compiled enhancer specs.
- **14 JSON-string tools** (`doc_md_template`, `doc_rasterize_pdf`, `video_conform`, `video_extract_frames`, `analyze_*`, `compare_*`, `io_read_json`, `comfyui_status`, `comfyui_history`, `cloud_status`): return structured JSON strings (`"status": "success"` on template/analytical/conform/rasterize/extract/history reports; `io_read_json` preserves file JSON, extracted key subset, or schema summary; `comfyui_status` and `cloud_status` always emit `"status": "ok"|"down"`).

### 1. Image Rendering (`render_image_`, 4 tools)
All generative image render tools require an explicit non-empty `prompt`, default to `asset_type="img"`, construct `wip/{asset_type}_{name}[_{view}].png`, and fall back to registry `view_sizes` (else `1024×1024`) when `width`/`height == 0` (`render_image_comfyui_inpaint` preserves exact `source_path` dimensions).

| Tool | Description |
|------|-------------|
| `render_image_comfyui_flux3` | All-purpose T2I & multi-reference R2I (`0..N` refs via `ReferenceMultiLatent`) via FLUX 3 Klein (`workflows/a2i_flux3.json`, `steps=16`, `cfg=1.0`, `use_distilled=True` GGUF Q4_K_M vs `False` Base nvfp4; resolution-aware native `compute_empirical_mu` timestep shift; auto-bumps `resolution.megapixels = 2.0` at `>= 2_000_000 px`) |
| `render_image_comfyui_inpaint` | Canvas-native latent-space masked inpainting via FLUX 3 Klein (`workflows/inpaint_flux3.json`, `DifferentialDiffusion` + `SetLatentNoiseMask` + `ImageCompositeMasked`, mutually exclusive `mask_box` in `px`/`0..1` or grayscale `mask_path`, optional `0..N` `references`, `feather_px=16`, `denoise=1.0`, `steps=16`, `cfg=1.0`, `use_distilled=True`, 16-px VAE padding + exact native crop-back) |
| `render_image_comfyui_krea2` | Unified T2I (0 ref) & single-reference R2I (1 ref) via Krea2 Turbo (`workflows/a2i_krea2.json`, `steps=8`, `cfg=1.0`, `rebalance=False`; calibrated `ConditioningKrea2Rebalance` weights live in workflow JSON) |
| `render_image_comfyui_removebg` | Local ComfyUI RGBA background removal (`workflows/remBG_simple.json`, model/providers live in workflow JSON) → `wip/stk_{name}[_{view}].png` with output `.seed` provenance (`width`/`height`, no `bulk.boxes`, never mutates source `.seed`) and reported alpha coverage/bbox (`contact_shadow` lives exclusively in `image_compose`) |

### 2. Video Rendering (`render_video_`, 6 tools)
Local ComfyUI video tools require an explicit non-empty `prompt`, default to `width=0, height=0` resolved via shared `resolve_registry_size("vid", view, width, height)` (`ASSET_REGISTRY["vid"]["view_sizes"]`: `default`/`landscape` `1280×704`, `portrait` `768×1280`, `square` `1024×1024`, turntable views, and symmetric `*_draft` variants inheriting their base view aspect), enforce `>= 32 px`, and support `two_pass: bool = True`: LTX-2.5 uses VAE `8k+1` frame cadence (`duration * frame_rate + 1`, `two_pass=False` = half-res Pass 1 draft); local MiniMax H3 uses native `17k+5` frame cadence (`5s → 124f`, `8s → 192f`), where `two_pass=True` runs Pass 1 + `MinimaxH3LatentUpscaler3D` + 4-step Pass 2 refine and `two_pass=False` keeps Pass 1 + `MinimaxH3LatentUpscaler3D` full-HD decode (fast & safe in 8 GB VRAM cohabitation with a local LLM).

| Tool | Description |
|------|-------------|
| `render_video_comfyui_ltx25_a2v` | Parallel ComfyUI LTX-2.5 Text-to-Video (0 ref) or single starting-frame Image-to-Video (1 ref) (`workflows/a2v_ltx_2.5.json`, `width=0/height=0` → registry `vid` default `1280×704`, `duration=5`, `frame_rate=24`, `two_pass=True`) → `wip/vid_{name}[_{view}].mp4`, reporting `({w}x{h}, {frames}f @ {fps}fps)` |
| `render_video_comfyui_ltx25_keyframes` | Timeline-series ComfyUI LTX-2.5 multi-keyframe video (`workflows/keyframes_ltx_2.5.json`, `references` = 2–8 keyframes, max 7 unique when `loop=True`; `width=0/height=0` → registry `vid` view/default, `duration=5`, `frame_rate=24`, `two_pass=True`; auto strengths start `1.0`, mid `0.65`, closing `0.85` for `loop=True` or `1.0` for open shots) |
| `render_video_comfyui_minimax_a2v` | Parallel ComfyUI MiniMax H3 Text-to-Video (0 ref) or multi-reference R2V (`1..9` images cited as `<Picture 1..N>`) (`workflows/a2v_minimax_h3.json`, `width=0/height=0` → registry `vid`, `duration=5` → `124f`, `two_pass=True` refine or `False` Pass 1 + 3D Upscaler HD) |
| `render_video_comfyui_minimax_keyframes` | Timeline-series ComfyUI MiniMax H3 keyframe video (`workflows/keyframes_minimax_h3.json`, `2` refs = native First+Last, `3..8` refs or `loop=True` add `MiniMaxH3AddGuide` anchors on `17k+5` grid; `width=0/height=0` → registry `vid`, `duration=5`, `two_pass=True` refine or `False` Pass 1 + 3D Upscaler HD) |
| `render_video_cloud_minimax` | Cloud video via MiniMax H3 (`provider="atlascloud"|"higgsfield"`; `references=""` for 0 = T2V, 1..2 images = I2V / `[first, last]`, video/audio or 3..9 images = multimodal R2V up to 9 img / 3 vid / 3 aud; `resolution="768P"`, `duration=5`, `.prediction` guard) |
| `render_video_cloud_seedance_r2v` | Cloud Reference/Edit/Extend/Draft via ByteDance Seedance 2.5 (`provider="atlascloud"|"higgsfield"`; `references` = 1–50 images/videos/audio — up to 30 img, 10 vid, 10 aud — cited as `@Image1`, `@Video1`, `@Audio1`; `task="auto"|"reference"|"edit"|"extend"`, `resolution="720p"`, `duration=8` (`4..30`, or `0` = video-edit), `draft=False` (480p preview returning 7-day `draft_id`), `draft_id=""` (finalize at `1080p`, AtlasCloud also `4k`), `generate_audio=True`, `return_last_frame=True`, `.prediction` guard) |

### 3. Canvas Containers (`canvas_`, 2 tools)
| Tool | Description |
|------|-------------|
| `canvas_compose` | Place reference images into sequential row-major NxM grid cells (`q1..qN`, left-to-right, top-to-bottom), filling empty cells with `background` |
| `canvas_slice` | Slice an NxM grid or strip in row-major order (`cols`, `rows`, `views=""`, `name=""`) using explicit CSV `views` (skipping empty slots) or row-major `q1..qN`, propagating grid `seed` as authoritative `seed` (`lineage.grid_seed`, `lineage.grid_source`, `lineage.previous_seed`) and cell `width`/`height` in `.seed` sidecars (no `bulk.boxes`) |

### 4. Image 2D Transforms & Compositing (`image_`, 2 tools)
| Tool | Description |
|------|-------------|
| `image_transform` | Pure 2D RGBA image transforms (`crop_box`, `flip`, `rotate_deg`, `scale`, `target_height`) to explicit `destination_path`, preserving alpha transparency without flattening |
| `image_compose` | Composite a foreground image onto a solid/studio backdrop (`'grey'`, `'studio'`, `'white'`, `'black'`, `'sky'`, `'#hex'`) or confined local base image (`A over B`) with exact `placement_box` (fit-and-place `'l,t,r,b'` in `px`/`0..1`, exclusive with `ground_y`/`offset`) or `offset_x`, `offset_y`, `width`, `height`, `ground_y`, plus optional grayscale `mask_path`, smoothstep `feather_px`, and soft elliptical `contact_shadow` |

**Container vs Transform vs Compositing Separation:**
- **Containers (`canvas_compose`, `canvas_slice`):** Pure geometry-agnostic row-major NxM grid tools (`q1..qN`, left-to-right, top-to-bottom). Turnaround panel ordering and view mappings live in project Skills (`.opencode/skills/recipe-*/SKILL.md`) and Markdown prompt scaffolds (`templates/scaffolds/`).
- **2D RGBA Transforms (`image_transform`):** Pure geometric crop/height-normalize/flip/rotate/scale preserving alpha transparency (`crop_box` accepts explicit `'l,t,r,b'` — required on opaque RGB images — or RGBA symbolic `'@primary[+margin%]'` on transparent images, raising an error on empty or inverted bounds).
- **Compositing (`image_compose`):** Places foreground `A` over backdrop or local base image `B` (`A over B`) using Porter-Duff `alpha_over` via `placement_box` or explicit `offset_x`/`offset_y`/`ground_y` with optional `mask_path`/`feather_px`/`contact_shadow` and zero silent scaling (reporting top-edge clipping explicitly).

### 5. Deterministic Video Processing (`video_`, 2 tools)
| Tool | Description |
|------|-------------|
| `video_conform` | Deterministic CPU/ffmpeg stream conformance to `destination_path` across 4 orthogonal modes (`remux`, `encode`, `interpolate`, `strip`): supports `trim_last`, `reverse`, `flip="h"\|"v"\|"hv"`, `target_fps`, `color_matrix="bt709"`, and `strip_count=8`; uses lightweight `probe_video_info` and returns JSON report |
| `video_extract_frames` | Pure full-resolution PNG frame extractor (`frame`, `step`, `count`, `output_dir="tmp"`) returning JSON metadata and extracted frame list |

### 6. Read-Only Single-Asset Telemetry (`analyze_`, 4 tools)
| Tool | Description |
|------|-------------|
| `analyze_image` | In-memory JSON photographic telemetry (`sharpness`, `mean_brightness`, `contrast`) + exact RGBA alpha `subject_bounds` (`boxes_source="alpha_mask"`; `subject_bounds: null`, `boxes_source: "none"`, `objects_count: 0` on opaque RGB/grayscale; merges lightweight `qa.image` into existing `wip/*.seed`; emits `objects` only when `objects_count > 1`) |
| `analyze_pose` | MediaPipe Pose landmark y-coordinates (`nose_y`, `nose_visibility`, `eye_line_y`, `shoulder_y`, `hip_y`, `feet_y`, `body_span_y`), YuNet `yunet_faces` count (`int \| None`), signed yaw/pitch, and continuous top-down clockwise turntable degrees (`shoulder/hip/head_turntable_deg`, `estimated_turntable_deg`, `turntable_source`), plus optional `target_deg` returning signed `delta_deg` in `(-180, 180]`; merges lightweight `qa.pose` into existing `wip/*.seed` |
| `analyze_video` | Stream metadata (`width`, `height`, `fps`, `frame_count`, `duration_s`, `file_size_bytes`, `aspect_ratio`), inter-frame cadence (`motion_spike_peak`, `gap_count`, `gap_events`, `duplicate_count`), and unconditional `loop_closure` (`seam_ncc`, `closure_mad`, `closure_step_px`); merges lightweight `qa.video` into existing `wip/*.seed` |
| `analyze_pdf` | PDF page count, page dimensions (pt), image placements (drawn pt/mm, `source_px`, `stretched`), text character count, and optional `contains` search |

### 7. Pairwise Comparison (`compare_`, 2 tools)
| Tool | Description |
|------|-------------|
| `compare_faces` | 128-d SFace cosine similarity (`0.0..1.0`) via OpenCV YuNet + SFace: both `reference` and `candidate` resolve image paths, registered character IDs (`'elena'`, `'elena:face_front_l'`, `'logs/char_elena.json'`), or cached `.seed` sidecar vectors (`read_id_embedding=True`, zero OpenCV); emits `candidate_face_box` (`[l,t,r,b]`) and `face_delta` (`scale_ratio`, `center_offset_px`) when available and merges lightweight `qa.faces` into existing candidate `wip/*.seed`; `write_id_embedding` (`'name'` or `'name:view'`, default view `'face_front_l'` via `CHARACTER_ANCHOR_VIEW`) persists `bulk.biometrics` to `wip/*.seed` and pointer to `logs/char_{name}.json` |
| `compare_images` | Structural similarity (`ncc`), pixel difference (`mad_luma`, `mad_rgb`), and luminance statistics (`sample_size=256`, optional `region=""` supporting explicit `'l,t,r,b'` on opaque RGB/any image or RGBA symbolic `@primary` / `@subject+margin%` on transparent local images) |

### 8. Documents & Prompt Enhancement (`doc_`, 4 tools · `prompt_`, 1 tool)
| Tool | Description |
|------|-------------|
| `doc_md_template` | Agnostic Markdown (`.md`) exchange template initializer & `AssetSheet` validator (`asset_type` in `'char'\|'loc'\|'prop'\|'sb'`, `name`, `project_root`, `reference_image=""`, `template_path=""`): creates `wip/{type}_{name}_sheet.md` (or `wip/sb_{name}_storyboard.md`) without overwriting existing files and returns structured registry JSON (`sheet_path`, `sheet_existed`, `anchor_view`, `subject_view`, `views`, `study_views`, `turntable`, `scaffolds`); when already on disk (`sheet_existed=True`), runs `AssetSheet.diff()`/`issues()` (`sheet_check`) and extracts verified verbatim view/scene prompts |
| `doc_md_to_html` | Pure Markdown-to-HTML paginator (`char`, `loc`, `prop`, `sb`), auto-syncing empty image tags and `.seed` values into the source `.md` when `sync_md=True` (default; reports `Synced media/seeds into {filename}` when modified) |
| `doc_html_to_pdf` | Converts HTML sheet to A4 landscape PDF (`297×210 mm`), optimizing oversized local rasters while preserving cutout alpha, and verifies placed image count via `pypdfium2` |
| `doc_rasterize_pdf` | Rasterizes one PDF page to PNG at `width` px (default `1080`, height follows page aspect) and returns JSON (`width`, `height`, `dpi`, `bytes`) |
| `prompt_enhance` | Compiles agnostic (`image`) or model-specific prompt formatting/expansion specifications (`prompt`, `target="flux3"`, `aspect_ratio=""`, `expand=False`, `template_path=""`, `project_root=""`): `expand=False` formats strictly to target syntax without inflating length or inventing traits, while `expand=True` expands short raw concepts (`*_promptEnhancer.md` in `{project_root}/.opencode/templates/` first, else server `templates/` for `flux3`, `krea2`, `image`, `ltx25`, `minimaxh3`, `seedance25`) |

### 9. Confined JSON I/O & Engine Diagnostics (`io_`, 2 tools · `comfyui_`, 2 tools · `cloud_`, 1 tool)
| Tool | Description |
|------|-------------|
| `io_read_json` | Confined surgical JSON reader inside `project_root` (or read-only master templates like `"seed_template.json"`): supports comma-separated `keys` with dot-notation, `bulk` fallback, `_missing` reporting, and `list_keys=True` recursive schema summary |
| `io_write_json` | Confined JSON writer inside `project_root` supporting full write (`merge=False`) or partial recursive + dot-notation deep-merge (`merge=True`; dicts deep-merge, lists replace) |
| `comfyui_status` | ComfyUI health check, queue depth, GPU & VRAM stats (always JSON `"status": "ok"\|"down"`) |
| `comfyui_history` | Recent ComfyUI execution history (`limit=5`), submitted graph inputs, outputs, and node errors |
| `cloud_status` | Read-only cloud provider connectivity, `{project_root}/.env` credential check, and USD usage (`higgsfield` `/models/usage`) or balance (`atlascloud` `/public/v1/balance`) (always JSON `"status": "ok"\|"down"`) |

---

## Client Orchestrator & OpenCode Skills (Project Template)

`yolkmcp serve` loads only `core` (3 tools) plus the packs explicitly enabled in user `config.yaml` or `--packs` / `YOLKMCP_PACKS`. Project-side behavior uses a **Single-Orchestrator** model with on-demand OpenCode Skills wired in the project workspace under `.opencode/`:

| Component | Path | Role |
|---|---|---|
| Rules & Manual | `.opencode/rules/01-principles.md`, `02-practices.md`, `.opencode/orchestrator.md` | Loaded via `instructions` in `opencode.json` — defines general-purpose direct production, compute serialization, directory roles, automatic server-side `.seed` sidecars, and project-side `logs/` approval gate. |
| Production Skills (8) | `.opencode/skills/<name>/SKILL.md` | Loaded on demand for structured multi-step workflows: `recipe-character-sheet`, `recipe-location-sheet`, `recipe-prop-sheet`, `recipe-storyboard`, `recipe-multiview-grid`, `recipe-turntable`, `recipe-video-keyframes`, and `comfyui-node-editor`. |
| Project Templates & Scaffolds | `.opencode/templates/` | Project-local overrides for `00-frontmatter.json`, `seed_template.json`, Markdown/HTML templates, `*_promptEnhancer.md`, and 5 pure-prompt `scaffolds/` (`char_views.md`, `prop_views.md`, `loc_views.md`, `multiview_grid.md`, `turntable.md`), falling back to user `paths.templates` and bundled `yolkmcp/data/templates/`. |

---

## Dimension Conventions

| Asset Type | View | Dimensions |
|---|---|---|
| Character (editorial presentation) | `face_expressive`, `gear_detail`, `face_front_l` | `1024×1024` (square) |
| Character (editorial presentation) | `hero_pose`, `body_front_l`, `body_rear_r` | `768×1280` (3:5 portrait, ~1 MP) |
| Character (`study_views`, 4-diagonal) | `face_front_l`, `face_rear_l`, `face_rear_r`, `face_front_r` | `1024×1024` (square) |
| Character (`study_views`, 4-diagonal) | `body_front_l`, `body_rear_l`, `body_rear_r`, `body_front_r` | `768×1280` (3:5 portrait, ~1 MP) |
| Location (wide) | `wide` | `1920×1080` (16:9 landscape) |
| Location (details) | `detail_1`, `detail_2`, `overhead` | `1024×1024` (square) |
| Prop (editorial presentation) | `front_l`, `rear_r`, `detail`, `in_use` | `1024×1024` (square) |
| Prop (`study_views`, 4-diagonal) | `front_l`, `rear_l`, `rear_r`, `front_r` | `1024×1024` (square) |
| Storyboard | `scene_1..N` | `1280×720` (16:9 HD) |
| Video (local ComfyUI `a2v` / `keyframes`) | `default` / `landscape`; `portrait`; `square` | `1280×704`; `768×1280`; `1024×1024` (32-px multiples) |
| Video (local 360° turntable) | `body_turntable`; `face_turntable` / `prop_turntable` | `768×1280`; `1024×1024` (`8s @ 24fps`: LTX-2.5 `193f` → `192f` trimmed, MiniMax H3 `192f`) |
| Video (cloud) | AtlasCloud / Higgsfield MiniMax & Seedance | Provider-side (`resolution` × `duration`) |

---

## Testing

```bash
# Run from the repository root
.venv/Scripts/python.exe -m pytest tests -q
```
