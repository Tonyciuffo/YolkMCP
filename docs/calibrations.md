# Empirical Calibrations & Pipeline Notes

This document records the empirical measurements, model calibrations, and telemetry thresholds that govern YolkMCP pipelines.

---

## 1. Krea2 Image Generation & Identity Conditioning

### Rebalance Node (`ConditioningKrea2Rebalance`)
The unified Krea2 workflow (`workflows/a2i_krea2.json`) routes T2I (`CLIPTextEncode` `20` + `ConditioningZeroOut` `21`) vs single-reference R2I (`Krea2EditGroundedEncode` `31`/`32`) through `ComfySwitchNode` (`40`/`41`), and defines `ConditioningKrea2Rebalance` (`42`) gated by `rebalance_switch` (`43`, controlled by `PrimitiveBoolean` `17`) on positive conditioning. Calibrated `multiplier` (`1.0`) and `per_layer_weights` live in the workflow JSON as SSoT:
- When `rebalance=False` (default on `render_image_comfyui_krea2`), nodes `42` and `43` are removed from the graph and the active positive encoder (`20` for T2I or `40` for single-ref R2I) wires directly into `KSampler` (`51`).
- When `rebalance=True`, `render_image_comfyui_krea2` routes positive conditioning through node `42` while keeping the workflow JSON's calibrated `multiplier` and `per_layer_weights` intact.

### Three Conditions for Pose Rotation & Reference Conditioning
1. **`ref_boost` is an attention-logit bias (`ln(ref_boost)`), not a linear weight.** Above `1.0`, the reference dominates attention and freezes the pose. Lower `ref_boost` values allow the head and torso to rotate away from the anchor during 3/4 turns.
2. **Identity stays in the reference, not in the prompt.** Below `ref_boost=1.0`, facial feature descriptions in the prompt compete with the reference image. Write facial features in T2I anchor prompts; reference-conditioned prompts specify pose, camera framing, lighting, and wardrobe.
3. **Reference token grid (`anchor_view` vs `subject_view`):** A full-figure reference covers the same token grid as a full-figure target and pins the pose. Character sheets (`ASSET_REGISTRY["char"]` / `recipe-character-sheet` Skill) therefore anchor on the 45° 3/4 portrait (`anchor_view = "face_front_l"`) and specify full wardrobe details in body prompts, while cross-asset scenes (storyboards) reference the full-body plate (`subject_view = "body_front_l"`).

---

## 2. FLUX 3 Timestep Shift & Multi-Reference Staging (`a2i_flux3.json`)

### Native Resolution-Aware Timestep Shift & Quantization Switch
`workflows/a2i_flux3.json` selects between GGUF Q4_K_M (`224`, `use_distilled=True` default) and Base nvfp4 (`177`, `use_distilled=False`) via `ComfySwitchNode` (`225`), and computes Black Forest Labs' empirical timestep shift `compute_empirical_mu(seq_len, steps)` natively inside `ComfyMathExpression` (node `185`, reading `width` `218`, `height` `219`, and `steps` `192` with `seq_len = width * height / 256`), wiring its output to both `base_shift` and `max_shift` of `ModelSamplingFlux` (node `186`). Timestep shift scales automatically with canvas resolution across 1 MP portraits and multi-megapixel 2×2 turnaround grids:

| Resolution Profile | Dimensions | `seq_len` | Native `mu` (`steps=16`) |
|---|---:|---:|---:|
| Storyboard HD (0.92 MP) | `1280×720` | `3,600` | `2.177` |
| Character body portrait (0.98 MP) | `768×1280` | `3,840` | `2.198` |
| Character face portrait (1.05 MP) | `1024×1024` | `4,096` | `2.221` |
| Location wide (2.07 MP) | `1920×1080` | `8,100` | `1.828` |
| Body 2×2 turnaround grid (3.93 MP) | `1536×2560` | `15,360` | `3.057` |
| Face 2×2 turnaround grid (4.19 MP) | `2048×2048` | `16,384` | `3.230` |

For multi-megapixel canvases (`width * height >= 2_000_000`), `render_image_comfyui_flux3` automatically raises `ReferenceMultiLatent` (`181`) `resolution.megapixels` from `0.5` to `2.0` so reference conditioning preserves fine detail across 2×2 turnarounds.

### Multi-Reference Scene Staging (`render_image_comfyui_flux3` vs Single-Ref `render_image_comfyui_krea2`)
- **`render_image_comfyui_flux3` (`a2i_flux3.json`):** Handles `0..N` parallel references natively in unified self-attention latents (`ReferenceMultiLatent` `181`). For scene staging, pass the environment reference first and character `body_front_l` (`subject_view`) references after; FLUX 3 Klein maintains subject identity and spatial integration without collage seams.
- **`render_image_comfyui_krea2` (`a2i_krea2.json`):** Scoped to `0` (T2I) or `1` (single-reference R2I via `Krea2EditGroundedEncode` node `31`). Multi-reference Qwen-edit conditioning exhibited identity collapse (`< 0.45` SFace cosine), face duplication, and vertical collage seams on multi-character scenes (36s runtime vs 131s for FLUX 3 multi-ref), so multi-reference scene staging uses `render_image_comfyui_flux3` (or pre-composited `canvas_compose` grids).

---

## 3. Alpha Channel, Cut-Outs (`stk`), and Neutral Grey Flattening

- **Pure atomic RGBA cutout (`render_image_comfyui_removebg`):** `ImageRemoveBackground+` (`4`) outputs `IMAGE` and `MASK` separately; `workflows/remBG_simple.json` keeps model (`isnet-general-use: general purpose`) and compute provider (`CPU`) on node `2` (`RemBGSession+`) and routes `InvertMask` (`6`) alongside the image into `SaveImageWithAlpha` (`5`) to write true RGBA PNGs (`wip/stk_{name}[_{view}].png`), reporting alpha coverage/bbox in tool output and propagating output `.seed` provenance (`width`/`height`, no `bulk.boxes`) without mutating the source `.seed`. `contact_shadow` lives exclusively in `image_compose`.
- **ComfyUI `LoadImage` drops alpha:** Passing an RGBA cut-out directly into a ComfyUI render node strips transparency and composites onto pure black `(0, 0, 0)`, shifting conditioning and clipping dark silhouettes. Always pass opaque studio plates (`wip/char_*`, `wip/prop_*`, `wip/loc_*`) or pre-flattened neutral grey plates into ComfyUI renders.
- **Neutral 50% Grey Flattening (`image_compose`):** Measured with fixed seed and subject, compositing an RGBA cut-out onto neutral 50% grey `(128, 128, 128)` matched the unflattened original exactly (`ncc = 1.0000`), whereas green shifted conditioning to `ncc = 0.4696` and unflattened black shifted to `ncc = 0.6314`.
- **Cloud video preserves alpha:** `encode_media_file` (AtlasCloud Base64, `mcp_core/cloud_client.py`) and `higgsfield_client.upload_file` (Higgsfield presigned PUT) transmit raw file bytes directly without PIL RGB conversion, so `stk_*` RGBA cut-outs transfer with intact transparency to `render_video_cloud_seedance_r2v`.

---

## 4. Quality Telemetry & PDF Verification

- **`compare_images` (`ncc` vs `mad_luma`, optional `region`):** Normalized cross-correlation (`ncc`) is invariant to linear exposure/gain shifts. On character sheets, accidentally duplicated views measure `ncc >= 0.9999`, while distinct poses measure `ncc <= 0.47`. Optional `region` (explicit `'l,t,r,b'` px/normalized for opaque RGB/any image, or symbolic `bbox_utils` `@primary[+margin%]` on transparent RGBA local images) scopes structural checks to a specific subject or crop.
- **`xhtml2pdf` Explicit `height` & A4 Landscape (`297×210 mm`):** `xhtml2pdf` ignores CSS `max-height` and `object-fit` on `<img>` tags, growing the containing cell instead of clamping the image. Asset sheet templates therefore use A4 landscape (`@page { size: 297mm 210mm landscape; }`) with explicit image `height` (`height: 68mm; width: auto;`), while storyboard vignettes declare explicit `width="226" height="127"` letterboxed to source aspect by `_letterbox_images()` in `yolkmcp/core/html_parser.py`.
- **PDF Placement Inspection (`doc_html_to_pdf`, `analyze_pdf`):** `xhtml2pdf` renders an empty box when an `<img>` path fails to resolve and ignores `<video>` elements. `doc_html_to_pdf` reports missing local references explicitly, optimizes oversized rasters via `optimize_raster_for_pdf` (preserving PNG alpha for `stk_*` cutouts), and verifies placed image counts via `pypdfium2`; `analyze_pdf` reports drawn dimensions (pt/mm), native `source_px`, and aspect-ratio stretch flags (`STRETCH_TOLERANCE = 0.01`).
- **1:1 CSS Pixel Rasterization (`doc_rasterize_pdf`):** CSS pixels map at 96 DPI. Rasterizing a template with `@page { size: 1080px 1080px; }` at `width=1080` yields a 1:1 pixel-accurate PNG (`width`, `height`, `dpi`, `bytes` in the returned JSON).

---

## 5. Face Identity Measurement (`compare_faces`)

SFace outputs a 128-d embedding trained on VGGFace2, so steep angles or low lighting score lower than frontal portraits. Interpret similarity scores against this empirical scale:

| Candidate (vs frontal anchor) | Cosine | Reading |
|---|---:|---|
| Anchor against itself | `1.000` | Ceiling |
| Source photograph (`source_photo_a.jpg`) | `0.760` | Photograph beats every generated view |
| Hard profile / rear-adjacent angle | `0.687` | Same person, steep angle |
| Three-quarter left face portrait | `0.640` | Same person, rotated |
| Full-body 3/4 right (unanchored serial render) | `0.254` | Identity drift (reads as a different subject) |
| Full-body 3/4 left (unanchored serial render) | `0.245` | Identity drift |
| Different character portrait | `0.214` | Floor for a different subject |
| Unrelated source photograph (`source_photo_b.jpg`) | `0.129` | Unrelated person |

- **Portrait vs Full-Body Usage:** SFace is diagnostic on close-up portraits (typical cross-angle range `0.52–0.63` on 3/4 views). On full-body plates or wide storyboard frames where faces span `~80–96 px`, pair `analyze_pose` with visual face inspection using a cropped zoom in `tmp/` via `image_transform`, because pose geometry can pass `analyze_pose` even when facial identity has drifted.
- **BGR boundary conversion:** `resolve_project_image` returns RGB; `mcp_core/biometrics.py` (`embed_faces`, invoked by `compare_faces`) converts to contiguous BGR at the OpenCV boundary. Feeding RGB directly into YuNet/SFace degraded a `0.254` match to `0.178` without raising an error.
- **Unit-vector normalization:** Raw SFace embeddings have L2 norm ≈ `12.24`. `mcp_core/biometrics.py` (`embed_faces`, `save_character_biometric`, `read_sidecar_biometric`) L2-normalizes every vector before computing dot products.
- **YuNet landmark slicing:** The five facial landmarks occupy indices `4..13` (`5×2` pairs) in YuNet's detection array and warp onto the 112×112 SFace alignment template via `estimateAffinePartial2D`.
- **`cosine` vs `per_face`:** Top-level `cosine` scores the largest detected face; `per_face` scores every detected face (`>= 24 px`), enabling multi-character scene verification.
- **Deterministic vs ancestral samplers:** Workflows using `euler` reproduce identical pixel bytes for a fixed seed; workflows using `euler_ancestral` vary in raw bytes while maintaining repeatable mean SFace cosine metrics.
- **Thread safety:** Synchronous MCP tools execute on worker threads (`anyio.to_thread.run_sync`). `mcp_core/biometrics.py` (invoked by `compare_faces`) serializes YuNet + SFace inference with `_models_lock`, while `mcp_core/pose_detector.py` guards `PoseLandmarker` (`_detector_lock`) and YuNet face-count checks (`_yunet_lock`).

### Resolution Floor
A full-body render typically places the face at ~80 px wide compared to ~236 px in a portrait close-up. Downscaling the identical portrait photograph measures pure pixel-scale attenuation with identity held constant:

| Face Width | Cosine |
|---:|---:|
| `236 px` (original) | `1.0000` |
| `147 px` | `0.9719` |
| `109 px` | `0.9674` |
| `86 px` | `0.9546` |
| `61 px` | `0.9496` |
| `52 px` | `0.9577` |
| `38 px` | `0.9331` |

Across that full range SFace loses ~`0.05`. The practical ceiling for an ~80 px full-body face is `~0.95`, meaning scores down near `0.20–0.25` reflect genuine identity drift rather than face pixel scale alone.

### Workflow Wiring Verification
`tests/test_workflow_wiring.py` walks every workflow graph loaded by tools to catch two silent defects that otherwise render without runtime error:
- **Disconnected conditioning paths:** Conditioning nodes bypassed or wired to the wrong latent never reach the sampler. Every image-aware conditioning node is verified to trace upstream to every `LoadImage` in its graph.
- **Dropped custom-node inputs:** Nodes updated across ComfyUI versions can silently absorb removed kwargs. Graph wiring checks ensure every mutated node input matches the live workflow contract and zero orphan workflows exist in `workflows/`.

---

## 6. Backend Comparison & Wardrobe Omission Rule

Empirical comparison on single-subject reference restaging with identical prompts specifying framing and wardrobe (without repeating facial features):

| Architecture | Tool | Identity (Portrait) | Identity (Full Body) | Angle Fidelity | Reading |
|---|---|---|---|---|---|
| FLUX 3 Klein | `render_image_comfyui_flux3` | **High** (`~0.90`) | **High** (`~0.93`) | Precise (`-35°`) | Obeys angle & preserves identity |
| PuLID / InsightFace | Embedding injection | Low (`0.19`) | Low (`0.29`) | Precise (`-34°`) | Angle kept, facial identity replaced |
| Krea2 Turbo | `render_image_comfyui_krea2` | Low-Mid (`0.30`) | Low (`0.24`) | Over-rotated (`-77°`) | Over-rotates 3/4 into profile (`+25–32°`) with drift |

### Wardrobe Omission Rule
Omitting wardrobe descriptions from a full-body reference prompt causes the model to render an unclothed figure while barely changing facial cosine (`0.777` vs `0.713`). Every full-body prompt must explicitly specify complete wardrobe and footwear.

---

## 7. Cloud Video Safeguards (AtlasCloud & Higgsfield)

- **Project-scoped billing (`.env`):** `atlascloud_client.api_key` (`ATLASCLOUD_API_KEY`) and `higgsfield_client.api_key` (`HIGGSFIELD_API_KEY`, format `<KEY_ID>:<KEY_SECRET>`) read strictly from `{project_root}/.env` via `read_project_env_key` with no server or OS environment fallback.
- **Provider-specific reference transport:** AtlasCloud accepts inline Base64 `data:` URIs, whereas Higgsfield requires public HTTPS URLs — `higgsfield_client.upload_file` / `upload_data_uri` runs presigned S3 uploads (`POST /files/generate-upload-url` + `PUT` with verbatim `upload_headers`) strictly **after** `duplicate_submit_guard` passes and only when `prediction_id` is empty.
- **Live-verified multimodal cloud routing:** Both `render_video_cloud_minimax` and `render_video_cloud_seedance_r2v` classify `references` by media kind (`.png/.jpg/.jpeg/.webp` images, `.mp4/.mov/.m4v/.webm` videos, `.mp3/.wav` audio). MiniMax H3 runs T2V (`0` refs), I2V/First+Last (`1..2` images), or multimodal R2V (any video/audio or `3..9` images, max `9 img / 3 vid / 3 aud / 12 total`, audio-only rejected; live-verified on `minimax/h3-highspeed/reference-to-video` with video ref): Higgsfield routes `480P`/`768P` to `minimax/h3-highspeed/{image|text|reference}-to-video` (`4..15s`) and `2K` to `minimax/h3/{image|text|reference}-to-video` (`5..15s`), while AtlasCloud routes R2V to `minimax/h3/reference-to-video` (`refers: [{url, type}]`). Seedance 2.5 routes via `task="auto"|"reference"|"edit"|"extend"` (`auto`: `duration=0` → `edit`, video + `duration=4..30` → `extend`, else `reference`) across three modes: `reference` (`bytedance/seedance-2.5/reference-to-video` on Higgsfield, `omni_reference_task_type="reference"` on AtlasCloud, up to `30 img / 10 vid / 10 aud` refs, `duration=4..30`, optional aspect ratio), `edit` (`bytedance/seedance-2.5/video-edit` with `video_url` and no `duration`/`aspect_ratio` on Higgsfield; `omni_reference_task_type="edit"`, `duration=-1`, `ratio="adaptive"` on AtlasCloud, rewriting a `4..30s` clip while inheriting source duration/ratio), and `extend` (`bytedance/seedance-2.5/video-extend` with `video_url`, `duration=4..30` new seconds, and no `aspect_ratio` on Higgsfield; `omni_reference_task_type="extend"`, `duration=4..30`, `ratio="adaptive"` on AtlasCloud, extending a clip while following source framing). ByteDance's upstream classifier rejects edit/extend prompts sent to `reference-to-video`; pass `task="extend"` (or default `auto` with video + `duration=4..30`) to append new seconds, `task="edit"` / `duration=0` to modify an existing clip, and explicit `task="reference"` for multimodal motion/camera transfer into a new shot.
- **Seedance 2.5 Draft Mode (`draft=True` & `draft_id` finalization):** Live-verified across all Seedance 2.5 routes on both providers (`reference-to-video`, `video-edit`, `video-extend`). Passing `draft=True` forces a low-cost `480p` preview (billed at standard 480p rate) and emits/saves a `draft_id` (the job's `prediction_id`, valid 7 days). Passing `draft_id="<id>"` with `resolution="1080p"` (AtlasCloud also `"4k"`, empty `prompt`/`references`, zero re-uploads) finalizes the approved take with identical seed, motion, framing, and references via `bytedance/seedance-2.5/finalize-draft` (Higgsfield) or `bytedance/seedance-2.5/draft-complete` (AtlasCloud), recording `model`, `params.task="finalize"`, and `params.draft_id` in `.seed`.
- **Sidecar cleanup on terminal failure:** `.prediction` stays on disk only for transient wait errors (timeout/network); terminal provider failures (`failed`, `nsfw`, `canceled`) clear `.prediction` so retries work without `force=True`.
- **Extension-based output classification & last-frame fallback:** When `return_last_frame=True` on `render_video_cloud_seedance_r2v`, `classify_cloud_outputs` separates returned URLs by file extension (`.mp4`/`.mov`/`.m4v`/`.webm` vs `.png`/`.jpg`/`.jpeg`/`.webp`) rather than assuming array order; if a provider returns only the MP4 (e.g., Higgsfield), `cloud_engine` extracts the final frame locally from the downloaded MP4.
- **Pre-flight reference dimension check:** Seedance accepts image references between `300 px` and `6000 px` per side; `check_reference_size` validates local image files before API submission.
- **Sidecar persistence & `duplicate_submit_guard`:** `prediction_id` writes to `wip/vid_{name}[_{view}].prediction` immediately on submission and unlinks on download, while `prediction_id`, `cost` (when reported by the provider), `engine`, `tool`, and probed video telemetry (`width`, `height`, `frames`, `fps`) persist in structured `wip/vid_{name}[_{view}].seed`. Re-calling while a `.prediction` or `.mp4` exists refuses submission unless `prediction_id=` (free collection) or `force=True` (explicit new billed run) is supplied.

---

## 8. Multi-View Turnaround Calibration: 2×2 Grids, 3×1 Stripes & LTX-2.5 Video

### Joint 2×2 Synthesis vs. Serial R2I Conditioning
Sequential single-view R2I conditioning across turnaround angles exhibited severe pose locking and compute inflation (identical `-47°` head yaw across 3/4 and profile targets) and identity drift in full-body renders (`0.245–0.254`).

Pre-compositing the anchor into the Top-Left cell of a neutral 50% grey (`#808080`) 2×2 canvas (`canvas_compose`), generating all three missing panels jointly in one `render_image_comfyui_flux3` call, and splitting into canonical views with `canvas_slice` binds identity, hair, and styling across DiT self-attention layers simultaneously:

- **Unified 4-Diagonal Z Row-Major Grid (`templates/scaffolds/multiview_grid.md`) vs Row-Major Containers (`canvas_compose` / `canvas_slice`):**
  - **Agnostic 4-diagonal Z row-major layout (Face, Body, and Prop):** Uses unified Z row-major order matching `canvas_slice` (`Top-Left panel` `45°` `*_front_l` anchor preserved → `Top-Right panel` `135°` `*_rear_l` → `Bottom-Left panel` `225°` `*_rear_r` → `Bottom-Right panel` `315°` `*_front_r`) with explicit positive guidance against rendered labels (since `cfg=1.0` leaves negative prompts inactive) and fixed `camera-left` studio key lighting. Use pure spatial panel names only — never write `Q1..Q4` tokens inside the prompt text.
  - **Why diagonal separation:** Pairs opposite front views (`45°` Top-Left vs `315°` Bottom-Right) and opposite rear views (`135°` Top-Right vs `225°` Bottom-Left) on diagonals — keeping every vertical column 180° apart to prevent FLUX 3 vertical copy-paste yaw-lock while yielding all 4 turntable plates with zero wasted anchor slot.
  - `canvas_compose` and `canvas_slice` index strictly in **row-major** order (`[Top-Left, Top-Right, Bottom-Left, Bottom-Right]`):
    - Face grid (`2048×2048`, cell `1024×1024`): `views="face_front_l,face_rear_l,face_rear_r,face_front_r"`
    - Body grid (`1536×2560`, cell `768×1280`): `views="body_front_l,body_rear_l,body_rear_r,body_front_r"`
    - Prop grid (`2048×2048`, cell `1024×1024`): `views="front_l,rear_l,rear_r,front_r"`
- **Empirical Identity Benchmarks (`compare_faces` on 2×2 FLUX 3 Klein `2048×2048`, `steps=16, cfg=1.0`):**
  - Anchor vs 3/4 Left panel: cosine **`0.7739`**; 3/4 Left vs 3/4 Right panel: cosine **`0.7546`**.
  - Three-quarter/diagonal 2×2 grids (e.g. `60° / 180° / 300°` baseline): **mean SFace cosine `0.715`** with clean bilateral symmetry, whereas `±90°` hard-profile grids dropped to **mean SFace cosine `0.467`** and collapsed asymmetrically on the second profile (`+35°` / `+72°` instead of `+90°`).
  - Pre-compositing via `canvas_compose` prevents verbatim anchor echo and enforces uniform neutral-grey framing across all four quadrants.
- **3-Panel Horizontal Stripe Refiner (`templates/scaffolds/multiview_grid.md`):** For a single view exhibiting yaw lock (`ncc > 0.88` against the anchor), compute the target `frame_idx` via the *a ritroso* angle formula, extract the proxy frame with `video_extract_frames(..., frame=<frame_idx>, output_dir="tmp")`, assemble a `3×1` strip (`Panel 1 = Identity Anchor`, `Panel 2 = 3D Proxy`, `Panel 3 = Empty Grey`) via `canvas_compose(cols=3, rows=1, background="grey")`, render with `render_image_comfyui_flux3`, and slice Panel 3 with `canvas_slice(cols=3, rows=1, views=",,<target_view>", name=...)`.

### LTX-2.5 Two-Pass Samplers, Resolution/Frame Cadence & 360° Turntable Calibration
- **Calibrated Samplers (`a2v_ltx_2.5.json` & `keyframes_ltx_2.5.json`):** Both local LTX-2.5 workflows pair **Pass 1 = `euler_ancestral`** (`398:352`, half-res latent motion synthesis) with **Pass 2 = `euler`** (`398:341`, 2× `LTXVLatentUpsampler` full-resolution detail refinement).
- **Two-Pass Draft-Then-Master Flow (`two_pass: bool = True`):** Both `render_video_comfyui_ltx25_a2v` and `render_video_comfyui_ltx25_keyframes` support `two_pass=False` to run Pass 1 half-res only — `two_pass=False` prunes Pass 2 and `LTXVLatentUpsampler` nodes (`edit_ltx25_a2v_workflow` / `edit_ltx25_keyframes_workflow` in `mcp_core/edit_comfyui_workflow.py`), wiring `VAEDecodeTiled` (`398:374`) and `LTXVAudioVAEDecode` (`398:358`) directly to Pass 1 outputs (while `a2v_ltx_2.5.json` routes `0` vs `1` ref via switch `398:363`) and recording `params.two_pass` in `.seed`. Validate motion direction, pacing, and anatomy on a fast `two_pass=False` draft before rendering the full-resolution `two_pass=True` master.
- **Spatial & Temporal Multiples:** Enforce `32 px` multiples on width/height (native `(round(a / 32) * 32) / 2` half-res rounding in `398:353`/`398:355`) and VAE `8k+1` frame counts via `duration * frame_rate + 1` (`398:378`, e.g., `5s @ 24fps = 121` frames, `8s @ 24fps = 193` frames).
- **Direct 50%-Grey Studio Plates vs Normalized Staging (`image_transform` + `image_compose`):** Pass uniform 50%-grey studio renders (`wip/char_*` / `wip/prop_*`) directly to `render_video_comfyui_ltx25_keyframes` to avoid `rembg` edge aliasing. When RGBA cutouts (`stk_*`) differ in scale or framing, measure exact alpha silhouette bounds with `analyze_image`, normalize crop and subject height in RGBA via `image_transform(crop_box=..., target_height=...)` (symbolic `@primary[+margin%]` on RGBA cutouts, or explicit `'l,t,r,b'` coordinates on opaque RGB crops), then place onto a shared neutral grey canvas in `tmp/` via `image_compose(destination_path="tmp/...", background="grey", width=..., height=..., ground_y=...)`. In `768×1280` body calibrations, ~80% subject height and a ~90% `ground_y` baseline lock cranial vertex height at `0.17–0.18` of frame height and align foot baselines across angles.
- **Calibrated 8s Turntable Cadence (`CHARACTER_TURNTABLE`, `PROP_TURNTABLE`, `templates/scaffolds/turntable.md`):**
  - Default turnaround cadence is **`duration=8`** at **`frame_rate=24`** (`192` intervals / `193` frames with closing loop frame `f0192 == f0000`, **`1.875°/frame`**).
  - **Opposite-Pair Yaw-Lock QA (`compare_images`):** After slicing a 4-diagonal grid (especially for props where `analyze_pose` does not apply), check `compare_images` on `(*_front_l, *_front_r)` and `(*_rear_l, *_rear_r)` — `ncc > 0.88` indicates duplicated/yaw-locked opposite angles to refine before `recipe-turntable`.
  - **Standard 4-Station Diagonal Cadence** (`start_deg=45.0`, `angles=[45, 135, 225, 315]`, `90°` arcs → **`[0, 48, 96, 144]`**, auto-closing onto `f0192`, sliced from `recipe-multiview-grid`):
    - `CHARACTER_TURNTABLE` (`768×1280` body, or `1024×1024` face): `['body_front_l', 'body_rear_l', 'body_rear_r', 'body_front_r']`
    - `PROP_TURNTABLE` (`1024×1024`): `['front_l', 'rear_l', 'rear_r', 'front_r']`
  - Custom external turnaround sets require a geometric minimum of `>= 3` clockwise stations (`3..7` with `loop=True`, max 8 guide slots).
  - Pass the pure `templates/scaffolds/turntable.md` prompt verbatim (optionally appending sparse secondary cloth/hair motion only; never add camera moves or contradictory gaze cues).
- **Closing Guide Strength Calibration & Pacing Tuning (`strengths=None`):**
  - With `loop=True`, `render_video_comfyui_ltx25_keyframes` defaults to `[1.0, 0.65, ..., 0.65, 0.85]` (reducing closing strength from `1.0` to `0.85` mitigates cross-fade/tail freeze vs `1.0`); with `loop=False` (open shots), defaults pin `[1.0, 0.65, ..., 0.65, 1.0]`.
  - When a subject or asymmetric station spacing still shows pacing drag on draft QA: lower closing strength (`0.50–0.70`) for tail freeze, lower mid strengths (`0.55`) for station lingering or duplicate frames, keep start `>= 0.85` to avoid seam pops, and if an angular gap exceeds `~130°`, add a 4th pacing station (e.g. `0°` front) to break the long arc.
- ***A Ritroso* Measured-Angle Timing & N-Station VRAM Budget:** Measure actual station angles with `analyze_pose` (`angles.estimated_turntable_deg`) and anchor **`start_deg = measured_deg(references[0])`** so `references[0]` always pins to `frame_positions[0] = 0` and loop closure `f{intervals:04d}` matches `f0000` verbatim:
  - Forward (degree → frame): `frame_idx = round(((measured_deg - start_deg) % 360.0) / (360.0 / intervals))`
  - Inverse (frame → degree): `deg = (start_deg + frame_idx * (360.0 / intervals)) % 360.0`
  - `_MAX_KEYFRAMES = 8` caps total guide slots at `8` (`2..8` open keyframes with `loop=False`, or **`3..7` strictly increasing clockwise station plates** with `loop=True` and `>= 18°` adjacent spacing — **`>= 3` stations** is the geometric minimum for an unambiguous 360° turntable, with **4 equispaced diagonal stations** `[0, 48, 96, 144]` as default). Because each `LTXVAddGuide` adds spatial-temporal latent tokens across both passes, **3–4 unique stations (`4–5` guide slots including closure)** is the sweet spot on 8 GB VRAM GPUs; reserve `5–7` unique stations for asymmetric subjects on `>= 16–24 GB` VRAM.
- **Framing Alignment Across Plates:** For full-body plates, check `landmarks.nose_y`, `landmarks.feet_y`, and `landmarks.body_span_y` (`analyze_pose`), plus exact RGBA alpha silhouette crown headroom `subject_bounds.normalized.top_margin`, `subject_bounds.normalized.height_ratio`, and bottom baseline `subject_bounds.box_dict.ymax` from `analyze_image` on transparent `stk_*` cutouts (opaque RGB plates return `subject_bounds: null`, `boxes_source: "none"`, `objects_count: 0`). For close-up portraits, align eye horizon using `landmarks.eye_line_y` (or `landmarks.nose_y` / `landmarks.shoulder_y` on rear plates where `yunet_faces == 0` suppresses `eye_line_y` to `None`) from `analyze_pose`, and crown headroom via `subject_bounds.normalized.top_margin` on RGBA cutouts from `analyze_image`.
- **Final Seamless Loop Trim (`193 → 192` frames):** After cadence and tail-frame QA (`analyze_video`, `video_conform(mode="strip")`, optional late-frame `video_extract_frames` + `analyze_pose`), drop the duplicate closing frame via `video_conform(mode="encode", trim_last=True)` for seamless playback looping.

### 8b. Local MiniMax H3 Video (`a2v_minimax_h3.json` & `keyframes_minimax_h3.json`)

- **Calibrated Local Stack (RTX 3070 8 GB / 32 GB RAM):** `minimax_h3_fl2va_pruned_fp8_scaled.safetensors` + `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` + `minimax_h3_video_vae_fp16` (`4.85 GB`) + `minimax_h3_audio_vae_fp32` + `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (`res_multistep` + `simple`, 8 steps Pass 1), guarded by `MiniMaxChunkFeedForward(chunks=2, seq_threshold=4096)`, `MiniMaxLowVRAMAttention(head_chunks=4)`, and `MiniMaxH3SigmaShift(shift_video=12.0, shift_audio=3.0)`. Pass 2 upscales the Pass 1 video latent via `MinimaxH3LatentUpscaler3D` (`mode="target dimensions"`, `align=32`, `enable_temporal_chunking=True`, `force_unload=True`, `precision="fp16"`) and refines at target resolution with 4-step `ManualSigmas("0.9035, 0.8000, 0.6316, 0.3158, 0.0000")`.
- **Native `17k+5` Frame Grid:** MiniMax H3 snaps `duration * frame_rate` upward to `17k + 5` (`align_minimax_frames`, e.g., `3s → 73f`, `5s → 124f`, `8s → 192f` exact at `24 fps`).
- **Two-Pass Modes & 8 GB VRAM Cohabitation (`two_pass: bool = True`):**
  - **`two_pass=True` (Standalone / Remote Orchestrator / ≥12 GB VRAM):** Full 2-pass cinema master (`1280×704`, `124f` parallel 2-ref R2V measured `9m53s`, `dupes=0`, `spike=1.85`, `peak_VRAM 7,275 MiB`, `peak_RAM 28.3 GB`). Do **not** run `two_pass=True` simultaneously with a ~4.8 GB local LLM on an 8 GB GPU (~2.4 GB left triggers PCIe spill >25 min on Pass 2 step 1).
  - **`two_pass=False` (Fast HD & Local LLM Cohabitation):** Keeps Pass 1 half-res + `MinimaxH3LatentUpscaler3D` (`27`, `8s`) wired directly into `VAEDecode` while pruning Pass 2 DiT nodes (`60, 25, 28, 29, 30, 31` plus `mmg*b` guide nodes via `edit_minimax_a2v_workflow` / `edit_minimax_keyframes_workflow`). Verified with Qwen4 awake (`4.8 GB` VRAM) + ComfyUI `run_lowVRAM.bat` (`--vram-headroom 0.5 --cache-ram 6`): full **`1280×704`, `124f`** in **`4m37s`** (`dupes=0`, `spike=2.05`, `peak_VRAM 7,467 MiB`, `peak_RAM 29.1 GB`, clean `/free` back to `20.1 GB`, Qwen4 KV-cache 100% preserved).
- **Empirical Role Split vs LTX-2.5:**
  - **Parallel Multi-Ref (`a2v_minimax_h3`, `1..9` `<Picture 1..N>`):** Class-A local R2V identity + location fidelity (`dupes=0`, `spike=1.85`), covering multi-reference synthesis that LTX-2.5 (`0..1` ref) does not offer.
  - **Pure 2-Station First+Last (`keyframes_minimax_h3`):** Native `MiniMaxH3ImageToVideo(first_frame, last_frame)` delivers smooth, cut-free transitions (`dupes=0`, `spike=1.76` on aerial drone; `spikes=[]`, `mad_max=4.12` on 90° character turns) with sharper detail than LTX-2.5.
  - **Multi-Station 360° Continuous Loops (4+ stations):** `MiniMaxH3AddGuide` re-injects condition tokens at hard `100%` weight (`img_update=False`, no continuous `strength` float); combined with H3's multi-shot cinema prior, intermediate anchors can trigger a hard jump cut (observed at `f143 → f144`, `MAD=25.66`, persisting even with `ConditioningSetTimestepRange` release at `0.55`/`0.40`). Keep `render_video_comfyui_ltx25_keyframes` as the primary engine for 4-station continuous 360° turntables.
- **MiniMax H3 Prompting Discipline (`templates/MiniMaxH3_promptEnhancer.md`, target `"minimaxh3"`):** Follow the official three-field structure (`integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`), assign each `<Picture N>` one clear role, specify `"single continuous uninterrupted shot"` when cuts are unwanted, and **never over-describe fine facial/eye/garment details already visible in `<Picture N>`** (redundant prose pushes features toward caricature).

---

## 9. Pose Telemetry (`analyze_pose`), Continuous Compass & Read-Only Inspection

All pose and turntable tools share the top-down clockwise compass (camera at 6 o'clock = `0°`, clockwise `+Δθ`): `0° = Front`, `45° = Front 3/4 Left` (`-45°`), `60° = 3/4 Left` (signed pose yaw `-60°`), `90° = Left Profile` (`-90°`), `135° = Rear 3/4 Left` (`-135°`), `180° = Back` (`±180°`), `225° = Rear 3/4 Right` (`+135°`), `270° = Right Profile` (`+90°`), `300° = 3/4 Right` (`+60°`), `315° = Front 3/4 Right` (`+45°`).
- **Continuous Compass & Damped Yaw (`calc_damped_yaw`, `yaw_to_turntable_deg`):** For each visible symmetrical landmark pair (`visibility >= VISIBILITY_THRESHOLD = 0.35`), `calc_damped_yaw` computes `atan2((p_left.z - p_right.z) * z_scale, p_left.x - p_right.x)` with `DEFAULT_Z_SCALE = 0.65`, and `yaw_to_turntable_deg` maps signed yaw to continuous `[0.0, 360.0)` via `round((360.0 - yaw) % 360.0, 1)` (wrapping `>= 360.0` to `0.0`). There is **zero `180°` clamping**, so intermediate rear angles (`135°`, `225°`, etc.) remain continuous for *a ritroso* turntable frame placement.
- **Pure-Measurement Schema (`evaluate_landmark_pose`, `analyze_pose`):** Following "tools measure, agent decides", `analyze_pose` emits raw measurements without discrete classification labels or heuristic weights — the orchestrator evaluates orientation and framing directly from the returned measurements:
  - `yunet_faces: int | None` from `detect_faces_count(rgb_np)` (`0, 1, 2, ...`, or `None` when either image dimension is `< 100 px` or YuNet fails — never fabricates a truthy value).
  - `landmarks`: `{nose_y, nose_visibility, eye_line_y, shoulder_y, hip_y, feet_y, body_span_y}` (normalized `[0..1]` y-coordinates filtered at `visibility >= 0.35`; `eye_line_y` is suppressed to `None` when `yunet_faces == 0` to prevent MediaPipe hair-mass hallucinations on rear views, while remaining measured when `yunet_faces is None`; `body_span_y = feet_y - nose_y`).
  - `angles`: `{z_scale, shoulder_yaw_degrees, hip_yaw_degrees, head_yaw_degrees, shoulder_turntable_deg, hip_turntable_deg, head_turntable_deg, pitch_deg, estimated_turntable_deg, turntable_source}`. When hips are visible (`hip_turntable_deg is not None`), `turntable_source` selects `"shoulders"` → `"hips"` → `"head"`; on close-ups without visible hips, it selects `"head"` → `"shoulders"` (`None` if no pair is visible). Multi-subject images expose subject `0` at top level and all detected subjects under `poses`.
- **Sidecar QA Persistence vs Read-Only Probes:** `analyze_pose`, `analyze_image`, `analyze_video`, and `compare_faces` never create new sidecars or touch `input/`/`tmp/`, while automatically merging lightweight scalar `qa.{pose,image,video,faces}` verdicts into already-existing `wip/*.seed` sidecars (cleared on re-render via `reset_qa=True`). `analyze_image` computes photographic telemetry (`sharpness`, `mean_brightness`, `contrast`) plus exact RGBA alpha `subject_bounds` via `measure_alpha_boxes` (`boxes_source: "alpha_mask"` on transparent RGBA; `subject_bounds: null`, `boxes_source: "none"`, `objects_count: 0` on opaque RGB/grayscale). Mutating image tools (`comfyui_engine`, `canvas_compose`, `canvas_slice`, `render_image_comfyui_removebg`, `image_compose`, `image_transform`) record `width`/`height` in output `.seed` sidecars without writing `bulk.boxes`, and `render_image_comfyui_removebg` never mutates the source `.seed`.

---

## 10. Video Cadence Diagnostics (`analyze_video`) & Broadcast BT.709 Conform (`video_conform`)

- **FPS-Dynamic Cadence & Unconditional Loop Closure (`analyze_video`):** `analyze_sequence_cadence` scans inter-frame phase-correlation steps and MAD with an fps-adaptive sliding window (`trend_window=0` → `max(3, round(fps))`) to report `motion_spike_peak`, `gap_count`, `gap_events` (contiguous burst count), `gap_frames` (`ratio > 1.6` and `step > 0.4`), `gap_spacings`, `phase_mod_fps_peak` (`cycle = max(2, round(fps))`), and adjacent `duplicate_frames` (`mad < 0.15`). For every clip with `> 1` frame, `analyze_video` unconditionally computes `loop_closure: {seam_ncc, closure_mad, closure_step_px}` comparing the final frame against frame `0`.
- **Orthogonal Explicit-Mode Conform (`video_conform`):** Uses lightweight `probe_video_info` with zero internal cadence heuristics and executes strictly one of four explicit modes (`remux`, `encode`, `interpolate`, `strip`), preserving `source_fps` (`target_fps=0`) and source colorimetry (`color_matrix=""`) by default and persisting probed output metadata + applied flags (`mode`, `frames`, `fps`, `width`, `height`, `color_matrix`, `trim_last`, `reversed`, `flipped`) to `wip/vid_*.seed`:
  - **`remux`:** Lossless stream copy (`-c:v copy`), optionally pinning BT.709 metadata.
  - **`encode`:** `libx264` (`-crf 18 -preset slow`) applying optional `reverse` (reversing embedded audio via `-af areverse -shortest`), `trim_last` (`N+1 -> N` loop closure cut applied after `reverse` via `trim=end_frame={total_frames - 1},setpts=PTS-STARTPTS`, clamping audio with `-shortest`), `flip` (`h`/`v`/`hv`), `target_fps`, and `color_matrix="bt709"`.
  - **`interpolate`:** Motion-compensated synthesis (`minterpolate=mi_mode=mci:mc_mode=obmc:me_mode=bidir:me=umh:mb_size=16:search_param=32`) with optional `reverse` (with `-af areverse -shortest`), `flip`, `target_fps`, and `color_matrix="bt709"`. Rejects `trim_last=True` so interpolation operates on the full clip before a separate `mode="encode", trim_last=True` pass, preventing frame double-drops (`193 → 192 → 191`).
  - **`strip`:** Single-pass ffmpeg equidistant horizontal contact strip PNG (`strip_count=8`).
- **Broadcast Color Matrix Accuracy (`color_matrix="bt709"`):** Default `ffmpeg` RGB-to-YUV conversion falls back to BT.601 coefficients, producing a `+8.5`-level luma shift on saturated primaries. Requesting `color_matrix="bt709"` applies `scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709` with explicit BT.709 container tags (`-color_primaries bt709 -color_trc bt709 -colorspace bt709`, or `h264_metadata` bitstream pinning on `remux`), keeping luma delta within `±0.4` levels.

---

## 11. FLUX 3 Klein Latent-Space Inpainting (`render_image_comfyui_inpaint`)

Measured on ComfyUI `0.47.0` (`NVIDIA GeForce RTX 3070`) with `workflows/inpaint_flux3.json` (`use_distilled=True`, `steps=16`, `cfg=1.0`, `denoise=1.0`, `feather_px=16`, `seed=42`) on the `1024×1024` ballroom plate (`char_edwige_ballroom.png`):

| Case | `mask_box` (`l,t,r,b`) | Coverage | `references` | Time | Output Size | Outside-Mask Diff (`mask==0`) | Quality / Metric |
|---|---|---:|---|---:|---|---|---|
| **T9 Object Swap (emerald satin bow)** | `435,295,710,790` | `12.8%` | `""` (latent-masked only) | `45.74s` | `1024×1024` | `913,987 px`, `max=0`, `mean=0.0` | Seamless chandelier sheen & lace continuity; tiny original pink tail corner peeking at bottom-right confirms strict mask boundary |
| **T7 Ref-Guided Face Swap (`Elena.jpg`)** | `472,91,661,325` | `4.1%` | `"input/Elena.jpg"` | `45.72s` | `1024×1024` | `1,005,192 px`, `max=0`, `mean=0.0` | SFace cosine `0.1836 → 0.347`; face box `141×186 → 138×184` (no scale drift, seamless hairline/neck blend) |

- **Design Verification (v2 — `#808080` Masked Base Context):** On Rectified Flow (`FLUX 3`) at `denoise=1.0`, the noisy latent is near-pure noise at `t ≈ 1.0` even outside the mask; without an un-noised context reference, close-up identity refs (`Lila.jpg`) dominated scale/composition and dragged eye-line down `+86 px`. Feeding the `#808080` masked base image natively into `ReferenceMultiLatent` as `images.image0` (`EmptyImage` + `ImageCompositeMasked`, zero extra upload; optional caller `references` shifted to `image1..N`) solved both scale and identity simultaneously:
  - **C2 Lila face A/B/C/D (`mask_box=391,83,646,423`, base `SFace=0.0672`, `eye_y=225.6`):**
    - `denoise=1.0`, no context ref (`v1`): `SFace=0.7395`, severe scale/framing drop (`+86 px`) and blonde-curl bleed.
    - `denoise=0.75`, no context ref (`Test B`): `SFace=0.6000`, `eye_y=228.9` (`Δy +3.3 px`), weakened likeness.
    - Full unmasked base as `image0` + `Lila.jpg` as `image1` (`Test D`): `SFace=0.0719` (copies old face; proves masked hole is mandatory).
    - **`#808080` masked base as `image0` + `Lila.jpg` as `image1` (`Test C`, `denoise=1.0`):** `SFace=0.7871`, `eye_y=228.8` (`Δy +3.2 px`), `interpupil=105.1 px` (base `94.8 px`), original hair/chin/chandelier lighting intact.
  - **C2 Bow swap (`references=""`, `mask_box=340,390,700,910`):** emerald satin bow rendered seamlessly in `45.4s` with `#808080` masked-base context alone.
- **Mask Polarity & VAE Alignment:** `ImageCompositeMasked(destination=base, source=decoded, mask=mask)` guarantees strictly `0` diff where `mask == 0` with no `InvertMask`. Non-16-px dimensions are edge-replicated / zero-padded up to `ceil16` before upload and cropped back to exact native `(orig_w, orig_h)` after download.
