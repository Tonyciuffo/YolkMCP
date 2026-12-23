# Third-Party Notices

This file lists third-party open-source dependencies used by `yolkmcp` and
`yolkmcp-studio`. YolkMCP does **not** bundle or redistribute external AI model
weights or external CLI binaries.

## `yolkmcp` (Core — Apache-2.0)
| Package | License |
| --- | --- |
| `mcp` | MIT |
| `PyYAML` | MIT |

## `yolkmcp-studio` (Optional Extras — Elastic License 2.0)
| Package | Extra(s) | License |
| --- | --- | --- |
| `pillow` | `media2d`, `comfyui`, `cloud`, `video`, `vision`, `docs` | MIT-CMU |
| `numpy` | `media2d`, `comfyui`, `video`, `vision` | BSD-3-Clause |
| `opencv-python` | `media2d`, `comfyui`, `video`, `vision` | Apache-2.0 |
| `mediapipe` | `vision` | Apache-2.0 |
| `xhtml2pdf` | `docs` | Apache-2.0 |
| `pypdfium2` | `docs` | BSD-3-Clause / Apache-2.0 |
| `reportlab` *(transitive of xhtml2pdf)* | `docs` | BSD |
| `pypdf` *(transitive of xhtml2pdf)* | `docs` | BSD-3-Clause |
| `html5lib` *(transitive of xhtml2pdf)* | `docs` | MIT |
| `lxml`, `cssselect2`, `tinycss2` *(transitive)* | `docs` | BSD |
| `svglib`, `python-bidi` *(transitive dynamic deps of xhtml2pdf)* | `docs` | LGPL-3.0 / LGPL |
| `certifi` *(transitive HTTP trust bundle)* | network | MPL-2.0 |

## External Binaries & Runtime Model Weights (Not Bundled)
- **`ffmpeg` / `ffprobe`:** Invoked externally via `subprocess` when installed on `PATH`; not bundled or statically linked.
- **Vision weights (downloaded on demand to OS cache):** OpenCV Zoo `YuNet` / `SFace` and MediaPipe `PoseLandmarker` remain governed by their upstream model licenses.
- **Generative models & cloud backends:** ComfyUI checkpoints (e.g., FLUX 3, Krea2, LTX-2.5, MiniMax H3, rembg) and external APIs (AtlasCloud, Higgsfield) are supplied separately by the user and governed by their respective provider/model terms.
