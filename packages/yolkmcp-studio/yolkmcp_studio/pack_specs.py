"""PackSpec descriptors exposed to YolkMCP via `yolkmcp.packs` entry points."""
from __future__ import annotations

from yolkmcp.pack_registry import PackSpec
from yolkmcp_studio import STUDIO_DATA_DIR

MEDIA2D_PACK = PackSpec(
    name="media2d",
    description="Deterministic 2D canvas grids, RGBA transforms, compositing, and image telemetry.",
    modules=(
        "yolkmcp_studio.packs.media2d.canvas_compose",
        "yolkmcp_studio.packs.media2d.canvas_slice",
        "yolkmcp_studio.packs.media2d.image_transform",
        "yolkmcp_studio.packs.media2d.image_compose",
        "yolkmcp_studio.packs.media2d.analyze_image",
        "yolkmcp_studio.packs.media2d.compare_images",
    ),
    requires=("PIL", "numpy", "cv2"),
    extra="media2d",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

COMFYUI_PACK = PackSpec(
    name="comfyui",
    description="Local ComfyUI image/inpaint/removebg/video rendering and engine diagnostics.",
    modules=(
        "yolkmcp_studio.packs.comfyui.comfyui_status",
        "yolkmcp_studio.packs.comfyui.comfyui_history",
        "yolkmcp_studio.packs.comfyui.comfyui_image_render",
        "yolkmcp_studio.packs.comfyui.comfyui_inpaint",
        "yolkmcp_studio.packs.comfyui.comfyui_removebg",
        "yolkmcp_studio.packs.comfyui.comfyui_video_render",
    ),
    requires=("PIL", "numpy", "cv2"),
    extra="comfyui",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

CLOUD_PACK = PackSpec(
    name="cloud",
    description="Cloud video generation and status for AtlasCloud and Higgsfield.",
    modules=(
        "yolkmcp_studio.packs.cloud.cloud_status",
        "yolkmcp_studio.packs.cloud.cloud_video_render",
    ),
    requires=("PIL",),
    extra="cloud",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

VIDEO_PACK = PackSpec(
    name="video",
    description="Deterministic video cadence analysis, ffmpeg stream conform, and frame extraction.",
    modules=(
        "yolkmcp_studio.packs.video.analyze_video",
        "yolkmcp_studio.packs.video.video_conform",
        "yolkmcp_studio.packs.video.video_extract_frames",
    ),
    requires=("cv2", "numpy", "PIL"),
    extra="video",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

VISION_PACK = PackSpec(
    name="vision",
    description="Biometric face comparison (YuNet/SFace) and MediaPipe pose telemetry.",
    modules=(
        "yolkmcp_studio.packs.vision.compare_faces",
        "yolkmcp_studio.packs.vision.analyze_pose",
    ),
    requires=("cv2", "numpy", "PIL", "mediapipe"),
    extra="vision",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

DOCS_PACK = PackSpec(
    name="docs",
    description="Markdown sheet/storyboard templates, HTML pagination, and PDF export/inspection.",
    modules=(
        "yolkmcp_studio.packs.docs.doc_md_template",
        "yolkmcp_studio.packs.docs.doc_md_to_html",
        "yolkmcp_studio.packs.docs.doc_html_to_pdf",
        "yolkmcp_studio.packs.docs.doc_rasterize_pdf",
        "yolkmcp_studio.packs.docs.analyze_pdf",
    ),
    requires=("PIL", "xhtml2pdf", "pypdfium2"),
    extra="docs",
    builtin=False,
    data_dir=STUDIO_DATA_DIR,
    install_package="yolkmcp-studio",
)

STUDIO_PACKS: dict[str, PackSpec] = {
    "media2d": MEDIA2D_PACK,
    "comfyui": COMFYUI_PACK,
    "cloud": CLOUD_PACK,
    "video": VIDEO_PACK,
    "vision": VISION_PACK,
    "docs": DOCS_PACK,
}
