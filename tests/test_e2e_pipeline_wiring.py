"""Full-chain end-to-end integration test for the V4.1 character asset pipeline.

Validates the full lifecycle in a single cohesive test:
- Phase 1: doc_md_template sheet initialization and prompt compilation SSoT
- Phase 2A: 2x2 Face & Body turnaround grids via FLUX 3 Klein (explicit linear prompt & dims)
  and explicit CSV canvas_slice, plus 3x1 stripe refiner
- Phase 2B: read-only pose measurement (analyze_pose), alpha stickers (stk_*), station plate transform + compose,
  and 120-degree LTX-2.5 turntable video (explicit linear prompt) with strip, extract, analyze, and conform
- Phase 3: Deliverable compilation (MD -> HTML -> PDF -> telemetry inspection -> rasterization)
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from yolkmcp_studio.core import comfyui_client, comfyui_engine
from yolkmcp_studio.core.asset_registry import CHARACTER_STUDY_VIEWS, CHARACTER_TURNTABLE, TEMPLATE_PROMPT_SLOT
from yolkmcp.core.io_manager import get_sidecar_bulk, read_seed_sidecar, write_seed_sidecar_json
from yolkmcp_studio.packs.docs.analyze_pdf import analyze_pdf
from yolkmcp_studio.packs.vision.analyze_pose import analyze_pose
from yolkmcp_studio.packs.video.analyze_video import analyze_video
from yolkmcp_studio.packs.media2d.canvas_compose import canvas_compose
from yolkmcp_studio.packs.media2d.canvas_slice import canvas_slice
from yolkmcp_studio.packs.comfyui.comfyui_image_render import render_image_comfyui_flux3
from yolkmcp_studio.packs.comfyui.comfyui_removebg import render_image_comfyui_removebg
from yolkmcp_studio.packs.comfyui.comfyui_video_render import render_video_comfyui_ltx25_keyframes
from yolkmcp_studio.packs.docs.doc_html_to_pdf import doc_html_to_pdf
from yolkmcp_studio.packs.docs.doc_md_template import doc_md_template
from yolkmcp_studio.packs.docs.doc_md_to_html import doc_md_to_html
from yolkmcp_studio.packs.docs.doc_rasterize_pdf import doc_rasterize_pdf
from yolkmcp_studio.packs.media2d.image_compose import image_compose
from yolkmcp_studio.packs.media2d.image_transform import image_transform
from yolkmcp_studio.packs.video.video_conform import video_conform
from yolkmcp_studio.packs.video.video_extract_frames import video_extract_frames


class FakeLandmark:
    def __init__(self, x: float = 0.5, y: float = 0.5, z: float = 0.0, visibility: float = 0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def _make_fake_pose_landmarks():
    lms = [FakeLandmark() for _ in range(33)]
    lms[0] = FakeLandmark(x=0.5, y=0.1, z=0.0, visibility=0.9)   # nose
    lms[7] = FakeLandmark(x=0.45, y=0.1, z=0.05, visibility=0.9)  # l_ear
    lms[8] = FakeLandmark(x=0.55, y=0.1, z=-0.05, visibility=0.9) # r_ear
    lms[11] = FakeLandmark(x=0.4, y=0.25, z=0.05, visibility=0.9) # l_sh
    lms[12] = FakeLandmark(x=0.6, y=0.25, z=-0.05, visibility=0.9)# r_sh
    lms[23] = FakeLandmark(x=0.45, y=0.5, z=0.0, visibility=0.9)  # l_hip
    lms[24] = FakeLandmark(x=0.55, y=0.5, z=0.0, visibility=0.9)  # r_hip
    lms[27] = FakeLandmark(x=0.45, y=0.85, z=0.0, visibility=0.9) # l_ankle
    lms[28] = FakeLandmark(x=0.55, y=0.85, z=0.0, visibility=0.9) # r_ankle
    lms[31] = FakeLandmark(x=0.45, y=0.9, z=0.0, visibility=0.9)  # l_foot
    lms[32] = FakeLandmark(x=0.55, y=0.9, z=0.0, visibility=0.9)  # r_foot
    return lms


class FakePoseDetectionResult:
    pose_landmarks = [_make_fake_pose_landmarks()]


class FakePoseDetector:
    def detect(self, mp_image):
        return FakePoseDetectionResult()


def test_character_pipeline_full_chain_wiring(tmp_path, monkeypatch):
    """End-to-end integration test verifying complete V4.1 linear character pipeline wiring."""
    project_root = str(tmp_path)

    # ---------------------------------------------------------
    # ComfyUI and MediaPipe Mocks
    # ---------------------------------------------------------
    monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
    monkeypatch.setattr(comfyui_client, "upload_image", lambda path: Path(path).name)
    monkeypatch.setattr(comfyui_client, "free_memory", lambda *args, **kwargs: True)

    captured_workflows: dict[str, dict] = {}

    def fake_execute_comfy_workflow(workflow, destination_path, seed=None, asset_type="image", tool="", metadata=None):
        dest = Path(destination_path)
        captured_workflows[dest.name] = workflow
        dest.parent.mkdir(parents=True, exist_ok=True)
        actual_seed = seed or 987654

        if dest.suffix.lower() == ".png":
            if dest.name.startswith("stk_"):
                im = Image.new("RGBA", (768, 1280), (0, 0, 0, 0))
                center = Image.new("RGBA", (400, 800), (140, 160, 200, 255))
                im.paste(center, (184, 240))
                im.save(dest)
            elif "face_grid" in dest.name:
                im = Image.new("RGB", (2048, 2048), (128, 128, 128))
                im.save(dest)
            elif "body_grid" in dest.name:
                im = Image.new("RGB", (1536, 2560), (128, 128, 128))
                im.save(dest)
            else:
                im = Image.new("RGB", (1024, 1024), (128, 128, 128))
                im.save(dest)
            write_seed_sidecar_json(dest, seed=actual_seed, engine="comfyui", tool=tool, extra=metadata)
            return f"Image saved to: {destination_path}\nSeed: {actual_seed}"

        elif dest.suffix.lower() == ".mp4":
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(str(dest), fourcc, 24.0, (768, 1280))
            for i in range(24):
                frame = np.full((1280, 768, 3), 128, dtype=np.uint8)
                x0 = 200 + (i % 23) * 10 if i < 23 else 200
                cv2.rectangle(frame, (x0, 400), (x0 + 120, 800), (220, 140, 60), -1)
                out.write(frame)
            out.release()
            write_seed_sidecar_json(dest, seed=actual_seed, engine="comfyui", tool=tool, extra=metadata)
            return f"Video saved to: {destination_path}\nSeed: {actual_seed}"

        return f"Completed: {destination_path}"

    monkeypatch.setattr(comfyui_engine, "execute_comfy_workflow", fake_execute_comfy_workflow)
    import yolkmcp_studio.packs.comfyui.comfyui_image_render as cir
    import yolkmcp_studio.packs.comfyui.comfyui_video_render as cvr
    import yolkmcp_studio.packs.comfyui.comfyui_removebg as trb
    monkeypatch.setattr(cir, "execute_comfy_workflow", fake_execute_comfy_workflow)
    monkeypatch.setattr(cvr, "execute_comfy_workflow", fake_execute_comfy_workflow)
    monkeypatch.setattr(trb.comfyui_engine, "execute_comfy_workflow", fake_execute_comfy_workflow)

    from yolkmcp_studio.core import pose_detector
    monkeypatch.setattr(pose_detector, "get_pose_detector", lambda: FakePoseDetector())
    monkeypatch.setattr(pose_detector, "detect_faces_count", lambda img: 1)

    # ---------------------------------------------------------
    # 1. Phase 1 — Sheet Initialization via doc_md_template
    # ---------------------------------------------------------
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    ref_anchor = input_dir / "pilot_ref.png"
    Image.new("RGB", (1024, 1024), (210, 130, 70)).save(ref_anchor)

    init_payload = json.loads(
        doc_md_template(
            asset_type="char",
            name="pilot",
            reference_image="input/pilot_ref.png",
            project_root=project_root,
        )
    )
    assert init_payload["status"] == "success"
    assert init_payload["sheet_path"] == "wip/char_pilot_sheet.md"
    assert init_payload["sheet_existed"] is False
    assert init_payload["anchor_view"] == "face_front_l"
    assert init_payload["subject_view"] == "body_front_l"
    assert [v["view"] for v in init_payload["study_views"]] == CHARACTER_STUDY_VIEWS
    assert init_payload["turntable"]["duration"] == 8
    assert init_payload["turntable"]["frame_rate"] == 24
    assert init_payload["turntable"]["start_deg"] == 45.0
    assert init_payload["turntable"]["angles"] == [45, 135, 225, 315]

    sheet_md = tmp_path / "wip" / "char_pilot_sheet.md"
    assert sheet_md.is_file()
    md_content = sheet_md.read_text(encoding="utf-8")
    assert "# pilot" in md_content
    assert "- **Name:** pilot" in md_content
    assert "- **Reference Image:** input/pilot_ref.png" in md_content
    assert TEMPLATE_PROMPT_SLOT in md_content

    view_prompts = {
        "Expressive close-up portrait": "Editorial portrait of futuristic pilot, focused smirk, 85mm lens",
        "Full-body hero pose": "Full-length hero stance of futuristic pilot gripping helmet, 50mm lens",
        "Outfit and equipment detail": "Macro detail of flight suit patch, brushed titanium buckle, oxygen conduit",
        "Face 3/4 left studio anchor": "Futuristic pilot portrait, eye level, 45 deg angle, neon visor, flight helmet",
        "Body 3/4 left studio anchor": "Full figure standing pilot, 45 deg angle, flight suit, altitude boots",
        "Body rear 3/4 right studio reference": "Full figure rear standing pilot, 225 deg angle, flight pack and oxygen harness",
    }
    for bullet_label, prompt_text in view_prompts.items():
        pattern = rf"(-\s+\*\*{re.escape(bullet_label)}:\*\*\s*)([^\n]+)"
        md_content = re.sub(pattern, rf"\g<1>{prompt_text}", md_content)

    sheet_md.write_text(md_content, encoding="utf-8")

    # ---------------------------------------------------------
    # 2. Phase 2A — 2x2 Z-Diagonal Face & Body Grids, Showcase Views, & 3x1 Stripe Refiner
    # ---------------------------------------------------------
    canvas_compose(
        references=["input/pilot_ref.png"],
        destination_path="tmp/char_pilot_face_grid_src.png",
        cols=2,
        rows=2,
        cell_width=1024,
        cell_height=1024,
        project_root=project_root,
    )
    assert (tmp_path / "tmp" / "char_pilot_face_grid_src.png").is_file()

    render_res = render_image_comfyui_flux3(
        prompt="Edit the 2x2 character face turnaround sheet in Z row-major order on neutral 50% grey studio backdrop.",
        name="pilot",
        view="face_grid",
        asset_type="char",
        width=2048,
        height=2048,
        references=["tmp/char_pilot_face_grid_src.png"],
        project_root=project_root,
    )
    assert "Image saved to" in render_res
    face_grid_png = tmp_path / "wip" / "char_pilot_face_grid.png"
    assert face_grid_png.is_file()
    assert (tmp_path / "wip" / "char_pilot_face_grid.seed").is_file()

    slice_res = canvas_slice(
        source_path="wip/char_pilot_face_grid.png",
        views="face_front_l,face_rear_l,face_rear_r,face_front_r",
        project_root=project_root,
    )
    assert "sliced" in slice_res.lower()
    for v in ("face_front_l", "face_rear_l", "face_rear_r", "face_front_r"):
        p = tmp_path / "wip" / f"char_pilot_{v}.png"
        assert p.is_file(), f"Missing sliced view {p}"
        sc = tmp_path / "wip" / f"char_pilot_{v}.seed"
        assert sc.is_file()
        assert read_seed_sidecar(sc)["lineage"]["grid_source"] == "char_pilot_face_grid.png"

    # Body Grid (4-diagonal turnaround study)
    canvas_compose(
        references=["input/pilot_ref.png"],
        destination_path="tmp/char_pilot_body_grid_src.png",
        cols=2,
        rows=2,
        cell_width=768,
        cell_height=1280,
        project_root=project_root,
    )
    render_image_comfyui_flux3(
        prompt="Edit the 2x2 character full-body turnaround sheet in Z row-major order on neutral 50% grey studio backdrop.",
        name="pilot",
        view="body_grid",
        asset_type="char",
        width=1536,
        height=2560,
        references=["tmp/char_pilot_body_grid_src.png"],
        project_root=project_root,
    )
    slice_body_res = canvas_slice(
        source_path="wip/char_pilot_body_grid.png",
        views="body_front_l,body_rear_l,body_rear_r,body_front_r",
        project_root=project_root,
    )
    assert "sliced" in slice_body_res.lower()
    for v in ("body_front_l", "body_rear_l", "body_rear_r", "body_front_r"):
        p = tmp_path / "wip" / f"char_pilot_{v}.png"
        assert p.is_file(), f"Missing sliced body view {p}"
        assert (tmp_path / "wip" / f"char_pilot_{v}.seed").is_file()

    # Editorial showcase views for presentation sheet
    for showcase_view in ("face_expressive", "hero_pose", "gear_detail"):
        sc_res = render_image_comfyui_flux3(
            prompt=f"Editorial {showcase_view} of futuristic pilot.",
            name="pilot",
            view=showcase_view,
            asset_type="char",
            references=["wip/char_pilot_face_front_l.png", "wip/char_pilot_body_front_l.png"],
            project_root=project_root,
        )
        assert "Image saved to" in sc_res
        assert (tmp_path / "wip" / f"char_pilot_{showcase_view}.png").is_file()

    # 3x1 Horizontal Stripe Refiner path
    canvas_compose(
        references=["wip/char_pilot_face_front_l.png", "wip/char_pilot_face_rear_r.png"],
        destination_path="tmp/char_pilot_face_rear_r_stripe_src.png",
        cols=3,
        rows=1,
        cell_width=1024,
        cell_height=1024,
        project_root=project_root,
    )
    stripe_src = tmp_path / "tmp" / "char_pilot_face_rear_r_stripe_src.png"
    assert stripe_src.is_file()

    slice_stripe_res = canvas_slice(
        source_path="tmp/char_pilot_face_rear_r_stripe_src.png",
        name="pilot",
        cols=3,
        rows=1,
        views=",,face_rear_r",
        project_root=project_root,
    )
    assert "face_rear_r" in slice_stripe_res

    # ---------------------------------------------------------
    # 3. Phase 2B — Pose Measurement (read-only), Cutouts, Transform+Compose & Turntable
    # ---------------------------------------------------------
    body_front_l_png = tmp_path / "wip" / "char_pilot_body_front_l.png"
    seed_before_pose = read_seed_sidecar(body_front_l_png)
    assert seed_before_pose is not None

    pose_res_str = analyze_pose(
        source_path="wip/char_pilot_body_front_l.png",
        project_root=project_root,
    )
    pose_data = json.loads(pose_res_str)
    assert pose_data["status"] == "success"
    assert pose_data["landmarks_detected"] is True
    assert pose_data["subjects_detected"] == 1
    assert pose_data["landmarks_count"] == 33
    assert pose_data["yunet_faces"] == 1
    assert pose_data["landmarks"]["nose_y"] == 0.1
    assert pose_data["landmarks"]["feet_y"] == 0.9
    assert pose_data["landmarks"]["body_span_y"] == 0.8
    assert isinstance(pose_data["angles"]["estimated_turntable_deg"], float)
    assert pose_data["angles"]["turntable_source"] == "shoulders"
    assert "weights" not in pose_data
    assert "orientation" not in pose_data
    assert "framing" not in pose_data

    # analyze_pose persists lightweight qa.pose into existing wip/*.seed without bulk.boxes/bulk.pose
    seed_data_body = read_seed_sidecar(body_front_l_png)
    assert seed_data_body["width"] == seed_before_pose["width"] == 768
    assert seed_data_body["height"] == seed_before_pose["height"] == 1280
    assert seed_data_body["resolution"] == "768x1280"
    assert seed_data_body["qa"]["pose"]["estimated_turntable_deg"] == pose_data["angles"]["estimated_turntable_deg"]
    assert get_sidecar_bulk(seed_data_body, "boxes") is None
    assert get_sidecar_bulk(seed_data_body, "pose") is None

    # Cut out transparent studio cutouts (stk_*) for study/turntable plates
    cutout_views = ["face_front_l", "body_front_l", "body_rear_l", "body_rear_r", "body_front_r"]
    for v in cutout_views:
        rem_res = render_image_comfyui_removebg(
            source_path=f"wip/char_pilot_{v}.png",
            name="pilot",
            view=v,
            project_root=project_root,
        )
        assert "Model:" in rem_res
        stk_png = tmp_path / "wip" / f"stk_pilot_{v}.png"
        assert stk_png.is_file()
        with Image.open(stk_png) as stk_im:
            assert stk_im.mode == "RGBA"

    # Verify source .seed was never mutated by removebg, and stk_*.seed records dimensions without bulk.boxes
    seed_after_cutout = read_seed_sidecar(body_front_l_png)
    assert seed_after_cutout == seed_data_body
    stk_seed = read_seed_sidecar(tmp_path / "wip" / "stk_pilot_body_front_l.png")
    assert stk_seed["width"] == 768
    assert stk_seed["height"] == 1280
    assert get_sidecar_bulk(stk_seed, "boxes") is None
    assert get_sidecar_bulk(stk_seed, "pose") is None

    # Normalize station plates (image_transform -> image_compose) for the 4 diagonal turntable stations
    turntable_stations = ["body_front_l", "body_rear_l", "body_rear_r", "body_front_r"]
    assert turntable_stations == CHARACTER_TURNTABLE["views"]
    assert CHARACTER_TURNTABLE["start_deg"] == 45.0
    assert CHARACTER_TURNTABLE["angles"] == [45, 135, 225, 315]
    assert CHARACTER_TURNTABLE["tool"] == "render_video_comfyui_ltx25_keyframes"
    assert CHARACTER_TURNTABLE["workflow"] == "keyframes_ltx_2.5.json"
    station_refs = []
    for v in turntable_stations:
        tx_rel = f"tmp/stk_pilot_{v}_norm.png"
        station_rel = f"tmp/img_pilot_{v}_station.png"
        tx_res = image_transform(
            source_path=f"wip/stk_pilot_{v}.png",
            destination_path=tx_rel,
            target_height=1024,
            project_root=project_root,
        )
        assert "Image transformed:" in tx_res
        prep_res = image_compose(
            source_path=tx_rel,
            destination_path=station_rel,
            background="studio",
            width=768,
            height=1280,
            ground_y=1150,
            contact_shadow=True,
            project_root=project_root,
        )
        assert "Image composed:" in prep_res
        assert (tmp_path / station_rel).is_file()
        assert not (tmp_path / station_rel).with_suffix(".seed").exists()
        station_refs.append(station_rel)

    # Render LTX-2.5 4-diagonal 90-degree turntable loop with explicit linear prompt
    explicit_tt_prompt = (
        "Static locked-off camera on a tripod, fixed studio framing, lighting, and neutral grey backdrop. "
        "The futuristic pilot rotates smoothly clockwise in place for a seamless 360-degree turnaround loop."
    )
    tt_video_res = render_video_comfyui_ltx25_keyframes(
        prompt=explicit_tt_prompt,
        references=station_refs,
        frame_positions=[0, 48, 96, 144, 192],
        duration=8,
        loop=True,
        name="pilot",
        view="body_turntable",
        project_root=project_root,
    )
    assert "Video saved to" in tt_video_res
    tt_video_path = tmp_path / "wip" / "vid_pilot_body_turntable.mp4"
    assert tt_video_path.is_file()

    tt_wf = captured_workflows["vid_pilot_body_turntable.mp4"]
    assert tt_wf["398:376"]["inputs"]["value"] == explicit_tt_prompt
    assert tt_wf["398:352"]["inputs"]["sampler_name"] == "euler_ancestral"
    assert tt_wf["398:341"]["inputs"]["sampler_name"] == "euler"
    tt_seed = read_seed_sidecar(tt_video_path)
    assert tt_seed["tool"] == "render_video_comfyui_ltx25_keyframes"
    assert tt_seed["workflow"]["file"] == "keyframes_ltx_2.5.json"
    assert tt_seed["params"]["two_pass"] is True
    assert tt_seed["params"]["strengths"] == [1.0, 0.65, 0.65, 0.65, 0.85]

    # Visual contact strip (mode='strip', no .seed)
    strip_report = json.loads(video_conform(
        source_path="wip/vid_pilot_body_turntable.mp4",
        destination_path="tmp/vid_pilot_strip.png",
        mode="strip",
        strip_count=4,
        project_root=project_root,
    ))
    assert strip_report["status"] == "success"
    assert strip_report["mode_used"] == "strip"
    assert (tmp_path / "tmp" / "vid_pilot_strip.png").is_file()
    assert not (tmp_path / "tmp" / "vid_pilot_strip.seed").exists()

    # Pure frame extraction
    frames_data = json.loads(video_extract_frames(
        source_path="wip/vid_pilot_body_turntable.mp4",
        count=4,
        output_dir="tmp",
        project_root=project_root,
    ))
    assert frames_data["status"] == "success"
    assert len(frames_data["extracted_frames"]) == 4
    assert "strip_path" not in frames_data
    assert "cadence" not in frames_data

    # Read-only video cadence + loop closure analysis
    analysis_data = json.loads(analyze_video(
        source_path="wip/vid_pilot_body_turntable.mp4",
        project_root=project_root,
    ))
    assert analysis_data["status"] == "success"
    assert "motion_spike_peak" in analysis_data["cadence"]
    assert "gap_events" in analysis_data["cadence"]
    assert isinstance(analysis_data["cadence"]["loop_closure"]["seam_ncc"], float)

    # Conform video stream
    conform_data = json.loads(video_conform(
        source_path="wip/vid_pilot_body_turntable.mp4",
        destination_path="wip/vid_pilot_conformed.mp4",
        mode="remux",
        project_root=project_root,
    ))
    assert conform_data["output_path"] == "wip/vid_pilot_conformed.mp4"
    assert conform_data["color_matrix"] == "preserved"
    assert conform_data["effective_fps"] == 24.0
    assert "source_info" in conform_data and "output_info" in conform_data
    conformed_mp4 = tmp_path / "wip" / "vid_pilot_conformed.mp4"
    assert conformed_mp4.is_file()
    conformed_seed = read_seed_sidecar(conformed_mp4)
    assert conformed_seed["tool"] == "video_conform"
    assert conformed_seed["mode"] == "remux"

    # ---------------------------------------------------------
    # 4. Phase 3 — Deliverable Packaging (MD -> HTML -> PDF -> Inspect)
    # ---------------------------------------------------------
    layout_res = doc_md_to_html(
        source_path="wip/char_pilot_sheet.md",
        destination_path="wip/char_pilot_sheet.html",
        project_root=project_root,
        asset_type="char",
    )
    assert "[WARNING]" not in layout_res
    assert layout_res.endswith("char_pilot_sheet.html")

    html_path = tmp_path / "wip" / "char_pilot_sheet.html"
    assert html_path.is_file()
    html_content = html_path.read_text(encoding="utf-8")
    assert "char_pilot_face_expressive.png" in html_content
    assert "char_pilot_hero_pose.png" in html_content
    assert "stk_pilot_face_front_l.png" in html_content
    assert "stk_pilot_body_front_l.png" in html_content

    pdf_res = doc_html_to_pdf(
        source_path="wip/char_pilot_sheet.html",
        destination_path="wip/char_pilot_sheet.pdf",
        project_root=project_root,
    )
    assert "PDF exported:" in pdf_res
    pdf_path = tmp_path / "wip" / "char_pilot_sheet.pdf"
    assert pdf_path.is_file()

    pdf_meta = json.loads(analyze_pdf(
        source_path="wip/char_pilot_sheet.pdf",
        project_root=project_root,
    ))
    assert pdf_meta["pages"] == 1
    assert pdf_meta["image_count"] == 6

    preview_meta = json.loads(doc_rasterize_pdf(
        source_path="wip/char_pilot_sheet.pdf",
        destination_path="tmp/char_pilot_sheet_preview.png",
        project_root=project_root,
        width=1080,
    ))
    assert (tmp_path / "tmp" / "char_pilot_sheet_preview.png").is_file()
    assert preview_meta["width"] == 1080
