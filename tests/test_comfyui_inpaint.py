"""Unit tests for canvas-native FLUX 3 Klein inpainting (prepare_inpaint_inputs, graph editor, tool)."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core import comfyui_client
from yolkmcp_studio.core.comfyui_engine import load_workflow
from yolkmcp_studio.core.edit_comfyui_workflow import edit_flux3_inpaint_workflow, validate_workflow_links
from yolkmcp_studio.core.image_compose_ops import prepare_inpaint_inputs
from yolkmcp.core.io_manager import read_seed_sidecar
from yolkmcp_studio.packs.comfyui import comfyui_inpaint as inpaint_tool


def _save_png(path: Path, size: tuple[int, int], mode: str = "RGB", color=(120, 140, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path, format="PNG")
    return path


class TestPrepareInpaintInputs:
    def test_mask_box_px_and_norm_with_crisp_frame_edge(self, tmp_path):
        src = _save_png(tmp_path / "base.png", (128, 128))
        res_px = prepare_inpaint_inputs(src, mask_box="0,32,64,96", feather_px=10)
        assert res_px["orig_size"] == (128, 128)
        assert res_px["padded"] is False
        assert res_px["mask_box_px"] == [0, 32, 64, 96]
        # Smoothstep ramp is 0 on the 1-px feathered interior border -> strictly under raw 25.0% box area
        assert 23.0 <= res_px["mask_coverage_pct"] <= 25.0

        with Image.open(io.BytesIO(res_px["mask_bytes"])) as m:
            arr = np.array(m)
        # Left edge touches frame border (l==0) -> stays crisp 255 inside vertical band
        assert arr[64, 0] == 255
        # Right edge is interior (r==64 < 128) -> feathered ramp down to 0
        assert arr[64, 63] < 255
        assert arr[64, 64] == 0

        res_norm = prepare_inpaint_inputs(src, mask_box="0,0.25,0.5,0.75", feather_px=10)
        assert res_norm["mask_box_px"] == [0, 32, 64, 96]

    def test_mask_path_resizes_feathers_and_rejects_all_black(self, tmp_path):
        src = _save_png(tmp_path / "base.png", (128, 96))
        mask = tmp_path / "mask.png"
        m_img = Image.new("L", (64, 48), 0)
        arr = np.array(m_img)
        arr[12:36, 16:48] = 255
        Image.fromarray(arr, mode="L").save(mask, format="PNG")

        res = prepare_inpaint_inputs(src, mask_path=mask, feather_px=4)
        assert res["mask_box_px"] is None
        assert res["orig_size"] == (128, 96)
        assert res["mask_coverage_pct"] > 0.0
        with Image.open(io.BytesIO(res["mask_bytes"])) as out_m:
            assert out_m.size == (128, 96)

        black = _save_png(tmp_path / "black.png", (64, 48), mode="L", color=0)
        with pytest.raises(ValueError, match="completely black"):
            prepare_inpaint_inputs(src, mask_path=black, feather_px=0)

    def test_mask_path_outward_feather_preserves_white_core(self, tmp_path):
        src = _save_png(tmp_path / "base.png", (128, 96))
        mask = tmp_path / "thin_bar_mask.png"
        arr = np.zeros((96, 128), dtype=np.uint8)
        arr[24:72, 54:74] = 255
        Image.fromarray(arr, mode="L").save(mask, format="PNG")

        res = prepare_inpaint_inputs(src, mask_path=mask, feather_px=16)
        with Image.open(io.BytesIO(res["mask_bytes"])) as out_m:
            out = np.array(out_m)
        assert np.all(out[24:72, 54:74] == 255)
        assert 0 < out[48, 76] < 255
        assert out[48, 120] == 0

    def test_mutual_exclusion_and_invalid_params(self, tmp_path):
        src = _save_png(tmp_path / "base.png", (64, 64))
        mask = _save_png(tmp_path / "mask.png", (64, 64), mode="L", color=255)
        with pytest.raises(ValueError, match="strictly one"):
            prepare_inpaint_inputs(src)
        with pytest.raises(ValueError, match="strictly one"):
            prepare_inpaint_inputs(src, mask_box="0,0,32,32", mask_path=mask)
        with pytest.raises(ValueError, match="feather_px"):
            prepare_inpaint_inputs(src, mask_box="0,0,32,32", feather_px=-1)

    def test_vae_16px_padding_and_rgba_flattening(self, tmp_path):
        src = _save_png(tmp_path / "rgba.png", (1000, 750), mode="RGBA", color=(200, 100, 50, 0))
        res = prepare_inpaint_inputs(src, mask_box="100,100,300,300", feather_px=0)
        assert res["orig_size"] == (1000, 750)
        assert res["padded_size"] == (1008, 752)
        assert res["padded"] is True
        with Image.open(io.BytesIO(res["base_bytes"])) as b:
            assert b.size == (1008, 752)
            assert b.mode == "RGB"
            # Transparent RGBA flattened to neutral grey (#808080)
            assert b.getpixel((50, 50)) == (128, 128, 128)
        with Image.open(io.BytesIO(res["mask_bytes"])) as m:
            assert m.size == (1008, 752)
            assert m.getpixel((1005, 750)) == 0


class TestEditFlux3InpaintWorkflow:
    def test_zero_refs_keeps_masked_base_context_and_prunes_ref_loader(self):
        wf = edit_flux3_inpaint_workflow(
            load_workflow("inpaint_flux3.json"),
            prompt="emerald silk bow",
            width=1024,
            height=1024,
            seed=42,
            steps=16,
            cfg=1.5,
            denoise=0.75,
            use_distilled=False,
            uploaded_base="u_base.png",
            uploaded_mask="u_mask.png",
            uploaded_refs=[],
            filename_prefix="img_test",
        )
        assert validate_workflow_links(wf) == []
        assert wf["209"]["inputs"]["value"] is True
        assert "226" not in wf
        assert "images.image1" not in wf["181"]["inputs"]
        assert wf["181"]["inputs"]["images.image0"] == ["238", 0]
        assert wf["181"]["inputs"]["resolution.megapixels"] == 1.0
        assert wf["237"]["class_type"] == "EmptyImage"
        assert wf["237"]["inputs"]["color"] == 8421504
        assert wf["238"]["class_type"] == "ImageCompositeMasked"
        assert wf["238"]["inputs"]["destination"] == ["230", 0]
        assert wf["238"]["inputs"]["source"] == ["237", 0]
        assert wf["238"]["inputs"]["mask"] == ["233", 0]
        assert wf["225"]["inputs"]["switch"] is False
        assert wf["230"]["inputs"]["image"] == "u_base.png"
        assert wf["231"]["inputs"]["image"] == "u_mask.png"
        assert wf["188"]["inputs"]["denoise"] == 0.75
        assert wf["195"]["inputs"]["value"] == 1.5
        assert wf["188"]["inputs"]["model"] == ["235", 0]
        assert wf["235"]["class_type"] == "DifferentialDiffusion"
        assert wf["236"]["class_type"] == "ImageCompositeMasked"
        assert wf["227"]["inputs"]["images"] == ["236", 0]

    def test_multi_refs_and_2mp_bump(self):
        base_kwargs = dict(
            prompt="elena face",
            seed=7,
            steps=16,
            cfg=1.0,
            denoise=1.0,
            use_distilled=True,
            uploaded_base="u_base.png",
            uploaded_mask="u_mask.png",
            filename_prefix="img_elena",
        )
        wf = edit_flux3_inpaint_workflow(
            load_workflow("inpaint_flux3.json"),
            width=2048,
            height=1024,
            uploaded_refs=["u_ref0.png", "u_ref1.png"],
            **base_kwargs,
        )
        assert validate_workflow_links(wf) == []
        assert wf["209"]["inputs"]["value"] is True
        assert wf["226"]["inputs"]["image"] == "u_ref0.png"
        assert wf["301"]["inputs"]["image"] == "u_ref1.png"
        assert wf["181"]["inputs"]["images.image0"] == ["238", 0]
        assert wf["181"]["inputs"]["images.image1"] == ["226", 0]
        assert wf["181"]["inputs"]["images.image2"] == ["301", 0]
        assert wf["181"]["inputs"]["resolution.megapixels"] == 1.0

        wf_two = edit_flux3_inpaint_workflow(
            load_workflow("inpaint_flux3.json"),
            width=2048,
            height=1024,
            uploaded_refs=["u_ref0.png"],
            **base_kwargs,
        )
        assert wf_two["181"]["inputs"]["resolution.megapixels"] == 1.5

        wf_one = edit_flux3_inpaint_workflow(
            load_workflow("inpaint_flux3.json"),
            width=2048,
            height=1024,
            uploaded_refs=[],
            **base_kwargs,
        )
        assert wf_one["181"]["inputs"]["resolution.megapixels"] == 2.0

        wf_four = edit_flux3_inpaint_workflow(
            load_workflow("inpaint_flux3.json"),
            width=1024,
            height=1024,
            uploaded_refs=["u_ref0.png", "u_ref1.png", "u_ref2.png"],
            **base_kwargs,
        )
        assert wf_four["181"]["inputs"]["resolution.megapixels"] == 0.75


class TestRenderImageComfyuiInpaint:
    def test_validation_guards(self, tmp_path):
        src = _save_png(tmp_path / "input" / "plate.png", (128, 128))
        pr = str(tmp_path)
        assert inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png", prompt="", name="x", project_root=pr, mask_box="0,0,64,64"
        ) == "Error: prompt is required."
        err_slot = inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png", prompt="fix [Insert view prompt]", name="x",
            project_root=pr, mask_box="0,0,64,64",
        )
        assert err_slot.startswith("Error:") and "unresolved slot" in err_slot
        assert "denoise" in inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png", prompt="ok", name="x", project_root=pr,
            mask_box="0,0,64,64", denoise=0.0,
        )
        assert "strictly one" in inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png", prompt="ok", name="x", project_root=pr
        )
        outside = _save_png(tmp_path.parent / "outside.png", (64, 64))
        assert inpaint_tool.render_image_comfyui_inpaint(
            source_path=str(outside), prompt="ok", name="x", project_root=pr, mask_box="0,0,32,32"
        ).startswith("Error:")
        assert src.is_file()

    def test_health_check_before_upload(self, monkeypatch, tmp_path):
        _save_png(tmp_path / "input" / "plate.png", (128, 128))
        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: False)
        monkeypatch.setattr(
            comfyui_client, "upload_image_bytes",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("upload before health check")),
        )
        res = inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png", prompt="ok", name="x",
            project_root=str(tmp_path), mask_box="0,0,64,64",
        )
        assert res == "Error: ComfyUI is not reachable. Check if it is running."

    def test_padded_plate_cropped_back_and_metadata_recorded(self, monkeypatch, tmp_path):
        _save_png(tmp_path / "input" / "plate.png", (100, 70))
        _save_png(tmp_path / "input" / "ref.png", (64, 64))
        uploads = []
        captured = {}

        monkeypatch.setattr(comfyui_client, "is_healthy", lambda: True)
        monkeypatch.setattr(
            comfyui_client, "upload_image_bytes",
            lambda data, filename="image.png", content_type="image/png": (
                uploads.append(filename) or f"u_{filename}"
            ),
        )
        monkeypatch.setattr(inpaint_tool, "resolve_reference", lambda p, pr: f"u_{Path(p).name}")

        def fake_exec(workflow, destination_path, seed, asset_type="image", tool="", metadata=None):
            captured["workflow"] = workflow
            captured["tool"] = tool
            captured["metadata"] = metadata
            dest = Path(destination_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (112, 80), (10, 20, 30)).save(dest, format="PNG")
            return f"Render completed. Saved to: {destination_path} (112x80) (Seed: {seed})"

        monkeypatch.setattr(inpaint_tool, "execute_comfy_workflow", fake_exec)

        res = inpaint_tool.render_image_comfyui_inpaint(
            source_path="input/plate.png",
            prompt="emerald bow",
            name="bow_fix",
            project_root=str(tmp_path),
            mask_box="10,10,60,50",
            references="input/ref.png",
            feather_px=8,
            denoise=0.85,
            seed=123,
            cfg=1.2,
        )
        assert "(100x70)" in res
        assert "Mask:" in res and "feather=8px" in res and "denoise=0.85" in res
        assert uploads == ["plate_base.png", "plate_mask.png"]

        dest = tmp_path / "wip" / "img_bow_fix.png"
        with Image.open(dest) as out_im:
            assert out_im.size == (100, 70)

        meta = read_seed_sidecar(dest)
        assert meta["width"] == 100 and meta["height"] == 70
        assert captured["tool"] == "render_image_comfyui_inpaint"
        assert captured["metadata"]["references"] == ["input/plate.png", "input/ref.png"]
        assert captured["metadata"]["params"]["denoise"] == 0.85
        assert captured["metadata"]["params"]["cfg"] == 1.2
        assert captured["workflow"]["218"]["inputs"]["value"] == 112
        assert captured["workflow"]["219"]["inputs"]["value"] == 80
