"""image_transform & image_compose: pure 2D RGBA transforms and A-over-B / backdrop compositing.

Local and free — no provider is called. `image_transform` handles crop, target_height, flip,
rotate, and scale while preserving RGBA alpha; `image_compose` places foreground over a solid/studio
backdrop or confined local base image (`A over B`) with optional grounding and contact shadow.
"""

import pytest
from PIL import Image

from yolkmcp_studio.core.asset_registry import NEUTRAL_BACKGROUND
from yolkmcp_studio.core.image_compose_ops import (
    compose_image_file,
    compose_onto_canvas,
    flatten_transparency,
    make_box_mask,
    parse_background,
)
from yolkmcp_studio.core.image_transform_ops import (
    has_transparency,
    resize_rgba_premultiplied,
    transform_2d,
    transform_image_file,
)
from yolkmcp.core.io_manager import read_seed_sidecar, write_seed_sidecar_json
from yolkmcp_studio.packs.media2d.image_compose import image_compose
from yolkmcp_studio.packs.media2d.image_transform import image_transform


def _cutout(tmp_path, name="bus.png", size=(200, 100)):
    """A transparent PNG with an opaque red block in the middle."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(50, 150):
        for y in range(20, 80):
            img.putpixel((x, y), (255, 0, 0, 255))
    path = tmp_path / name
    img.save(path)
    return path


class TestParseBackground:
    def test_hex_variants(self):
        assert parse_background("#808080") == (128, 128, 128)
        assert parse_background("808080") == (128, 128, 128)
        assert parse_background("#abc") == (170, 187, 204)

    def test_names(self):
        assert parse_background("white") == (255, 255, 255)
        assert parse_background("sky") == (174, 200, 224)

    @pytest.mark.parametrize("bad", ["", "#12", "nope", "#gggggg", "#12345"])
    def test_rejects_junk(self, bad):
        with pytest.raises(ValueError):
            parse_background(bad)

    def test_rejects_non_string(self):
        with pytest.raises(ValueError):
            parse_background((1, 2, 3))


class TestHasTransparency:
    def test_real_cutout_is_transparent(self, tmp_path):
        assert has_transparency(Image.open(_cutout(tmp_path)))

    def test_opaque_rgba_is_not_transparent(self):
        """An alpha channel that is uniformly 255 has nothing to flatten."""
        assert not has_transparency(Image.new("RGBA", (10, 10), (9, 9, 9, 255)))

    def test_rgb_is_not_transparent(self):
        assert not has_transparency(Image.new("RGB", (10, 10), (9, 9, 9)))


class TestFlattenTransparency:
    def test_transparent_area_takes_the_background(self, tmp_path):
        flat, had = flatten_transparency(Image.open(_cutout(tmp_path)), "white")
        assert had is True
        assert flat.mode == "RGB"
        assert flat.getpixel((0, 0)) == (255, 255, 255)
        assert flat.getpixel((100, 50)) == (255, 0, 0)

    def test_black_background_is_not_implicit(self, tmp_path):
        """The failure this prevents: a cut-out arriving as a subject on black."""
        flat, _ = flatten_transparency(Image.open(_cutout(tmp_path)), "sky")
        assert flat.getpixel((0, 0)) == (174, 200, 224)

    def test_opaque_image_is_reported_as_untouched(self):
        flat, had = flatten_transparency(Image.new("RGBA", (4, 4), (1, 2, 3, 255)), "white")
        assert had is False
        assert flat.getpixel((0, 0)) == (1, 2, 3)

    def test_accepts_a_tuple_colour(self, tmp_path):
        flat, _ = flatten_transparency(Image.open(_cutout(tmp_path)), (10, 20, 30))
        assert flat.getpixel((0, 0)) == (10, 20, 30)


class TestImageCompose:
    def test_writes_a_clean_rgb_png(self, tmp_path):
        _cutout(tmp_path)
        out = image_compose(
            source_path="bus.png",
            destination_path="wip/img_bus_clean.png",
            project_root=str(tmp_path),
            background="#808080",
        )
        assert not out.startswith("Error:")
        dest = tmp_path / "wip" / "img_bus_clean.png"
        assert dest.exists()
        with Image.open(dest) as img:
            assert img.mode == "RGB"
            assert img.getpixel((0, 0)) == (128, 128, 128)
            assert img.getpixel((100, 50)) == (255, 0, 0)
        assert "alpha composited onto #808080" in out
        assert "Source: bus.png 200x100\nOutput: img_bus_clean.png 200x100\n" in out

    def test_a_over_b_with_local_background_image_path(self, tmp_path):
        """image_compose composites an RGBA sticker over a confined local background image (A over B)."""
        bg_path = tmp_path / "wip" / "loc_bg.png"
        bg_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (160, 120), (20, 60, 200)).save(bg_path)

        fg_path = tmp_path / "wip" / "stk_badge.png"
        fg = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        for x in range(8, 32):
            for y in range(4, 20):
                fg.putpixel((x, y), (255, 0, 0, 255))
            for y in range(20, 36):
                fg.putpixel((x, y), (0, 200, 0, 128))
        fg.save(fg_path)

        out = image_compose(
            source_path="wip/stk_badge.png",
            destination_path="tmp/badge_over_bg.png",
            project_root=str(tmp_path),
            background="wip/loc_bg.png",
        )
        assert not out.startswith("Error:"), out
        assert "Background: loc_bg.png" in out
        assert "alpha composited onto loc_bg.png" in out

        dest = tmp_path / "tmp" / "badge_over_bg.png"
        assert dest.is_file()
        with Image.open(dest) as im:
            assert im.mode == "RGB"
            assert im.size == (160, 120)
            # Centered at paste_x=(160-40)//2=60, paste_y=(120-40)//2=40
            assert im.getpixel((5, 5)) == (20, 60, 200)          # pure background
            assert im.getpixel((80, 50)) == (255, 0, 0)          # opaque red foreground
            # Semi-transparent green (0,200,0,128) over opaque blue (20,60,200,255)
            a = 128 / 255.0
            exp = (round(20 * (1.0 - a)), round(200 * a + 60 * (1.0 - a)), round(200 * (1.0 - a)))
            act = im.getpixel((80, 68))
            for c_act, c_exp in zip(act, exp):
                assert abs(c_act - c_exp) <= 2

        # Background path escaping project_root is rejected
        esc = image_compose(
            source_path="wip/stk_badge.png",
            destination_path="tmp/esc.png",
            project_root=str(tmp_path),
            background="../outside.png",
        )
        assert esc.startswith("Error:")

    def test_reports_honestly_when_source_is_opaque(self, tmp_path):
        src = tmp_path / "plain.png"
        Image.new("RGB", (8, 8), (4, 5, 6)).save(src)
        out = image_compose(
            source_path="plain.png",
            destination_path="wip/img_plain.png",
            project_root=str(tmp_path),
        )
        assert "composited onto grey" in out
        assert "alpha composited" not in out

    def test_missing_source_is_named(self, tmp_path):
        out = image_compose(
            source_path="nope.png",
            destination_path="wip/x.png",
            project_root=str(tmp_path),
        )
        assert out.startswith("Error:")
        assert "nope.png" in out

    def test_bad_background_is_rejected(self, tmp_path):
        _cutout(tmp_path)
        out = image_compose(
            source_path="bus.png",
            destination_path="wip/x.png",
            project_root=str(tmp_path),
            background="zzz",
        )
        assert out.startswith("Error:")
        assert "zzz" in out

    def test_source_outside_project_root_is_refused(self, tmp_path):
        out = image_compose(
            source_path="C:/Windows/win.ini",
            destination_path="wip/x.png",
            project_root=str(tmp_path),
        )
        assert out.startswith("Error:")

    def test_unreadable_file_is_reported(self, tmp_path):
        junk = tmp_path / "broken.png"
        junk.write_bytes(b"not an image at all")
        out = image_compose(
            source_path="broken.png",
            destination_path="wip/x.png",
            project_root=str(tmp_path),
        )
        assert out.startswith("Error:")


class TestImageTransform:
    def test_preserves_rgba_alpha_on_non_rectangular_cutout(self, tmp_path):
        """image_transform preserves transparency on a non-rectangular RGBA cutout through flip/scale/rotate."""
        import numpy as np

        arr = np.zeros((100, 100, 4), dtype=np.uint8)
        # Non-rectangular L-shaped cutout inside [10:90, 10:90]
        arr[10:90, 10:40] = [220, 40, 40, 255]
        arr[60:90, 10:80] = [220, 40, 40, 255]
        src = tmp_path / "wip" / "stk_lshape.png"
        src.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGBA").save(src)
        write_seed_sidecar_json(src, seed=31415, engine="comfyui", tool="render_image_comfyui_removebg")

        out = image_transform(
            source_path="wip/stk_lshape.png",
            destination_path="wip/stk_lshape_tx.png",
            project_root=str(tmp_path),
            flip="h",
            scale=0.5,
        )
        assert out.startswith("Image transformed:")
        assert "alpha preserved" in out
        assert "flip: h" in out
        assert "scale: 0.5" in out

        dest = tmp_path / "wip" / "stk_lshape_tx.png"
        assert dest.is_file()
        with Image.open(dest) as im:
            assert im.mode == "RGBA"
            assert im.size == (50, 50)
            # Top-left corner was outside L-shape after horizontal flip -> remains transparent
            assert im.getpixel((5, 5))[3] == 0
            # Vertical stem moved to right side (x=30..45, y=5..45)
            assert im.getpixel((38, 15)) == (220, 40, 40, 255)
            # Inner cutout pocket on upper-left stays transparent (non-rectangular preserved!)
            assert im.getpixel((15, 15))[3] == 0

        meta = read_seed_sidecar(dest)
        assert meta["seed"] == 31415
        assert meta["tool"] == "image_transform"
        assert meta["width"] == 50
        assert meta["height"] == 50
        assert meta["resolution"] == "50x50"
        assert "boxes" not in meta.get("bulk", {})

    @pytest.mark.parametrize(
        "bad_kwargs,expected_fragment",
        [
            ({"crop_box": "10,20,30"}, "4 numbers"),
            ({"crop_box": "a,b,c,d"}, "4 numbers"),
            ({"crop_box": "@nonexistent"}, "could not resolve"),
            ({"flip": "diagonal"}, "Unsupported flip"),
            ({"scale": 0.0}, "scale must be > 0"),
            ({"scale": -1.0}, "scale must be > 0"),
            ({"target_height": -5}, "target_height must be >= 0"),
        ],
    )
    def test_validation_errors(self, tmp_path, bad_kwargs, expected_fragment):
        src = _cutout(tmp_path)
        res = image_transform(
            source_path=str(src),
            destination_path="tmp/out.png",
            project_root=str(tmp_path),
            **bad_kwargs,
        )
        assert res.startswith("Error:")
        assert expected_fragment in res


class TestComposeImageFileDefaults:
    """File-level backdrop composition defaults: open/compose/save without re-implementing PIL boilerplate."""

    def test_writes_rgb_and_reports_the_truth(self, tmp_path):
        source = _cutout(tmp_path)
        dest = tmp_path / "wip" / "out.png"
        had_alpha, src_size, out_size = compose_image_file(source, dest)
        assert had_alpha is True
        assert src_size == (200, 100)
        assert out_size == (200, 100)
        with Image.open(dest) as written:
            assert written.mode == "RGB"

    def test_creates_the_destination_directory(self, tmp_path):
        source = _cutout(tmp_path)
        dest = tmp_path / "deep" / "nested" / "out.png"
        compose_image_file(source, dest)
        assert dest.exists()

    def test_defaults_to_the_neutral_background(self, tmp_path):
        """The default is the measured one, so it is asserted rather than trusted."""
        source = _cutout(tmp_path)
        dest = tmp_path / "out.png"
        compose_image_file(source, dest)
        with Image.open(dest) as written:
            corner = written.convert("RGB").getpixel((0, 0))
        assert corner == NEUTRAL_BACKGROUND
        assert NEUTRAL_BACKGROUND == (128, 128, 128)

    def test_an_opaque_source_is_reported_as_nothing_to_do(self, tmp_path):
        plain = tmp_path / "plain.png"
        Image.new("RGB", (20, 20), (10, 20, 30)).save(plain)
        had_alpha, src_size, out_size = compose_image_file(plain, tmp_path / "out.png")
        assert had_alpha is False
        assert src_size == (20, 20)
        assert out_size == (20, 20)

    def test_a_source_file_is_usable_after_the_call(self, tmp_path):
        """Loading is forced before the source closes — a lazy read afterwards truncates."""
        source = _cutout(tmp_path)
        compose_image_file(source, tmp_path / "out.png")
        assert source.stat().st_size == _cutout(tmp_path, "again.png").stat().st_size


def test_image_transform_and_compose_station_plate(tmp_path):
    """Chained image_transform + image_compose preserves studio backdrop and casts a soft elliptical contact shadow."""
    import numpy as np

    subj = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    subj_arr = np.array(subj)
    subj_arr[20:80, 30:70] = [255, 0, 0, 255]
    src_img = Image.fromarray(subj_arr, mode="RGBA")
    src_file = tmp_path / "subject.png"
    src_img.save(src_file)

    tx_res = image_transform(
        source_path=str(src_file),
        destination_path="tmp/subject_norm.png",
        project_root=str(tmp_path),
        target_height=120,
    )
    assert "Image transformed:" in tx_res
    assert "target_height: 120px" in tx_res

    res = image_compose(
        source_path="tmp/subject_norm.png",
        destination_path="wip/img_test_subject_station1.png",
        project_root=str(tmp_path),
        background="studio",
        width=200,
        height=200,
        ground_y=180,
        contact_shadow=True,
    )
    assert "Image composed:" in res
    assert "Output: img_test_subject_station1.png 200x200\n" in res
    assert "ground_y: 180px" in res
    assert "contact_shadow: enabled" in res

    out_file = tmp_path / "wip" / "img_test_subject_station1.png"
    assert out_file.is_file()
    with Image.open(out_file) as im:
        assert im.size == (200, 200)
        assert im.mode == "RGB"
        arr = np.array(im, dtype=np.float32)

        # Subject transparency composited cleanly onto studio backdrop
        assert tuple(int(c) for c in arr[120, 100]) == (255, 0, 0)
        assert arr[10, 10, 0] < arr[190, 10, 0]  # Studio vertical gradient preserved

        # Soft elliptical contact shadow beneath grounded base center (y=180..185, cx=100)
        under_center = float(arr[182, 100].mean())
        left_same_row = float(arr[182, 10].mean())
        right_same_row = float(arr[182, 190].mean())
        far_corner = float(arr[195, 5].mean())
        assert under_center < left_same_row - 10.0
        assert under_center < right_same_row - 10.0
        assert under_center < far_corner - 10.0

        # Zero hard rectangular strip edge at left/right canvas borders
        assert abs(float(arr[180, 0].mean()) - float(arr[180, 10].mean())) <= 1.0
        assert abs(float(arr[180, 199].mean()) - float(arr[180, 190].mean())) <= 1.0


def test_image_compose_contact_shadow_soft_ellipse_on_solid_backdrop(tmp_path):
    """contact_shadow=True produces radial soft elliptical falloff on solid backdrop without border artifacts."""
    import numpy as np

    subj = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    subj_arr = np.array(subj)
    subj_arr[20:80, 30:70] = [255, 0, 0, 255]
    src_file = tmp_path / "cutout.png"
    Image.fromarray(subj_arr, mode="RGBA").save(src_file)

    image_transform(
        source_path=str(src_file),
        destination_path="tmp/cutout_norm.png",
        project_root=str(tmp_path),
        target_height=120,
    )
    res = image_compose(
        source_path="tmp/cutout_norm.png",
        destination_path="wip/img_shadow_check.png",
        project_root=str(tmp_path),
        background="white",
        width=200,
        height=200,
        ground_y=180,
        contact_shadow=True,
    )
    assert "contact_shadow: enabled" in res
    out_file = tmp_path / "wip" / "img_shadow_check.png"
    assert out_file.is_file()

    with Image.open(out_file) as im:
        arr = np.array(im, dtype=np.float32)
        center_luma = float(arr[182, 100].mean())
        edge_x_luma = float(arr[182, 65].mean())
        lower_y_luma = float(arr[189, 100].mean())

        # Darkest right beneath base center, softening smoothly outward along X and Y
        assert center_luma < 220.0
        assert center_luma < edge_x_luma < 255.0
        assert center_luma < lower_y_luma

        # Far corners and left/right borders remain pure white (no full-width shadow band)
        assert tuple(int(c) for c in arr[5, 5]) == (255, 255, 255)
        assert tuple(int(c) for c in arr[195, 195]) == (255, 255, 255)
        assert tuple(int(c) for c in arr[180, 0]) == (255, 255, 255)
        assert tuple(int(c) for c in arr[180, 199]) == (255, 255, 255)


def test_symbolic_crop_box_selector(tmp_path):
    import numpy as np
    from yolkmcp_studio.core.bbox_utils import resolve_crop_box_selector

    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    arr = np.array(im)
    arr[20:60, 20:60] = [200, 10, 10, 255]
    src = tmp_path / "test_subj.png"
    Image.fromarray(arr, mode="RGBA").save(src)

    resolved = resolve_crop_box_selector("@primary+10%", src, 100, 100)
    assert resolved is not None
    l, t, r, b = resolved
    assert l == 16
    assert t == 16
    assert r == 64
    assert b == 64

    res = image_transform(
        source_path=str(src),
        destination_path="wip/img_cropped_target.png",
        project_root=str(tmp_path),
        crop_box="@primary+10%",
    )
    assert "Image transformed:" in res
    dest = tmp_path / "wip" / "img_cropped_target.png"
    assert dest.is_file()
    with Image.open(dest) as cropped_im:
        assert cropped_im.size == (48, 48)
        assert cropped_im.mode == "RGBA"


def test_weighted_alpha_centroid_ignores_faint_noise():
    """Faint alpha noise at boundary must not shift the solid subject off-center."""
    import numpy as np

    arr = np.zeros((100, 100, 4), dtype=np.uint8)
    arr[30:70, 40:60] = [200, 50, 50, 255]
    arr[30:70, 0:2] = [200, 50, 50, 20]
    im = Image.fromarray(arr, mode="RGBA")

    layer, alpha_cx = transform_2d(im, target_height=40)
    res = compose_onto_canvas(layer, canvas_width=100, canvas_height=100, alpha_cx=alpha_cx)
    res_arr = np.array(res)
    assert res_arr[50, 50, 0] == 200


def test_image_transform_opaque_without_crop_box_performs_zero_implicit_autocrop(tmp_path):
    """Opaque RGB sources without crop_box preserve their frame (zero implicit auto-crop);
    symbolic crop_box='@primary' on opaque RGB returns an explicit RGBA-required error.
    """
    opaque = Image.new("RGB", (100, 160), (200, 200, 200))
    for y in range(20, 120):
        for x in range(30, 70):
            opaque.putpixel((x, y), (220, 40, 40))
    src = tmp_path / "opaque_studio.png"
    opaque.save(src)

    # 1. Without crop_box: whole (100, 160) image scales to 80px tall (50x80), preserving original
    #    (200, 200, 200) top/bottom frame margins at y=60..70 and y=120..140.
    tx_uncropped = image_transform(
        source_path=str(src),
        destination_path="tmp/hero_full_tx.png",
        project_root=str(tmp_path),
        target_height=80,
    )
    assert "Image transformed:" in tx_uncropped
    note_line = [line for line in tx_uncropped.splitlines() if line.startswith("Note:")][0]
    assert "cropped" not in note_line
    res_uncropped = image_compose(
        source_path="tmp/hero_full_tx.png",
        destination_path="wip/img_hero_full.png",
        project_root=str(tmp_path),
        width=120,
        height=160,
        ground_y=140,
    )
    assert "Image composed:" in res_uncropped
    out_uncropped = tmp_path / "wip" / "img_hero_full.png"
    assert out_uncropped.is_file()
    with Image.open(out_uncropped) as im:
        assert im.size == (120, 160)
        assert im.getpixel((60, 65)) == (200, 200, 200)
        assert im.getpixel((60, 130)) == (200, 200, 200)
        assert im.getpixel((60, 90)) == (220, 40, 40)

    # 2. Symbolic crop_box="@primary" on opaque RGB returns a clear RGBA-required error
    tx_symbolic = image_transform(
        source_path=str(src),
        destination_path="tmp/hero_primary_tx.png",
        project_root=str(tmp_path),
        crop_box="@primary",
        target_height=80,
    )
    assert tx_symbolic.startswith("Error:")
    assert "RGBA" in tx_symbolic and "transparency" in tx_symbolic
    assert not (tmp_path / "tmp" / "hero_primary_tx.png").exists()


def test_transform_and_compose_fits_within_ground_y_headroom(tmp_path):
    """SoC contract: transform_2d preserves scale on ground_y > 0, compose_onto_canvas clips at y=0,
    and image_compose reports 'subject clipped top edge by N px'."""
    tall = Image.new("RGB", (100, 200), (210, 50, 50))
    layer, alpha_cx = transform_2d(tall)
    assert layer.size == (100, 200)  # zero stealth downscaling
    assert alpha_cx is None

    res = compose_onto_canvas(
        layer, canvas_width=120, canvas_height=200, ground_y=150, alpha_cx=alpha_cx
    )
    assert res.size == (120, 200)
    # Unscaled width=100 centered at x=10..109; paste_y = 150 - 200 = -50 -> top 50px clipped at y=0
    assert res.getpixel((12, 0)) == (210, 50, 50)
    assert res.getpixel((8, 0)) == (128, 128, 128)
    assert res.getpixel((60, 149)) == (210, 50, 50)
    assert res.getpixel((60, 150)) == (128, 128, 128)

    # image_compose reports the clipped pixels transparently
    src_path = tmp_path / "tall.png"
    tall.save(src_path)
    out = image_compose(
        source_path="tall.png",
        destination_path="wip/img_tall_clipped.png",
        project_root=str(tmp_path),
        width=120,
        height=200,
        ground_y=150,
    )
    assert "subject clipped top edge by 50 px" in out

    # Transparent cutout margin above the visible subject does not trigger false clipping
    cutout = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    for x in range(20, 80):
        for y in range(80, 200):
            cutout.putpixel((x, y), (30, 180, 90, 255))
    cutout_path = tmp_path / "tall_margin.png"
    cutout.save(cutout_path)
    out_margin = image_compose(
        source_path="tall_margin.png",
        destination_path="wip/img_tall_margin_ok.png",
        project_root=str(tmp_path),
        width=120,
        height=200,
        ground_y=150,
    )
    assert "subject clipped top edge" not in out_margin


def test_image_transform_opaque_with_explicit_crop_box_scales_to_target_height(tmp_path):
    """Opaque sources WITH explicit crop_box resize cropped subject cleanly to target_height."""
    opaque = Image.new("RGB", (100, 160), (200, 200, 200))
    for y in range(20, 120):
        for x in range(30, 70):
            opaque.putpixel((x, y), (220, 40, 40))
    src = tmp_path / "opaque_box.png"
    opaque.save(src)

    tx = image_transform(
        source_path=str(src),
        destination_path="tmp/hero_cropped.png",
        project_root=str(tmp_path),
        crop_box="30,20,70,120",
        target_height=80,
    )
    assert "Image transformed:" in tx
    res = image_compose(
        source_path="tmp/hero_cropped.png",
        destination_path="wip/img_hero.png",
        project_root=str(tmp_path),
        width=120,
        height=160,
        ground_y=140,
    )
    assert "Image composed:" in res
    out_file = tmp_path / "wip" / "img_hero.png"
    assert out_file.is_file()
    with Image.open(out_file) as im:
        assert im.size == (120, 160)
        # Top of pasted red subject should sit at ground_y - target_height = 60, not clipped at y=0
        assert im.getpixel((60, 10)) != (220, 40, 40)
        assert im.getpixel((60, 70)) == (220, 40, 40)


def test_image_compose_writes_explicit_destination_and_records_provenance(tmp_path):
    """image_compose writes strictly to destination_path and records seed provenance with tool='image_compose'."""
    wip_dir = tmp_path / "wip"
    wip_dir.mkdir(parents=True, exist_ok=True)

    char_src = wip_dir / "char_hero_ref.png"
    Image.new("RGB", (64, 64), (180, 90, 40)).save(char_src)
    write_seed_sidecar_json(char_src, seed=424242, engine="comfyui", tool="render_image_comfyui_flux3")

    res_char = image_compose(
        source_path="wip/char_hero_ref.png",
        destination_path="wip/img_hero.png",
        project_root=str(tmp_path),
    )
    assert "Image composed:" in res_char
    char_dest = wip_dir / "img_hero.png"
    assert char_dest.is_file()
    char_meta = read_seed_sidecar(char_dest)
    assert char_meta.get("seed") == 424242
    assert char_meta.get("tool") == "image_compose"

    prop_src = wip_dir / "prop_sword_front_l.png"
    Image.new("RGB", (64, 64), (40, 120, 200)).save(prop_src)
    write_seed_sidecar_json(prop_src, seed=778899, engine="comfyui", tool="render_image_comfyui_krea2")

    res_prop = image_compose(
        source_path="wip/prop_sword_front_l.png",
        destination_path="wip/img_sword_plate.png",
        project_root=str(tmp_path),
    )
    assert "Image composed:" in res_prop
    prop_dest = wip_dir / "img_sword_plate.png"
    assert prop_dest.is_file()
    prop_meta = read_seed_sidecar(prop_dest)
    assert prop_meta.get("seed") == 778899
    assert prop_meta.get("tool") == "image_compose"


def test_transform_and_compose_all_transparent_alpha_draws_no_contact_shadow():
    """All-transparent RGBA input must keep has_alpha=True and skip rectangular contact shadow."""
    import numpy as np

    empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    layer, alpha_cx = transform_2d(empty, target_height=60)
    res = compose_onto_canvas(
        layer,
        background="white",
        canvas_width=100,
        canvas_height=100,
        ground_y=90,
        alpha_cx=alpha_cx,
        contact_shadow=True,
    )
    arr = np.array(res)
    assert arr.min() == 255


def test_transform_and_compose_studio_out_of_bounds_crop_preserves_cutout_alpha():
    """Out-of-bounds crop_box on an RGBA cutout with background='studio' keeps transparent padding."""
    import numpy as np
    from yolkmcp_studio.core.image_compose_ops import make_studio_backdrop

    arr = np.zeros((60, 60, 4), dtype=np.uint8)
    arr[10:50, 10:50] = [210, 40, 40, 255]
    cutout = Image.fromarray(arr, mode="RGBA")

    layer, alpha_cx = transform_2d(cutout, crop_box=(-20, -10, 80, 70))
    res = compose_onto_canvas(
        layer,
        background="studio",
        canvas_width=200,
        canvas_height=200,
        alpha_cx=alpha_cx,
    )
    studio_ref = make_studio_backdrop(200, 200)
    # Padded margin around centered 100x80 crop region (x=50..150, y=60..140) must reveal the 200x200 studio backdrop
    assert res.getpixel((52, 72)) == studio_ref.getpixel((52, 72))
    assert res.getpixel((100, 100)) == (210, 40, 40)


def test_image_transform_and_compose_report_distinct_output_dimensions(tmp_path):
    """Output line reflects transformed/padded pixel dimensions when they differ from source."""
    src = tmp_path / "wide.png"
    Image.new("RGB", (200, 100), (60, 120, 180)).save(src)

    res_scaled = image_transform(
        source_path="wide.png",
        destination_path="wip/img_cropped_scaled.png",
        project_root=str(tmp_path),
        crop_box="20,10,120,60",
        scale=0.5,
    )
    assert "Source: wide.png 200x100\nOutput: img_cropped_scaled.png 50x25\n" in res_scaled
    with Image.open(tmp_path / "wip" / "img_cropped_scaled.png") as out_im:
        assert out_im.size == (50, 25)

    res_padded = image_compose(
        source_path="wide.png",
        destination_path="wip/img_padded.png",
        project_root=str(tmp_path),
        width=320,
        height=180,
    )
    assert "Source: wide.png 200x100\nOutput: img_padded.png 320x180\n" in res_padded
    with Image.open(tmp_path / "wip" / "img_padded.png") as pad_im:
        assert pad_im.size == (320, 180)


def test_alpha_over_porter_duff_and_clipping():
    """alpha_over performs full Porter-Duff source-over composition and clips out-of-bounds offsets."""
    from yolkmcp_studio.core.image_compose_ops import alpha_over

    bg_color = (20, 40, 180, 128)
    fg_color = (200, 100, 50, 128)
    bg = Image.new("RGBA", (20, 20), bg_color)
    fg = Image.new("RGBA", (10, 10), fg_color)

    # Semi-transparent foreground over semi-transparent background
    composed = alpha_over(fg, bg, (5, 5))
    assert composed.mode == "RGBA"
    assert bg.getpixel((5, 5)) == bg_color  # inputs not mutated

    # Exact Porter-Duff: a_o = a_s + a_b * (1 - a_s); C_o = (C_s*a_s + C_b*a_b*(1-a_s)) / a_o
    a_s = 128 / 255.0
    a_b = 128 / 255.0
    a_o = a_s + a_b * (1.0 - a_s)
    expected = (
        round((200 * a_s + 20 * a_b * (1.0 - a_s)) / a_o),
        round((100 * a_s + 40 * a_b * (1.0 - a_s)) / a_o),
        round((50 * a_s + 180 * a_b * (1.0 - a_s)) / a_o),
        round(a_o * 255.0),
    )
    actual = composed.getpixel((7, 7))
    for ch_act, ch_exp in zip(actual, expected):
        assert abs(ch_act - ch_exp) <= 2
    assert composed.getpixel((0, 0)) == bg_color

    # Partial negative and positive clipping
    clip_tl = alpha_over(fg, bg, (-4, -3))
    assert clip_tl.getpixel((0, 0)) == actual
    assert clip_tl.getpixel((5, 6)) == actual
    assert clip_tl.getpixel((6, 0)) == bg_color
    assert clip_tl.getpixel((0, 7)) == bg_color

    clip_br = alpha_over(fg, bg, (16, 17))
    assert clip_br.getpixel((19, 19)) == actual
    assert clip_br.getpixel((15, 19)) == bg_color
    assert clip_br.getpixel((19, 16)) == bg_color

    # Completely off-canvas leaves background untouched
    for off_dest in ((-20, 0), (20, 0), (0, -20), (0, 20)):
        untouched = alpha_over(fg, bg, off_dest)
        assert untouched.tobytes() == bg.tobytes()


@pytest.mark.parametrize(
    "bad_box,box_str",
    [
        ((10, 10, 10, 50), "10,10,10,50"),
        ((10, 20, 50, 20), "10,20,50,20"),
        ((50, 10, 20, 50), "50,10,20,50"),
        ((10, 50, 50, 20), "10,50,50,20"),
        ((0.5, 0.2, 0.5, 0.8), "0.5,0.2,0.5,0.8"),
        ((0.8, 0.2, 0.3, 0.8), "0.8,0.2,0.3,0.8"),
    ],
)
def test_crop_box_inverted_or_zero_size_raises_and_returns_tool_error(tmp_path, bad_box, box_str):
    from yolkmcp_studio.core.image_transform_ops import transform_2d

    img = Image.new("RGBA", (100, 100), (200, 50, 50, 255))
    with pytest.raises(ValueError, match="empty or inverted"):
        transform_2d(img, crop_box=bad_box)

    src = tmp_path / "src.png"
    img.save(src)
    res = image_transform(
        source_path="src.png",
        destination_path="wip/bad_crop.png",
        project_root=str(tmp_path),
        crop_box=box_str,
    )
    assert res.startswith("Error:")
    assert "empty or inverted" in res


def test_image_compose_destination_path_writes_outside_wip_with_sidecar(tmp_path):
    """image_compose(..., destination_path='tmp/...') writes outside wip/ inside project_root
    and writes its .seed sidecar beside destination_path."""
    wip_dir = tmp_path / "wip"
    wip_dir.mkdir(parents=True, exist_ok=True)
    src = wip_dir / "stk_hero_body_34_l.png"
    cutout = Image.new("RGBA", (80, 120), (0, 0, 0, 0))
    for x in range(20, 60):
        for y in range(10, 110):
            cutout.putpixel((x, y), (40, 160, 220, 255))
    cutout.save(src)
    write_seed_sidecar_json(src, seed=556677, engine="comfyui", tool="render_image_comfyui_removebg")

    dest_rel = "wip/img_hero_body_34_l_station.png"
    res = image_compose(
        source_path="wip/stk_hero_body_34_l.png",
        destination_path=dest_rel,
        project_root=str(tmp_path),
        background="grey",
        width=100,
        height=140,
    )
    assert "Image composed:" in res
    dest_file = tmp_path / dest_rel
    assert dest_file.is_file()
    assert not (wip_dir / "img_hero.png").exists()

    sidecar = dest_file.with_suffix(".seed")
    assert sidecar.is_file()
    meta = read_seed_sidecar(dest_file)
    assert meta["seed"] == 556677
    assert meta["tool"] == "image_compose"
    assert meta["file"] == "img_hero_body_34_l_station.png"
    assert meta["width"] == 100
    assert meta["height"] == 140
    assert meta["resolution"] == "100x140"
    assert "boxes" not in meta.get("bulk", {})

    # Ephemeral destinations under tmp/ skip .seed sidecars
    scratch_rel = "tmp/nested/scratch_comp.png"
    assert "Image composed:" in image_compose(
        source_path="wip/stk_hero_body_34_l.png",
        destination_path=scratch_rel,
        project_root=str(tmp_path),
        background="grey",
    )
    assert (tmp_path / scratch_rel).is_file()
    assert not (tmp_path / scratch_rel).with_suffix(".seed").exists()

    # Confined to project_root
    escape_res = image_compose(
        source_path="wip/stk_hero_body_34_l.png",
        destination_path="../outside_station.png",
        project_root=str(tmp_path),
    )
    assert escape_res.startswith("Error:")


def test_compose_onto_canvas_pil_image_background_and_resize():
    """compose_onto_canvas supports PIL.Image backgrounds (A over B) and canvas resizing."""
    bg = Image.new("RGB", (120, 80), (20, 60, 200))
    bg_before = bg.tobytes()

    fg = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    for x in range(10, 30):
        for y in range(5, 20):
            fg.putpixel((x, y), (255, 0, 0, 255))
        for y in range(20, 35):
            fg.putpixel((x, y), (0, 200, 0, 128))

    composed = compose_onto_canvas(fg, background=bg)
    assert composed.mode == "RGB"
    assert composed.size == (120, 80)
    assert bg.tobytes() == bg_before  # background not mutated

    # fg is centered on 120x80 at paste_x=40, paste_y=20
    assert composed.getpixel((5, 5)) == (20, 60, 200)          # pure background
    assert composed.getpixel((60, 30)) == (255, 0, 0)          # opaque red foreground
    # Semi-transparent green (0,200,0,128) over opaque blue (20,60,200,255)
    a = 128 / 255.0
    exp_r = round(0 * a + 20 * (1.0 - a))
    exp_g = round(200 * a + 60 * (1.0 - a))
    exp_b = round(0 * a + 200 * (1.0 - a))
    act_r, act_g, act_b = composed.getpixel((60, 48))
    assert abs(act_r - exp_r) <= 2
    assert abs(act_g - exp_g) <= 2
    assert abs(act_b - exp_b) <= 2

    # Resizes background when canvas_width/canvas_height are provided
    resized_both = compose_onto_canvas(fg, background=bg, canvas_width=160, canvas_height=100)
    assert resized_both.size == (160, 100)
    assert resized_both.getpixel((5, 5)) == (20, 60, 200)
    assert resized_both.getpixel((80, 40)) == (255, 0, 0)

    resized_width_only = compose_onto_canvas(fg, background=bg, canvas_width=160)
    assert resized_width_only.size == (160, 80)


def test_compose_image_file_pil_background_resize_and_diagnostics(tmp_path):
    """compose_image_file composites source onto a PIL.Image base, resizes, and reports clipping."""
    src = tmp_path / "fg_tall.png"
    fg = Image.new("RGBA", (40, 100), (0, 0, 0, 0))
    for x in range(10, 30):
        for y in range(0, 100):
            fg.putpixel((x, y), (220, 40, 40, 255))
    fg.save(src)

    bg = Image.new("RGB", (100, 100), (30, 120, 210))
    dest = tmp_path / "out" / "composed.png"
    diag: dict = {}
    had_alpha, src_size, out_size = compose_image_file(
        src,
        dest,
        background=bg,
        canvas_width=140,
        canvas_height=120,
        ground_y=80,
        diagnostics=diag,
    )
    assert had_alpha is True
    assert src_size == (40, 100)
    assert out_size == (140, 120)
    assert diag["clipped_top_px"] == 20  # ground_y(80) - height(100) = -20
    assert dest.is_file()
    with Image.open(dest) as im:
        assert im.mode == "RGB"
        assert im.size == (140, 120)
        assert im.getpixel((5, 5)) == (30, 120, 210)
        assert im.getpixel((70, 40)) == (220, 40, 40)
        assert im.getpixel((70, 90)) == (30, 120, 210)


def test_transform_image_file_preserves_rgba_and_outputs_rgb_when_opaque(tmp_path):
    """transform_image_file writes RGBA PNG when output has transparency and RGB PNG when opaque."""
    # 1. Input with transparency -> RGBA output preserved, flip applied
    alpha_src = tmp_path / "cutout.png"
    cutout = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    for x in range(10, 30):
        for y in range(10, 30):
            cutout.putpixel((x, y), (255, 0, 0, 255))
    cutout.save(alpha_src)

    alpha_dest = tmp_path / "out" / "cutout_flipped.png"
    had_alpha, src_size, out_size = transform_image_file(
        alpha_src, alpha_dest, flip="h", scale=0.5
    )
    assert had_alpha is True
    assert src_size == (80, 40)
    assert out_size == (40, 20)
    with Image.open(alpha_dest) as im:
        assert im.mode == "RGBA"
        assert im.size == (40, 20)
        # Left side is now transparent (alpha=0); red block moved to right side (x=25..35, y=5..15)
        assert im.getpixel((5, 10))[3] == 0
        assert im.getpixel((30, 10)) == (255, 0, 0, 255)

    # 2. Opaque RGB input -> RGB PNG output
    opaque_src = tmp_path / "opaque_rgb.png"
    Image.new("RGB", (60, 40), (40, 100, 180)).save(opaque_src)
    opaque_dest = tmp_path / "out" / "opaque_scaled.png"
    had_alpha_rgb, src_rgb, out_rgb = transform_image_file(
        opaque_src, opaque_dest, scale=0.5
    )
    assert had_alpha_rgb is False
    assert src_rgb == (60, 40)
    assert out_rgb == (30, 20)
    with Image.open(opaque_dest) as im:
        assert im.mode == "RGB"
        assert im.size == (30, 20)
        assert im.getpixel((10, 10)) == (40, 100, 180)

    # 3. Opaque RGBA (alpha uniformly 255) -> RGB PNG output
    opaque_rgba_src = tmp_path / "opaque_rgba.png"
    Image.new("RGBA", (40, 40), (90, 120, 30, 255)).save(opaque_rgba_src)
    opaque_rgba_dest = tmp_path / "out" / "opaque_rgba_out.png"
    had_alpha_flat, _, _ = transform_image_file(opaque_rgba_src, opaque_rgba_dest)
    assert had_alpha_flat is False
    with Image.open(opaque_rgba_dest) as im:
        assert im.mode == "RGB"
        assert im.getpixel((10, 10)) == (90, 120, 30)


class TestImageComposeMaskAndFeather:
    def test_mask_path_multiplies_foreground_alpha_and_resizes_mismatched_mask(self, tmp_path):
        """E2: mask_path applies a grayscale mask (white=keep, black=reveal bg, grey=blend)."""
        fg = tmp_path / "wip" / "fg.png"
        fg.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (60, 60), (240, 20, 20)).save(fg)

        # Create a 30x30 mask (half-res to test auto-resize): left=0, center=128, right=255
        mask = Image.new("L", (30, 30), 0)
        for x in range(10, 20):
            for y in range(30):
                mask.putpixel((x, y), 128)
        for x in range(20, 30):
            for y in range(30):
                mask.putpixel((x, y), 255)
        mask_path = tmp_path / "wip" / "mask.png"
        mask.save(mask_path)

        out = image_compose(
            source_path="wip/fg.png",
            destination_path="tmp/masked.png",
            project_root=str(tmp_path),
            background="black",
            mask_path="wip/mask.png",
        )
        assert not out.startswith("Error:"), out
        assert "mask: mask.png" in out

        with Image.open(tmp_path / "tmp" / "masked.png") as im:
            assert im.size == (60, 60)
            assert im.getpixel((5, 30)) == (0, 0, 0)         # black mask -> pure background
            assert im.getpixel((55, 30)) == (240, 20, 20)    # white mask -> full foreground
            mid_r, mid_g, mid_b = im.getpixel((30, 30))      # grey mask -> ~50% blend
            assert 105 <= mid_r <= 135
            assert mid_g <= 20 and mid_b <= 20

    def test_feather_px_softens_mask_and_opaque_and_cutout_edges(self, tmp_path):
        """E2: feather_px applies Gaussian edge feathering with mask_path, RGBA cutouts, and opaque sources."""
        fg = tmp_path / "wip" / "fg_red.png"
        fg.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (80, 80), (240, 0, 0)).save(fg)

        # Hard half-split mask at x=40
        mask = Image.new("L", (80, 80), 0)
        for x in range(40, 80):
            for y in range(80):
                mask.putpixel((x, y), 255)
        mask_path = tmp_path / "wip" / "split_mask.png"
        mask.save(mask_path)

        out_masked = image_compose(
            source_path="wip/fg_red.png",
            destination_path="tmp/feathered_masked.png",
            project_root=str(tmp_path),
            background="black",
            mask_path="wip/split_mask.png",
            feather_px=6,
        )
        assert not out_masked.startswith("Error:"), out_masked
        assert "mask: split_mask.png" in out_masked
        assert "feather_px: 6" in out_masked
        with Image.open(tmp_path / "tmp" / "feathered_masked.png") as im:
            # Far left stays black, far right stays full red, boundary at x=40 is softly blended
            assert im.getpixel((4, 40))[0] == 0
            assert im.getpixel((75, 40))[0] == 240
            seam_r = im.getpixel((40, 40))[0]
            assert 60 < seam_r < 200

        # Opaque source without mask + feather_px creates soft edge vignette onto background
        out_opaque = image_compose(
            source_path="wip/fg_red.png",
            destination_path="tmp/feathered_opaque.png",
            project_root=str(tmp_path),
            background="black",
            feather_px=6,
        )
        assert not out_opaque.startswith("Error:"), out_opaque
        assert "feather_px: 6" in out_opaque
        with Image.open(tmp_path / "tmp" / "feathered_opaque.png") as im:
            assert im.getpixel((40, 40))[0] > 230
            assert im.getpixel((0, 0))[0] < 80

    def test_mask_and_feather_validation_errors(self, tmp_path):
        src = _cutout(tmp_path)
        assert image_compose(
            source_path=str(src),
            destination_path="tmp/out.png",
            project_root=str(tmp_path),
            feather_px=-2,
        ).startswith("Error: feather_px must be >= 0")

        assert image_compose(
            source_path=str(src),
            destination_path="tmp/out.png",
            project_root=str(tmp_path),
            mask_path="wip/missing_mask.png",
        ).startswith("Error: mask not found:")

        assert image_compose(
            source_path=str(src),
            destination_path="tmp/out.png",
            project_root=str(tmp_path),
            mask_path="../outside_mask.png",
        ).startswith("Error: invalid mask_path:")


class TestMakeBoxMaskAndPlacementBox:
    def test_make_box_mask_hard_smoothstep_and_feather_sides(self):
        hard = make_box_mask((100, 80), (20, 10, 60, 50), feather_px=0)
        assert hard.mode == "L" and hard.size == (100, 80)
        assert hard.getpixel((40, 30)) == 255
        assert hard.getpixel((20, 10)) == 255
        assert hard.getpixel((19, 10)) == 0
        assert hard.getpixel((60, 50)) == 0

        soft = make_box_mask((100, 80), (20, 10, 60, 50), feather_px=6)
        # Strict 100% opacity everywhere at dist >= feather_px
        assert soft.getpixel((26, 16)) == 255
        assert soft.getpixel((40, 30)) == 255
        assert soft.getpixel((53, 43)) == 255
        # Smooth ramp along edges (0 at outer edge, intermediate inside)
        assert soft.getpixel((20, 30)) == 0
        assert 0 < soft.getpixel((23, 30)) < 255
        assert soft.getpixel((0, 0)) == 0

        # Frame-touching sides disabled -> crisp 255 right up to top/left/right borders
        top_strip = make_box_mask(
            (100, 80), (0, 0, 100, 40), feather_px=10, feather_sides=(False, False, False, True)
        )
        assert top_strip.getpixel((0, 0)) == 255
        assert top_strip.getpixel((99, 0)) == 255
        assert top_strip.getpixel((0, 20)) == 255
        assert top_strip.getpixel((50, 29)) == 255
        assert 0 < top_strip.getpixel((50, 35)) < 255
        assert top_strip.getpixel((50, 39)) == 0

        with pytest.raises(ValueError):
            make_box_mask((100, 80), (50, 10, 50, 50))
        with pytest.raises(ValueError):
            make_box_mask((100, 80), (10, 10, 40, 40), feather_px=-1)

    def test_resize_rgba_premultiplied_prevents_black_fringe(self):
        # White square floating on transparent black (0, 0, 0, 0)
        img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        for y in range(25, 75):
            for x in range(25, 75):
                img.putpixel((x, y), (255, 255, 255, 255))

        down = resize_rgba_premultiplied(img, (37, 37))
        assert down.mode == "RGBA" and down.size == (37, 37)
        semi_edges = [
            down.getpixel((x, y))
            for y in range(37)
            for x in range(37)
            if 20 < down.getpixel((x, y))[3] < 235
        ]
        assert semi_edges, "expected anti-aliased semi-transparent border pixels"
        for r, g, b, _ in semi_edges:
            assert min(r, g, b) >= 240, f"dark halo detected on semi-transparent edge: {(r, g, b)}"

        # Opaque image returns exact requested size cleanly
        op = Image.new("RGB", (60, 40), (10, 20, 30))
        assert resize_rgba_premultiplied(op, (30, 20)).size == (30, 20)

    def test_placement_box_edge_touching_keeps_frame_borders_crisp_and_interior_opaque(self, tmp_path):
        base = Image.new("RGB", (200, 200), (20, 40, 160))
        base_path = tmp_path / "wip" / "base.png"
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base.save(base_path)

        patch = Image.new("RGB", (200, 70), (240, 200, 10))
        patch_path = tmp_path / "wip" / "patch.png"
        patch.save(patch_path)

        out = image_compose(
            source_path="wip/patch.png",
            destination_path="tmp/edge_patch.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="0,0,1,0.35",
            feather_px=16,
        )
        assert not out.startswith("Error:"), out
        assert "Placed: (0, 0) 200x70" in out
        with Image.open(tmp_path / "tmp" / "edge_patch.png") as im:
            # Frame-touching top, left, and right borders stay 100% exact
            assert im.getpixel((0, 0)) == (240, 200, 10)
            assert im.getpixel((199, 0)) == (240, 200, 10)
            assert im.getpixel((0, 40)) == (240, 200, 10)
            assert im.getpixel((199, 40)) == (240, 200, 10)
            # Interior at dist >= feather_px (70 - 16 = 54) stays 100% opaque (no 97% bleed)
            assert im.getpixel((100, 50)) == (240, 200, 10)
            # Bottom interior seam smoothly blends into base
            seam_r, _, seam_b = im.getpixel((100, 62))
            assert 20 < seam_r < 240
            assert 40 < seam_b < 160
            # Untouched bottom matches base bit-exact
            assert im.getpixel((100, 70)) == (20, 40, 160)

    def test_placement_box_exact_coords_and_mutual_exclusion(self, tmp_path):
        base = Image.new("RGB", (200, 100), (20, 40, 160))
        base_path = tmp_path / "wip" / "base.png"
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base.save(base_path)

        patch = Image.new("RGB", (50, 30), (240, 200, 10))
        patch_path = tmp_path / "wip" / "patch.png"
        patch.save(patch_path)

        # Normalized box (0.25, 0.2, 0.75, 0.8) -> (50, 20, 150, 80) = 100x60
        out = image_compose(
            source_path="wip/patch.png",
            destination_path="tmp/placed.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="0.25,0.2,0.75,0.8",
        )
        assert not out.startswith("Error:"), out
        assert "placement_box: [50, 20, 150, 80]" in out
        assert "aspect_mismatch" not in out
        with Image.open(tmp_path / "tmp" / "placed.png") as im:
            assert im.getpixel((50, 20)) == (240, 200, 10)
            assert im.getpixel((149, 79)) == (240, 200, 10)
            assert im.getpixel((49, 20)) == (20, 40, 160)
            assert im.getpixel((150, 79)) == (20, 40, 160)

        # Aspect ratio mismatch diagnostic (square source into 2:1 box -> uniform contain fit, never stretched)
        sq = Image.new("RGB", (60, 60), (10, 200, 30))
        sq.save(tmp_path / "wip" / "sq.png")
        out_ar = image_compose(
            source_path="wip/sq.png",
            destination_path="tmp/placed_ar.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="20,10,120,60",
        )
        assert "box_fit: 50x50 in 100x50 box" in out_ar
        assert "Placed: (45, 10) 50x50" in out_ar
        with Image.open(tmp_path / "tmp" / "placed_ar.png") as im:
            assert im.getpixel((45, 10)) == (10, 200, 30)
            assert im.getpixel((94, 59)) == (10, 200, 30)
            assert im.getpixel((44, 35)) == (20, 40, 160)
            assert im.getpixel((95, 35)) == (20, 40, 160)

        # RGBA cutout slack reports @primary hint in box_fit
        cutout_sq = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
        for x in range(15, 45):
            for y in range(15, 45):
                cutout_sq.putpixel((x, y), (220, 30, 30, 255))
        cutout_sq.save(tmp_path / "wip" / "cutout_sq.png")
        out_rgba_fit = image_compose(
            source_path="wip/cutout_sq.png",
            destination_path="tmp/placed_rgba.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="20,10,120,60",
        )
        assert "box_fit: 50x50 in 100x50 box" in out_rgba_fit
        assert "@primary" in out_rgba_fit

        # contact_shadow=True aligns bottom of fitted fg to b_px (paste_y = b_px - fit_h)
        tall_fg = Image.new("RGB", (20, 60), (200, 20, 200))
        tall_fg.save(tmp_path / "wip" / "tall_fg.png")
        out_grounded = image_compose(
            source_path="wip/tall_fg.png",
            destination_path="tmp/placed_grounded.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="20,10,120,70",
            contact_shadow=True,
        )
        assert "Placed: (60, 10) 20x60" in out_grounded
        wide_fg = Image.new("RGB", (80, 40), (200, 20, 200))
        wide_fg.save(tmp_path / "wip" / "wide_fg.png")
        out_grounded_slack = image_compose(
            source_path="wip/wide_fg.png",
            destination_path="tmp/placed_grounded_slack.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="20,10,100,90",
            contact_shadow=True,
        )
        # 80x40 in 80x80 box grounded to b_px=90 -> paste_y = 90 - 40 = 50
        assert "Placed: (20, 50) 80x40" in out_grounded_slack

        # .seed sidecar logs params in wip/ for both image_compose and image_transform
        write_seed_sidecar_json(tmp_path / "wip" / "sq.png", seed=12345, engine="comfyui")
        image_transform(
            source_path="wip/sq.png",
            destination_path="wip/sq_tx.png",
            project_root=str(tmp_path),
            crop_box="10,10,50,50",
            flip="h",
            scale=0.5,
        )
        tx_meta = read_seed_sidecar(tmp_path / "wip" / "sq_tx.png")
        assert tx_meta["params"] == {"crop_box": "10,10,50,50", "flip": "h", "scale": 0.5}

        image_compose(
            source_path="wip/sq_tx.png",
            destination_path="wip/sq_comp.png",
            project_root=str(tmp_path),
            background="wip/base.png",
            placement_box="20,10,120,60",
            feather_px=4,
            contact_shadow=True,
        )
        comp_meta = read_seed_sidecar(tmp_path / "wip" / "sq_comp.png")
        assert comp_meta["params"] == {
            "background": "base.png",
            "placement_box": [20, 10, 120, 60],
            "placed_at": [45, 10],
            "placed_size": [50, 50],
            "feather_px": 4,
            "contact_shadow": True,
        }

        # Mutual exclusion with ground_y / offset_x / offset_y
        for kwargs in ({"ground_y": 80}, {"offset_x": 5}, {"offset_y": -5}):
            err = image_compose(
                source_path="wip/patch.png",
                destination_path="tmp/bad.png",
                project_root=str(tmp_path),
                background="wip/base.png",
                placement_box="50,20,150,80",
                **kwargs,
            )
            assert err.startswith("Error: placement_box cannot be combined")

        with pytest.raises(ValueError):
            compose_onto_canvas(patch, background=base, placement_box="50,20,150,80", offset_x=4)

    def test_crop_edit_compose_roundtrip_preserves_outside_and_feathers_seam(self, tmp_path):
        base = Image.new("RGB", (200, 100), (15, 60, 180))
        base_path = tmp_path / "wip" / "plate.png"
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base.save(base_path)

        # 1. Crop normalized region -> (50, 20, 150, 80)
        res_crop = image_transform(
            source_path="wip/plate.png",
            destination_path="tmp/crop.png",
            project_root=str(tmp_path),
            crop_box="0.25,0.2,0.75,0.8",
        )
        assert not res_crop.startswith("Error:"), res_crop
        crop_path = tmp_path / "tmp" / "crop.png"
        with Image.open(crop_path) as cropped:
            assert cropped.size == (100, 60)

        # 2. Simulate edit inside cropped patch
        Image.new("RGB", (100, 60), (235, 30, 30)).save(crop_path)

        # 3. Replace back using identical placement_box + feather_px=4
        res_comp = image_compose(
            source_path="tmp/crop.png",
            destination_path="tmp/replaced.png",
            project_root=str(tmp_path),
            background="wip/plate.png",
            placement_box="0.25,0.2,0.75,0.8",
            feather_px=4,
        )
        assert not res_comp.startswith("Error:"), res_comp
        with Image.open(tmp_path / "tmp" / "replaced.png") as out:
            assert out.size == (200, 100)
            # Far outside box stays bit-identical to base
            assert out.getpixel((10, 10)) == (15, 60, 180)
            assert out.getpixel((190, 90)) == (15, 60, 180)
            assert out.getpixel((49, 50)) == (15, 60, 180)
            # Interior matches edited patch exactly
            assert out.getpixel((100, 50)) == (235, 30, 30)
            # Edge inside box is feathered between base and edited patch
            edge_r, _, edge_b = out.getpixel((52, 50))
            assert 15 < edge_r < 235
            assert 30 < edge_b < 180

