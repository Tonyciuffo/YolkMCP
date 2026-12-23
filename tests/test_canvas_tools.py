from pathlib import Path
from PIL import Image

from yolkmcp_studio.core.canvas_grid import grid_cell_boxes
from yolkmcp.core.io_manager import (
    get_sidecar_bulk,
    read_seed_sidecar,
    read_seed_value,
    write_seed_sidecar_json,
)
from yolkmcp_studio.packs.media2d.canvas_compose import canvas_compose
from yolkmcp_studio.packs.media2d.canvas_slice import canvas_slice


def test_compose_and_slice_2x2_turnaround(tmp_path):
    # Setup reference image
    ref_dir = tmp_path / "wip"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ref_dir / "char_hero_ref.png"
    Image.new("RGB", (1024, 1024), (200, 40, 40)).save(ref_path)

    # Compose 2x2 turnaround grid with ref in Q1
    dest_path = "wip/char_hero_face_grid.png"
    res = canvas_compose(
        destination_path=dest_path,
        project_root=str(tmp_path),
        references=[str(ref_path)],
        cols=2,
        rows=2,
        cell_width=1024,
        cell_height=1024,
    )
    assert "Canvas composed: wip/char_hero_face_grid.png (2048x2048)" in res
    assert "Grid: 2x2 (1 populated, 3 awaiting generation)" in res

    # Verify canvas on disk: Q1 has ref colour, Q2..Q4 are neutral grey (128, 128, 128)
    grid_img_path = tmp_path / dest_path
    assert grid_img_path.is_file()
    with Image.open(grid_img_path) as im:
        assert im.size == (2048, 2048)
        assert im.getpixel((500, 500)) == (200, 40, 40)      # Q1: populated
        assert im.getpixel((1500, 500)) == (128, 128, 128)   # Q2: neutral grey
        assert im.getpixel((500, 1500)) == (128, 128, 128)  # Q3: neutral grey
        assert im.getpixel((1500, 1500)) == (128, 128, 128)  # Q4: neutral grey

    grid_meta = read_seed_sidecar(grid_img_path)
    assert grid_meta["width"] == 2048
    assert grid_meta["height"] == 2048
    assert grid_meta["resolution"] == "2048x2048"
    assert get_sidecar_bulk(grid_meta, "boxes") is None


def test_compose_and_slice_3x1_stripe(tmp_path):
    # Setup 2 references: Q1 = Identity Anchor, Q2 = 3D Pose Proxy
    wip_dir = tmp_path / "wip"
    wip_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ref1 = wip_dir / "char_hero_face_34_l.png"
    ref2 = tmp_dir / "vid_hero_face_turntable_f0060.png"
    Image.new("RGB", (1024, 1024), (10, 200, 10)).save(ref1)
    Image.new("RGB", (1024, 1024), (10, 10, 200)).save(ref2)

    # Compose 3x1 stripe: Q1=ref1, Q2=ref2, Q3=empty grey
    stripe_dest = "tmp/char_hero_face_back_stripe.png"
    res = canvas_compose(
        destination_path=stripe_dest,
        project_root=str(tmp_path),
        references=[str(ref1), str(ref2)],
        cols=3,
        rows=1,
        cell_width=1024,
        cell_height=1024,
    )
    assert "Canvas composed: tmp/char_hero_face_back_stripe.png (3072x1024)" in res
    assert "Grid: 3x1 (2 populated, 1 awaiting generation)" in res

    stripe_file = tmp_path / stripe_dest
    assert stripe_file.is_file()
    with Image.open(stripe_file) as im:
        assert im.size == (3072, 1024)
        assert im.getpixel((500, 500)) == (10, 200, 10)     # Panel 1: Identity
        assert im.getpixel((1500, 500)) == (10, 10, 200)    # Panel 2: Pose Proxy
        assert im.getpixel((2500, 500)) == (128, 128, 128)  # Panel 3: Target

    # Slice panel 3 to target canonical view using custom views string
    slice_res = canvas_slice(
        source_path=stripe_dest,
        project_root=str(tmp_path),
        name="hero",
        cols=3,
        rows=1,
        views=",,face_back",
    )
    assert "face_back:" in slice_res
    out_back = wip_dir / "char_hero_face_back.png"
    assert out_back.is_file()
    with Image.open(out_back) as im:
        assert im.size == (1024, 1024)
        assert im.getpixel((500, 500)) == (128, 128, 128)


def test_canvas_slice_missing_file(tmp_path):
    res = canvas_slice(
        source_path="nonexistent.png",
        project_root=str(tmp_path),
        name="eve",
    )
    assert res.startswith("Error:")
    assert "not found" in res.lower()


def test_canvas_slice_defaults_to_q1_q4_and_accepts_explicit_views_csv(tmp_path):
    """V4.1 pure geometry: canvas_slice defaults to q1..qN when views='', and uses explicit CSV views when provided."""
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "char_elena_face_grid.png"

    # Create a 2048x2048 mock canvas with 4 quadrants in distinct colors (row-major: TL, TR, BL, BR)
    grid = Image.new("RGB", (2048, 2048))
    q1 = Image.new("RGB", (1024, 1024), (255, 0, 0))    # Red: TL
    q2 = Image.new("RGB", (1024, 1024), (0, 255, 0))    # Green: TR
    q3 = Image.new("RGB", (1024, 1024), (0, 0, 255))    # Blue: BL
    q4 = Image.new("RGB", (1024, 1024), (255, 255, 0))  # Yellow: BR
    grid.paste(q1, (0, 0))
    grid.paste(q2, (1024, 0))
    grid.paste(q3, (0, 1024))
    grid.paste(q4, (1024, 1024))
    grid.save(grid_path)
    write_seed_sidecar_json(grid_path, 20261027, engine="comfyui")

    # 1. Default views="" -> pure q1..q4
    res_default = canvas_slice(
        source_path="wip/char_elena_face_grid.png",
        project_root=str(tmp_path),
    )
    assert "4-views canvas sliced (4 views):" in res_default
    for idx, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], start=1):
        assert f"[Q{idx}] q{idx}:" in res_default
        q_file = tmp_path / "wip" / f"char_elena_q{idx}.png"
        assert q_file.is_file()
        with Image.open(q_file) as im:
            assert im.size == (1024, 1024)
            assert im.getpixel((500, 500)) == color

    # 2. Explicit CSV views -> canonical view filenames + lineage sidecar propagation
    res = canvas_slice(
        source_path="wip/char_elena_face_grid.png",
        project_root=str(tmp_path),
        views="ref,face_34_l,face_34_r,face_back",
    )
    assert "4-views canvas sliced (4 views):" in res
    assert "[Q1] ref:" in res
    assert "[Q2] face_34_l:" in res
    assert "[Q3] face_34_r:" in res
    assert "[Q4] face_back:" in res

    f34 = tmp_path / "wip" / "char_elena_face_34_l.png"
    f34r = tmp_path / "wip" / "char_elena_face_34_r.png"
    fback = tmp_path / "wip" / "char_elena_face_back.png"
    fref = tmp_path / "wip" / "char_elena_ref.png"
    assert f34.is_file() and f34r.is_file() and fback.is_file() and fref.is_file()

    for path, color in [
        (fref, (255, 0, 0)),
        (f34, (0, 255, 0)),
        (f34r, (0, 0, 255)),
        (fback, (255, 255, 0)),
    ]:
        with Image.open(path) as im:
            assert im.size == (1024, 1024)
            assert im.getpixel((500, 500)) == color

    s34 = tmp_path / "wip" / "char_elena_face_34_l.seed"
    assert s34.is_file()
    assert read_seed_value(s34) == "20261027"
    meta34 = read_seed_sidecar(s34)
    assert meta34.get("seed") == 20261027
    assert meta34.get("tool") == "canvas_slice"
    assert meta34["lineage"] == {
        "grid_seed": 20261027,
        "grid_source": "char_elena_face_grid.png",
    }
    assert meta34["width"] == 1024
    assert meta34["height"] == 1024
    assert meta34["resolution"] == "1024x1024"
    assert get_sidecar_bulk(meta34, "boxes") is None


def test_canvas_slice_unprefixed_saves_alongside_source(tmp_path):
    """Unprefixed tmp/sheet.png with views='' and name='' saves tmp/sheet_q1.png..sheet_q4.png."""
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = tmp_dir / "sheet.png"
    grid = Image.new("RGB", (200, 200))
    colors = [(220, 40, 40), (40, 220, 40), (40, 40, 220), (220, 220, 40)]
    boxes = [(0, 0), (100, 0), (0, 100), (100, 100)]
    for rgb, (ox, oy) in zip(colors, boxes):
        grid.paste(Image.new("RGB", (100, 100), rgb), (ox, oy))
    grid.save(sheet_path)

    res = canvas_slice(source_path="tmp/sheet.png", project_root=str(tmp_path))
    assert "4-views canvas sliced (4 views):" in res
    assert not (tmp_path / "wip").exists()

    for idx, expected_rgb in enumerate(colors, start=1):
        out_q = tmp_dir / f"sheet_q{idx}.png"
        assert out_q.is_file()
        with Image.open(out_q) as im:
            assert im.size == (100, 100)
            assert im.getpixel((50, 50)) == expected_rgb


def test_canvas_slice_overwrites_seed_with_grid_seed_and_records_lineage(tmp_path):
    """canvas_slice propagates grid_seed as authoritative seed and records grid_seed/grid_source/previous_seed under lineage."""
    import inspect

    assert "preserve_own_seed" not in inspect.signature(canvas_slice).parameters

    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "char_eve_face_grid.png"
    fback = tmp_path / "wip" / "char_eve_face_back.png"

    grid = Image.new("RGB", (2048, 2048), (128, 128, 128))
    grid.save(grid_path)
    write_seed_sidecar_json(grid_path, 999999, engine="comfyui", tool="render_image_comfyui_flux3")

    # Destination previously had an individual re-render seed
    Image.new("RGB", (1024, 1024), (200, 200, 200)).save(fback)
    write_seed_sidecar_json(fback, 777111, engine="comfyui", tool="render_image_comfyui_krea2")

    res = canvas_slice(
        source_path="wip/char_eve_face_grid.png",
        project_root=str(tmp_path),
        views="ref,face_34_l,face_34_r,face_back",
    )
    assert "4-views canvas sliced" in res

    back_meta = read_seed_sidecar(tmp_path / "wip" / "char_eve_face_back.seed")
    assert back_meta.get("seed") == 999999
    assert back_meta.get("tool") == "canvas_slice"
    assert back_meta["lineage"] == {
        "grid_seed": 999999,
        "grid_source": "char_eve_face_grid.png",
        "previous_seed": 777111,
    }

    # Freshly sliced views without a differing prior seed do not record previous_seed
    f34_meta = read_seed_sidecar(tmp_path / "wip" / "char_eve_face_34_l.seed")
    assert f34_meta.get("seed") == 999999
    assert "previous_seed" not in f34_meta.get("lineage", {})


def test_canvas_slice_prop_grid_defaults_q1_q4_and_explicit_views(tmp_path):
    """canvas_slice on wip/prop_{name}_prop_grid.png defaults to q1..q4 and supports explicit CSV views."""
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "prop_lantern_prop_grid.png"
    grid = Image.new("RGB", (2048, 2048))
    grid.paste(Image.new("RGB", (1024, 1024), (255, 0, 0)), (0, 0))        # Q1: front_l (45°)
    grid.paste(Image.new("RGB", (1024, 1024), (0, 255, 0)), (1024, 0))     # Q2: rear_l (135°)
    grid.paste(Image.new("RGB", (1024, 1024), (0, 0, 255)), (0, 1024))     # Q3: rear_r (225°)
    grid.paste(Image.new("RGB", (1024, 1024), (255, 255, 0)), (1024, 1024))# Q4: front_r (315°)
    grid.save(grid_path)

    res_q = canvas_slice(source_path="wip/prop_lantern_prop_grid.png", project_root=str(tmp_path))
    assert "4-views canvas sliced (4 views):" in res_q
    assert (tmp_path / "wip" / "prop_lantern_q1.png").is_file()
    assert (tmp_path / "wip" / "prop_lantern_q4.png").is_file()

    res = canvas_slice(
        source_path="wip/prop_lantern_prop_grid.png",
        project_root=str(tmp_path),
        views="front_l,rear_l,rear_r,front_r",
    )
    assert "4-views canvas sliced (4 views):" in res
    for view, expected_rgb in [
        ("front_l", (255, 0, 0)),
        ("rear_l", (0, 255, 0)),
        ("rear_r", (0, 0, 255)),
        ("front_r", (255, 255, 0)),
    ]:
        out_p = tmp_path / "wip" / f"prop_lantern_{view}.png"
        assert out_p.is_file()
        with Image.open(out_p) as im:
            assert im.getpixel((500, 500)) == expected_rgb


def test_canvas_slice_resolution_agnostic(tmp_path):
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "char_eve_face_grid.png"

    # Canvas created from 512x512 quadrants -> 1024x1024 total canvas
    grid = Image.new("RGB", (1024, 1024), (128, 128, 128))
    grid.save(grid_path)

    res = canvas_slice(
        source_path="wip/char_eve_face_grid.png",
        project_root=str(tmp_path),
    )
    assert "4-views canvas sliced" in res
    q2 = tmp_path / "wip" / "char_eve_q2.png"
    with Image.open(q2) as im:
        assert im.size == (512, 512)


def test_slice_horizontal_strip_4x1(tmp_path):
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    strip_path = tmp_path / "wip" / "char_hero_face_grid.png"
    strip = Image.new("RGB", (4096, 1024), (100, 150, 200))
    strip.save(strip_path)

    res = canvas_slice(
        source_path="wip/char_hero_face_grid.png",
        project_root=str(tmp_path),
        cols=4,
        rows=1,
    )
    assert "4-views canvas sliced (4 views):" in res
    q2 = tmp_path / "wip" / "char_hero_q2.png"
    assert q2.is_file()
    with Image.open(q2) as im:
        assert im.size == (1024, 1024)


def test_slice_vertical_strip_1x4(tmp_path):
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    strip_path = tmp_path / "wip" / "char_hero_face_grid.png"
    strip = Image.new("RGB", (1024, 4096), (100, 150, 200))
    strip.save(strip_path)

    res = canvas_slice(
        source_path="wip/char_hero_face_grid.png",
        project_root=str(tmp_path),
        cols=1,
        rows=4,
    )
    assert "4-views canvas sliced (4 views):" in res
    q2 = tmp_path / "wip" / "char_hero_q2.png"
    assert q2.is_file()
    with Image.open(q2) as im:
        assert im.size == (1024, 1024)


def test_canvas_slice_prop_explicit_views(tmp_path):
    """canvas_slice on a prefixed prop grid with explicit views routes to wip/prop_{name}_{view}.png."""
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "prop_sword_grid.png"

    grid = Image.new("RGB", (2048, 2048))
    q1 = Image.new("RGB", (1024, 1024), (255, 0, 0))    # Red: front_l
    q2 = Image.new("RGB", (1024, 1024), (0, 255, 0))    # Green: rear_l
    q3 = Image.new("RGB", (1024, 1024), (0, 0, 255))    # Blue: rear_r
    q4 = Image.new("RGB", (1024, 1024), (255, 255, 0))  # Yellow: front_r
    grid.paste(q1, (0, 0))
    grid.paste(q2, (1024, 0))
    grid.paste(q3, (0, 1024))
    grid.paste(q4, (1024, 1024))
    grid.save(grid_path)

    res = canvas_slice(
        source_path="wip/prop_sword_grid.png",
        project_root=str(tmp_path),
        views="front_l,rear_l,rear_r,front_r",
    )
    assert "4-views canvas sliced (4 views):" in res
    assert "[Q1] front_l:" in res
    assert "[Q2] rear_l:" in res
    assert "[Q3] rear_r:" in res
    assert "[Q4] front_r:" in res

    ffront_l = tmp_path / "wip" / "prop_sword_front_l.png"
    frear_l = tmp_path / "wip" / "prop_sword_rear_l.png"
    frear_r = tmp_path / "wip" / "prop_sword_rear_r.png"
    ffront_r = tmp_path / "wip" / "prop_sword_front_r.png"
    assert ffront_l.is_file() and frear_l.is_file() and frear_r.is_file() and ffront_r.is_file()

    for path, color in [
        (ffront_l, (255, 0, 0)),   # Q1=TL
        (frear_l, (0, 255, 0)),    # Q2=TR
        (frear_r, (0, 0, 255)),    # Q3=BL
        (ffront_r, (255, 255, 0)), # Q4=BR
    ]:
        with Image.open(path) as im:
            assert im.size == (1024, 1024)
            assert im.getpixel((500, 500)) == color


def test_canvas_slice_loc_explicit_views(tmp_path):
    """canvas_slice on a prefixed location grid with explicit views routes to wip/loc_{name}_{view}.png."""
    (tmp_path / "wip").mkdir(parents=True, exist_ok=True)
    grid_path = tmp_path / "wip" / "loc_greenhouse_grid.png"

    grid = Image.new("RGB", (2048, 2048))
    q1 = Image.new("RGB", (1024, 1024), (255, 0, 0))    # Red: wide
    q2 = Image.new("RGB", (1024, 1024), (0, 255, 0))    # Green: detail_1
    q3 = Image.new("RGB", (1024, 1024), (0, 0, 255))    # Blue: detail_2
    q4 = Image.new("RGB", (1024, 1024), (255, 255, 0))  # Yellow: overhead
    grid.paste(q1, (0, 0))
    grid.paste(q2, (1024, 0))
    grid.paste(q3, (0, 1024))
    grid.paste(q4, (1024, 1024))
    grid.save(grid_path)

    res = canvas_slice(
        source_path="wip/loc_greenhouse_grid.png",
        project_root=str(tmp_path),
        views="wide,detail_1,detail_2,overhead",
    )
    assert "4-views canvas sliced (4 views):" in res
    assert "[Q1] wide:" in res
    assert "[Q2] detail_1:" in res
    assert "[Q3] detail_2:" in res
    assert "[Q4] overhead:" in res

    for view_name, color in [
        ("wide", (255, 0, 0)),        # Q1=TL
        ("detail_1", (0, 255, 0)),    # Q2=TR
        ("detail_2", (0, 0, 255)),    # Q3=BL
        ("overhead", (255, 255, 0)),  # Q4=BR
    ]:
        out_path = tmp_path / "wip" / f"loc_greenhouse_{view_name}.png"
        assert out_path.is_file()
        with Image.open(out_path) as im:
            assert im.size == (1024, 1024)
            assert im.getpixel((500, 500)) == color


def test_direct_canvas_grid_compose_and_slice(tmp_path):
    from yolkmcp_studio.core.canvas_grid import grid_cell_boxes, grid_compose_canvas, grid_slice_image

    img1 = tmp_path / "cell1.png"
    img2 = tmp_path / "cell2.png"
    img3 = tmp_path / "cell3.png"
    Image.new("RGB", (256, 256), (255, 0, 0)).save(img1)
    Image.new("RGB", (256, 256), (0, 255, 0)).save(img2)
    Image.new("RGB", (256, 256), (0, 0, 255)).save(img3)

    grid_dest = tmp_path / "composed_grid.png"
    out_path = grid_compose_canvas(
        references=[img1, img2, img3],
        destination_path=grid_dest,
        cols=2,
        rows=2,
        cell_size=(256, 256),
    )
    assert out_path.is_file()
    with Image.open(out_path) as im:
        assert im.size == (512, 512)

    # Now slice all 4 quadrants with grid_slice_image (row-major: Q1=TL, Q2=TR, Q3=BL, Q4=BR)
    output_paths = {f"q{i}": tmp_path / f"q{i}.png" for i in range(1, 5)}
    saved = grid_slice_image(
        source_path=grid_dest,
        output_paths=output_paths,
        target_quadrant_size=(256, 256),
        cols=2,
        rows=2,
    )
    expected_2x2 = {
        "q1": (255, 0, 0),    # TL
        "q2": (0, 255, 0),    # TR
        "q3": (0, 0, 255),    # BL
        "q4": (128, 128, 128),  # BR empty cell is neutral grey
    }
    for q_key, expected_rgb in expected_2x2.items():
        assert q_key in saved and saved[q_key].is_file()
        with Image.open(saved[q_key]) as q_im:
            assert q_im.size == (256, 256)
            assert q_im.getpixel((10, 10)) == expected_rgb

    # 3x3 symmetry assertion: grid_cell_boxes, grid_compose_canvas, and grid_slice_image
    # share identical row-major cell coordinates (L->R, T->B).
    expected_boxes_3x3 = [
        ("q1", (0, 0, 64, 64)),
        ("q2", (64, 0, 128, 64)),
        ("q3", (128, 0, 192, 64)),
        ("q4", (0, 64, 64, 128)),
        ("q5", (64, 64, 128, 128)),
        ("q6", (128, 64, 192, 128)),
        ("q7", (0, 128, 64, 192)),
        ("q8", (64, 128, 128, 192)),
        ("q9", (128, 128, 192, 192)),
    ]
    assert grid_cell_boxes(192, 192, 3, 3) == expected_boxes_3x3

    colors_3x3 = [(20 + i * 25, 240 - i * 20, (i * 41) % 255) for i in range(9)]
    refs_3x3 = []
    for idx, color in enumerate(colors_3x3, start=1):
        p = tmp_path / f"cell3x3_{idx}.png"
        Image.new("RGB", (64, 64), color).save(p)
        refs_3x3.append(p)

    grid_3x3 = tmp_path / "grid_3x3.png"
    grid_compose_canvas(
        references=refs_3x3,
        destination_path=grid_3x3,
        cols=3,
        rows=3,
        cell_size=(64, 64),
    )
    with Image.open(grid_3x3) as im3:
        assert im3.size == (192, 192)
        for (_qk, (x0, y0, x1, y1)), expected_rgb in zip(expected_boxes_3x3, colors_3x3):
            assert im3.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) == expected_rgb

    out_3x3 = {f"q{i}": tmp_path / f"slice3x3_q{i}.png" for i in range(1, 10)}
    sliced_3x3 = grid_slice_image(source_path=grid_3x3, output_paths=out_3x3, cols=3, rows=3)
    for i, expected_rgb in enumerate(colors_3x3, start=1):
        q_key = f"q{i}"
        assert q_key in sliced_3x3 and sliced_3x3[q_key].is_file()
        with Image.open(sliced_3x3[q_key]) as q_im:
            assert q_im.size == (64, 64)
            assert q_im.getpixel((32, 32)) == expected_rgb


def test_non_square_grid_compose_slice_round_trip(tmp_path: Path):
    """grid_cell_boxes, canvas_compose, and canvas_slice preserve non-square cell geometry."""
    expected_boxes = [
        ("q1", (0, 0, 72, 120)),
        ("q2", (72, 0, 144, 120)),
        ("q3", (0, 120, 72, 240)),
        ("q4", (72, 120, 144, 240)),
    ]
    assert grid_cell_boxes(144, 240, cols=2, rows=2) == expected_boxes

    cell_colors = [
        (220, 40, 40),
        (40, 220, 40),
        (40, 40, 220),
        (220, 220, 40),
    ]
    wip_dir = tmp_path / "wip"
    wip_dir.mkdir(parents=True, exist_ok=True)
    ref_paths = []
    for idx, rgb in enumerate(cell_colors, start=1):
        rel = f"wip/nonsq_q{idx}.png"
        Image.new("RGB", (72, 120), rgb).save(tmp_path / rel)
        ref_paths.append(rel)

    comp_out = canvas_compose(
        destination_path="wip/char_hero_body_grid.png",
        project_root=str(tmp_path),
        references=ref_paths,
        cols=2,
        rows=2,
        cell_width=72,
        cell_height=120,
    )
    assert not comp_out.startswith("Error:"), comp_out

    with Image.open(tmp_path / "wip" / "char_hero_body_grid.png") as grid_im:
        assert grid_im.size == (144, 240)
        centers = [(36, 60), (108, 60), (36, 180), (108, 180)]
        for center, expected_rgb in zip(centers, cell_colors):
            assert grid_im.getpixel(center) == expected_rgb

    slice_out = canvas_slice(
        source_path="wip/char_hero_body_grid.png",
        project_root=str(tmp_path),
        cols=2,
        rows=2,
        views="body_ref,body_34_l,body_34_r,body_back",
    )
    assert not slice_out.startswith("Error:"), slice_out

    expected_views = ["body_ref", "body_34_l", "body_34_r", "body_back"]
    for view, expected_rgb in zip(expected_views, cell_colors):
        out_file = tmp_path / "wip" / f"char_hero_{view}.png"
        assert out_file.is_file(), f"Missing sliced PNG for {view} (output: {slice_out})"
        with Image.open(out_file) as cell_im:
            assert cell_im.size == (72, 120)
            assert cell_im.getpixel((36, 60)) == expected_rgb


def test_canvas_slice_reports_clean_dimensions_without_bbox_tags(tmp_path: Path):
    """canvas_slice reports clean (WxH) without bbox source tags/h_ratio and stores width/height without bulk.boxes."""
    wip_dir = tmp_path / "wip"
    wip_dir.mkdir(parents=True, exist_ok=True)
    grid_path = wip_dir / "char_src_face_grid.png"
    Image.new("RGB", (256, 256), (128, 128, 128)).save(grid_path)

    res = canvas_slice(
        source_path="wip/char_src_face_grid.png",
        project_root=str(tmp_path),
        cols=2,
        rows=2,
    )
    lines = [line for line in res.splitlines() if line.startswith("- [Q")]
    assert len(lines) == 4
    for idx, line in enumerate(lines, start=1):
        assert line.startswith(f"- [Q{idx}] q{idx}:")
        assert line.endswith("(128x128)")
        for forbidden in ("src=", "studio_bg_diff", "grabcut_saliency", "alpha_mask", "h_ratio"):
            assert forbidden not in line
        meta = read_seed_sidecar(wip_dir / f"char_src_q{idx}.png")
        assert meta["width"] == 128
        assert meta["height"] == 128
        assert meta["resolution"] == "128x128"
        assert get_sidecar_bulk(meta, "boxes") is None
