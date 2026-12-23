"""The PDF reading and rasterizing tools, against PDFs produced by the real renderer."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yolkmcp_studio.core.html_parser import sanitize_pdf_text
from yolkmcp_studio.core.image_io import optimize_raster_for_pdf
from yolkmcp_studio.packs.docs import analyze_pdf, doc_html_to_pdf, doc_rasterize_pdf


@pytest.fixture
def img_2x1(tmp_path):
    """A source image with a 2:1 aspect."""
    path = tmp_path / "wide.png"
    Image.new("RGB", (200, 100), "white").save(path)
    return path


@pytest.fixture
def sheet(tmp_path, img_2x1):
    """A PDF whose image is drawn into a square frame, so its placement is stretched.

    Minimal and self-contained: the questions under test are what landed in the file and at
    what size, not how a particular sheet template lays out.
    """
    (tmp_path / "sheet.html").write_text(
        "<html><body><h1>HEADWORD</h1>"
        f'<img src="{img_2x1.as_posix()}" width="200" height="200" />'
        "</body></html>",
        encoding="utf-8",
    )
    result = doc_html_to_pdf.doc_html_to_pdf(
        source_path="sheet.html", destination_path="sheet.pdf",
        project_root=str(tmp_path),
    )
    assert result.startswith("PDF exported:")
    return tmp_path


class TestAnalyzePdf:
    def test_reports_pages_and_page_size(self, sheet):
        report = json.loads(analyze_pdf.analyze_pdf(
            source_path="sheet.pdf", project_root=str(sheet)))
        assert report["status"] == "success"
        assert report["pages"] >= 1
        width, height = report["page_size_pt"]
        assert width > 0 and height > 0

    def test_counts_the_images_actually_drawn(self, sheet):
        report = json.loads(analyze_pdf.analyze_pdf(
            source_path="sheet.pdf", project_root=str(sheet)))
        assert report["image_count"] == 1
        placement = report["images"][0]
        assert placement["source_px"] == [200, 100]

    def test_reports_each_size_in_pt_and_mm(self, sheet):
        placement = json.loads(analyze_pdf.analyze_pdf(
            source_path="sheet.pdf", project_root=str(sheet)))["images"][0]
        assert placement["drawn_pt"][0] > 0 and placement["drawn_pt"][1] > 0
        assert placement["drawn_mm"][1] == pytest.approx(
            placement["drawn_pt"][1] * 25.4 / 72, abs=0.02)

    def test_flags_a_stretched_placement(self, sheet):
        """The defect the reader exists for: an image drawn at an aspect its source does
        not have. The square frame here holds a 4:3 source, so it must be flagged."""
        report = json.loads(analyze_pdf.analyze_pdf(
            source_path="sheet.pdf", project_root=str(sheet)))
        assert any(img["stretched"] for img in report["images"])
        for img in report["images"]:
            assert img["drawn_aspect"] != pytest.approx(img["source_aspect"], abs=0.01)

    def test_contains_searches_the_text(self, sheet):
        report = json.loads(analyze_pdf.analyze_pdf(
            source_path="sheet.pdf", project_root=str(sheet), contains="HEADWORD,Nonsense"))
        assert report["contains"]["HEADWORD"] is True
        assert report["contains"]["Nonsense"] is False
        assert report["text_chars"] > 0

    def test_missing_source_errors(self, tmp_path):
        result = analyze_pdf.analyze_pdf(source_path="nope.pdf", project_root=str(tmp_path))
        assert result.startswith("Error: source file not found:")

    def test_empty_pdf_reports_zero_images(self, tmp_path):
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument.new()
        doc.new_page(595, 842)
        doc.save(tmp_path / "blank.pdf")
        doc.close()
        report = json.loads(analyze_pdf.analyze_pdf(
            source_path="blank.pdf", project_root=str(tmp_path)))
        assert report["image_count"] == 0
        assert report["text_chars"] == 0


class TestDocRasterizePdf:
    def test_raster_at_the_requested_width(self, sheet):
        report = json.loads(doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="out.png",
            width=800, project_root=str(sheet)))
        assert report["status"] == "success"
        assert report["width"] == 800
        with Image.open(sheet / "out.png") as img:
            assert img.size == (800, report["height"])

    def test_default_width_is_1080(self, sheet):
        report = json.loads(doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="default.png",
            project_root=str(sheet)))
        assert report["status"] == "success"
        assert report["width"] == 1080
        assert report["height"] > 0

    def test_height_follows_the_page_aspect(self, sheet):
        report = json.loads(doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="out.png",
            width=1000, project_root=str(sheet)))
        expected = round(1000 * report["height"] / 1000)
        assert report["height"] == expected
        assert report["dpi"] > 0

    def test_two_widths_give_the_same_shape(self, sheet):
        a = json.loads(doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="a.png", width=400,
            project_root=str(sheet)))
        b = json.loads(doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="b.png", width=1200,
            project_root=str(sheet)))
        assert a["height"] / a["width"] == pytest.approx(
            b["height"] / b["width"], abs=0.01)

    def test_page_out_of_range_errors(self, sheet):
        result = doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="out.png",
            width=400, page=99, project_root=str(sheet))
        assert result.startswith("Error: page 99 out of range")

    def test_bad_width_errors(self, sheet):
        result = doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="sheet.pdf", destination_path="out.png",
            width=0, project_root=str(sheet))
        assert result.startswith("Error: width must be positive")

    def test_missing_source_errors(self, tmp_path):
        result = doc_rasterize_pdf.doc_rasterize_pdf(
            source_path="nope.pdf", destination_path="out.png",
            width=400, project_root=str(tmp_path))
        assert result.startswith("Error: source file not found:")


class TestConvertReportsWhatItEmbedded:
    """The producer states how many images landed, so a silently empty sheet is visible
    in the tool's own return value."""

    def test_counts_embedded_images(self, sheet):
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="sheet.html", destination_path="again.pdf",
            project_root=str(sheet))
        assert "(1 image placed)" in result

    def test_plural_when_several(self, tmp_path):
        from PIL import Image
        cells = []
        for name in ("a.png", "b.png"):
            Image.new("RGB", (64, 64), "white").save(tmp_path / name)
            cells.append(f'<img src="{(tmp_path / name).as_posix()}" />')
        (tmp_path / "two.html").write_text(
            "<html><body>" + "".join(cells) + "</body></html>", encoding="utf-8")
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="two.html", destination_path="two.pdf",
            project_root=str(tmp_path))
        assert "(2 images placed)" in result

    def test_missing_image_warning_still_wins(self, tmp_path):
        (tmp_path / "s.html").write_text(
            '<html><body><img src="gone.png"></body></html>', encoding="utf-8")
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="s.html", destination_path="s.pdf", project_root=str(tmp_path))
        assert "warning: 1 referenced image missing" in result
        assert "placed" not in result

    def test_no_warning_and_no_count_when_images_are_missing(self, tmp_path):
        """Keeps the existing contract: 'warning' never appears on a clean conversion."""
        Image.new("RGB", (8, 8)).save(tmp_path / "ok.png")
        (tmp_path / "s.html").write_text(
            f'<html><body><img src="{(tmp_path / "ok.png").as_posix()}"></body></html>',
            encoding="utf-8")
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="s.html", destination_path="s.pdf", project_root=str(tmp_path))
        assert "warning" not in result

    def test_sanitizes_extended_latin_diacritics(self, tmp_path):
        """Extended characters like 'ē' are decomposed to avoid black boxes in PDF output."""
        html = "<html><body><h1>Helénē di Sparta</h1></body></html>"
        sanitized = sanitize_pdf_text(html)
        assert "Heléne" in sanitized
        assert "ē" not in sanitized

    def test_project_root_fallback_resolves_relative_asset(self, tmp_path):
        """HTML inside wip/ referencing assets/front.png resolves relative to project_root."""
        (tmp_path / "assets").mkdir()
        (tmp_path / "wip").mkdir()
        Image.new("RGB", (120, 90), "navy").save(tmp_path / "assets" / "front.png")
        (tmp_path / "wip" / "sheet.html").write_text(
            '<html><body><img src="assets/front.png" /></body></html>',
            encoding="utf-8",
        )
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="wip/sheet.html",
            destination_path="wip/sheet.pdf",
            project_root=str(tmp_path),
        )
        assert result.startswith("PDF exported:")
        assert "warning" not in result
        assert "1 image placed" in result
        assert (tmp_path / "wip" / "sheet.pdf").is_file()

    def test_missing_image_warning_lists_deduplicated_filenames(self, tmp_path):
        """Missing local image refs report total missing count with deduplicated names."""
        (tmp_path / "missing.html").write_text(
            "<html><body>"
            '<img src="missing_a.png" />'
            '<img src="assets/missing_b.png" />'
            '<img src="missing_a.png" />'
            "</body></html>",
            encoding="utf-8",
        )
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="missing.html",
            destination_path="missing.pdf",
            project_root=str(tmp_path),
        )
        assert "warning: 3 referenced images missing: missing_a.png, assets/missing_b.png" in result
        assert result.count("missing_a.png") == 1
        assert "placed" not in result


class TestOptimizeRasterForPdf:
    """PDF raster optimization contracts: size/type bypass, JPEG conversion, alpha preservation."""

    def test_small_raster_and_svg_returned_untouched(self, tmp_path):
        """Small rasters within budget and non-raster SVGs skip re-encoding."""
        small = tmp_path / "small.png"
        Image.new("RGB", (64, 64), "red").save(small)
        svg = tmp_path / "vector.svg"
        svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="2400"></svg>', encoding="utf-8")
        cache_dir = tmp_path / "cache"

        assert optimize_raster_for_pdf(small, cache_dir) == small
        assert optimize_raster_for_pdf(svg, cache_dir) == svg
        assert not cache_dir.exists()

    @pytest.mark.parametrize("mode,color", [("RGB", (40, 120, 200)), ("RGBA", (40, 120, 200, 255))])
    def test_oversized_opaque_png_converts_to_downscaled_jpg(self, tmp_path, mode, color):
        """Opaque rasters >1280px (including RGBA without real transparency) become RGB JPEGs <=1280px."""
        src = tmp_path / f"opaque_{mode}.png"
        Image.new(mode, (2000, 1000), color).save(src)
        cache_dir = tmp_path / "cache"

        out = optimize_raster_for_pdf(src, cache_dir)
        assert out.parent == cache_dir
        assert out.suffix == ".jpg"
        assert out.is_file()
        with Image.open(out) as im:
            assert im.mode == "RGB"
            assert im.size == (1280, 640)
            assert max(im.size) <= 1280

    @pytest.mark.parametrize(
        "size,min_bytes,expected_size",
        [
            ((1600, 1200), 350_000, (1280, 960)),
            ((400, 400), 100, (400, 400)),
        ],
    )
    def test_oversized_transparent_rgba_preserves_png_and_alpha(self, tmp_path, size, min_bytes, expected_size):
        """Transparent RGBA cutouts triggered by dimension or byte size keep RGBA PNG output."""
        src = tmp_path / f"stk_cutout_{size[0]}.png"
        w, h = size
        cutout = Image.new("RGBA", size, (0, 0, 0, 0))
        cutout.paste((220, 80, 40, 255), (w // 4, h // 4, 3 * w // 4, 3 * h // 4))
        cutout.save(src)
        cache_dir = tmp_path / "cache"

        out = optimize_raster_for_pdf(src, cache_dir, min_bytes=min_bytes)
        assert out.parent == cache_dir
        assert out.suffix == ".png"
        assert out.is_file()
        with Image.open(out) as im:
            assert im.mode == "RGBA"
            assert im.size == expected_size
            assert max(im.size) <= 1280
            assert im.getpixel((0, 0))[3] == 0
            assert im.getpixel((im.width // 2, im.height // 2))[3] == 255

    def test_doc_html_to_pdf_optimizes_oversized_png_smaller_than_source(self, tmp_path, monkeypatch):
        """End-to-end PDF export shrinks a multi-hundred-KB high-res PNG and cleans up its temp cache."""
        arr = np.zeros((1600, 1600, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(30, 220, 1600, dtype=np.uint8)[:, None]
        arr[:, :, 1] = 110
        rng = np.random.default_rng(42)
        arr[:256, :, :] = rng.integers(0, 256, (256, 1600, 3), dtype=np.uint8)

        src_png = tmp_path / "hero_4k.png"
        Image.fromarray(arr, mode="RGB").save(src_png, format="PNG", compress_level=1)
        src_bytes = src_png.stat().st_size
        assert src_bytes > 350_000

        sys_tmp = tmp_path / "pdf_tmp"
        sys_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(sys_tmp))

        (tmp_path / "sheet.html").write_text(
            '<html><body><img src="hero_4k.png" width="400" /></body></html>',
            encoding="utf-8",
        )
        result = doc_html_to_pdf.doc_html_to_pdf(
            source_path="sheet.html",
            destination_path="sheet.pdf",
            project_root=str(tmp_path),
        )
        assert result.startswith("PDF exported:")
        assert "warning" not in result
        assert "(1 image placed)" in result
        assert list(sys_tmp.iterdir()) == []

        pdf_bytes = (tmp_path / "sheet.pdf").stat().st_size
        assert pdf_bytes < src_bytes

        report = json.loads(analyze_pdf.analyze_pdf(source_path="sheet.pdf", project_root=str(tmp_path)))
        assert report["image_count"] == 1
        assert max(report["images"][0]["source_px"]) <= 1280
