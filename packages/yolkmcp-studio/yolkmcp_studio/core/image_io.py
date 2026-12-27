"""Image source classification, URI/Base64/path decoding, data-URI encoding, and PDF raster optimization.

Layer-1 pure-PIL image transport, transparency, palette, and physical telemetry module.
"""
from __future__ import annotations

import base64
import hashlib
import io
import logging
import mimetypes
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Union

from PIL import Image, ImageOps, ImageStat

from yolkmcp.core.source_utils import (
    SOURCE_BLOB,
    SOURCE_DATA_URI,
    SOURCE_FILE_URI,
    SOURCE_PATH_OR_BASE64,
    SOURCE_URL,
    classify_source,
    encode_image,
    is_remote_source,
    is_uri_source,
)

logger = logging.getLogger(__name__)

_PDF_RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FLAT_STD_THRESHOLD = 3.0


def measure_image_stats(path: str | Path) -> dict[str, Any] | None:
    """Measure basic pure-PIL physical image telemetry (`width`, `height`, `luma`, `std`, `flat`)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None
            stat = ImageStat.Stat(im.convert("L"))
            luma = round(float(stat.mean[0]), 1)
            std = round(float(stat.stddev[0]), 1)
        return {
            "width": int(w),
            "height": int(h),
            "luma": luma,
            "std": std,
            "flat": bool(std < FLAT_STD_THRESHOLD),
        }
    except Exception:
        return None


def has_transparency(img: Image.Image) -> bool:
    """True if the image actually has a transparent pixel.

    An RGBA image whose alpha is uniformly 255 is reported as opaque: it carries an alpha
    channel but nothing to flatten, and claiming otherwise would make a caller report a
    change it did not make.
    """
    if "transparency" in img.info and img.mode in ("P", "L"):
        return True
    if img.mode not in ("RGBA", "LA", "PA"):
        return False
    return img.convert("RGBA").getchannel("A").getextrema()[0] < 255


def resolve_image_input(
    img_input: Union[Image.Image, bytes, str],
    timeout_seconds: int = 15,
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) YolkMCP/1.0",
    preserve_alpha: bool = False,
) -> Image.Image:
    """
    Resolves various image input types into a PIL.Image (RGB by default, or RGBA when
    preserve_alpha=True and the source carries real transparency).

    Args:
        img_input: PIL.Image, bytes, or string (URL/Path/Base64/Data URI)
        timeout_seconds: Timeout for HTTP downloads
        user_agent: User-Agent for HTTP requests
        preserve_alpha: When True and the image carries transparency, return RGBA instead of RGB.

    Returns:
        PIL.Image in RGB format (or RGBA when preserve_alpha=True and transparent)

    Raises:
        TypeError: If input type is not supported
        ValueError: If parsing fails
    """
    img = None
    source = "unknown"

    try:
        # 1. PIL.Image
        if isinstance(img_input, Image.Image):
            logger.debug("Input recognized as PIL.Image")
            img = img_input
            source = "PIL.Image"

        # 2. Raw bytes
        elif isinstance(img_input, bytes):
            logger.debug(f"Input recognized as bytes ({len(img_input)} bytes)")
            img = Image.open(io.BytesIO(img_input))
            source = "bytes"

        # 3. Strings (URL, Path, Data URI, Base64)
        elif isinstance(img_input, str):
            img = _resolve_string_input(
                img_input,
                timeout_seconds=timeout_seconds,
                user_agent=user_agent
            )
            source = "string"

        else:
            raise TypeError(f"Unsupported type: {type(img_input).__name__}")

        # Dimension validation (max 8192x8192 = 67MP)
        max_dim = 8192
        if img.size[0] > max_dim or img.size[1] > max_dim:
            logger.warning(
                f"Very large image detected: {img.size}. "
                f"Recommended max dimension: {max_dim}x{max_dim}"
            )

        # Uniform conversion to RGB unless caller explicitly requests alpha preservation
        if preserve_alpha and has_transparency(img):
            result = img.convert("RGBA")
        else:
            result = img.convert("RGB")
        if result is not img and not isinstance(img_input, Image.Image):
            img.close()
        logger.debug(f"Image converted to {result.mode}: {result.size} from {source}")
        return result

    except (TypeError, ValueError) as e:
        logger.error(f"Image parsing error ({source}): {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error ({source}): {str(e)}")
        raise ValueError(f"Unexpected error: {str(e)}")


def _resolve_string_input(
    string_input: str,
    timeout_seconds: int = 15,
    user_agent: str = "Mozilla/5.0"
) -> Image.Image:
    """Resolves string input (URL, Path, Base64, Data URI)."""
    clean = string_input.strip()
    kind = classify_source(clean)

    if kind == SOURCE_BLOB:
        raise ValueError(
            "URL 'blob:' not supported. Convert to Base64 Data URI from frontend."
        )

    if kind == SOURCE_DATA_URI:
        logger.debug("Recognized Data URI")
        return _parse_data_uri(clean)

    if kind == SOURCE_URL:
        logger.debug(f"Recognized HTTP(S) URL: {clean[:50]}...")
        return _download_url(clean, timeout_seconds, user_agent)

    return _resolve_path_or_base64(clean)


def _parse_data_uri(data_uri: str) -> Image.Image:
    """Parses Data URI in format data:image/...;base64,..."""
    try:
        _, encoded = data_uri.split(",", 1)
        img_data = base64.b64decode(encoded.strip())
        logger.debug("Data URI decoded successfully")
        return Image.open(io.BytesIO(img_data))
    except (ValueError, Exception) as e:
        raise ValueError(f"Malformed or corrupted Data URI: {str(e)}")


def _download_url(url: str, timeout_seconds: int, user_agent: str) -> Image.Image:
    """Downloads image from URL."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            data = response.read()
            logger.debug(f"URL downloaded: {response.status}, {len(data)} bytes")
            return Image.open(io.BytesIO(data))
    except urllib.error.URLError as e:
        raise ValueError(f"Download error: {str(e)}")
    except TimeoutError:
        raise ValueError(f"URL download timeout after {timeout_seconds}s")


def _resolve_path_or_base64(string_input: str) -> Image.Image:
    """
    Resolves local path or raw Base64.

    Note: On Windows, MAX_PATH limit is 260 characters for traditional paths.
    This check is OS-independent and fallback-safe.
    """
    clean_input = string_input.strip("\"' ")

    # Attempt 1: Local path
    # Preventive limit: if > 4096, almost certainly not a valid path
    if len(clean_input) < 4096:
        looks_like_path = (
            any(clean_input.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"))
            or "/" in clean_input
            or "\\" in clean_input
        )
        try:
            path_obj = Path(clean_input)

            # .exists() and .is_file() raise OSError on illegal paths
            if path_obj.exists() and path_obj.is_file():
                logger.debug(f"Recognized local path: {path_obj}")
                try:
                    img = Image.open(path_obj)
                    logger.debug(f"Image loaded from file: {path_obj.stat().st_size} bytes")
                    return img
                except Exception as e:
                    raise ValueError(f"Corrupted image file: {str(e)}")
            elif looks_like_path:
                raise FileNotFoundError(f"Image file not found: {clean_input}")

        except OSError as e:
            if looks_like_path:
                raise FileNotFoundError(f"Image file not found: {clean_input}")
            logger.debug(f"Filesystem error (might be path too long): {str(e)}")
            pass
        except Exception as e:
            if isinstance(e, (FileNotFoundError, ValueError)):
                raise
            logger.debug(f"Path resolution failed (not a valid path): {str(e)}")
            pass
    else:
        logger.debug(f"String too long ({len(clean_input)} chars) to be a valid path")

    # Attempt 2: Raw Base64
    logger.debug("Attempting Base64 parsing...")
    try:
        clean_b64 = string_input.replace("\n", "").replace("\r", "").replace(" ", "")

        # Base64 validation
        if len(clean_b64) < 100:
            raise ValueError(
                "String too short. Not a valid Base64."
            )

        # Correct padding
        padding = 4 - (len(clean_b64) % 4)
        if padding < 4:
            clean_b64 += "=" * padding

        img_data = base64.b64decode(clean_b64, validate=True)
        logger.debug(f"Base64 decoded successfully: {len(img_data)} bytes")
        return Image.open(io.BytesIO(img_data))

    except (ValueError, base64.binascii.Error) as e:
        raise ValueError(
            f"Invalid input. Not found as existing local path, "
            f"and not decodable Base64. Details: {str(e)}"
        )
    except Exception as e:
        raise ValueError(f"Unexpected error in Base64 parsing: {str(e)}")


def optimize_raster_for_pdf(
    image_path: Path,
    cache_dir: Path,
    max_dim: int = 1280,
    min_bytes: int = 350_000,
) -> Path:
    """Downscale and re-encode oversized rasters for PDF embedding, preserving alpha.

    Small images (file_size <= min_bytes and max(w, h) <= max_dim), non-raster files
    (e.g. SVG), and unreadable files are returned untouched.
    """
    image_path = Path(image_path)
    cache_dir = Path(cache_dir)
    if not image_path.is_file() or image_path.suffix.lower() not in _PDF_RASTER_EXTS:
        return image_path

    try:
        file_size = image_path.stat().st_size
        with Image.open(image_path) as opened:
            w, h = opened.size
            if file_size <= min_bytes and max(w, h) <= max_dim:
                return image_path

            im = ImageOps.exif_transpose(opened)
            has_alpha = has_transparency(im)
            target_mode = "RGBA" if has_alpha else "RGB"
            if im.mode != target_mode:
                im = im.convert(target_mode)
            else:
                im = im.copy()

            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(str(image_path.resolve()).encode("utf-8")).hexdigest()[:10]
            stem = f"{image_path.stem}_{digest}"

            if has_alpha:
                out_path = cache_dir / f"{stem}.png"
                im.save(out_path, format="PNG", optimize=True, compress_level=9)
            else:
                out_path = cache_dir / f"{stem}.jpg"
                im.save(out_path, format="JPEG", quality=85, optimize=True)
            return out_path
    except Exception as exc:
        logger.debug("Skipping PDF image optimization for %s: %s", image_path, exc)
        return image_path


def resolve_project_image(value: str, project_root: str | Path, preserve_alpha: bool = False):
    """Resolve an image argument that accepts a local file, an http(s) URL or a data URI."""
    from yolkmcp.core.io_manager import resolve_path
    from yolkmcp.core.source_utils import SOURCE_PATH_OR_BASE64

    if classify_source(value) == SOURCE_PATH_OR_BASE64:
        value = str(resolve_path(value, str(project_root)))
    return resolve_image_input(value, preserve_alpha=preserve_alpha)


def extract_dominant_palette(image_path: Path, count: int = 5) -> list[str]:
    """Extract up to `count` dominant hex colors from an image using pure PIL.

    Returns [] if `count <= 0`, the file is missing, or the image cannot be read.
    When the image has real transparency, only pixels with alpha >= 128 are sampled.
    For opaque images, near-neutral studio greys are deprioritized behind chromatic colors.
    """
    if count <= 0:
        return []
    path = Path(image_path)
    if not path.is_file():
        return []

    try:
        with Image.open(path) as opened:
            had_alpha = has_transparency(opened)
            im = opened.convert("RGBA" if had_alpha else "RGB")
            im.thumbnail((160, 160), Image.Resampling.BILINEAR)

            if had_alpha:
                opaque_pixels = [
                    (r, g, b)
                    for r, g, b, a in im.get_flattened_data()
                    if a >= 128
                ]
                if not opaque_pixels:
                    return []
                work = Image.new("RGB", (len(opaque_pixels), 1))
                work.putdata(opaque_pixels)
            else:
                work = im

            quant_colors = min(max(count * 4, 16), 32)
            quantized = work.quantize(colors=quant_colors, method=Image.Quantize.MEDIANCUT)
            color_counts = quantized.getcolors(maxcolors=quant_colors)
            palette = quantized.getpalette()
            if not color_counts or not palette:
                return []

            sorted_counts = sorted(color_counts, key=lambda item: item[0], reverse=True)
            deduped: list[tuple[int, int, int]] = []
            for _freq, idx in sorted_counts:
                base = idx * 3
                if base + 2 >= len(palette):
                    continue
                rgb = (palette[base], palette[base + 1], palette[base + 2])
                if any(
                    abs(rgb[0] - r2) + abs(rgb[1] - g2) + abs(rgb[2] - b2) < 42
                    for r2, g2, b2 in deduped
                ):
                    continue
                deduped.append(rgb)

            if not had_alpha:
                chromatic = [
                    rgb for rgb in deduped
                    if not (max(rgb) - min(rgb) < 18 and 80 <= sum(rgb) / 3.0 <= 185)
                ]
                neutral = [
                    rgb for rgb in deduped
                    if max(rgb) - min(rgb) < 18 and 80 <= sum(rgb) / 3.0 <= 185
                ]
                deduped = chromatic + neutral

            return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in deduped[:count]]
    except Exception as exc:
        logger.debug("Skipping dominant palette extraction for %s: %s", path, exc)
        return []
