"""Image loading (RAF and other RAW via LibRaw, JPG/PNG/TIFF) and saving."""
from __future__ import annotations

import os
import numpy as np

from .engine import srgb_decode, srgb_encode

RAW_EXT = {".raf", ".dng", ".nef", ".cr2", ".cr3", ".arw", ".orf", ".rw2", ".pef", ".srw"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def is_raw(path):
    return os.path.splitext(path)[1].lower() in RAW_EXT


def load_linear(path, half_size=False):
    """Returns (H, W, 3) float32 linear sRGB, scene referred."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":                       # FilmLab version cache (linear, float16)
        return np.load(path).astype(np.float32)
    if ext in RAW_EXT:
        import rawpy
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),
                output_color=rawpy.ColorSpace.sRGB,
                highlight_mode=rawpy.HighlightMode.Blend,
                half_size=half_size,
                demosaic_algorithm=None,
            )
        return (rgb.astype(np.float32) / 65535.0)
    from PIL import Image, ImageOps
    if ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
    else:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I"):
            a = np.asarray(im).astype(np.float32) / 65535.0
            a = np.repeat(a[..., None], 3, axis=2)
            return srgb_decode(a)
        im = im.convert("RGB")
        a = np.asarray(im)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    a = a[..., :3]
    if a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    elif a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32)
        if a.max() > 1.5:
            a /= a.max()
    return srgb_decode(a)


def downscale(rgb, long_side):
    """Area-averaging downscale of a float image to the given long side."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return rgb
    from PIL import Image
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    out = np.empty((nh, nw, 3), np.float32)
    for c in range(3):
        out[..., c] = np.asarray(Image.fromarray(rgb[..., c]).resize((nw, nh), Image.BOX))
    return out


def to_uint8(lin):
    return (srgb_encode(lin) * 255.0 + 0.5).astype(np.uint8)


def save_image(path, lin, quality=95):
    ext = os.path.splitext(path)[1].lower()
    enc = srgb_encode(lin)
    if ext in (".tif", ".tiff"):
        import tifffile
        tifffile.imwrite(path, (enc * 65535.0 + 0.5).astype(np.uint16), photometric="rgb",
                         compression="zlib")
    else:
        from PIL import Image
        im = Image.fromarray((enc * 255.0 + 0.5).astype(np.uint8))
        if ext == ".png":
            im.save(path)
        else:
            im.save(path, quality=quality, subsampling=0, optimize=True)


def thumbnail(path, size=180):
    """Fast small preview (embedded JPEG for RAW files) as uint8 RGB."""
    from PIL import Image, ImageOps
    import io
    ext = os.path.splitext(path)[1].lower()
    im = None
    if ext == ".npy":
        a = np.load(path, mmap_mode="r")
        step = max(1, max(a.shape[:2]) // size)
        return to_uint8(np.asarray(a[::step, ::step], np.float32))
    if ext in RAW_EXT:
        import rawpy
        try:
            with rawpy.imread(path) as raw:
                flip = raw.sizes.flip
                th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(th.data))
                else:
                    im = Image.fromarray(th.data)
        except Exception:
            im = None
        if im is None:
            return to_uint8(downscale(load_linear(path, half_size=True), size))
    else:
        im = Image.open(path)
        try:
            im.draft("RGB", (size * 2, size * 2))
        except Exception:
            pass
    had_exif = bool(im.getexif().get(0x0112, 1) != 1) if hasattr(im, "getexif") else False
    im = ImageOps.exif_transpose(im).convert("RGB")
    if ext in RAW_EXT and not had_exif:
        im = {3: lambda i: i.rotate(180, expand=True), 5: lambda i: i.rotate(90, expand=True),
              6: lambda i: i.rotate(-90, expand=True)}.get(locals().get("flip", 0), lambda i: i)(im)
    im.thumbnail((size, size))
    return np.asarray(im)
