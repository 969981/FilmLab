"""Manual photo edits that happen on the digital image before the film simulation:
geometry (rotate, flip, straighten, crop), local tone (highlights, shadows, lens
vignetting) and dodge & burn strokes, plus the detail-preserving merge used for AI edits.

All coordinates are normalised (0..1) so the same edits apply to the preview, a 100 %
crop and the full-resolution export.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from scipy import ndimage

DEFAULT_EDITS = dict(
    rot90=0,            # number of 90 degree counter-clockwise turns
    flip=False,         # horizontal mirror
    straighten=0.0,     # degrees, positive = counter-clockwise
    crop=None,          # (x0, y0, x1, y1) normalised, after rotation/straighten
    strokes=[],         # dodge & burn dabs: dict(x, y, r, ev)
)

MASK_MAX_SIDE = 640


def new_edits():
    return copy.deepcopy(DEFAULT_EDITS)


def has_geometry(ed):
    return bool(ed.get("rot90", 0) % 4 or ed.get("flip") or abs(ed.get("straighten", 0.0)) > 1e-3
                or ed.get("crop"))


# ----------------------------------------------------------------------------- geometry
def _straighten(img, angle):
    """Rotate by `angle` degrees and zoom in just enough to hide the empty corners."""
    if abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    a = math.radians(abs(angle))
    zoom = math.cos(a) + math.sin(a) * max(w / h, h / w)
    th = math.radians(angle)
    c, s = math.cos(th), math.sin(th)
    # output (row, col) -> input (row, col), rotation about the centre with zoom
    M = np.array([[c, s], [-s, c]]) / zoom
    centre = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    offset = centre - M @ centre
    out = np.empty_like(img)
    for ch in range(img.shape[2]):
        out[..., ch] = ndimage.affine_transform(img[..., ch], M, offset=offset, order=1,
                                                mode="nearest", prefilter=False)
    return out


def apply_geometry(img, ed, crop=True):
    if ed is None:
        return img
    k = int(ed.get("rot90", 0)) % 4
    if k:
        img = np.rot90(img, k)
    if ed.get("flip"):
        img = img[:, ::-1]
    img = _straighten(np.ascontiguousarray(img), float(ed.get("straighten", 0.0)))
    c = ed.get("crop")
    if crop and c:
        h, w = img.shape[:2]
        x0, y0, x1, y1 = c
        l, r = int(round(x0 * w)), int(round(x1 * w))
        t, b = int(round(y0 * h)), int(round(y1 * h))
        if r - l >= 8 and b - t >= 8:
            img = img[t:b, l:r]
    return np.ascontiguousarray(img)


def geometry_shape(shape, ed):
    """Output (h, w) of apply_geometry without doing the work."""
    h, w = shape[:2]
    if int(ed.get("rot90", 0)) % 2:
        h, w = w, h
    c = ed.get("crop")
    if c:
        x0, y0, x1, y1 = c
        w = int(round(x1 * w)) - int(round(x0 * w))
        h = int(round(y1 * h)) - int(round(y0 * h))
    return h, w


# ----------------------------------------------------------------------------- dodge & burn
def stroke_mask(strokes, H, W):
    """Exposure change in EV for every pixel of an (H, W) image."""
    if not strokes:
        return None
    from .engine import resize_linear
    s = MASK_MAX_SIDE / max(H, W)
    mh, mw = max(2, int(round(H * min(s, 1.0)))), max(2, int(round(W * min(s, 1.0))))
    m = np.zeros((mh, mw), np.float32)
    L = max(mh, mw)
    for d in strokes:
        cx, cy = d["x"] * mw, d["y"] * mh
        sig = max(0.6, d["r"] * L / 2.0)
        x0, x1 = int(max(0, cx - 3 * sig)), int(min(mw, cx + 3 * sig + 1))
        y0, y1 = int(max(0, cy - 3 * sig)), int(min(mh, cy + 3 * sig + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1] += d["ev"] * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))
    np.clip(m, -3.0, 3.0, out=m)
    return resize_linear(m, H, W)


# ----------------------------------------------------------------------------- local tone
def local_adjust(img, p, gain, ev_mask=None, frame=None):
    """Scene-side local adjustments on an (H, W, 3) linear image.
    frame = (y0, x0, FH, FW): position of this image inside the full frame (for 100 % crops)."""
    from .engine import blur
    H, W = img.shape[:2]
    y0, x0, FH, FW = frame if frame else (0, 0, H, W)
    ev = np.zeros((H, W), np.float32) if ev_mask is None else ev_mask.astype(np.float32)
    v = float(p.get("vignette", 0.0))
    if v:
        yy = (np.arange(H, dtype=np.float32) + y0 - (FH - 1) / 2) / (0.5 * math.hypot(FH, FW))
        xx = (np.arange(W, dtype=np.float32) + x0 - (FW - 1) / 2) / (0.5 * math.hypot(FH, FW))
        rr = yy[:, None] ** 2 + xx[None, :] ** 2
        ev = ev - 1.6 * v * np.power(rr, 1.2)
    hi, sh = float(p.get("highlights", 0.0)), float(p.get("shadows", 0.0))
    if hi or sh:
        lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
        Y = np.maximum(img @ lum, 1e-6) * np.float32(gain)
        base = blur(np.log2(Y).astype(np.float32), 0.012 * max(FH, FW))
        if sh:
            ev = ev + 1.4 * sh * np.clip((-base - 0.5) / 3.0, 0.0, 1.0)
        if hi:
            ev = ev + 1.4 * hi * np.clip((base - 0.8) / 2.5, 0.0, 1.0)
    if not ev.any():
        return img
    return img * np.power(np.float32(2.0), ev)[..., None]


# ----------------------------------------------------------------------------- AI merge
def _resize_rgb(a, h, w):
    from PIL import Image
    out = np.empty((h, w, 3), np.float32)
    for c in range(3):
        out[..., c] = np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c], dtype=np.float32))
                                 .resize((w, h), Image.BICUBIC))
    return out


def merge_ai_result(orig_lin, ai_srgb8, gain, preserve_detail=True):
    """Combine a (lower resolution) AI-edited image with the full-resolution original.

    orig_lin: (H, W, 3) linear original (geometry applied); ai_srgb8: AI output, display
    referred, made from orig_lin * gain. Where the AI changed the structure (objects
    removed or added) the AI pixels are used; elsewhere the original's fine detail is
    transferred onto the AI result, so global edits (colour, light) keep full sharpness.
    """
    from .engine import srgb_encode, srgb_decode
    H, W = orig_lin.shape[:2]
    ai = ai_srgb8.astype(np.float32) / 255.0
    ah, aw = ai.shape[:2]
    if abs(ah / aw - H / W) > 0.01:            # AI changed the aspect slightly: refit
        ah = int(round(aw * H / W))
        ai = np.clip(_resize_rgb(ai, ah, aw), 0, 1)
    orig_disp = srgb_encode(np.clip(orig_lin * gain, 0, 1)).astype(np.float32)
    o_small = _resize_rgb(orig_disp, ah, aw)
    ai_up = np.clip(_resize_rgb(ai, H, W), 0, 1)
    if not preserve_detail:
        return srgb_decode(ai_up) / gain
    d = np.abs(ai - o_small).mean(axis=2)
    # structural change = difference that is not explained by a smooth colour/light change
    smooth = ndimage.gaussian_filter(ai - o_small, (max(1, ah / 60), max(1, aw / 60), 0))
    d_struct = np.abs((ai - o_small) - smooth).mean(axis=2) + 0.5 * np.maximum(d - 0.25, 0)
    m = np.clip((d_struct - 0.05) / 0.08, 0, 1)
    m = ndimage.maximum_filter(m, size=max(3, int(ah / 150)))
    m = ndimage.gaussian_filter(m, max(1.0, ah / 250))
    from .engine import resize_linear
    M = np.clip(resize_linear(m.astype(np.float32), H, W), 0, 1)[..., None]
    up_orig = _resize_rgb(o_small, H, W)
    detail = orig_disp - up_orig                       # what the low-res AI image lacks
    out_disp = np.clip(ai_up + detail * (1.0 - M), 0, 1)
    out_lin = srgb_decode(out_disp) / gain
    # untouched areas whose colour also did not change: keep the original exactly
    same = np.clip(1.0 - d / 0.03, 0, 1)
    same = resize_linear(ndimage.gaussian_filter(same, 2).astype(np.float32), H, W)[..., None]
    same = same * (1.0 - M)
    return (orig_lin * same + out_lin * (1.0 - same)).astype(np.float32)


# ----------------------------------------------------------------------------- vintage lens
LENS_KEYS = ("lens_distortion", "lens_ca", "lens_soft", "lens_swirl", "lens_glow", "lens_veil",
             "lens_flare", "lens_fringe")

# One-click lens characters (values for the sliders above; vignette lives in Light & colour).
LENS_PROFILES = {
    "None (clean modern lens)": dict(lens_distortion=0, lens_ca=0, lens_soft=0, lens_swirl=0, lens_glow=0,
                                     lens_veil=0, lens_flare=0, lens_fringe=0, vignette=0),
    "Helios 44-2 (swirly 58 mm)": dict(lens_distortion=0.1, lens_ca=0.3, lens_soft=0.35, lens_swirl=0.65,
                                       lens_glow=0.3, lens_veil=0.15, lens_flare=0.35, lens_fringe=0.2,
                                       vignette=0.35),
    "Petzval (strong swirl, soft edges)": dict(lens_distortion=0.0, lens_ca=0.25, lens_soft=0.75,
                                               lens_swirl=1.0, lens_glow=0.4, lens_veil=0.2, lens_flare=0.2,
                                               lens_fringe=0.15, vignette=0.55),
    "Uncoated 1950s (glow, low contrast)": dict(lens_distortion=0.05, lens_ca=0.2, lens_soft=0.3,
                                                lens_swirl=0.15, lens_glow=0.55, lens_veil=0.6, lens_flare=0.6,
                                                lens_fringe=0.1, vignette=0.3),
    "Toy camera (plastic lens)": dict(lens_distortion=0.45, lens_ca=0.6, lens_soft=1.0, lens_swirl=0.2,
                                      lens_glow=0.35, lens_veil=0.35, lens_flare=0.3, lens_fringe=0.3,
                                      vignette=0.8),
    "Cheap kit zoom (fringing)": dict(lens_distortion=0.3, lens_ca=0.55, lens_soft=0.25, lens_swirl=0.0,
                                      lens_glow=0.1, lens_veil=0.1, lens_flare=0.2, lens_fringe=0.6,
                                      vignette=0.25),
}


def _lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def lens_optics(img, p, frame=None):
    """Optics of an old lens, applied to the scene light before the film (so grain, halation
    and the film's response stay physically consistent on top of it):
    - barrel distortion and lateral chromatic aberration (red/blue magnified differently);
    - swirl: off-axis sagittal blur (Helios/Petzval), a rotational smear growing to the edges;
    - soft corners (field curvature / off-axis aberrations);
    - glow: spherical aberration wide open, a soft halo of every point (strongest on highlights);
    - veiling glare: light scattered inside uncoated glass, lifting shadows, lowering contrast;
    - flare: ghost reflections of bright light sources mirrored through the frame centre, plus
      a warm veil around them;
    - purple fringing: longitudinal CA at high-contrast edges of bright highlights.
    All strengths are relative to the image itself (scene-light units), so they work the same on
    RAW and JPEG. frame = (y0, x0, FH, FW) for crops of a larger frame."""
    vals = {k: float(p.get(k, 0.0)) for k in LENS_KEYS}
    if not any(vals.values()):
        return img
    from .engine import blur
    k, ca, soft = vals["lens_distortion"], vals["lens_ca"], vals["lens_soft"]
    H, W = img.shape[:2]
    y0, x0, FH, FW = frame if frame else (0, 0, H, W)
    L = max(FH, FW)
    R = 0.5 * math.hypot(FH, FW)
    cy, cx = (FH - 1) / 2.0 - y0, (FW - 1) / 2.0 - x0
    dy = ((np.arange(H, dtype=np.float32) - cy) / R)[:, None]
    dx = ((np.arange(W, dtype=np.float32) - cx) / R)[None, :]
    r2 = dy * dy + dx * dx
    out = img.astype(np.float32)
    bl3 = lambda a, sg: np.stack([blur(np.ascontiguousarray(a[..., c]), sg) for c in range(3)], axis=-1)

    # --- geometry: distortion + lateral CA (one resampling)
    if k or ca:
        a = 0.18 * k                                   # barrel: magnification falls off with radius
        base = (1.0 + a * r2) / (1.0 + a)              # zoomed so the corners stay filled
        res = np.empty_like(out)
        for c, sc in enumerate((1.0 + 0.0025 * ca, 1.0, 1.0 - 0.0025 * ca)):
            f = base * sc
            sy = cy + dy * R * f
            sx = cx + dx * R * f
            res[..., c] = ndimage.map_coordinates(out[..., c], [np.broadcast_to(sy, (H, W)),
                                                                np.broadcast_to(sx, (H, W))],
                                                  order=1, mode="nearest", prefilter=False)
        out = res

    # --- swirl: rotational (sagittal) smear, zero at the centre, growing towards the edges
    sw = vals["lens_swirl"]
    if sw > 0:
        n = 9
        rr = np.sqrt(r2)
        amp = sw * 0.022 * np.clip((rr - 0.25) / 0.75, 0, 1) ** 1.6          # radians at the edge
        acc = np.zeros_like(out)
        Y = np.broadcast_to(dy * R, (H, W)); X = np.broadcast_to(dx * R, (H, W))
        for i in range(n):
            t = (i - (n - 1) / 2) / ((n - 1) / 2)
            ang = amp * t
            ca_, sa_ = np.cos(ang), np.sin(ang)
            sy = cy + Y * ca_ + X * sa_
            sx = cx - Y * sa_ + X * ca_
            for c in range(3):
                acc[..., c] += ndimage.map_coordinates(out[..., c], [sy, sx], order=1, mode="nearest",
                                                       prefilter=False)
        out = acc / n

    # --- soft corners
    if soft:
        sig = soft * 0.0035 * L
        w = (np.clip((r2 - 0.2) / 0.7, 0, 1) ** 1.5 * min(soft, 1.0))[..., None].astype(np.float32)
        out = out * (1 - w) + bl3(out, sig) * w

    lum = _lum(out)
    med = float(np.median(lum)) + 1e-6

    # --- purple fringing: edges of bright highlights (before glow/flare soften them)
    fr = vals["lens_fringe"]
    if fr > 0:
        thr = max(float(np.percentile(lum, 99.0)), 3.0 * med)
        B = np.clip((lum - thr) / thr, 0, 1).astype(np.float32)
        if B.any():
            sg = max(1.0, 0.0012 * L)
            halo = np.clip(blur(B, sg) * 1.6 - B, 0, 1)
            out = out + (fr * 1.2 * thr) * halo[..., None] * np.array([0.55, 0.08, 0.85], np.float32)

    # --- glow (spherical aberration): soft halo of every point, strongest from highlights
    gl = vals["lens_glow"]
    if gl > 0:
        a = 0.28 * gl
        hal = bl3(out, 0.008 * L)
        hi = np.clip((lum - 2.0 * med) / (6.0 * med), 0, 1)[..., None]
        out = out * (1 - a) + hal * a + bl3(out * hi, 0.02 * L) * (0.6 * gl)

    # --- flare: ghosts of bright sources mirrored through the centre + warm veiling flare
    fl = vals["lens_flare"]
    if fl > 0:
        lum2 = _lum(out)
        S = np.clip(lum2 - 6.0 * med, 0, None).astype(np.float32)   # light sources: far above the scene
        if S.any():
            f = max(1.0, L / 700.0)                                   # work on a ~700 px grid
            sh, sw_ = max(8, int(H / f)), max(8, int(W / f))
            from .engine import resize_linear
            Ss = resize_linear(S, sh, sw_)
            ys = (np.arange(sh, dtype=np.float32) + 0.5) * H / sh - 0.5
            xs = (np.arange(sw_, dtype=np.float32) + 0.5) * W / sw_ - 0.5
            YY, XX = np.meshgrid(ys, xs, indexing="ij")
            ghosts = np.zeros((sh, sw_, 3), np.float32)
            for scale, size, tint in ((-0.55, 0.010, (0.35, 0.75, 1.0)), (-0.25, 0.022, (1.0, 0.75, 0.3)),
                                      (0.42, 0.016, (0.45, 1.0, 0.55)), (-1.0, 0.035, (1.0, 0.55, 0.85))):
                # a ghost at image point x shows the source at c + (x - c) / scale
                sy = (cy + (YY - cy) / scale) * sh / H
                sx = (cx + (XX - cx) / scale) * sw_ / W
                g = ndimage.map_coordinates(Ss, [sy, sx], order=1, mode="constant", cval=0.0)
                g = ndimage.gaussian_filter(g, max(1.0, size * max(sh, sw_)))
                ghosts += g[..., None] * np.array(tint, np.float32) * (0.10 / abs(scale) ** 0.5)
            veil = ndimage.gaussian_filter(Ss, 0.08 * max(sh, sw_))[..., None] * np.array([1.0, 0.82, 0.6],
                                                                                         np.float32)
            # how strong the ghosts get depends on how bright the sources are (a lamp or the sun:
            # clearly visible; a bright window: faint); peaks are set relative to the scene
            src = float(np.clip(S.max() / (25.0 * med), 0, 1))
            ghosts *= (2.5 * med * src) / max(float(ghosts.max()), 1e-9)
            veil *= (1.2 * med * src) / max(float(veil.max()), 1e-9)
            add = (ghosts + veil) * fl
            out = out + np.stack([resize_linear(add[..., c], H, W) for c in range(3)], axis=-1)

    # --- veiling glare: scattered light lifts the blacks, lowers contrast (global + wide halo)
    vg = vals["lens_veil"]
    if vg > 0:
        wide = bl3(out, 0.15 * L)
        out = out + vg * (0.06 * wide + 0.025 * float(_lum(out).mean()))

    return np.maximum(out, 0).astype(np.float32)


# ----------------------------------------------------------------------------- retro bokeh
def _sharpness(gray):
    lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(gray, 1.0)))
    return ndimage.gaussian_filter(lap, 6)


def _gray8(a):
    return np.asarray(a, np.float32).mean(axis=2) / 255.0


def auto_focus(pre8):
    """Most detailed area of the photo = where the photographer focused."""
    s = _sharpness(_gray8(pre8))
    s = ndimage.gaussian_filter(s, max(s.shape) / 15)
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return x / s.shape[1], y / s.shape[0]


def same_framing(pre8, ai8):
    """False if the AI re-composed the picture (then its defocus map cannot be trusted)."""
    from PIL import Image
    a = np.asarray(Image.fromarray(pre8).convert("L").resize((96, 96)), np.float32)
    b = np.asarray(Image.fromarray(ai8).convert("L").resize((96, 96)), np.float32)
    ga, gb = np.hypot(*np.gradient(a)), np.hypot(*np.gradient(b))
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / (np.sqrt((ga ** 2).sum() * (gb ** 2).sum()) + 1e-6)) > 0.45


def retro_defocus_map(pre8, ai8=None, focus=None, subject=0.22):
    """0 = in focus, 1 = fully defocused, at the resolution of pre8.
    With ai8 (an AI 'shallow depth of field' version) the map follows where the AI defocused;
    otherwise blur grows with distance from the focus point. The subject around the focus
    point is always protected."""
    h, w = pre8.shape[:2]
    L = max(h, w)
    fx, fy = focus if focus else auto_focus(pre8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx / w - fx) / 0.8) ** 2 + ((yy / h - fy)) ** 2)
    prior = np.clip((dist - subject) / 0.45, 0, 1)
    if ai8 is not None:
        from PIL import Image
        pre = _gray8(pre8)
        ai = _gray8(np.asarray(Image.fromarray(ai8).resize((w, h), Image.BICUBIC)))
        sp, sa = _sharpness(pre), _sharpness(ai)
        drop = np.clip((sp - sa) / (sp + 0.004), 0, 1)
        m = ndimage.maximum_filter(ndimage.gaussian_filter(drop, L / 120), size=max(3, int(L / 25)))
        m = np.clip((ndimage.gaussian_filter(m, L / 22) - 0.15) / 0.4, 0, 1)
        m = np.maximum(m, 0.5 * prior)          # smooth fall-off around the AI's zones
    else:
        m = prior
    keep = np.clip((1.35 - dist / subject) / 0.5, 0, 1)   # the subject stays sharp
    return (m * (1 - keep)).astype(np.float32)


def disc_blur(img, radius_px, soft=0.0):
    """Lens blur with a round aperture (bright points become discs), computed on a reduced
    grid for speed and scaled back."""
    from scipy.signal import fftconvolve
    from .engine import resize_linear
    if radius_px < 1:
        return img
    H, W = img.shape[:2]
    f = max(1.0, radius_px / 12.0)
    h, w = max(8, int(round(H / f))), max(8, int(round(W / f)))
    r = radius_px / f
    yy, xx = np.mgrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2].astype(np.float32)
    k = np.clip(r + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1)       # anti-aliased disc
    if soft > 0:                                                    # soft rim, like old glass
        k = np.pad(k, int(soft * r) + 2)
        k = ndimage.gaussian_filter(k, soft * r * 0.5)
    k /= k.sum()
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        small = resize_linear(ndimage.gaussian_filter(img[..., c], 0.45 * f) if f > 1.3 else img[..., c], h, w)
        pd = k.shape[0] // 2 + 2
        b = fftconvolve(np.pad(small, pd, mode="reflect"), k, mode="same")[pd:-pd, pd:-pd]
        up = resize_linear(b.astype(np.float32), H, W)
        # bilinear upsampling of the coarse grid leaves a faint mesh in flat areas: smooth it
        out[..., c] = ndimage.gaussian_filter(up, 0.6 * f) if f > 1.3 else up
    return out


def aperture_blur(img, radius_px, rim=0.5):
    """Defocus through a wide-open vintage lens: a hard-edged round aperture whose rim is a
    little brighter than its centre (spherical aberration: the "soap-bubble" discs of old
    double-Gauss lenses). Unlike a Gaussian, every bright point becomes a distinct disc."""
    from scipy.signal import fftconvolve
    from .engine import resize_linear
    if radius_px < 0.75:
        return img
    H, W = img.shape[:2]
    f = max(1.0, radius_px / 24.0)                 # work grid: disc radius <= 24 cells
    h, w = max(8, int(round(H / f))), max(8, int(round(W / f)))
    r = radius_px / f
    n = int(r) + 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    rho = np.sqrt(xx ** 2 + yy ** 2)
    k = np.clip(r + 0.5 - rho, 0, 1) * (1.0 + rim * np.clip(rho / max(r, 1e-6), 0, 1) ** 4)
    k /= k.sum()
    pd = n + 2
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        ch = img[..., c]
        small = resize_linear(ndimage.gaussian_filter(ch, 0.4 * f) if f > 1.3 else ch, h, w)
        b = fftconvolve(np.pad(small, pd, mode="reflect"), k, mode="same")[pd:-pd, pd:-pd]
        up = resize_linear(b.astype(np.float32), H, W)
        out[..., c] = ndimage.gaussian_filter(up, 0.22 * f) if f > 1.3 else up
    return out


def highlight_energy(lin, gain=None):
    """Scene light the sensor could not record: where the file is really clipped (a plateau at
    its white level - lamps, sun glints), the scene was brighter than the stored value, so a
    defocused clipped point must bloom into a brighter disc than the file alone would give.
    Unclipped pixels are real measurements and are left exactly as they are."""
    from .engine import white_level_of
    wl = white_level_of(lin)
    if wl <= 0:
        return lin
    L = lin.max(axis=2, keepdims=True)
    ramp = np.clip((L / wl - 0.92) / 0.08, 0, 1)            # 0 below 92% of white, 1 when clipped
    return lin * (1.0 + 3.0 * ramp)


def specular_points(lin, gain, amount=1.0):
    """Bright points that stand out from their immediate surroundings - sky seen through
    leaves, glints on wet surfaces, small lights. Through a wide-open lens each of them turns
    into its own visible disc with the shape of the aperture; giving them extra weight before the
    defocus (like the "specular highlights" control of lens-blur tools) is what produces that
    textured bokeh of overlapping circles instead of a smooth haze. Relative to each point's own
    neighbourhood, so large even areas (a whole sky, a wall) are not brightened."""
    H, W = lin.shape[:2]
    L = (lin * gain).mean(axis=2)
    s = max(2.0, max(H, W) / 400.0)                         # "small" = a few leaf-gaps wide
    Lm = ndimage.gaussian_filter(L, s)
    ratio = L / (Lm + 1e-4)
    med = float(np.median(L))
    spec = np.clip((ratio - 1.12) / 0.45, 0, 1) * np.clip((L - med) / (med + 1e-4), 0, 1)
    spec = ndimage.gaussian_filter(spec, 0.7)
    return lin * (1.0 + 2.5 * amount * spec[..., None] ** 1.5)


def render_defocus(orig_lin, Rf, gain, levels, sharp=None, front=None):
    """Scatter-style defocus of the original pixels. Rf: per-pixel disc radius (full-res px).
    Each pixel spreads into a disc of ITS OWN size (sorted into radius levels, interpolated),
    like light through a lens, instead of each output pixel averaging its neighbours.
    sharp: weight of the in-focus plane (kept exactly as the original);
    front: weight of things nearer than the focus plane - composited OVER everything, so their
    blur spills softly across the subject's outline, as a real lens does."""
    H, W = Rf.shape
    src = specular_points(highlight_energy(orig_lin, gain), gain)
    if front is None:
        front = np.zeros((H, W), np.float32)
    back = 1.0 - front
    Cb = np.zeros_like(orig_lin); Ab = np.zeros((H, W), np.float32)
    Cf = np.zeros_like(orig_lin); Af = np.zeros((H, W), np.float32)
    for k, r in enumerate(levels):
        if k == 0:
            wk = np.clip(1.0 - Rf / max(levels[1], 1e-6), 0, 1)
        elif k + 1 < len(levels):
            lo, hi = levels[k - 1], levels[k + 1]
            wk = np.clip(np.where(Rf <= r, (Rf - lo) / max(r - lo, 1e-6), (hi - Rf) / max(hi - r, 1e-6)), 0, 1)
        else:
            wk = np.clip((Rf - levels[k - 1]) / max(r - levels[k - 1], 1e-6), 0, 1)
        wk = wk.astype(np.float32)
        if not wk.any():
            continue
        s_img = orig_lin if r < 0.75 else src
        for mask, C, A in ((back, Cb, Ab), (front, Cf, Af)):
            m = wk * mask
            if not m.any():
                continue
            stack = np.concatenate([s_img * m[..., None], m[..., None]], axis=2)
            b = aperture_blur(stack, r) if r >= 0.75 else stack
            C += b[..., :3]
            A += b[..., 3]
    out = Cb / np.maximum(Ab, 1e-4)[..., None]
    if sharp is not None:                                  # the focus plane itself: original pixels
        sw = sharp[..., None]
        out = orig_lin * sw + out * (1 - sw)
    af = np.clip(Af, 0, 1)[..., None]                      # nearer things in front of everything
    out = (Cf / np.maximum(Af, 1e-4)[..., None]) * af + out * (1 - af)
    return np.maximum(out, 0).astype(np.float32)


def retro_bokeh(img_lin, defocus_small, strength=1.0):
    """Apply graduated round-aperture blur to the full-resolution linear image."""
    from .engine import resize_linear
    H, W = img_lin.shape[:2]
    M = np.clip(resize_linear(defocus_small, H, W), 0, 1)[..., None]
    R = 0.011 * strength * max(H, W)
    b1, b2 = disc_blur(img_lin, R * 0.45), disc_blur(img_lin, R)
    w2 = np.clip((M - 0.5) * 2, 0, 1)
    w1 = np.clip(M * 2, 0, 1) - w2
    return (img_lin * (1 - w1 - w2) + b1 * w1 + b2 * w2).astype(np.float32)


# ----------------------------------------------------------------------------- depth-of-field
def focus_disparity(depth, focus=None, win=0.03):
    """Depth (relative inverse depth, 1 = near) at the focus point: median of a small window."""
    h, w = depth.shape
    if focus is None:
        g = np.repeat(np.clip(depth[..., None] * 255, 0, 255).astype(np.uint8), 3, -1)
        focus = auto_focus(g)
    fx, fy = focus
    r = max(3, int(win * max(h, w)))
    y, x = int(fy * (h - 1)), int(fx * (w - 1))
    return float(np.median(depth[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]))


def guided_filter(guide, src, r, eps):
    """He et al. guided filter: transfers the guide's edges onto src (edge-aware smoothing)."""
    mean = lambda x: ndimage.uniform_filter(x, 2 * r + 1, mode="reflect")
    mI, mp = mean(guide), mean(src)
    cov = mean(guide * src) - mI * mp
    var = mean(guide * guide) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return (mean(a) * guide + mean(b)).astype(np.float32)


def refine_depth(depth, img8):
    """Snap the depth map's edges to the real contours of the photo."""
    g = np.asarray(img8, np.float32).mean(axis=2) / 255.0
    if g.shape != depth.shape:
        from .engine import resize_linear
        g = resize_linear(g, *depth.shape)
    r = max(2, int(max(depth.shape) / 300))
    return np.clip(guided_filter(g, depth, r, 1e-4), 0, 1)


def clean_depth(depth):
    """Prepare a depth map for depth of field:
    - edge-preserving smoothing (self-guided filter): small noisy variations inside foliage or
      walls are flattened, the big jumps between objects are kept;
    - edge snapping: pixels caught between two depths (soft edges of the estimate) are assigned
      to the nearer or the farther side, so no thin sharp outline survives around blurred objects."""
    L = max(depth.shape)
    d = guided_filter(depth, depth, max(2, int(L / 90)), 0.04 ** 2)
    k = max(3, int(L / 320) * 2 + 1)
    dmax, dmin = ndimage.grey_dilation(d, size=(k, k)), ndimage.grey_erosion(d, size=(k, k))
    edge = (dmax - dmin) > 0.06
    snapped = np.where(d - dmin < dmax - d, dmin, dmax)
    return np.where(edge, snapped, d).astype(np.float32)


def depth_of_field(img_lin, depth_small, focus=None, strength=1.0, n_layers=24):
    """Thin-lens style depth of field on the full-resolution linear image.

    depth_small: relative inverse depth (disparity) in 0..1, any resolution. Blur radius is
    proportional to |disparity - focus disparity| (the circle of confusion of a real lens), so it
    grows smoothly with distance. Rendering is layered back-to-front with round-aperture blur:
    blurred foreground spills over the subject, the background never bleeds onto it."""
    from .engine import resize_linear
    H, W = img_lin.shape[:2]
    work = 2000
    if max(H, W) > work * 1.15:
        # Large files: the blur is rendered at ~2000 px (out-of-focus areas carry no fine detail
        # anyway) with an extra "sharpness" channel composited like a colour. The full-resolution
        # detail is then added back exactly where the composite stays in focus, so the subject
        # keeps every pixel of the original while memory and time stay small.
        from .imageio_utils import downscale
        small = downscale(img_lin, work)
        h, w = small.shape[:2]
        sc = max(H, W) / max(h, w)
        ext = np.concatenate([small, np.ones((h, w, 1), np.float32)], 2)
        res = _dof_layers(ext, depth_small, focus, strength, n_layers, sharp_px=2.5 / sc)
        rs = lambda x: np.stack([resize_linear(x[..., i], H, W) for i in range(x.shape[2])], -1)
        up = rs(res)
        base_small = rs(small)
        detail = img_lin - base_small
        wgt = np.clip(up[..., 3:4], 0, 1)
        out = up[..., :3] + detail * wgt
        return np.maximum(out, 0).astype(np.float32)
    ext = np.concatenate([img_lin, np.ones((H, W, 1), np.float32)], 2)
    return _dof_layers(ext, depth_small, focus, strength, n_layers, sharp_px=1.2)[..., :3]


def _dof_layers(img_lin, depth_small, focus, strength, n_layers, sharp_px):
    """Layered renderer; the last channel of img_lin is the sharpness channel (input 1.0),
    replaced per layer by how sharp that layer stays (1 in focus, 0 once the disc > ~1 full-res px)."""
    from .engine import resize_linear
    H, W = img_lin.shape[:2]
    dc = clean_depth(depth_small)
    df = focus_disparity(dc, focus)
    d = np.clip(resize_linear(dc, H, W), 0, 1)
    s = d - df                                         # signed: <0 behind the subject, >0 in front
    # depth of field: a zone around the focus plane stays perfectly sharp (also absorbs the
    # small jitter of the depth estimate across the subject), blur starts growing beyond it
    z = 0.045
    s = (np.sign(s) * np.maximum(np.abs(s) - z, 0)).astype(np.float32)
    smin, smax = float(s.min()), float(s.max())
    span = max(abs(smin), abs(smax), 1e-3)
    Rmax = 0.014 * strength * max(H, W)               # disc radius at the largest defocus
    step = (smax - smin) / max(n_layers - 1, 1) or 1.0
    # put one layer exactly on the focus plane, so the subject is rendered with zero blur
    k0 = np.floor(smin / step)
    centers = (np.arange(k0, np.ceil(smax / step) + 1) * step).astype(np.float32)
    # Premultiplied back-to-front "over" compositing, normalised by the accumulated coverage.
    # Neighbouring layers share pixels (triangular memberships), so coverage inside a smooth
    # surface is < 1; normalising fills those gaps with the blurred layers instead of letting
    # the sharp original show through (which made round sharp patches in the background).
    P = np.zeros_like(img_lin)
    F = np.zeros((H, W), np.float32)
    for c in centers:                                  # far (negative) -> near (positive)
        a = np.clip(1.0 - np.abs(s - c) / step, 0, 1).astype(np.float32)   # triangular membership
        if not a.any():
            continue
        r = Rmax * abs(c) / span
        src = img_lin.copy()
        src[..., -1] = float(np.exp(-(r / max(sharp_px, 1e-3)) ** 2))
        prem = src * a[..., None]
        if r >= 0.75:
            C = np.maximum(disc_blur(prem, r, soft=0.7), 0)
            A = np.clip(disc_blur(a[..., None], r, soft=0.7)[..., 0], 0, 1)
        else:
            C, A = prem, a
        P = C + P * (1 - A[..., None])
        F = A + F * (1 - A)
    out = P / np.maximum(F, 1e-4)[..., None]
    w = np.clip(F / 0.05, 0, 1)[..., None]            # only where nothing landed at all
    out = out * w + img_lin * (1 - w)
    return out.astype(np.float32)


def align_to(img, ref, tile=None):
    """Warp img (H, W, 3) onto ref (same size) with a smooth displacement field: phase
    correlation in overlapping tiles (band-passed, so blur and grain matter little), confident
    tiles only, interpolated with normalised Gaussian weights. Generative models often shift
    objects by a few pixels; without this, pasting original pixels back would ghost."""
    h, w = ref.shape[:2]
    T = tile or max(48, int(max(h, w) / 14) // 2 * 2)
    band = lambda x: ndimage.gaussian_filter(x.mean(axis=2), 1.0) - ndimage.gaussian_filter(x.mean(axis=2), 5.0)
    A, B = band(img), band(ref)
    win = np.outer(np.hanning(T), np.hanning(T)).astype(np.float32)
    ys = list(range(0, max(1, h - T + 1), T // 2))
    xs = list(range(0, max(1, w - T + 1), T // 2))
    DX = np.zeros((len(ys), len(xs)), np.float32); DY = np.zeros_like(DX); C = np.zeros_like(DX)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            a, b_ = A[y:y + T, x:x + T] * win, B[y:y + T, x:x + T] * win
            if b_.std() < 1e-3 or a.std() < 1e-3:
                continue
            Fa, Fb = np.fft.fft2(a), np.fft.fft2(b_)
            R = Fb * np.conj(Fa)
            r = np.real(np.fft.ifft2(R / (np.abs(R) + 1e-9)))
            k = np.unravel_index(np.argmax(r), r.shape)
            peak = r[k]
            if peak < 0.08:
                continue
            dy, dx = [((v + T // 2) % T) - T // 2 for v in k]
            if abs(dx) > T // 4 or abs(dy) > T // 4:
                continue
            # sub-pixel refinement (parabola through neighbours)
            def sub(m, p0, pm, pp):
                d = pm - 2 * p0 + pp
                return m + (0.5 * (pm - pp) / d if abs(d) > 1e-9 else 0.0)
            ky, kx = k
            dy = sub(dy, peak, r[(ky - 1) % T, kx], r[(ky + 1) % T, kx])
            dx = sub(dx, peak, r[ky, (kx - 1) % T], r[ky, (kx + 1) % T])
            DX[i, j], DY[i, j], C[i, j] = dx, dy, peak
    if C.sum() == 0:
        return img
    sg = 1.0
    num_x, num_y, den = (ndimage.gaussian_filter(v, sg) for v in (DX * C, DY * C, C))
    fx = num_x / np.maximum(den, 1e-6); fy = num_y / np.maximum(den, 1e-6)
    # tile grid -> pixel grid (tile centres)
    cy = np.array(ys, np.float32) + T / 2; cx = np.array(xs, np.float32) + T / 2
    gy = np.interp(np.arange(h), cy, np.arange(len(ys))); gx = np.interp(np.arange(w), cx, np.arange(len(xs)))
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    ux = ndimage.map_coordinates(fx, [GY, GX], order=1, mode="nearest")
    uy = ndimage.map_coordinates(fy, [GY, GX], order=1, mode="nearest")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = ndimage.map_coordinates(img[..., c], [yy - uy, xx - ux], order=1, mode="nearest")
    return out


BLUR_LEVELS = (0.0, 1.0, 2.0, 3.0, 4.5, 6.5, 9.0, 12.5, 17.0, 23.0, 30.0)   # disc radii at ~1536 px


def ai_blur_map(orig_small, ai_small, levels=BLUR_LEVELS):
    """How much lens blur the AI applied at each pixel, in px at the AI's resolution.
    The original is blurred with round-aperture discs of increasing size; at every point the
    level that best explains the AI render wins (soft arg-min of local error). Only the AMOUNT
    of blur is taken from the AI, never its pixels."""
    h, w = orig_small.shape[:2]
    se = max(h, w) / 200.0
    E = []
    for r in levels:
        b = orig_small if r == 0 else disc_blur(orig_small, r, soft=0.5)
        E.append(ndimage.gaussian_filter(((ai_small - b) ** 2).sum(axis=2), se))
    E = np.stack(E)
    emin = E.min(axis=0)
    wts = np.exp(-(E - emin) / (0.35 * emin + 2e-5))
    R = (wts * np.asarray(levels, np.float32)[:, None, None]).sum(0) / wts.sum(0)
    # confidence: how clearly one blur level is preferred (flat areas cannot tell); low
    # confidence areas take the value of their surroundings
    conf = (E.max(axis=0) - emin) + 1e-7
    sr = max(h, w) / 110.0
    R = ndimage.gaussian_filter(R * conf, sr) / ndimage.gaussian_filter(conf, sr)
    return R.astype(np.float32)


def merge_ai_bokeh(orig_lin, ai_srgb8, gain, focus=None, depth=None, strength=1.0):
    """Retro bokeh = the AI's own re-render (its natural optical blur and bokeh discs), with:
    - the render aligned to the original (generative models shift objects by a few pixels);
    - the original colours and local contrast restored (the AI tends to grade and add contrast);
    - the original's highlight energy above white restored, spread softly;
    - on the focus plane (depth AI) or wherever the AI kept the photo sharp: the original
      full-resolution pixels, so the subject and any text on it stay exact.
    Returns (image, sharp-weight map at AI resolution)."""
    from .engine import srgb_encode, srgb_decode, resize_linear
    H, W = orig_lin.shape[:2]
    ai = ai_srgb8.astype(np.float32) / 255.0
    ah, aw = ai.shape[:2]
    if abs(ah / aw - H / W) > 0.01:
        ah = int(round(aw * H / W))
        ai = np.clip(_resize_rgb(ai, ah, aw), 0, 1)
    orig_disp = srgb_encode(np.clip(orig_lin * gain, 0, 1)).astype(np.float32)
    o_small = _resize_rgb(orig_disp, ah, aw)
    ai = np.clip(align_to(ai, o_small), 0, 1)
    sig = max(ah, aw) / 40.0
    ai = np.clip(ai + ndimage.gaussian_filter(o_small - ai, (sig, sig, 0)), 0, 1)     # colours
    def lstd(x):
        m = ndimage.gaussian_filter(x, (sig, sig, 0))
        return np.sqrt(ndimage.gaussian_filter((x - m) ** 2, (sig, sig, 0)) + 1e-6), m
    sa, ma = lstd(ai)
    so, _ = lstd(o_small)
    # bring the AI's local contrast back to the original's - never raise it above the AI's own
    # (blurred areas legitimately have less contrast than the sharp original)
    ai = np.clip((ai - ma) * np.clip(so / sa, 0.5, 1.0) + ma, 0, 1)
    if depth is not None:
        dc = clean_depth(depth)
        df = focus_disparity(dc, focus)
        dz = np.abs(dc - df)
        # depth of field: the zone kept sharp around the focus plane shrinks as the bokeh
        # strength (aperture) grows - low strength keeps more of the scene in focus
        st = max(float(strength), 0.3)
        half, fall = 0.01 + 0.07 / st ** 1.5, 0.03 + 0.13 / st ** 1.5
        w = np.clip(1.0 - (dz - half) / fall, 0, 1) ** 2
        w = resize_linear(w.astype(np.float32), ah, aw)
        w = np.clip(guided_filter(o_small.mean(axis=2), w, max(2, int(max(ah, aw) / 200)), 1e-3), 0, 1)
        R = max(3, int(max(ah, aw) / 50))          # reach of the AI's blur at its resolution
        k = 2 * R + 1
        # 1) Out-of-focus things IN FRONT of the focus plane come from the AI entirely, including
        #    their thin outer parts (leaves, twigs) that the depth map tends to lose to the
        #    background: no sharp original outline around a blurred foreground blob.
        sd = resize_linear((dc - df).astype(np.float32), ah, aw)
        front = np.clip((sd - half) / max(0.5 * fall, 1e-3), 0, 1)
        front = ndimage.gaussian_filter(ndimage.grey_dilation(front, size=(k, k)), R / 3)
        w = w * (1 - np.clip(front, 0, 1))
        # 2) Behind the sharp subject, the AI's blur contains a blurred copy of the subject (a
        #    dark or bright halo around its outline). A real lens never mixes the subject into
        #    the background blur: rebuild that band from the surrounding AI background only.
        sharp = np.clip(w * 1.5, 0, 1)
        kr = R // 2 * 2 + 1                       # the halo is about half the blur reach wide
        grown = ndimage.grey_dilation(sharp, size=(kr, kr))
        ring = ndimage.gaussian_filter(np.clip(grown - sharp, 0, 1), R / 6) * (1 - front)
        keep_bg = np.clip(1 - grown, 0, 1)
        sf = R / 2.5
        fill = ndimage.gaussian_filter(ai * keep_bg[..., None], (sf, sf, 0)) /             np.maximum(ndimage.gaussian_filter(keep_bg, sf)[..., None], 1e-3)
        valid = np.clip(ndimage.gaussian_filter(keep_bg, sf) / 0.15, 0, 1)[..., None]
        rw = (ring[..., None] * valid)
        ai = np.clip(ai * (1 - rw) + fill * rw, 0, 1)
    else:
        # no depth: keep the original wherever the AI kept the original's edges
        band = lambda x: (ndimage.gaussian_filter(x.mean(axis=2), 1.0) -
                          ndimage.gaussian_filter(x.mean(axis=2), 3.0))
        ba, bo = band(ai), band(o_small)
        s_reg = max(ah, aw) / 90.0
        k = ndimage.gaussian_filter(ba * bo, s_reg) / (ndimage.gaussian_filter(bo * bo, s_reg) + 1e-7)
        w = ndimage.gaussian_filter(np.clip((k - 0.35) / 0.4, 0, 1), s_reg * 0.5)
    Wf = np.clip(resize_linear(w.astype(np.float32), H, W), 0, 1)[..., None]
    ai_lin = srgb_decode(np.clip(_resize_rgb(ai, H, W), 0, 1)) / gain
    ex = np.maximum(orig_lin * gain - 1.0, 0)                 # light above white the AI never saw
    if ex.max() > 0:
        exs = _resize_rgb(ex.astype(np.float32), ah, aw)
        sb = max(ah, aw) / 160.0
        exs = ndimage.gaussian_filter(exs, (sb, sb, 0))
        ai_lin = ai_lin + np.maximum(_resize_rgb(exs, H, W), 0) / gain
    return (ai_lin * (1 - Wf) + orig_lin * Wf).astype(np.float32), w


def bokeh_refine_merge(pre_lin, ai_srgb8, gain, depth, focus=None):
    """Retro bokeh, step 3. `pre_lin` is the physically defocused photo (depth_of_field: the
    subject sharp, the background blur free of the subject, foreground spilling over it), the
    AI has turned its blur into vintage-lens bokeh. Here the AI render gets the photo's colours
    and local contrast back, and on the focus plane - where both images are sharp and therefore
    agree - the photo's own pixels are used, so text and fine detail stay exact. There is no
    seam to hide: around the subject both images already contain the same, halo-free blur."""
    from .engine import srgb_encode, srgb_decode, resize_linear
    H, W = pre_lin.shape[:2]
    ai = ai_srgb8.astype(np.float32) / 255.0
    ah, aw = ai.shape[:2]
    if abs(ah / aw - H / W) > 0.01:
        ah = int(round(aw * H / W))
        ai = np.clip(_resize_rgb(ai, ah, aw), 0, 1)
    pre_disp = srgb_encode(np.clip(pre_lin * gain, 0, 1)).astype(np.float32)
    p_small = _resize_rgb(pre_disp, ah, aw)
    ai = np.clip(align_to(ai, p_small), 0, 1)
    sig = max(ah, aw) / 40.0
    ai = np.clip(ai + ndimage.gaussian_filter(p_small - ai, (sig, sig, 0)), 0, 1)        # colours
    def lstd(x):
        m = ndimage.gaussian_filter(x, (sig, sig, 0))
        return np.sqrt(ndimage.gaussian_filter((x - m) ** 2, (sig, sig, 0)) + 1e-6), m
    sa, ma = lstd(ai)
    so, _ = lstd(p_small)
    ai = np.clip((ai - ma) * np.clip(so / sa, 0.5, 1.0) + ma, 0, 1)                    # contrast
    # the focus plane: the same zone depth_of_field kept at zero blur
    dc = clean_depth(depth)
    df = focus_disparity(dc, focus)
    w = np.clip(1.0 - (np.abs(dc - df) - 0.03) / 0.03, 0, 1).astype(np.float32)
    w = np.clip(resize_linear(w, ah, aw), 0, 1)
    w = np.clip(guided_filter(p_small.mean(axis=2), w, max(2, int(max(ah, aw) / 300)), 1e-3), 0, 1)
    Wf = np.clip(resize_linear(w, H, W), 0, 1)[..., None]
    ai_lin = srgb_decode(np.clip(_resize_rgb(ai, H, W), 0, 1)) / gain
    ex = np.maximum(pre_lin * gain - 1.0, 0)                   # light above white the AI never saw
    if ex.max() > 0:
        ai_lin = ai_lin + _resize_rgb(_resize_rgb(ex.astype(np.float32), ah, aw), H, W) / gain
    return (ai_lin * (1 - Wf) + pre_lin * Wf).astype(np.float32), w


def lens_bokeh_from_ai(orig_lin, ai_srgb8, gain, focus=None, depth=None, strength=1.0):
    """Retro bokeh guided by an AI re-render, applied to the ORIGINAL pixels.

    The AI decides the optics: where and how strongly the photo goes out of focus (it renders a
    natural, gradual depth of field around the chosen focus point). FilmLab measures that blur
    amount per pixel and applies the same amount of real round-aperture lens blur to the
    original full-resolution linear image. Nothing is redrawn: shapes, contrast, colours and
    highlights all come from the original; on the focus plane (depth AI) the original stays sharp.
    Returns (image, blur map in AI px)."""
    from .engine import srgb_encode, resize_linear
    H, W = orig_lin.shape[:2]
    ai = ai_srgb8.astype(np.float32) / 255.0
    ah, aw = ai.shape[:2]
    if abs(ah / aw - H / W) > 0.01:
        ah = int(round(aw * H / W))
        ai = np.clip(_resize_rgb(ai, ah, aw), 0, 1)
    orig_disp = srgb_encode(np.clip(orig_lin * gain, 0, 1)).astype(np.float32)
    o_small = _resize_rgb(orig_disp, ah, aw)
    ai = np.clip(align_to(ai, o_small), 0, 1)              # undo small AI shifts of objects
    sig = max(ah, aw) / 40.0
    ai = np.clip(ai + ndimage.gaussian_filter(o_small - ai, (sig, sig, 0)), 0, 1)   # same colours
    # the AI's added contrast must not read as "sharpness": match local contrast too
    def lstd(x):
        m = ndimage.gaussian_filter(x, (sig, sig, 0))
        return np.sqrt(ndimage.gaussian_filter((x - m) ** 2, (sig, sig, 0)) + 1e-6), m
    sa, ma = lstd(ai)
    so, mo = lstd(o_small)
    ai = np.clip((ai - ma) * np.clip(so / sa, 0.5, 2.0) + ma, 0, 1)
    R = ai_blur_map(o_small, ai)
    wd = None
    if depth is not None:
        # everything at the focus distance stays sharp, falling off smoothly with depth
        dc = clean_depth(depth)
        df = focus_disparity(dc, focus)
        dz = np.abs(dc - df)
        wd = np.clip(1.0 - (dz - 0.06) / 0.10, 0, 1) ** 2
        wd = resize_linear(wd.astype(np.float32), ah, aw)
        wd = np.clip(guided_filter(o_small.mean(axis=2), wd, max(2, int(max(ah, aw) / 200)), 1e-3), 0, 1)
        # things at the same distance get (at least nearly) the same blur: fit the AI's blur
        # amount as a function of signed depth distance and fill spots the AI left too sharp
        sd = resize_linear((dc - df).astype(np.float32), ah, aw)
        edges = np.quantile(sd, np.linspace(0, 1, 25))
        cen, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (sd >= lo) & (sd <= hi)
            if m.sum() > 50:
                cen.append(float(np.median(sd[m]))); med.append(float(np.median(R[m])))
        if len(cen) >= 3:
            # like a real lens, blur depends only on distance from the focus plane: the AI gives
            # the curve (how much blur at each depth offset), the depth map decides where.
            # The curve must grow monotonically away from the focus plane on both sides.
            cen, med = np.array(cen), np.array(med)
            for side in (cen > 0, cen < 0):
                idx = np.where(side)[0]
                if len(idx):
                    order = idx[np.argsort(np.abs(cen[idx]))]
                    med[order] = np.maximum.accumulate(med[order])
            R = np.interp(sd, cen, med).astype(np.float32)
        R = R * (1 - wd)
    if wd is None:
        R = ndimage.gaussian_filter(R, max(ah, aw) / 400.0)
    R = R * float(strength)                       # user's bokeh strength scales the disc sizes
    scale = max(H, W) / max(ah, aw)
    Rf = np.clip(resize_linear(R.astype(np.float32), H, W), 0, None) * scale
    levels = [r * scale for r in BLUR_LEVELS]
    sharp = front = None
    if wd is not None:
        sharp = np.clip(resize_linear(wd.astype(np.float32), H, W), 0, 1)
        # nearer than the focus plane (positive disparity offset beyond the sharp zone)
        fr = np.clip((sd - 0.06) / 0.06, 0, 1) * (1 - wd)
        front = np.clip(resize_linear(fr.astype(np.float32), H, W), 0, 1)
    return render_defocus(orig_lin, Rf, gain, levels, sharp, front), R
