"""FilmLab — graphical interface (PySide6).

Several photos are loaded into a filmstrip; every photo keeps its own film settings,
manual edits (geometry, local tone, dodge & burn) and AI edit history.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np
from PySide6.QtCore import Qt, QObject, QThread, Signal, Slot, QTimer, QPointF, QRectF, QSize, QProcess
from PySide6.QtGui import (QImage, QPixmap, QPainter, QColor, QPen, QAction, QKeySequence, QFont, QIcon,
                           QBrush, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QLabel,
    QSlider, QComboBox, QPushButton, QScrollArea, QGroupBox, QFileDialog, QSplitter,
    QProgressBar, QProgressDialog, QStatusBar, QToolBar, QInputDialog, QMessageBox, QSpinBox, QSizePolicy,
    QToolButton, QTabWidget, QListWidget, QListWidgetItem, QAbstractItemView, QPlainTextEdit,
    QLineEdit, QCheckBox, QButtonGroup, QRadioButton, QGridLayout,
)

from .engine import Engine, meter, white_level_of
from .imageio_utils import (load_linear, downscale, to_uint8, save_image, RAW_EXT, IMG_EXT, is_raw,
                            thumbnail)
from .stocks import STOCKS, PRESETS, DEFAULTS, FORMATS, LENS_FILTERS, SCENE_LIGHTS, METER_MODES
from . import edits as E

from .paths import (APP_DIR, DATA_DIR, USER_PRESETS, SETTINGS_FILE, CACHE_DIR, FROZEN,
                    migrate_legacy)
OLD_USER_PRESETS = os.path.join(DATA_DIR, "presets_utilizator.json")
IMG_FILTER = "Images (" + " ".join("*" + e for e in sorted(RAW_EXT | IMG_EXT)) + " " + \
             " ".join("*" + e.upper() for e in sorted(RAW_EXT | IMG_EXT)) + ")"

# key, label, min, max, step, tooltip
FILM_SLIDERS = {
    "Development (chemistry)": [
        ("push", "Push / Pull (stops)", -1.0, 3.0, 0.1,
         "Longer development (push) raises contrast, density and fog."),
        ("agitation", "Agitation", 0.02, 1.0, 0.01,
         "Low agitation (stand) -> developer exhausts locally -> strong adjacency effects, Mackie lines."),
        ("adjacency", "Developer exhaustion", 0.0, 3.0, 0.05,
         "How fast developer is consumed where density forms (edge effects, highlight compensation)."),
        ("dir_strength", "DIR couplers (inter-image)", 0.0, 2.5, 0.05,
         "Development inhibitors diffusing between layers: colour saturation and acutance."),
    ],
    "Grain": [
        ("grain_amount", "Grain amount", 0.0, 3.0, 0.05,
         "Multiplier of the datasheet RMS granularity of the film."),
        ("grain_size", "Dye cloud size", 0.5, 3.0, 0.05,
         "Size of the dye clouds / silver grains."),
    ],
    "Optics in the emulsion": [
        ("halation", "Halation", 0.0, 6.0, 0.05,
         "Light reflected by the film base back into the red layer: red-orange glow around highlights."),
        ("halation_radius", "Halation radius", 0.3, 3.0, 0.05, ""),
        ("highlight_expand", "Clipped highlight recovery", 0.0, 2.0, 0.05,
         "The sensor clips light sources; film sees them many stops brighter (hence the halos). "
         "Re-expands saturated areas."),
        ("bloom", "Wide diffusion (bloom)", 0.0, 4.0, 0.05, "Light scattered over long distances."),
        ("diffusion", "Emulsion scattering", 0.3, 3.0, 0.05,
         "Turbidity of the emulsion: how softly each layer records the image."),
        ("aging", "Expired film", 0.0, 1.0, 0.01,
         "Aging: speed loss (blue layer first), more fog and grain."),
    ],
    "Print / scan": [
        ("print_exposure", "Print brightness (EV)", -2.0, 2.0, 0.05, ""),
        ("print_contrast", "Paper contrast grade", 0.6, 1.6, 0.01, "Contrast grade of the photographic paper."),
        ("print_warm", "Print cool / warm", -3.0, 3.0, 0.05, "Yellow/blue filtration in the enlarger."),
        ("print_tint", "Print green / magenta", -3.0, 3.0, 0.05, ""),
        ("print_cyan", "Print red / cyan", -3.0, 3.0, 0.05, ""),
        ("auto_neutral", "Lab auto correction", 0.0, 1.0, 0.01,
         "1 = the lab neutralises the colour of the scene light; 0 = fixed filtration."),
        ("paper_dmax", "Paper black (Dmax)", 0.6, 1.2, 0.01, "Lower = matte, faded blacks."),
        ("bw_tone", "B&W paper tone (cool / warm)", -1.0, 1.0, 0.01, ""),
        ("scan_sharpen", "Scanner sharpening", 0.0, 1.5, 0.01, ""),
        ("scan_black", "Scanner black point", 0.0, 0.06, 0.001,
         "Where the scanner sets black. Raise it to remove a foggy, milky look in the shadows."),
    ],
}
EDIT_SLIDERS = {
    "Light & colour": [
        ("exposure_ev", "Exposure (EV)", -3.0, 3.0, 0.05,
         "Over/under-exposure of the film relative to the meter. Negative film loves overexposure."),
        ("contrast", "Contrast", 0.5, 2.0, 0.01,
         "Scene contrast, applied before the film so the film keeps its own toe and shoulder."),
        ("highlights", "Highlights", -1.0, 1.0, 0.01, "Local: darken (−) or brighten (+) bright areas."),
        ("shadows", "Shadows", -1.0, 1.0, 0.01, "Local: lift (+) or deepen (−) dark areas."),
        ("saturation", "Saturation", 0.0, 2.0, 0.01, "Scene colour saturation before the film."),
        ("temperature", "Temperature (cool / warm)", -5.0, 5.0, 0.05, "Camera white balance."),
        ("tint", "Tint (green / magenta)", -5.0, 5.0, 0.05, "Camera white balance tint."),
        ("vignette", "Lens vignetting", -1.0, 1.0, 0.01, "Darken (+) or brighten (−) the corners."),
    ],
    "Vintage lens": [
        ("lens_distortion", "Barrel distortion", 0.0, 1.0, 0.01, "Old wide/normal lenses bulge straight lines."),
        ("lens_ca", "Chromatic aberration", 0.0, 1.0, 0.01, "Red/blue colour fringes towards the corners."),
        ("lens_soft", "Soft corners", 0.0, 1.0, 0.01, "Sharp centre, softer edges, like old glass wide open."),
        ("lens_swirl", "Swirl", 0.0, 1.0, 0.01,
         "Helios/Petzval swirl: a circular smear that grows towards the edges of the frame."),
        ("lens_glow", "Glow", 0.0, 1.0, 0.01,
         "Spherical aberration wide open: a soft halo around everything, strongest on highlights."),
        ("lens_veil", "Veiling glare", 0.0, 1.0, 0.01,
         "Light scattered in uncoated glass: lifted shadows, lower contrast, a hazy look."),
        ("lens_flare", "Flare & ghosts", 0.0, 1.0, 0.01,
         "Bright light sources leave coloured ghost reflections across the frame and a warm veil."),
        ("lens_fringe", "Purple fringing", 0.0, 1.0, 0.01,
         "Purple/violet edges around very bright, high-contrast highlights."),
    ],
}
CROP_RATIOS = [("Free", None), ("Original", "orig"), ("1:1", 1.0), ("3:2", 1.5), ("2:3", 2 / 3),
               ("4:3", 4 / 3), ("3:4", 0.75), ("4:5", 0.8), ("5:4", 1.25), ("16:9", 16 / 9),
               ("6×7", 7 / 6), ("XPan 65:24", 65 / 24)]


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(s):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def all_dabs(ed):
    return [d for group in ed.get("strokes", []) for d in group]


def geo_key(ed):
    return (int(ed.get("rot90", 0)) % 4, bool(ed.get("flip")), round(float(ed.get("straighten", 0)), 3),
            tuple(ed["crop"]) if ed.get("crop") else None)


# =============================================================================
# data
# =============================================================================
class PhotoItem:
    def __init__(self, path):
        self.path = path                       # original file
        self.versions = [(path, None)]          # (source path, geometry edits before AI) stack
        self.params = dict(DEFAULTS)
        self.edits = E.new_edits()
        self.thumb = None
        self.list_item = None

    @property
    def source(self):
        return self.versions[-1][0]

    @property
    def raw(self):
        return is_raw(self.source)


# =============================================================================
# workers
# =============================================================================
class Worker(QObject):
    progress = Signal(float, str)
    finished = Signal(object, object)   # (job, result)
    failed = Signal(object, str)

    def __init__(self):
        super().__init__()
        self.engine = Engine()
        self._geo_cache = (None, None)
        self.local_ai = None
        self.gemini = None

    def _full_geo(self, src_key, full, ed):
        key = (src_key, geo_key(ed))
        if self._geo_cache[0] != key:
            self._geo_cache = (key, E.apply_geometry(full, ed))
        return self._geo_cache[1]

    def _prog(self, prefix=""):
        return lambda x, m: self.progress.emit(x, prefix + m)

    @Slot(object)
    def run(self, job):
        try:
            getattr(self, "job_" + job["kind"])(job)
        except Exception as e:  # noqa
            self.failed.emit(job, f"{e}\n{traceback.format_exc()}")

    def job_load(self, job):
        full = load_linear(job["path"])
        prev = downscale(full, job["preview_size"])
        self.finished.emit(job, (full, prev))

    def job_render(self, job):
        img = job["image"]
        ed = job["edits"]
        frame = None
        if job.get("crop100"):
            # 100 % view: a window of the full-resolution, geometry-corrected image
            full_geo = self._full_geo(job["src_key"], job["full"], ed)
            FH, FW = full_geo.shape[:2]
            t0, l0, b0, r0 = job["crop100"]
            t0, b0 = min(t0, FH - 8), min(b0, FH)
            l0, r0 = min(l0, FW - 8), min(r0, FW)
            img = np.ascontiguousarray(full_geo[t0:b0, l0:r0])
            frame = (t0, l0, FH, FW)
            dabs = all_dabs(ed)
            mask = E.stroke_mask(dabs, FH, FW)
            mask = None if mask is None else mask[t0:b0, l0:r0]
            px = self.engine.px_um(job["params"], (FH, FW))
        else:
            mask = E.stroke_mask(all_dabs(ed), *img.shape[:2])
            px = self.engine.px_um(job["params"], img.shape)
        res = self.engine.process(img, job["params"], job["meter"], px, progress=self._prog(),
                                  white_level=job.get("white"), source_raw=job.get("raw", False),
                                  ev_mask=mask, frame=frame)
        job["shown_src"] = img
        if job.get("trim"):
            t, l, h, w = job["trim"]
            res = res[t:t + h, l:l + w]
            job["shown_src"] = img[t:t + h, l:l + w]
        self.finished.emit(job, res)

    def job_export(self, job):
        outs = []
        n = len(job["items"])
        for i, it in enumerate(job["items"]):
            pre = f"[{i + 1}/{n}] "
            self.progress.emit(0.0, pre + f"Loading {os.path.basename(it['src'])}")
            full = it.get("image")
            if full is None:
                full = load_linear(it["src"])
            geo = E.apply_geometry(full, it["edits"])
            small = downscale(geo, 1200)
            g = meter(small, it["params"].get("meter_mode", "matrix"), it["raw"])
            mask = E.stroke_mask(all_dabs(it["edits"]), *geo.shape[:2])
            px = self.engine.px_um(it["params"], geo.shape)
            res = self.engine.process(geo, it["params"], g, px, progress=self._prog(pre),
                                      white_level=white_level_of(full), source_raw=it["raw"], ev_mask=mask)
            save_image(it["dst"], res)
            outs.append(it["dst"])
            del res, geo, full
        self.finished.emit(job, outs)

    def job_ai(self, job):
        from . import ai
        prog = self._prog("AI: ")
        prog(0.02, "Preparing image…")
        full = job["full"]
        geo = E.apply_geometry(full, job["edits"])
        gain = meter(downscale(geo, 1200), "matrix", False)
        send = to_uint8(downscale(np.clip(geo * gain, 0, 1), job["send_side"]))
        bok = job.get("bokeh")
        if bok is not None:
            self._bokeh(job, bok, geo, send)
            return
        if job["backend"] == "local":
            if self.local_ai is None:
                self.local_ai = ai.AIProcess()
            out8 = self.local_ai.edit(send, job["prompt"], steps=job["steps"], seed=job["seed"],
                                      progress=prog)
        else:
            if self.gemini is None:
                self.gemini = ai.GeminiEditor()
            out8 = self.gemini.edit(send, job["prompt"], job["api_key"], job["model"], progress=prog)
        prog(0.96, "Merging with full-resolution original…")
        merged = E.merge_ai_result(geo, out8, gain, preserve_detail=job["preserve"])
        self._save_ai(job, merged, out8)

    def _save_ai(self, job, merged, out8):
        os.makedirs(CACHE_DIR, exist_ok=True)
        tag = hashlib.md5(f"{job['src']}{time.time()}".encode()).hexdigest()[:8]
        dst = os.path.join(CACHE_DIR, os.path.splitext(os.path.basename(job["orig"]))[0] + f"_ai_{tag}.npy")
        np.save(dst, merged.astype(np.float16))
        self.finished.emit(job, (dst, merged, out8))

    def _bokeh(self, job, bok, geo, send):
        """Retro lens bokeh rendered by the AI from the ORIGINAL photo (it sees everything, so the
        blur is built from real detail). The focus is steered inside the generation: the object
        under the focus point is segmented (Segment Anything) and held at the photo during the
        denoising steps, so the AI renders the bokeh around a subject that stays sharp and makes
        the transition itself - nothing is pasted back afterwards, no halos or seams.
        Gemini (or no local AI): the focus is only described in the prompt."""
        from scipy import ndimage
        from . import ai
        prog = self._prog("Bokeh: ")
        gain = meter(downscale(geo, 1200), "matrix", False)
        focus = bok["focus"]
        keep = None
        if job["backend"] == "local":
            if self.local_ai is None:
                self.local_ai = ai.AIProcess()
            if focus is None:
                focus = E.auto_focus(send)
            prog(0.05, "Finding the subject under the focus point…")
            try:
                m = self.local_ai.segment(send, focus)
                k = max(3, int(max(m.shape) / 150)) | 1
                keep = ndimage.gaussian_filter(ndimage.grey_dilation(m, size=(k, k)), k / 2)
                job["note"] = f"Kept sharp: {100 * float(m.mean()):.0f}% of the photo."
            except Exception as e:
                job["note"] = f"Subject detection unavailable ({e}); focus follows the AI."
        prompt = ai.bokeh_prompt(focus, bok["strength"], bok.get("subject", ""))
        if job["backend"] == "local":
            out8 = self.local_ai.edit(send, prompt, steps=job["steps"], seed=job["seed"], progress=prog,
                                      keep_mask=keep)
        else:
            if self.gemini is None:
                self.gemini = ai.GeminiEditor()
            out8 = self.gemini.edit(send, prompt, job["api_key"], job["model"], progress=prog)
        prog(0.96, "Merging with full-resolution original…")
        merged = E.merge_ai_result(geo, out8, gain, preserve_detail=True)
        self._save_ai(job, merged, out8)

    def job_unload_ai(self, job):
        if self.local_ai is not None:
            self.local_ai.kill()                # ends the AI process: frees all GPU and RAM
            self.local_ai = None
        self.finished.emit(job, None)


class UpdateCheck(QThread):
    """Asks GitHub for the latest release without blocking the UI."""
    done = Signal(object, str)          # (release dict or None, error text)

    def run(self):
        from . import updater
        try:
            self.done.emit(updater.latest_release(), "")
        except Exception as e:
            self.done.emit(None, str(e))


class UpdateDownload(QThread):
    progress = Signal(float, float, str)
    done = Signal(object, str)          # (installer exe path or None, error text)

    def __init__(self, files):
        super().__init__()
        self.files = files
        self.stop = False

    def run(self):
        from . import updater
        try:
            exe = updater.download(self.files, lambda d, t, n: self.progress.emit(d, t, n),
                                   cancelled=lambda: self.stop)
            self.done.emit(exe, "")
        except Exception as e:
            self.done.emit(None, str(e))


class ThumbWorker(QObject):
    done = Signal(object, object)   # (PhotoItem, uint8 array)

    @Slot(object)
    def make(self, item):
        try:
            self.done.emit(item, thumbnail(item.source, 200))
        except Exception:
            self.done.emit(item, None)


# =============================================================================
# widgets
# =============================================================================
class ImageView(QWidget):
    clicked = Signal(float, float)          # normalised coordinates
    crop_drawn = Signal(object)             # (x0, y0, x1, y1) normalised
    stroke_done = Signal(object)            # list of dabs (normalised)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 300)
        self.pix = None
        self.overlay = ""
        self.mode = "none"                  # none | crop | brush
        self.crop_rect = None               # normalised, shown in crop mode
        self.crop_aspect = None             # w/h in image pixels
        self._drag = None
        self.brush_r = 0.05                 # fraction of the long side
        self.brush_ev = 0.15
        self._dabs = []
        self._hover = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)

    def set_image(self, rgb8):
        if rgb8 is None:
            self.pix = None
        else:
            h, w, _ = rgb8.shape
            buf = np.ascontiguousarray(rgb8)
            self.pix = QPixmap.fromImage(QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self.update()

    def _target(self):
        if self.pix is None:
            return QRectF()
        W, H = self.width(), self.height()
        pw, ph = self.pix.width(), self.pix.height()
        s = min(W / pw, H / ph)
        if self.property("one_to_one"):
            s = min(s, 1.0)
        tw, th = pw * s, ph * s
        return QRectF((W - tw) / 2, (H - th) / 2, tw, th)

    def _norm(self, pos):
        r = self._target()
        if r.isEmpty():
            return None
        return ((pos.x() - r.left()) / r.width(), (pos.y() - r.top()) / r.height())

    def _to_view(self, x, y):
        r = self._target()
        return QPointF(r.left() + x * r.width(), r.top() + y * r.height())

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 26))
        r = self._target()
        if self.pix is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform, not self.property("one_to_one"))
            p.drawPixmap(r, self.pix, QRectF(self.pix.rect()))
        else:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Open photos (RAF, DNG, JPG, PNG, TIFF)\nor drop files here")
        if self.mode == "crop" and self.pix is not None and self.crop_rect:
            x0, y0, x1, y1 = self.crop_rect
            a, b = self._to_view(x0, y0), self._to_view(x1, y1)
            cr = QRectF(a, b).normalized()
            shade = QColor(0, 0, 0, 150)
            p.fillRect(QRectF(r.left(), r.top(), r.width(), cr.top() - r.top()), shade)
            p.fillRect(QRectF(r.left(), cr.bottom(), r.width(), r.bottom() - cr.bottom()), shade)
            p.fillRect(QRectF(r.left(), cr.top(), cr.left() - r.left(), cr.height()), shade)
            p.fillRect(QRectF(cr.right(), cr.top(), r.right() - cr.right(), cr.height()), shade)
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            p.drawRect(cr)
            p.setPen(QPen(QColor(255, 255, 255, 90), 1))
            for k in (1, 2):
                p.drawLine(QPointF(cr.left() + cr.width() * k / 3, cr.top()),
                           QPointF(cr.left() + cr.width() * k / 3, cr.bottom()))
                p.drawLine(QPointF(cr.left(), cr.top() + cr.height() * k / 3),
                           QPointF(cr.right(), cr.top() + cr.height() * k / 3))
        if self.mode == "brush" and self.pix is not None:
            L = max(r.width(), r.height())
            col = QColor(255, 220, 120, 60) if self.brush_ev > 0 else QColor(60, 120, 255, 60)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(col))
            for d in self._dabs:
                c = self._to_view(d["x"], d["y"])
                p.drawEllipse(c, d["r"] * L, d["r"] * L)
            if self._hover is not None:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.DashLine))
                p.drawEllipse(self._hover, self.brush_r * L, self.brush_r * L)
        if self.overlay:
            p.setPen(QColor(255, 255, 255))
            f = QFont(); f.setPointSize(10); f.setBold(True); p.setFont(f)
            p.fillRect(QRectF(8, 6, 16 + p.fontMetrics().horizontalAdvance(self.overlay), 24),
                       QColor(0, 0, 0, 140))
            p.drawText(self.rect().adjusted(16, 10, -12, -10), Qt.AlignLeft | Qt.AlignTop, self.overlay)
        p.end()

    # -------------------------------------------------------------- mouse
    def _constrain(self, sx, sy, x, y):
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        if self.crop_aspect and self.pix is not None:
            pw, ph = self.pix.width(), self.pix.height()
            dx, dy = (x - sx) * pw, (y - sy) * ph
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                return x, y
            a = self.crop_aspect
            if abs(dx) / a > abs(dy):
                dy = np.sign(dy or 1) * abs(dx) / a
            else:
                dx = np.sign(dx or 1) * abs(dy) * a
            x, y = sx + dx / pw, sy + dy / ph
            if not (0 <= x <= 1 and 0 <= y <= 1):     # shrink to stay inside the image
                kx = (min(max(x, 0), 1) - sx) / (x - sx) if x != sx else 1
                ky = (min(max(y, 0), 1) - sy) / (y - sy) if y != sy else 1
                k = min(kx, ky)
                x, y = sx + (x - sx) * k, sy + (y - sy) * k
        return x, y

    def _add_dab(self, n):
        if self._dabs:
            last = self._dabs[-1]
            if np.hypot(n[0] - last["x"], n[1] - last["y"]) < self.brush_r * 0.35:
                return
        self._dabs.append(dict(x=n[0], y=n[1], r=self.brush_r, ev=self.brush_ev))

    def mousePressEvent(self, e):
        n = self._norm(e.position())
        if n is None or not (0 <= n[0] <= 1 and 0 <= n[1] <= 1):
            return
        if self.mode == "crop":
            self._drag = n
            self.crop_rect = (n[0], n[1], n[0], n[1])
            self.update()
        elif self.mode == "brush":
            self._dabs = []
            self._add_dab(n)
            self.update()
        else:
            self.clicked.emit(*n)

    def mouseMoveEvent(self, e):
        if self.mode == "brush":
            self._hover = e.position()
        n = self._norm(e.position())
        if n is not None and e.buttons() & Qt.LeftButton:
            if self.mode == "crop" and self._drag:
                x, y = self._constrain(self._drag[0], self._drag[1], n[0], n[1])
                self.crop_rect = (self._drag[0], self._drag[1], x, y)
            elif self.mode == "brush" and 0 <= n[0] <= 1 and 0 <= n[1] <= 1:
                self._add_dab(n)
        self.update()

    def mouseReleaseEvent(self, e):
        if self.mode == "crop" and self._drag and self.crop_rect:
            x0, y0, x1, y1 = self.crop_rect
            x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
            self._drag = None
            if (x1 - x0) > 0.02 and (y1 - y0) > 0.02:
                self.crop_rect = (x0, y0, x1, y1)
                self.crop_drawn.emit(self.crop_rect)
            self.update()
        elif self.mode == "brush" and self._dabs:
            dabs, self._dabs = self._dabs, []
            self.stroke_done.emit(dabs)
            self.update()

    def leaveEvent(self, e):
        self._hover = None
        self.update()


class CurveView(QWidget):
    """Characteristic curves (density vs log exposure) of the current film."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(140)
        self.data = None

    def set_data(self, u, D, kind):
        self.data = (u, D, kind)
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(30, 30, 33))
        if not self.data:
            return
        u, D, kind = self.data
        m = 26
        W, H = self.width() - 2 * m, self.height() - 2 * m
        dmax = max(3.6, float(D.max()) * 1.05)
        p.setPen(QPen(QColor(70, 70, 75), 1))
        for k in range(0, int(dmax) + 1):
            y = m + H - k / dmax * H
            p.drawLine(QPointF(m, y), QPointF(m + W, y))
        x0 = m + (0 - u[0]) / (u[-1] - u[0]) * W
        p.setPen(QPen(QColor(120, 120, 125), 1, Qt.DashLine))
        p.drawLine(QPointF(x0, m), QPointF(x0, m + H))
        cols = [QColor(235, 80, 70), QColor(90, 210, 100), QColor(90, 140, 255)]
        if D.shape[0] == 1:
            cols = [QColor(230, 230, 230)]
        for j in range(D.shape[0]):
            p.setPen(QPen(cols[j], 2))
            pts = [QPointF(m + (uu - u[0]) / (u[-1] - u[0]) * W, m + H - d / dmax * H)
                   for uu, d in zip(u, D[j])]
            for a, b in zip(pts[:-1], pts[1:]):
                p.drawLine(a, b)
        p.setPen(QColor(170, 170, 175))
        f = QFont(); f.setPointSize(8); p.setFont(f)
        p.drawText(m, 14, "Density" + (" - dye (slide)" if kind == "slide" else " - negative"))
        p.drawText(m + W - 120, self.height() - 6, "log exposure (0 = 18% grey)")
        p.end()


class ParamSlider(QWidget):
    changed = Signal(str, float)

    def __init__(self, key, label, lo, hi, step, tip):
        super().__init__()
        self.key, self.lo, self.step = key, lo, step
        self.n = int(round((hi - lo) / step))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(0)
        top = QHBoxLayout()
        self.lbl = QLabel(label.replace("&", "&&"))
        self.val = QLabel()
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val.setMinimumWidth(44)
        top.addWidget(self.lbl)
        top.addStretch(1)
        top.addWidget(self.val)
        lay.addLayout(top)
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(0, self.n)
        self.s.valueChanged.connect(self._on)
        lay.addWidget(self.s)
        if tip:
            self.setToolTip(tip)
        self.default = None

    def value(self):
        return round(self.lo + self.s.value() * self.step, 4)

    def set_value(self, v, silent=True):
        self.s.blockSignals(silent)
        self.s.setValue(int(round((v - self.lo) / self.step)))
        self.s.blockSignals(False)
        self._update_label()

    def _update_label(self):
        v = self.value()
        self.val.setText(f"{v:+.2f}" if self.lo < 0 else f"{v:.2f}")

    def _on(self, _):
        self._update_label()
        self.changed.emit(self.key, self.value())

    def mouseDoubleClickEvent(self, e):
        if self.default is not None:
            self.set_value(self.default, silent=False)


def scroll(widget):
    sc = QScrollArea()
    sc.setWidget(widget)
    sc.setWidgetResizable(True)
    sc.setFrameShape(QScrollArea.NoFrame)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return sc


def note(text):
    l = QLabel(text)
    l.setWordWrap(True)
    l.setStyleSheet("color:#999; font-size:11px")
    return l


# =============================================================================
# main window
# =============================================================================
class MainWindow(QMainWindow):
    request = Signal(object)
    thumb_request = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FilmLab — physical analog film simulation")
        self.resize(1560, 980)
        self.settings = load_settings()
        self.params = dict(DEFAULTS)
        self.items: list[PhotoItem] = []
        self.cur: PhotoItem | None = None
        self.full = None
        self.prev = None
        self.full_key = None
        self.cache = {}                  # source path -> (full, prev)
        self._prev_geo = (None, None)
        self.meter_gain = 1.0
        self.white = None
        self.busy = False
        self.pending = None
        self.result = None
        self.show_before = False
        self.one_to_one = False
        self.crop_center = (0.5, 0.5)
        self.preview_size = 1200
        self.job_id = 0
        self.clipboard = None
        self.user_presets = self._load_user_presets()
        self.curve_engine = Engine()
        self.sliders = {}

        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.request.connect(self.worker.run)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.progress.connect(self._on_progress)
        self.thread.start()

        self.tthread = QThread(self)
        self.tworker = ThumbWorker()
        self.tworker.moveToThread(self.tthread)
        self.thumb_request.connect(self.tworker.make)
        self.tworker.done.connect(self._on_thumb)
        self.tthread.start()

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(220)
        self.debounce.timeout.connect(self.render_preview)

        self._build_ui()
        self.apply_params(dict(DEFAULTS))
        self._sync_edit_ui()
        self.setAcceptDrops(True)

    # ================================================================== UI
    def _build_ui(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)
        a_open = QAction("📂 Add photos", self); a_open.setShortcut(QKeySequence.Open)
        a_open.triggered.connect(self.open_files)
        a_exp = QAction("💾 Export", self); a_exp.setShortcut(QKeySequence.Save)
        a_exp.triggered.connect(self.export_current)
        a_all = QAction("🗂 Export selected / all…", self)
        a_all.triggered.connect(self.export_many)
        tb.addAction(a_open); tb.addAction(a_exp); tb.addAction(a_all)
        tb.addSeparator()
        self.btn_before = QToolButton(); self.btn_before.setText("◐ Before / After (hold)")
        self.btn_before.pressed.connect(lambda: self._set_before(True))
        self.btn_before.released.connect(lambda: self._set_before(False))
        tb.addWidget(self.btn_before)
        self.a_zoom = QAction("🔍 100% view", self, checkable=True)
        self.a_zoom.setShortcut("Z")
        self.a_zoom.toggled.connect(self._toggle_zoom)
        tb.addAction(self.a_zoom)
        a_upd = QAction("⟳ Check for updates", self)
        a_upd.triggered.connect(lambda: self.check_updates(manual=True))
        tb.addAction(a_upd)
        tb.addSeparator()
        tb.addWidget(QLabel(" Preview: "))
        self.cb_prev = QComboBox()
        for s in (900, 1200, 1600, 2400, 3200):
            self.cb_prev.addItem(f"{s} px", s)
        self.cb_prev.setCurrentIndex(1)
        self.cb_prev.currentIndexChanged.connect(self._preview_size_changed)
        tb.addWidget(self.cb_prev)

        # ---------------------------------------------------- centre: view + filmstrip
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(4)
        self.view = ImageView()
        self.view.clicked.connect(self._on_view_click)
        self.view.crop_drawn.connect(self._on_crop_drawn)
        self.view.stroke_done.connect(self._on_stroke)
        cl.addWidget(self.view, 1)

        strip_bar = QHBoxLayout()
        strip_bar.setContentsMargins(6, 0, 6, 0)
        for text, slot, tip in [
            ("➕ Add", self.open_files, "Add photos to the filmstrip"),
            ("✖ Remove", self.remove_selected, "Remove selected photos from the filmstrip"),
            ("⧉ Copy settings", self.copy_settings, "Copy film + light settings of the current photo"),
            ("📋 Paste to selected", self.paste_settings, "Paste copied settings to the selected photos"),
            ("⇉ Apply to all", self.apply_to_all, "Give every photo the current photo's settings"),
        ]:
            b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(slot)
            strip_bar.addWidget(b)
        strip_bar.addStretch(1)
        self.lbl_count = QLabel("")
        strip_bar.addWidget(self.lbl_count)
        cl.addLayout(strip_bar)

        self.strip = QListWidget()
        self.strip.setViewMode(QListWidget.IconMode)
        self.strip.setFlow(QListWidget.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(130, 130))
        self.strip.setFixedHeight(172)
        self.strip.setMovement(QListWidget.Static)
        self.strip.setSpacing(4)
        self.strip.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.strip.currentItemChanged.connect(self._on_strip_current)
        cl.addWidget(self.strip)

        # ---------------------------------------------------- right: tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(scroll(self._film_tab()), "🎞 Film")
        self.tabs.addTab(scroll(self._edit_tab()), "✏ Edit")
        self.tabs.addTab(scroll(self._ai_tab()), "✨ AI")
        self.tabs.setMinimumWidth(400)

        split = QSplitter()
        split.addWidget(centre)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 1)
        split.setSizes([1130, 420])
        self.setCentralWidget(split)

        sb = QStatusBar()
        self.setStatusBar(sb)
        self.lbl_status = QLabel("Ready.")
        self.pbar = QProgressBar(); self.pbar.setMaximumWidth(260); self.pbar.setRange(0, 100)
        sb.addWidget(self.lbl_status, 1)
        sb.addPermanentWidget(self.pbar)

        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_stroke)
        QShortcut(QKeySequence("C"), self, activated=lambda: self.btn_crop.toggle())
        QShortcut(QKeySequence("B"), self, activated=lambda: self._set_brush("dodge" if self.view.mode != "brush"
                                                                             else "off"))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self._step_photo(1))
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self._step_photo(-1))

    def _slider_group(self, title, items, layout):
        gb = QGroupBox(title.replace("&", "&&"))
        vl = QVBoxLayout(gb)
        vl.setSpacing(2)
        for key, label, lo, hi, step, tip in items:
            w = ParamSlider(key, label, lo, hi, step, tip)
            w.default = DEFAULTS[key]
            w.changed.connect(self._set_param)
            self.sliders[key] = w
            vl.addWidget(w)
        layout.addWidget(gb)
        return gb, vl

    # ------------------------------------------------------------------ film tab
    def _film_tab(self):
        if not hasattr(self, "sliders"):
            self.sliders = {}
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(8, 8, 8, 8)
        gb = QGroupBox("Presets")
        gl = QVBoxLayout(gb)
        self.cb_preset = QComboBox()
        self._fill_presets()
        self.cb_preset.activated.connect(self._on_preset)
        gl.addWidget(self.cb_preset)
        row = QHBoxLayout()
        b_save = QPushButton("Save as preset…"); b_save.clicked.connect(self.save_preset)
        b_del = QPushButton("Delete"); b_del.clicked.connect(self.delete_preset)
        b_reset = QPushButton("Reset"); b_reset.clicked.connect(lambda: self.apply_params(
            dict(DEFAULTS, stock=self.params["stock"])))
        row.addWidget(b_save); row.addWidget(b_del); row.addWidget(b_reset)
        gl.addLayout(row)
        pl.addWidget(gb)

        gb = QGroupBox("Film && camera")
        fl = QFormLayout(gb)
        self.cb_stock = QComboBox()
        for k, st in STOCKS.items():
            self.cb_stock.addItem(st["name"].split(" — ")[0], k)
        self.cb_stock.activated.connect(lambda _: self._set_param("stock", self.cb_stock.currentData()))
        fl.addRow("Film:", self.cb_stock)
        self.lbl_stock = QLabel(); self.lbl_stock.setWordWrap(True)
        self.lbl_stock.setStyleSheet("color:#aaa; font-size:11px")
        fl.addRow(self.lbl_stock)
        self.cb_format = QComboBox()
        for k in FORMATS:
            self.cb_format.addItem(k, k)
        self.cb_format.activated.connect(lambda _: self._set_param("format", self.cb_format.currentData()))
        fl.addRow("Format:", self.cb_format)
        self.cb_light = QComboBox()
        for k, v in SCENE_LIGHTS.items():
            self.cb_light.addItem(v, k)
        self.cb_light.activated.connect(lambda _: self._set_param("scene_light", self.cb_light.currentData()))
        fl.addRow("Scene light:", self.cb_light)
        self.cb_meter = QComboBox()
        for k, v in METER_MODES.items():
            self.cb_meter.addItem(v, k)
        self.cb_meter.activated.connect(lambda _: self._set_param("meter_mode", self.cb_meter.currentData()))
        fl.addRow("Metering:", self.cb_meter)
        self.cb_filter = QComboBox()
        for k, v in LENS_FILTERS.items():
            self.cb_filter.addItem(v, k)
        self.cb_filter.activated.connect(lambda _: self._set_param("lens_filter", self.cb_filter.currentData()))
        fl.addRow("Lens filter (B&&W):", self.cb_filter)
        pl.addWidget(gb)

        self.curves = CurveView()
        pl.addWidget(self.curves)

        for group, items in FILM_SLIDERS.items():
            gb, vl = self._slider_group(group, items, pl)
            if group == "Grain":
                row = QHBoxLayout()
                row.addWidget(QLabel("Grain seed:"))
                self.sp_seed = QSpinBox(); self.sp_seed.setRange(0, 99999)
                self.sp_seed.valueChanged.connect(lambda v: self._set_param("seed", int(v)))
                row.addWidget(self.sp_seed)
                b = QPushButton("🎲"); b.setFixedWidth(34)
                b.clicked.connect(lambda: self.sp_seed.setValue(int(np.random.randint(0, 99999))))
                row.addWidget(b)
                vl.addLayout(row)
        pl.addWidget(note("Double-click a slider = default value.  Z = 100% view (click the image to "
                          "choose the area).  ←/→ = previous/next photo."))
        pl.addStretch(1)
        return panel

    # ------------------------------------------------------------------ edit tab
    def _edit_tab(self):
        if not hasattr(self, "sliders"):
            self.sliders = {}
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(8, 8, 8, 8)

        gb = QGroupBox("Crop && geometry")
        gl = QVBoxLayout(gb)
        row = QHBoxLayout()
        for text, slot, tip in [("⟲", lambda: self._rotate(1), "Rotate left"),
                                ("⟳", lambda: self._rotate(-1), "Rotate right"),
                                ("⇋", self._flip, "Mirror horizontally")]:
            b = QPushButton(text); b.setToolTip(tip); b.setFixedWidth(46); b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        gl.addLayout(row)
        self.sl_straighten = ParamSlider("straighten", "Straighten (°)", -15.0, 15.0, 0.05,
                                         "Rotate by a few degrees to level the horizon.")
        self.sl_straighten.default = 0.0
        self.sl_straighten.changed.connect(lambda k, v: self._set_geometry(straighten=v))
        gl.addWidget(self.sl_straighten)
        row = QHBoxLayout()
        row.addWidget(QLabel("Ratio:"))
        self.cb_ratio = QComboBox()
        for name, val in CROP_RATIOS:
            self.cb_ratio.addItem(name, val)
        self.cb_ratio.currentIndexChanged.connect(self._ratio_changed)
        row.addWidget(self.cb_ratio, 1)
        self.btn_crop = QPushButton("✂ Crop (C)")
        self.btn_crop.setCheckable(True)
        self.btn_crop.toggled.connect(self._crop_mode)
        row.addWidget(self.btn_crop)
        b = QPushButton("Reset crop"); b.clicked.connect(lambda: self._set_geometry(crop=None))
        row.addWidget(b)
        gl.addLayout(row)
        gl.addWidget(note("In crop mode drag a rectangle on the photo; press Crop again to see the result."))
        b = QPushButton("Reset all geometry")
        b.clicked.connect(lambda: self._set_geometry(rot90=0, flip=False, straighten=0.0, crop=None))
        gl.addWidget(b)
        pl.addWidget(gb)

        gb = QGroupBox("Lens profile")
        gl = QVBoxLayout(gb)
        self.cb_lens = QComboBox()
        self.cb_lens.addItem("— choose a lens character —", None)
        for name in E.LENS_PROFILES:
            self.cb_lens.addItem(name, name)
        self.cb_lens.activated.connect(self._on_lens_profile)
        gl.addWidget(self.cb_lens)
        gl.addWidget(note("Sets vignetting and the Vintage lens sliders below in one click; fine-tune them afterwards."))
        pl.addWidget(gb)

        for group, items in EDIT_SLIDERS.items():
            self._slider_group(group, items, pl)

        gb = QGroupBox("Dodge && burn (darkroom brush)")
        gl = QVBoxLayout(gb)
        row = QHBoxLayout()
        self.brush_group = QButtonGroup(self)
        for i, (text, mode) in enumerate([("Off", "off"), ("☀ Dodge (lighten)", "dodge"),
                                          ("🔥 Burn (darken)", "burn")]):
            rb = QRadioButton(text)
            rb.setProperty("mode", mode)
            self.brush_group.addButton(rb, i)
            row.addWidget(rb)
            if mode == "off":
                rb.setChecked(True)
        self.brush_group.buttonClicked.connect(lambda b: self._set_brush(b.property("mode")))
        gl.addLayout(row)
        self.sl_brush = ParamSlider("brush", "Brush size", 0.01, 0.3, 0.005, "")
        self.sl_brush.set_value(0.06)
        self.sl_brush.changed.connect(lambda k, v: setattr(self.view, "brush_r", v))
        gl.addWidget(self.sl_brush)
        self.sl_flow = ParamSlider("flow", "Strength per stroke (EV)", 0.02, 0.6, 0.01, "")
        self.sl_flow.set_value(0.15)
        self.sl_flow.changed.connect(lambda k, v: self._set_brush(self._brush_mode()))
        gl.addWidget(self.sl_flow)
        row = QHBoxLayout()
        b = QPushButton("↶ Undo stroke (Ctrl+Z)"); b.clicked.connect(self.undo_stroke); row.addWidget(b)
        b = QPushButton("Clear all"); b.clicked.connect(self.clear_strokes); row.addWidget(b)
        gl.addLayout(row)
        gl.addWidget(note("Paint on the photo like an enlarger dodge/burn tool. Strokes add up; "
                          "they are applied to the light before the film."))
        pl.addWidget(gb)
        b = QPushButton("Reset all edits of this photo")
        b.clicked.connect(self.reset_edits)
        pl.addWidget(b)
        pl.addStretch(1)
        return panel

    # ------------------------------------------------------------------ AI tab
    def _ai_tab(self):
        from . import ai
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(8, 8, 8, 8)
        gb = QGroupBox("AI engine")
        fl = QFormLayout(gb)
        self.cb_ai = QComboBox()
        self.cb_ai.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_ai.setMinimumContentsLength(20)
        self.cb_ai.addItem("Local — FLUX.2 [klein] 4B (free, private, GPU)", ("local", None))
        for mid, name in ai.GEMINI_MODELS.items():
            self.cb_ai.addItem("Gemini — " + name, ("gemini", mid))
        i = self.cb_ai.findText(self.settings.get("ai_engine", ""))
        self.cb_ai.setCurrentIndex(max(0, i))
        self.cb_ai.currentIndexChanged.connect(self._ai_engine_changed)
        fl.addRow("Engine:", self.cb_ai)
        self.ed_key = QLineEdit(self.settings.get("gemini_key", ""))
        self.ed_key.setEchoMode(QLineEdit.Password)
        self.ed_key.setPlaceholderText("Gemini API key (aistudio.google.com → Get API key)")
        fl.addRow("API key:", self.ed_key)
        self.chk_key = QCheckBox("Remember key on this computer")
        self.chk_key.setChecked(bool(self.settings.get("gemini_key")))
        fl.addRow("", self.chk_key)
        self.sp_steps = QSpinBox(); self.sp_steps.setRange(2, 50); self.sp_steps.setValue(4)
        self.sp_steps.setToolTip("FLUX.2 [klein] is distilled for 4 steps.")
        fl.addRow("Local steps:", self.sp_steps)
        self.sp_ai_seed = QSpinBox(); self.sp_ai_seed.setRange(0, 999999); self.sp_ai_seed.setValue(42)
        fl.addRow("Local seed:", self.sp_ai_seed)
        self.lbl_ai_engine = note("")
        fl.addRow(self.lbl_ai_engine)
        self.btn_install = QPushButton("⬇ Install local AI (PyTorch + diffusers, ~3 GB; model ~16 GB on first use)")
        self.btn_install.clicked.connect(self.install_local_ai)
        fl.addRow(self.btn_install)
        pl.addWidget(gb)

        gb = QGroupBox("Describe the edit")
        gl = QVBoxLayout(gb)
        self.ed_prompt = QPlainTextEdit()
        self.ed_prompt.setPlaceholderText("e.g. Remove the people in the background and fill naturally. "
                                          "Keep everything else identical.")
        self.ed_prompt.setFixedHeight(90)
        gl.addWidget(self.ed_prompt)
        grid = QGridLayout()
        for i, (title, text) in enumerate(ai.QUICK_PROMPTS):
            b = QPushButton(title.replace("&", "&&"))
            b.setToolTip(text)
            b.clicked.connect(lambda _=False, t=text: self.ed_prompt.setPlainText(t))
            grid.addWidget(b, i // 2, i % 2)
        gl.addLayout(grid)
        self.chk_preserve = QCheckBox("Preserve original detail (use AI pixels only where it changed things)")
        self.chk_preserve.setChecked(True)
        gl.addWidget(self.chk_preserve)
        row = QHBoxLayout()
        self.btn_ai = QPushButton("✨ Apply AI edit")
        self.btn_ai.setStyleSheet("font-weight:bold; padding:6px")
        self.btn_ai.clicked.connect(self.run_ai)
        row.addWidget(self.btn_ai, 2)
        b = QPushButton("↶ Undo AI edit"); b.clicked.connect(self.undo_ai)
        row.addWidget(b, 1)
        gl.addLayout(row)
        self.lbl_versions = note("")
        gl.addWidget(self.lbl_versions)
        pl.addWidget(gb)

        gb = QGroupBox("Retro lens bokeh")
        gl = QVBoxLayout(gb)
        row = QHBoxLayout()
        self.btn_focus = QPushButton("🎯 Pick focus point")
        self.btn_focus.setCheckable(True)
        self.btn_focus.setToolTip("Then click the subject on the photo. Without a point, the sharpest area is used.")
        self.btn_focus.toggled.connect(self._focus_pick_toggled)
        row.addWidget(self.btn_focus)
        self.lbl_focus = QLabel("Focus: automatic")
        self.lbl_focus.setStyleSheet("color:#aaa")
        row.addWidget(self.lbl_focus, 1)
        gl.addLayout(row)
        self.sl_bokeh = ParamSlider("bokeh_strength", "Bokeh strength", 0.3, 2.0, 0.05,
                                    "How far the background melts (size of the out-of-focus discs).")
        self.sl_bokeh.default = 1.0
        self.sl_bokeh.set_value(1.0)
        gl.addWidget(self.sl_bokeh)
        self.ed_bokeh_subject = QLineEdit()
        self.ed_bokeh_subject.setPlaceholderText("What stays sharp (optional), e.g. the cathedral tower")
        self.ed_bokeh_subject.setToolTip("Naming the subject gives the best result. Empty = the focus point you "
                                         "picked (or the main subject).")
        gl.addWidget(self.ed_bokeh_subject)
        self.btn_bokeh = QPushButton("🔆 Add retro bokeh")
        self.btn_bokeh.setStyleSheet("font-weight:bold; padding:6px")
        self.btn_bokeh.clicked.connect(self.run_bokeh)
        gl.addWidget(self.btn_bokeh)
        gl.addWidget(note("Shallow depth of field like an old 58 mm lens wide open: the AI engine selected above "
                          "re-renders the photo with soft, swirly bokeh. Click the subject with Pick focus point: it "
                          "is outlined automatically and held sharp while the AI renders the blur around it. "
                          "Strength = aperture (f/2 … f/1.2). Different seeds give different renders. Undo with "
                          "↶ Undo AI edit."))
        pl.addWidget(gb)
        pl.addWidget(note(
            "AI edits change the digital photo itself (remove objects, change light, retouch). "
            "The film simulation is then applied on top, so grain, halation and colour stay physically "
            "consistent. AI works at ~1–4 MP; with 'Preserve original detail' the full-resolution "
            "detail of your file is kept everywhere the AI did not alter the content.\n\n"
            "Local (FLUX.2 [klein] 4B): free, offline, private; ~20–25 s per edit on an 8 GB GPU (4-bit mode, 1536 px); good "
            "at removals, light and style changes, weaker at complex multi-step instructions.\n"
            "Gemini (Nano Banana): best instruction following and realism; needs an API key with billing "
            "in Google AI Studio (the Gemini app / Google AI Pro subscription does not include API calls). "
            "Your photo is uploaded to Google."))
        b = QPushButton("Free GPU memory (unload local model)")
        b.clicked.connect(lambda: self._submit({"kind": "unload_ai"}))
        pl.addWidget(b)
        pl.addStretch(1)
        self._ai_engine_changed()
        return panel

    # ================================================================== photos
    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add photos", self.settings.get("last_dir", ""),
                                                IMG_FILTER)
        if files:
            self.settings["last_dir"] = os.path.dirname(files[0])
            save_settings(self.settings)
            self.add_photos(files)

    def add_photos(self, files):
        first = None
        known = {it.path for it in self.items}
        for f in files:
            if f in known or os.path.splitext(f)[1].lower() not in (RAW_EXT | IMG_EXT):
                continue
            it = PhotoItem(f)
            it.params = dict(self.params) if self.cur is None else dict(self.cur.params)
            it.list_item = QListWidgetItem(os.path.basename(f))
            it.list_item.setData(Qt.UserRole, it)
            it.list_item.setSizeHint(QSize(140, 162))
            it.list_item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            self.strip.addItem(it.list_item)
            self.items.append(it)
            self.thumb_request.emit(it)
            first = first or it
        self._update_count()
        if self.cur is None and first is not None:
            self.strip.setCurrentItem(first.list_item)

    def _update_count(self):
        self.lbl_count.setText(f"{len(self.items)} photo(s)")

    @Slot(object, object)
    def _on_thumb(self, item, arr):
        if arr is None or item.list_item is None:
            return
        item.thumb = arr
        h, w, _ = arr.shape
        buf = np.ascontiguousarray(arr)
        pm = QPixmap.fromImage(QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        item.list_item.setIcon(QIcon(pm))

    def _on_strip_current(self, cur, prev):
        if cur is None:
            return
        self._store_current()
        it = cur.data(Qt.UserRole)
        self.cur = it
        self.params = dict(it.params)
        self.apply_params(it.params, render=False)
        self._sync_edit_ui()
        self._set_focus_label()
        self._load_source()

    def _store_current(self):
        if self.cur is not None:
            self.cur.params = dict(self.params)

    def _step_photo(self, d):
        if not self.items:
            return
        i = self.strip.currentRow() + d
        if 0 <= i < self.strip.count():
            self.strip.setCurrentRow(i)

    def _load_source(self):
        it = self.cur
        src = it.source
        self.result = None
        self.setWindowTitle(f"FilmLab — {os.path.basename(it.path)}")
        if src in self.cache:
            self.full, self.prev = self.cache[src]
            self.full_key = src
            self._source_ready()
            return
        self.full = None
        self.view.overlay = "Loading…"
        self.view.update()
        self.lbl_status.setText(f"Loading {os.path.basename(it.path)}…")
        self._submit({"kind": "load", "path": src, "item": it, "preview_size": self.preview_size})

    def _source_ready(self):
        self._prev_geo = (None, None)
        self._remeter()
        h, w = self.full.shape[:2]
        v = len(self.cur.versions) - 1
        self.lbl_status.setText(f"{os.path.basename(self.cur.path)}: {w}×{h} px ({w * h / 1e6:.1f} MP)"
                                + (f" · AI version {v}" if v else ""))
        self._update_versions_label()
        self.render_preview()

    def _remember(self, src, full, prev):
        self.cache[src] = (full, prev)
        while len(self.cache) > 2:
            k = next(iter(self.cache))
            if k == src:
                break
            self.cache.pop(k)

    def remove_selected(self):
        sel = self.strip.selectedItems()
        if not sel:
            return
        for li in sel:
            it = li.data(Qt.UserRole)
            self.items.remove(it)
            self.strip.takeItem(self.strip.row(li))
            it.list_item = None
            if it is self.cur:
                self.cur = None
        self._update_count()
        if self.cur is None:
            self.full = self.prev = self.result = None
            self.view.set_image(None)
            if self.items:
                self.strip.setCurrentItem(self.items[0].list_item)

    def copy_settings(self):
        if self.cur:
            self.clipboard = dict(self.params)
            self.lbl_status.setText("Settings copied.")

    def paste_settings(self):
        if not self.clipboard:
            return
        targets = [li.data(Qt.UserRole) for li in self.strip.selectedItems()] or ([self.cur] if self.cur else [])
        for it in targets:
            it.params = dict(self.clipboard, seed=it.params.get("seed", DEFAULTS["seed"]))
        if self.cur in targets:
            self.apply_params(self.cur.params)
        self.lbl_status.setText(f"Settings pasted to {len(targets)} photo(s).")

    def apply_to_all(self):
        for it in self.items:
            it.params = dict(self.params)
        self.lbl_status.setText(f"Current settings applied to all {len(self.items)} photo(s).")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isdir(p):
                files += [os.path.join(p, f) for f in sorted(os.listdir(p))]
            else:
                files.append(p)
        self.add_photos(files)

    # ================================================================== presets
    def _load_user_presets(self):
        for path in (USER_PRESETS, OLD_USER_PRESETS):
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _fill_presets(self):
        self.cb_preset.clear()
        self.cb_preset.addItem("— choose a preset —", None)
        for k in PRESETS:
            self.cb_preset.addItem(k, ("builtin", k))
        for k in self.user_presets:
            self.cb_preset.addItem("★ " + k, ("user", k))

    def _on_preset(self, idx):
        d = self.cb_preset.itemData(idx)
        if not d:
            return
        src, name = d
        p = dict(DEFAULTS)
        # keep the photo's own light edits, take the film look from the preset
        for k in ("highlights", "shadows", "vignette", "temperature", "tint", "meter_mode") + E.LENS_KEYS:
            p[k] = self.params.get(k, DEFAULTS[k])
        p.update(PRESETS[name] if src == "builtin" else self.user_presets[name])
        p["seed"] = self.params.get("seed", DEFAULTS["seed"])
        self.apply_params(p)

    def _on_lens_profile(self, idx):
        name = self.cb_lens.itemData(idx)
        if not name:
            return
        p = dict(self.params)
        p.update(E.LENS_PROFILES[name])
        self.apply_params(p)

    def save_preset(self):
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
        if not ok or not name.strip():
            return
        diff = {k: v for k, v in self.params.items() if DEFAULTS.get(k) != v and k != "seed"}
        diff["stock"] = self.params["stock"]
        self.user_presets[name.strip()] = diff
        with open(USER_PRESETS, "w", encoding="utf-8") as f:
            json.dump(self.user_presets, f, ensure_ascii=False, indent=2)
        self._fill_presets()
        self.cb_preset.setCurrentText("★ " + name.strip())

    def delete_preset(self):
        d = self.cb_preset.currentData()
        if not d or d[0] != "user":
            QMessageBox.information(self, "FilmLab", "Only your own presets (★) can be deleted.")
            return
        self.user_presets.pop(d[1], None)
        with open(USER_PRESETS, "w", encoding="utf-8") as f:
            json.dump(self.user_presets, f, ensure_ascii=False, indent=2)
        self._fill_presets()

    # ================================================================== params
    def apply_params(self, p, render=True):
        self.params = dict(DEFAULTS)
        self.params.update(p)
        for k, w in self.sliders.items():
            w.set_value(float(self.params[k]))
        for cb, key in ((self.cb_stock, "stock"), (self.cb_format, "format"),
                        (self.cb_light, "scene_light"), (self.cb_filter, "lens_filter"),
                        (self.cb_meter, "meter_mode")):
            i = cb.findData(self.params[key])
            cb.setCurrentIndex(max(0, i))
        self.sp_seed.blockSignals(True)
        self.sp_seed.setValue(int(self.params["seed"]))
        self.sp_seed.blockSignals(False)
        self._stock_changed()
        self._store_current()
        if render:
            self._remeter()
            self.schedule()

    def _set_param(self, key, value):
        self.params[key] = value
        self._store_current()
        if key == "stock":
            self._stock_changed()
        if key == "meter_mode":
            self._remeter()
        self.schedule()

    def _remeter(self):
        pg = self._preview_geo()
        if pg is not None:
            self.white = white_level_of(self.prev)
            self.meter_gain = meter(pg, self.params.get("meter_mode", "matrix"), self.cur.raw)

    def _stock_changed(self):
        st = STOCKS[self.params["stock"]]
        none = st["kind"] == "none"
        self.lbl_stock.setText(st["name"].split(" — ", 1)[-1] + ("" if none else f"  ·  ISO {st['iso']}"))
        self.curves.setVisible(not none)
        if none:
            # nothing film-specific applies: no curves, no B&W filter
            self.cb_filter.setEnabled(False)
            self.sliders["bw_tone"].setEnabled(False)
            return
        bw = st["kind"] == "bw"
        self.cb_filter.setEnabled(bw)
        self.sliders["bw_tone"].setEnabled(bw)
        for k in ("print_tint", "print_cyan", "auto_neutral"):
            self.sliders[k].setEnabled(not bw)
        try:
            m = self.curve_engine.model(self.params)
            u, D = m.characteristic_curves()
            self.curves.set_data(u, D, m.kind)
        except Exception:
            pass

    # ================================================================== manual edits
    def _edits(self):
        return self.cur.edits if self.cur else E.new_edits()

    def _sync_edit_ui(self):
        ed = self._edits()
        self.sl_straighten.set_value(float(ed.get("straighten", 0.0)))

    def _set_geometry(self, **kw):
        if not self.cur:
            return
        ed = self.cur.edits
        if any(k in kw for k in ("rot90", "flip", "straighten")) and "crop" not in kw:
            kw["crop"] = None            # crop rectangle is relative to the old geometry
        ed.update(kw)
        self._sync_edit_ui()
        self._prev_geo = (None, None)
        self._remeter()
        if self.btn_crop.isChecked():
            self._show_crop_source()
        else:
            self.schedule()

    def _rotate(self, k):
        if self.cur:
            self._set_geometry(rot90=(self.cur.edits.get("rot90", 0) + k) % 4)

    def _flip(self):
        if self.cur:
            self._set_geometry(flip=not self.cur.edits.get("flip", False))

    def _preview_geo(self, crop=True):
        if self.prev is None or self.cur is None:
            return None
        ed = self.cur.edits
        key = (self.full_key, geo_key(ed), crop)
        if self._prev_geo[0] != key:
            self._prev_geo = (key, E.apply_geometry(self.prev, ed, crop=crop))
        return self._prev_geo[1]

    def _ratio_changed(self):
        val = self.cb_ratio.currentData()
        if val == "orig" and self.prev is not None:
            h, w = E.geometry_shape(self.prev.shape, dict(self._edits(), crop=None))
            val = w / h
        self.view.crop_aspect = val

    def _crop_mode(self, on):
        if on:
            self._set_brush("off")
            self.a_zoom.setChecked(False)
            self.view.mode = "crop"
            self._ratio_changed()
            self.view.crop_rect = self._edits().get("crop") or (0.0, 0.0, 1.0, 1.0)
            self._show_crop_source()
        else:
            self.view.mode = "none"
            self.schedule()

    def _show_crop_source(self):
        if self.prev is None:
            return
        src = E.apply_geometry(self.prev, self._edits(), crop=False)
        self.view.setProperty("one_to_one", False)
        self.view.overlay = "CROP — drag a rectangle"
        self.view.set_image(to_uint8(np.clip(src * self.meter_gain * 2 ** self.params["exposure_ev"], 0, 1)))

    def _on_crop_drawn(self, rect):
        if self.cur:
            self.cur.edits["crop"] = tuple(float(v) for v in rect)
            self._prev_geo = (None, None)
            self._remeter()

    def _brush_mode(self):
        b = self.brush_group.checkedButton()
        return b.property("mode") if b else "off"

    def _set_brush(self, mode):
        for b in self.brush_group.buttons():
            if b.property("mode") == mode:
                b.setChecked(True)
        if mode == "off":
            if self.view.mode == "brush":
                self.view.mode = "none"
            self.view.update()
            return
        if self.btn_crop.isChecked():
            self.btn_crop.setChecked(False)
        self.a_zoom.setChecked(False)
        self.view.mode = "brush"
        flow = self.sl_flow.value()
        self.view.brush_ev = flow if mode == "dodge" else -flow
        self.view.brush_r = self.sl_brush.value()
        self.view.update()

    def _on_stroke(self, dabs):
        if self.cur:
            self.cur.edits.setdefault("strokes", []).append(dabs)
            self.schedule()

    def undo_stroke(self):
        if self.cur and self.cur.edits.get("strokes"):
            self.cur.edits["strokes"].pop()
            self.schedule()

    def clear_strokes(self):
        if self.cur:
            self.cur.edits["strokes"] = []
            self.schedule()

    def reset_edits(self):
        if not self.cur:
            return
        self.cur.edits = E.new_edits()
        for k in ("exposure_ev", "contrast", "highlights", "shadows", "saturation", "temperature",
                  "tint", "vignette"):
            self.params[k] = DEFAULTS[k]
            self.sliders[k].set_value(DEFAULTS[k])
        self._store_current()
        self._sync_edit_ui()
        self._prev_geo = (None, None)
        self._remeter()
        self.schedule()

    # ================================================================== AI
    def _ai_engine_changed(self):
        from . import ai
        kind, _ = self.cb_ai.currentData()
        local = kind == "local"
        self.ed_key.setEnabled(not local)
        self.chk_key.setEnabled(not local)
        self.sp_steps.setEnabled(local)
        self.sp_ai_seed.setEnabled(local)
        ok = ai.local_ai_available()
        self.btn_install.setVisible(local and not ok and not FROZEN)
        if local and not ok and FROZEN:
            self.lbl_ai_engine.setText("Local AI is not part of this light installation. Use the full "
                                       "FilmLab installer for offline AI, or pick a Gemini engine.")
        elif local:
            self.lbl_ai_engine.setText(
                ("Ready" if ok else "Not installed") + " · model "
                + ("downloaded" if ai.local_model_downloaded() else "downloads on first use (~16 GB)"))
        else:
            self.lbl_ai_engine.setText("Photo is sent to Google's Gemini API; billed per edit to your API key.")
        self.settings["ai_engine"] = self.cb_ai.currentText()
        save_settings(self.settings)

    def run_ai(self):
        if self.full is None or self.cur is None:
            return
        prompt = self.ed_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, "FilmLab", "Describe the edit first.")
            return
        kind, model = self.cb_ai.currentData()
        key = self.ed_key.text().strip()
        if kind == "gemini":
            if not key:
                QMessageBox.information(self, "FilmLab", "Enter your Gemini API key first.")
                return
            if self.chk_key.isChecked():
                self.settings["gemini_key"] = key
            else:
                self.settings.pop("gemini_key", None)
            save_settings(self.settings)
        else:
            from . import ai
            if not ai.local_ai_available():
                QMessageBox.information(self, "FilmLab", "Install the local AI first (button above).")
                return
        geo_only = dict(self._edits(), strokes=[])
        self.btn_ai.setEnabled(False)
        self._submit({"kind": "ai", "item": self.cur, "full": self.full, "edits": geo_only,
                      "src": self.cur.source, "orig": self.cur.path, "backend": kind, "model": model,
                      "api_key": key, "prompt": prompt, "preserve": self.chk_preserve.isChecked(),
                      "steps": self.sp_steps.value(), "seed": self.sp_ai_seed.value(),
                      "send_side": 1600 if kind == "local" else 2048})

    def run_bokeh(self):
        if self.full is None or self.cur is None:
            return
        kind, model = self.cb_ai.currentData()
        key = self.ed_key.text().strip()
        from . import ai
        if kind == "gemini" and not key:
            QMessageBox.information(self, "FilmLab", "Enter your Gemini API key, or pick the local AI engine.")
            return
        if kind == "local" and not ai.local_ai_available():
            QMessageBox.information(self, "FilmLab", "Local AI is not available in this version: pick a Gemini engine.")
            return
        from .ai import BOKEH_PROMPT
        geo_only = dict(self._edits(), strokes=[])
        self.btn_ai.setEnabled(False)
        self.btn_bokeh.setEnabled(False)
        self._submit({"kind": "ai", "item": self.cur, "full": self.full, "edits": geo_only,
                      "src": self.cur.source, "orig": self.cur.path, "backend": kind, "model": model,
                      "api_key": key, "prompt": BOKEH_PROMPT, "preserve": True,
                      "steps": self.sp_steps.value(), "seed": self.sp_ai_seed.value(),
                      "send_side": 1600,
                      "bokeh": dict(strength=self.sl_bokeh.value(), focus=getattr(self.cur, "focus", None),
                                    subject=self.ed_bokeh_subject.text())})

    def _ai_done(self, job, res):
        self.btn_ai.setEnabled(True)
        self.btn_bokeh.setEnabled(True)
        it = job["item"]
        dst, merged, _ = res
        geom = {k: copy.deepcopy(it.edits.get(k)) for k in ("rot90", "flip", "straighten", "crop")}
        it.versions[-1] = (it.versions[-1][0], geom)       # geometry that was baked into the next version
        it.versions.append((dst, None))
        it.edits.update(rot90=0, flip=False, straighten=0.0, crop=None)
        prev = downscale(merged, self.preview_size)
        self._remember(dst, merged, prev)
        self.thumb_request.emit(it)
        if it is self.cur:
            self._sync_edit_ui()
            self.full, self.prev, self.full_key = merged, prev, dst
            self._source_ready()
        what = "Retro bokeh" if job.get("bokeh") else "AI edit"
        self.lbl_status.setText(f"{what} applied in {time.time() - job['t0']:.0f} s." +
                                (" " + job["note"] if job.get("note") else ""))

    def undo_ai(self):
        it = self.cur
        if not it or len(it.versions) < 2:
            return
        it.versions.pop()
        src, geom = it.versions[-1]
        if geom:
            it.edits.update(geom)
        it.versions[-1] = (src, None)
        self._sync_edit_ui()
        self.thumb_request.emit(it)
        self._load_source()

    def _update_versions_label(self):
        if self.cur:
            n = len(self.cur.versions) - 1
            self.lbl_versions.setText(f"{n} AI edit(s) on this photo." if n else "No AI edits on this photo.")

    def install_local_ai(self):
        py = sys.executable.replace("pythonw.exe", "python.exe")
        script = (f'"{py}" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 && '
                  f'"{py}" -m pip install -U diffusers transformers accelerate huggingface_hub safetensors')
        self.btn_install.setEnabled(False)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyRead.connect(lambda: self.lbl_status.setText(
            "Installing: " + bytes(self.proc.readAll()).decode(errors="replace").strip()[-160:]))
        self.proc.finished.connect(lambda code, _s: (self.btn_install.setEnabled(True), self._ai_engine_changed(),
                                                     self.lbl_status.setText(
                                                         "Local AI installed." if code == 0 else
                                                         f"Install failed (code {code}).")))
        self.proc.start("cmd.exe", ["/c", script])

    # ================================================================== rendering
    def _preview_size_changed(self):
        self.preview_size = self.cb_prev.currentData()
        if self.full is not None:
            self.prev = downscale(self.full, self.preview_size)
            self.cache[self.full_key] = (self.full, self.prev)
            self._prev_geo = (None, None)
            self._remeter()
            self.schedule()

    def schedule(self):
        if self.full is not None and not self.btn_crop.isChecked():
            self.debounce.start()

    def render_preview(self):
        if self.full is None or self.cur is None or self.btn_crop.isChecked():
            return
        ed = copy.deepcopy(self.cur.edits)
        job = {"kind": "render", "params": dict(self.params), "meter": self.meter_gain,
               "white": self.white, "raw": self.cur.raw, "edits": ed, "item": self.cur,
               "one_to_one": self.one_to_one}
        if self.one_to_one:
            FH, FW = E.geometry_shape(self.full.shape, ed)
            vw, vh = max(200, self.view.width()), max(200, self.view.height())
            cw, ch = min(FW, vw), min(FH, vh)
            cx, cy = int(self.crop_center[0] * FW), int(self.crop_center[1] * FH)
            left = int(np.clip(cx - cw // 2, 0, FW - cw))
            top = int(np.clip(cy - ch // 2, 0, FH - ch))
            m = 260
            t0, l0 = max(0, top - m), max(0, left - m)
            job.update(full=self.full, src_key=self.full_key, image=None,
                       crop100=(t0, l0, min(FH, top + ch + m), min(FW, left + cw + m)),
                       trim=(top - t0, left - l0, ch, cw))
        else:
            job.update(image=self._preview_geo(), trim=None)
        self._submit(job)

    def _submit(self, job):
        self.job_id += 1
        job["id"] = self.job_id
        job["t0"] = time.time()
        if self.busy:
            if self.pending and self.pending["kind"] in ("export", "ai", "load") and job["kind"] == "render":
                self.pending["after_render"] = True
                return
            if self.pending and self.pending["kind"] in ("export", "ai") and job["kind"] == "load":
                self.pending["then"] = job
                return
            self.pending = job
            return
        self.busy = True
        self.request.emit(job)

    def _next(self):
        self.busy = False
        if self.pending is not None:
            j, self.pending = self.pending, None
            then = j.pop("then", None)
            if then:
                self.pending = then
            self.busy = True
            self.request.emit(j)

    @Slot(object, object)
    def _on_finished(self, job, res):
        kind = job["kind"]
        if kind == "load":
            full, prev = res
            self._remember(job["path"], full, prev)
            self._next()
            if job["item"] is self.cur and self.cur.source == job["path"]:
                self.full, self.prev, self.full_key = full, prev, job["path"]
                self._source_ready()
            return
        if kind == "render":
            if job["item"] is self.cur:
                self.result = (job, res)
                self._show()
                self.lbl_status.setText(f"Preview{' 100%' if job['one_to_one'] else ''} "
                                        f"ready in {time.time() - job['t0']:.1f} s")
            self.pbar.setValue(100)
        elif kind == "export":
            self.pbar.setValue(100)
            self.lbl_status.setText(f"Export finished ({len(res)} file(s)) in "
                                    f"{time.time() - job['t0']:.0f} s → {os.path.dirname(res[0])}")
        elif kind == "ai":
            self._ai_done(job, res)
        elif kind == "unload_ai":
            self.lbl_status.setText("Local AI model unloaded.")
        self._next()
        if job.get("after_render"):
            self.schedule()

    @Slot(object, str)
    def _on_failed(self, job, msg):
        if job["kind"] == "ai":
            self.btn_ai.setEnabled(True)
            self.btn_bokeh.setEnabled(True)
        self.lbl_status.setText("Error: " + msg.splitlines()[0])
        QMessageBox.warning(self, "FilmLab — error", msg[:2000])
        self._next()

    @Slot(float, str)
    def _on_progress(self, x, msg):
        self.pbar.setValue(int(x * 100))
        self.lbl_status.setText(msg)

    def _show(self):
        if self.result is None or self.btn_crop.isChecked():
            return
        job, res = self.result
        if self.show_before:
            img = np.clip(job["shown_src"] * (self.meter_gain * 2 ** self.params["exposure_ev"]), 0, 1)
            self.view.overlay = "BEFORE (digital)"
        else:
            img = res
            self.view.overlay = STOCKS[job["params"]["stock"]]["name"].split(" — ")[0] + \
                ("  ·  100%" if job.get("one_to_one") else "")
        self.view.setProperty("one_to_one", bool(job.get("one_to_one")))
        self.view.set_image(to_uint8(img))

    def _set_before(self, v):
        self.show_before = v
        self._show()

    def _toggle_zoom(self, on):
        if on and (self.btn_crop.isChecked() or self.view.mode == "brush"):
            self.btn_crop.setChecked(False)
            self._set_brush("off")
        self.one_to_one = on
        self.render_preview()

    def _focus_pick_toggled(self, on):
        if on:
            self.btn_crop.setChecked(False)
            self._set_brush("off")
            self.a_zoom.setChecked(False)
            self.lbl_status.setText("Click the subject that should stay sharp.")

    def _set_focus_label(self):
        f = getattr(self.cur, "focus", None) if self.cur else None
        self.lbl_focus.setText("Focus: automatic" if f is None
                               else f"Focus: {f[0] * 100:.0f}% across, {f[1] * 100:.0f}% down")

    def _on_view_click(self, x, y):
        if self.btn_focus.isChecked() and self.cur is not None:
            self.cur.focus = (float(x), float(y))
            self.btn_focus.setChecked(False)
            self._set_focus_label()
            self.lbl_status.setText("Focus point set. Press 🔆 Add retro bokeh.")
            return
        if self.one_to_one:
            return
        self.crop_center = (x, y)
        self.a_zoom.setChecked(True)

    # ================================================================== export
    def _default_name(self, it, ext=".jpg"):
        base = os.path.splitext(os.path.basename(it.path))[0]
        return f"{base}_FilmLab_{it.params['stock']}{ext}"

    def _export_item(self, it, dst):
        return {"src": it.source, "dst": dst, "params": dict(it.params), "edits": copy.deepcopy(it.edits),
                "raw": it.raw, "image": self.full if (it is self.cur and self.full is not None) else
                (self.cache.get(it.source, (None, None))[0])}

    def export_current(self):
        if self.full is None or self.cur is None:
            return
        it = self.cur
        dst, _ = QFileDialog.getSaveFileName(
            self, "Export image", os.path.join(os.path.dirname(it.path), self._default_name(it)),
            "JPEG (*.jpg);;TIFF 16-bit (*.tif);;PNG (*.png)")
        if not dst:
            return
        self.lbl_status.setText("Exporting at full resolution (may take a few minutes)…")
        self._submit({"kind": "export", "items": [self._export_item(it, dst)]})

    def export_many(self):
        if not self.items:
            return
        sel = [li.data(Qt.UserRole) for li in self.strip.selectedItems()]
        targets = sel if len(sel) > 1 else self.items
        out = QFileDialog.getExistingDirectory(self, f"Destination folder for {len(targets)} photo(s)",
                                               os.path.dirname(targets[0].path))
        if not out:
            return
        fmt, ok = QInputDialog.getItem(self, "Format", "Export format:", ["JPEG", "TIFF 16-bit"], 0, False)
        if not ok:
            return
        ext = ".jpg" if fmt == "JPEG" else ".tif"
        self._store_current()
        items = [self._export_item(it, os.path.join(out, self._default_name(it, ext))) for it in targets]
        self.lbl_status.setText(f"Exporting {len(items)} photo(s), each with its own settings…")
        self._submit({"kind": "export", "items": items})

    # ================================================================== updates
    def check_updates(self, manual=False):
        """Ask GitHub for a newer release (in the background). Automatic checks stay silent
        when offline or up to date; a manual check always reports."""
        if getattr(self, "_upd_thread", None) is not None and self._upd_thread.isRunning():
            return
        self._upd_manual = manual
        self._upd_thread = UpdateCheck(self)
        self._upd_thread.done.connect(self._update_checked)
        self._upd_thread.start()
        if manual:
            self.lbl_status.setText("Checking GitHub for a new FilmLab version…")

    def _update_checked(self, rel, err):
        from . import __version__, updater
        manual = self._upd_manual
        if rel is None:
            if manual:
                QMessageBox.warning(self, "FilmLab", f"Could not reach GitHub to check for updates.\n\n{err}")
            return
        if not updater.is_newer(rel["tag"], __version__):
            if manual:
                QMessageBox.information(self, "FilmLab", f"You have the latest version ({__version__}).")
            return
        if not manual and self.settings.get("skip_version") == rel["tag"]:
            return
        notes = rel["notes"].strip()
        if len(notes) > 1200:
            notes = notes[:1200] + "…"
        box = QMessageBox(self)
        box.setWindowTitle("FilmLab update")
        box.setIcon(QMessageBox.Information)
        box.setText(f"<b>{rel['name']}</b> is available (you have {__version__}).")
        box.setInformativeText("Update now? FilmLab downloads the installer, then closes so it can be replaced. "
                               "Your presets, settings and AI model are kept.")
        if notes:
            box.setDetailedText(notes)
        b_now = box.addButton("Update now", QMessageBox.AcceptRole)
        b_later = box.addButton("Later", QMessageBox.RejectRole)
        b_skip = box.addButton("Skip this version", QMessageBox.DestructiveRole)
        box.setDefaultButton(b_now)
        box.exec()
        clicked = box.clickedButton()
        if clicked is b_skip:
            self.settings["skip_version"] = rel["tag"]
            save_settings(self.settings)
        elif clicked is b_now:
            self._start_update(rel)

    def _start_update(self, rel):
        from . import updater
        import webbrowser
        if not FROZEN:                       # running from source: there is nothing to install
            webbrowser.open(rel["url"])
            return
        files = updater.installer_files(rel, updater.edition())
        if not files:
            webbrowser.open(rel["url"])
            return
        total = sum(f[2] for f in files)
        dlg = QProgressDialog(f"Downloading {rel['name']} ({total / 1e6:,.0f} MB)…", "Cancel", 0, 1000, self)
        dlg.setWindowTitle("FilmLab update")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        th = UpdateDownload(files)
        self._dl_thread = th

        def prog(d, t, name):
            dlg.setValue(int(1000 * d / max(t, 1)))
            dlg.setLabelText(f"Downloading {rel['name']}: {d / 1e6:,.0f} / {t / 1e6:,.0f} MB")

        def finished(exe, err):
            dlg.close()
            if err:
                QMessageBox.warning(self, "FilmLab", f"The update could not be downloaded.\n\n{err}")
            elif exe:
                try:
                    updater.launch_installer(exe)
                except Exception as e:
                    QMessageBox.warning(self, "FilmLab", f"Could not start the installer:\n{e}\n\n{exe}")
                    return
                QApplication.instance().quit()
        th.progress.connect(prog)
        th.done.connect(finished)
        dlg.canceled.connect(lambda: setattr(th, "stop", True))
        th.start()

    def closeEvent(self, e):
        if getattr(self.worker, "local_ai", None) is not None:
            self.worker.local_ai.kill()             # the AI process must not outlive the window
        for th in (self.thread, self.tthread):
            th.quit()
            th.wait(2000)
        super().closeEvent(e)


def main():
    migrate_legacy()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("FilmLab")
    icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "filmlab.ico")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    from PySide6.QtGui import QPalette
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(38, 38, 42))
    pal.setColor(QPalette.WindowText, QColor(225, 225, 225))
    pal.setColor(QPalette.Base, QColor(28, 28, 31))
    pal.setColor(QPalette.AlternateBase, QColor(45, 45, 50))
    pal.setColor(QPalette.Text, QColor(225, 225, 225))
    pal.setColor(QPalette.Button, QColor(50, 50, 55))
    pal.setColor(QPalette.ButtonText, QColor(225, 225, 225))
    pal.setColor(QPalette.Highlight, QColor(200, 120, 50))
    pal.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    pal.setColor(QPalette.ToolTipBase, QColor(50, 50, 55))
    pal.setColor(QPalette.ToolTipText, QColor(230, 230, 230))
    app.setPalette(pal)
    w = MainWindow()
    w.show()
    if w.settings.get("check_updates", True):
        QTimer.singleShot(4000, w.check_updates)
    files = [a for a in sys.argv[1:] if os.path.exists(a)]
    if files:
        w.add_photos(files)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
