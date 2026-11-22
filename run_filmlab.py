"""FilmLab entry point (also used by PyInstaller).

Hidden diagnostics for packaged builds (a windowed exe has no console, so results go to a log):
    FilmLab.exe --selftest <out_dir> [--raw <file.RAF>] [--ai]
"""
import multiprocessing
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def selftest(out_dir, raw=None, use_ai=False):
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "selftest.log"), "w", encoding="utf-8")

    def say(*a):
        log.write(" ".join(str(x) for x in a) + "\n")
        log.flush()

    try:
        import numpy as np
        from filmlab.engine import Engine, meter, white_level_of
        from filmlab.imageio_utils import load_linear, downscale, save_image, to_uint8
        from filmlab.stocks import DEFAULTS, PRESETS
        from filmlab import paths
        say("frozen", paths.FROZEN, "| data", paths.DATA_DIR, "| models", paths.models_dir())
        if raw:
            t = time.time()
            img = downscale(load_linear(raw), 1200)
            say("raw decode ok", img.shape, f"{time.time() - t:.1f}s")
        else:
            y, x = np.mgrid[0:800, 0:1200].astype(np.float32)
            img = np.stack([x / 1200, y / 800, 1 - x / 1200], -1) ** 2.2 * 0.9
        eng = Engine()
        for name in ("Portrait 400 — daylight", "B&W 400 — classic street", "Natural Slide 100"):
            p = dict(DEFAULTS); p.update(PRESETS[name])
            t = time.time()
            res = eng.process(img, p, meter(img), eng.px_um(p, img.shape), white_level=white_level_of(img))
            save_image(os.path.join(out_dir, f"film_{p['stock']}.jpg"), res)
            say("render ok", name, f"{time.time() - t:.1f}s")
        from filmlab import ai
        say("local AI available:", ai.local_ai_available(), "| model downloaded:", ai.local_model_downloaded())
        if use_ai:
            # same path as the app: models run in the separate AI process
            from filmlab import edits as E
            from PIL import Image
            proc = ai.AIProcess()
            try:
                g = meter(img)
                send = to_uint8(np.clip(img * g, 0, 1))
                t = time.time()
                out = proc.edit(send, "Make the sky a warm sunset.", steps=4, seed=1)
                Image.fromarray(out).save(os.path.join(out_dir, "ai_edit1.jpg"))
                say("AI edit 1 ok", out.shape, f"{time.time() - t:.0f}s")
                t = time.time()
                m = proc.segment(send, (0.5, 0.5))
                say("segment ok", m.shape, f"area {float(m.mean()):.2f}", f"{time.time() - t:.1f}s")
                t = time.time()
                out = proc.edit(send, ai.bokeh_prompt((0.5, 0.5), 1.0), steps=4, seed=2, keep_mask=m)
                Image.fromarray(out).save(os.path.join(out_dir, "ai_bokeh.jpg"))
                say("AI bokeh (kept subject) ok", out.shape, f"{time.time() - t:.0f}s")
                merged = E.merge_ai_result(img, out, g, preserve_detail=True)
                save_image(os.path.join(out_dir, "bokeh_merge.jpg"), np.clip(merged * g, 0, 1))
                say("bokeh merge ok", merged.shape)
            finally:
                proc.kill()
        if "--gui" in sys.argv and raw:
            from PySide6.QtWidgets import QApplication
            from PySide6.QtCore import QTimer
            from filmlab.gui import MainWindow
            app = QApplication.instance() or QApplication(sys.argv)
            w = MainWindow(); w.resize(1500, 950); w.show()
            w.add_photos([raw])
            st = {"n": 0}

            def tick():
                st["n"] += 1
                if (w.result is not None and not w.busy) or st["n"] > 600:
                    w.grab().save(os.path.join(out_dir, "gui.png"))
                    say("gui ok" if w.result is not None else "gui TIMEOUT", w.lbl_status.text())
                    app.quit()
            tm = QTimer(); tm.timeout.connect(tick); tm.start(200)
            app.exec()
        say("SELFTEST PASSED")
    except Exception:
        say("SELFTEST FAILED\n" + traceback.format_exc())
    log.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        out = sys.argv[i + 1]
        raw = sys.argv[sys.argv.index("--raw") + 1] if "--raw" in sys.argv else None
        selftest(out, raw, "--ai" in sys.argv)
        sys.exit(0)
    from filmlab.gui import main
    main()
