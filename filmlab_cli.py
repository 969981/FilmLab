r"""FilmLab — command-line batch processing.

Examples:
  python filmlab_cli.py photos\*.RAF --preset "Portrait 400 — daylight" --out results
  python filmlab_cli.py DSCF0001.RAF --stock bw400 --set push=1 grain_amount=1.3 --tif
  python filmlab_cli.py --list
"""
import argparse, glob, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from filmlab.engine import Engine, meter, white_level_of
from filmlab.imageio_utils import load_linear, downscale, save_image, is_raw
from filmlab.stocks import PRESETS, DEFAULTS, STOCKS


def main():
    ap = argparse.ArgumentParser(description="Physical analog film simulation")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--preset", help="preset name (see --list)")
    ap.add_argument("--stock", help="film id (see --list)")
    ap.add_argument("--set", nargs="*", default=[], help="parameters key=value")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--tif", action="store_true", help="save 16-bit TIFF instead of JPEG")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("Films:"); [print(f"  {k:12s} {v['name']}") for k, v in STOCKS.items()]
        print("Presets:"); [print("  " + k) for k in PRESETS]
        print("Parameters:"); [print(f"  {k} = {v}") for k, v in DEFAULTS.items()]
        return
    p = dict(DEFAULTS)
    if a.preset:
        p.update(PRESETS[a.preset])
    if a.stock:
        p["stock"] = a.stock
    for kv in a.set:
        k, v = kv.split("=", 1)
        p[k] = type(DEFAULTS[k])(v) if not isinstance(DEFAULTS[k], str) else v
    files = [f for pat in a.files for f in (glob.glob(pat) or [pat])]
    eng = Engine()
    for f in files:
        t = time.time()
        img = load_linear(f)
        small = downscale(img, 1200)
        g = meter(small, p["meter_mode"], is_raw(f))
        res = eng.process(img, p, g, eng.px_um(p, img.shape), white_level=white_level_of(img),
                          source_raw=is_raw(f),
                          progress=lambda x, m: print(f"\r  {x * 100:5.1f}% {m:45s}", end="", flush=True))
        out_dir = a.out or os.path.dirname(os.path.abspath(f))
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0]
                           + f"_FilmLab_{p['stock']}" + (".tif" if a.tif else ".jpg"))
        save_image(dst, res)
        print(f"\r{os.path.basename(f)} -> {dst}  ({time.time() - t:.0f} s)" + " " * 20)


if __name__ == "__main__":
    main()
