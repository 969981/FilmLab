"""AI photo editing backends.

* LocalEditor  — FLUX.2 [klein] 4B (Black Forest Labs, Apache 2.0), runs on the local GPU.
* GeminiEditor — Google "Nano Banana" image models through the Gemini API (needs an API
                 key from Google AI Studio with billing; a Gemini app subscription does not
                 include API access).

Both take and return display-referred uint8 RGB arrays.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request

import numpy as np

from .paths import models_dir, LOCAL_REPO, FROZEN

MODELS_DIR = models_dir()
os.environ.setdefault("HF_HOME", MODELS_DIR)

GEMINI_MODELS = {
    "gemini-3.1-flash-image": "Nano Banana 2 (Gemini 3.1 Flash Image) — ~$0.07 / edit",
    "gemini-3-pro-image": "Nano Banana Pro (Gemini 3 Pro Image) — best, ~$0.14 / edit",
    "gemini-3.1-flash-lite-image": "Nano Banana 2 Lite — cheapest, ~$0.03 / edit",
}

BOKEH_PROMPT = ("Make it look shot on a vintage 58mm lens wide open at f/1.4: very shallow depth of field. "
                "The main subject stays in sharp focus while the background and the foreground melt into soft, "
                "creamy, slightly swirly bokeh with round out-of-focus highlights. Keep the composition, "
                "framing, light and colours exactly the same.")

QUICK_PROMPTS = [
    ("Remove people in background", "Remove the people in the background and fill the area naturally. "
     "Keep everything else exactly the same."),
    ("Remove distractions", "Remove distracting objects (wires, signs, litter, poles) and fill naturally. "
     "Keep the main subject and everything else unchanged."),
    ("Clean dust & blemishes", "Remove dust spots, small blemishes and sensor dust. Keep skin texture "
     "natural and keep everything else identical."),
    ("Golden hour light", "Change the lighting to warm golden-hour sunlight with soft long shadows. "
     "Keep composition, people and objects identical."),
    ("Overcast → sunny", "Make it a sunny day with a blue sky and soft clouds. Keep everything else identical."),
    ("Close eyes → open", "Open the closed eyes of the person naturally. Keep the face identity identical."),
]


def _to_png_bytes(img8, max_side, fmt="JPEG"):
    from PIL import Image
    im = Image.fromarray(img8)
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((int(round(im.width * s)), int(round(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt == "JPEG":
        im.save(buf, "JPEG", quality=93)
    else:
        im.save(buf, "PNG")
    return buf.getvalue()


# ============================================================================= Gemini
class GeminiEditor:
    ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def edit(self, img8, prompt, api_key, model="gemini-3.1-flash-image", progress=None):
        if not api_key:
            raise RuntimeError("Enter a Gemini API key (Google AI Studio → Get API key).")
        if progress:
            progress(0.1, f"Sending to {model}…")
        data = base64.b64encode(_to_png_bytes(img8, 2048)).decode("ascii")
        body = {
            "contents": [{"parts": [
                {"text": prompt + "\nReturn the edited photograph only, same framing and aspect ratio, "
                                  "photorealistic, no added text or borders."},
                {"inline_data": {"mime_type": "image/jpeg", "data": data}},
            ]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }
        if model.startswith("gemini-3"):
            body["generationConfig"]["imageConfig"] = {"imageSize": "2K"}
        req = urllib.request.Request(self.ENDPOINT.format(model=model), data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            try:
                msg = json.loads(msg)["error"]["message"]
            except Exception:
                pass
            raise RuntimeError(f"Gemini API error {e.code}: {msg}") from None
        if progress:
            progress(0.9, "Decoding result…")
        texts = []
        for cand in resp.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    from PIL import Image
                    im = Image.open(io.BytesIO(base64.b64decode(inline["data"]))).convert("RGB")
                    return np.asarray(im)
                if part.get("text"):
                    texts.append(part["text"])
        reason = resp.get("promptFeedback", {}).get("blockReason") or " ".join(texts)[:400]
        raise RuntimeError(f"Gemini returned no image. {reason}")


# ============================================================================= Local
def local_ai_available():
    """True if PyTorch + diffusers are present (source install, or the full installer build).
    Uses find_spec so app start-up does not pay for importing PyTorch."""
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) for m in ("torch", "diffusers", "transformers"))
    except Exception:
        return False


def local_model_downloaded():
    hub = os.path.join(MODELS_DIR, "hub", "models--" + LOCAL_REPO.replace("/", "--"))
    blobs = os.path.join(hub, "blobs")
    snaps = os.path.join(hub, "snapshots")
    if not os.path.isdir(snaps) or not os.path.isdir(blobs):
        return False
    if any(f.endswith(".incomplete") for f in os.listdir(blobs)):
        return False
    for root, _dirs, files in os.walk(snaps):
        if os.path.basename(root) == "transformer" and any(f.endswith(".safetensors") for f in files):
            return True
    return False


class LocalEditor:
    """FLUX.2 [klein] 4B, distilled (4 steps). Fits an 8 GB laptop GPU with offloading."""

    def __init__(self):
        self.pipe = None
        self.mode = ""

    def load(self, progress=None):
        if self.pipe is not None:
            return
        import torch
        import diffusers
        if progress:
            progress(0.02, "Loading FLUX.2 [klein] 4B (first time downloads ~16 GB)…")
        cls = getattr(diffusers, "Flux2KleinPipeline", None) or diffusers.DiffusionPipeline
        vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else 0
        if 0 < vram < 12:
            # 8 GB laptop GPUs: 4-bit NF4 transformer + text encoder (~2.5 GB each), moved to the
            # GPU one at a time. Streaming bf16 weights instead spills into shared memory and
            # becomes extremely slow on Windows.
            try:
                from diffusers.quantizers import PipelineQuantizationConfig
                q = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_4bit",
                    quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                  "bnb_4bit_compute_dtype": torch.bfloat16},
                    components_to_quantize=["transformer", "text_encoder"])
                pipe = cls.from_pretrained(LOCAL_REPO, torch_dtype=torch.bfloat16, quantization_config=q)
                pipe.enable_model_cpu_offload()
                self.mode = "GPU, 4-bit NF4 (8 GB mode)"
                self.pipe = pipe
                return
            except Exception:
                pass
        pipe = cls.from_pretrained(LOCAL_REPO, torch_dtype=torch.bfloat16)
        if not torch.cuda.is_available():
            self.mode = "CPU (very slow)"
        else:
            vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            if vram >= 20:
                pipe.to("cuda"); self.mode = "GPU"
            elif vram >= 12:
                pipe.enable_model_cpu_offload(); self.mode = "GPU + CPU offload"
            else:
                # 8 GB cards: weights live in RAM and are streamed to the GPU layer by layer
                try:
                    from diffusers.hooks import apply_group_offloading
                    cuda, cpu = torch.device("cuda"), torch.device("cpu")
                    # transformer runs every step: stream it with pinned memory (fast)
                    apply_group_offloading(pipe.transformer, onload_device=cuda, offload_device=cpu,
                                           offload_type="leaf_level", use_stream=True)
                    # text encoder runs once per edit: plain offload, no pinning (Windows caps
                    # pinned memory, and 8 GB of Qwen3 weights does not fit in it)
                    apply_group_offloading(pipe.text_encoder, onload_device=cuda, offload_device=cpu,
                                           offload_type="block_level", num_blocks_per_group=4,
                                           use_stream=False)
                    pipe.vae.to(cuda)
                    self.mode = "GPU (group offload, 8 GB mode)"
                except Exception:
                    pipe = cls.from_pretrained(LOCAL_REPO, torch_dtype=torch.bfloat16)
                    pipe.enable_sequential_cpu_offload()
                    self.mode = "GPU (sequential offload)"
        self.pipe = pipe

    def unload(self):
        self.pipe = None
        try:
            import torch, gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    def edit(self, img8, prompt, steps=4, seed=0, max_side=1536, progress=None, keep_mask=None):
        """keep_mask: optional float map (any size, 0..1) of areas that must stay as in img8.
        It is applied INSIDE the generation (differential diffusion): after each denoising step
        those areas are reset to the photo's own latent at the current noise level, so the model
        renders everything else around a subject that stays sharp - and blends the transition
        itself, instead of a sharp subject being pasted onto a render afterwards."""
        import torch
        from PIL import Image
        self.load(progress)
        im = Image.fromarray(img8)
        s = max_side / max(im.size)
        w = max(256, int(round(im.width * min(s, 1.0) / 16)) * 16)
        h = max(256, int(round(im.height * min(s, 1.0) / 16)) * 16)
        im = im.resize((w, h), Image.LANCZOS)
        if progress:
            progress(0.3, f"Generating with FLUX.2 [klein] — {self.mode}…")
        keep = None
        if keep_mask is not None:
            pipe = self.pipe
            dev = pipe._execution_device
            dt = pipe.transformer.dtype if hasattr(pipe.transformer, "dtype") else torch.bfloat16
            with torch.no_grad():
                x = pipe.image_processor.preprocess(im, height=h, width=w).to(dev, dtype=pipe.vae.dtype)
                x0 = pipe._encode_vae_image(x, torch.Generator("cpu").manual_seed(0))
                x0 = pipe._pack_latents(x0).to(dev, dt)                        # (1, N, C)
            th, tw = h // 16, w // 16
            m = np.asarray(Image.fromarray((np.clip(keep_mask, 0, 1) * 255).astype(np.uint8))
                           .resize((tw, th), Image.BILINEAR), np.float32) / 255.0
            m_t = torch.from_numpy(m.reshape(1, -1, 1)).to(dev, dt)
            noise = torch.randn(x0.shape, generator=torch.Generator("cpu").manual_seed(int(seed) + 1)).to(dev, dt)
            keep = (x0, m_t, noise)

        def cb(pipe, i, t, kw):
            if progress:
                progress(0.3 + 0.65 * (i + 1) / steps, f"FLUX.2 [klein] step {i + 1}/{steps}")
            if keep is not None and i < steps - 1:
                x0, m_t, noise = keep
                sig = float(pipe.scheduler.sigmas[i + 1])
                target = (1.0 - sig) * x0 + sig * noise                         # photo at this noise level
                # soft edges: a token stays tied to the photo for as many steps as its mask value
                wgt = torch.clamp((m_t - (i + 1) / steps) * steps + 1.0, 0, 1)
                kw["latents"] = kw["latents"] * (1 - wgt) + target * wgt
            return kw

        gen = torch.Generator("cpu").manual_seed(int(seed))
        kwargs = dict(image=im, prompt=prompt, height=h, width=w, num_inference_steps=int(steps),
                      guidance_scale=1.0, generator=gen)
        try:
            out = self.pipe(**kwargs, callback_on_step_end=cb).images[0]
        except TypeError:
            out = self.pipe(**kwargs).images[0]
        return np.asarray(out.convert("RGB"))



# ============================================================================= Depth
def _where(fx, fy):
    h = "left" if fx < 0.36 else "right" if fx > 0.64 else ""
    v = "upper" if fy < 0.36 else "lower" if fy > 0.64 else ""
    pos = " ".join(x for x in (v, h) if x) or "central"
    return f"{pos} part of the frame (about {fx * 100:.0f}% from the left edge, {fy * 100:.0f}% from the top edge)"


def bokeh_prompt(focus=None, strength=1.0, subject=""):
    """The prompt that produced the approved retro-bokeh look: it names what stays sharp and
    what melts into bokeh. `subject` is the user's own words ("the cathedral tower"); without
    them the clicked focus point is described by its position."""
    lens = "f/1.2" if strength >= 1.4 else "f/1.4" if strength >= 0.8 else "f/2"
    depth = ("extremely shallow" if strength >= 1.4 else "very shallow" if strength >= 0.8 else "shallow")
    subject = (subject or "").strip().rstrip(".")
    if subject:
        sharp = subject[0].upper() + subject[1:]
    elif focus is not None:
        sharp = f"The subject in the {_where(*focus)}"
    else:
        sharp = "The main subject"
    # The AI must only defocus what is already there: phrases like "everything in front of it"
    # made it invent foreground leaves, branches and light spots, so that is forbidden explicitly.
    return (f"Change only the focus of this photograph, as if it were shot with a vintage 58mm lens wide open "
            f"at {lens}: {depth} depth of field. {sharp} stays in sharp focus; everything else that is already "
            "in the photo goes softly out of focus according to its distance, with creamy, slightly swirly bokeh "
            "and round out-of-focus highlights. Do not add anything new: no leaves, branches, plants, lines, "
            "objects or light spots that are not in the original photo. Keep the composition, the objects, the "
            "light and the colours the same. Natural photograph.")


def bokeh_refine_prompt(strength=1.0):
    """For a photo that FilmLab has already defocused physically (correct focus, no halos):
    the AI only turns the existing blur into vintage-lens bokeh and must not move the focus."""
    lens = "f/1.2" if strength >= 1.4 else "f/1.4" if strength >= 0.8 else "f/2"
    return (f"This photograph was taken with a vintage 58mm lens wide open at {lens}. Make the areas that are "
            "already out of focus look like natural optical bokeh from that lens: creamy, slightly swirly, with "
            "soft round out-of-focus highlights. Keep every sharp area exactly as sharp as it is; do not sharpen "
            "blurred areas and do not blur sharp areas. Do not add anything new: no leaves, branches, lines, "
            "objects or light spots that are not in the photo. Keep the composition, the objects, the light and "
            "the colours the same. Natural photograph.")


DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"


def depth_ai_available():
    return local_ai_available()


SEG_REPO = "facebook/sam-vit-base"


class Segmenter:
    """Segment Anything (ViT-B, Apache 2.0): the whole object under a clicked point."""

    def __init__(self):
        self.model = None
        self.proc = None

    def segment(self, img8, point, progress=None):
        """img8 (H, W, 3) uint8, point (x, y) in 0..1. Returns a float mask (H, W) in 0..1."""
        import torch
        from transformers import SamModel, SamProcessor
        from PIL import Image
        if self.model is None:
            if progress:
                progress(0.05, "Loading segmentation model…")
            self.proc = SamProcessor.from_pretrained(SEG_REPO)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = SamModel.from_pretrained(SEG_REPO).to(dev).eval()
        h, w = img8.shape[:2]
        im = Image.fromarray(img8)
        px = [[[float(point[0]) * (w - 1), float(point[1]) * (h - 1)]]]
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            inp = self.proc(im, input_points=px, return_tensors="pt").to(dev)
            out = self.model(**inp, multimask_output=True)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
        scores = out.iou_scores.cpu()[0, 0].numpy()
        areas = masks.reshape(masks.shape[0], -1).float().mean(1).numpy()
        # prefer the most confident mask; among near-equal scores take the larger (whole object,
        # not one of its parts)
        top = float(scores.max())
        ok = [k for k in range(len(scores)) if scores[k] >= top - 0.12] or [int(scores.argmax())]
        best = max(ok, key=lambda k: areas[k])
        return masks[best].numpy().astype(np.float32)

    def unload(self):
        self.model = None


class DepthEstimator:
    """Depth Anything V2 Small (Apache 2.0, ~100 MB): relative inverse depth, 1 = near."""

    def __init__(self):
        self.model = None
        self.proc = None

    def estimate(self, img8, short_side=770, progress=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from PIL import Image
        if self.model is None:
            if progress:
                progress(0.1, "Loading depth model (first time downloads ~100 MB)…")
            self.proc = AutoImageProcessor.from_pretrained(DEPTH_REPO)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_REPO).to(dev).eval()
        im = Image.fromarray(img8)
        h, w = img8.shape[:2]
        s = short_side / min(h, w)
        th, tw = int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            inp = self.proc(images=im, return_tensors="pt", size={"height": th, "width": tw},
                            keep_aspect_ratio=False, do_resize=True).to(dev)
            d = self.model(**inp).predicted_depth
            d = torch.nn.functional.interpolate(d[:, None], size=(h, w), mode="bicubic")[0, 0]
        d = d.float().cpu().numpy()
        lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)

    def unload(self):
        self.model = None


# ============================================================================= AI process
def _server_main(conn):
    """Child process: owns the GPU models (FLUX.2 klein, Depth Anything). Isolated from the GUI's
    threads, so native thread pools (PyTorch OpenMP vs. Qt/rawpy/numpy) can never deadlock it."""
    editor, depth, seg = None, None, None
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            return
        kind = req[0]
        try:
            if kind == "quit":
                return
            prog = lambda f, msg="": conn.send(("progress", float(f), str(msg)))
            if kind == "edit":
                _, img8, prompt, steps, seed = req[:5]
                keep = req[5] if len(req) > 5 else None
                if editor is None:
                    editor = LocalEditor()
                out = editor.edit(img8, prompt, steps=steps, seed=seed, progress=prog, keep_mask=keep)
                conn.send(("result", out))
            elif kind == "segment":
                if seg is None:
                    seg = Segmenter()
                conn.send(("result", seg.segment(req[1], req[2], progress=prog)))
            elif kind == "depth":
                if depth is None:
                    depth = DepthEstimator()
                conn.send(("result", depth.estimate(req[1], progress=prog)))
            elif kind == "unload":
                editor, depth, seg = None, None, None
                import gc
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                conn.send(("result", None))
            elif kind == "mode":
                conn.send(("result", getattr(editor, "mode", "")))
        except Exception as e:
            import traceback
            conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"))


class AIProcess:
    """Client side: runs local AI requests in a persistent child process. If the child stops
    reporting progress for `stall` seconds it is killed and restarted, and the request fails
    with a clear message instead of hanging the app."""

    def __init__(self, stall=300.0):
        self.proc = None
        self.conn = None
        self.stall = stall

    def _ensure(self):
        import multiprocessing as mp
        if self.proc is not None and self.proc.is_alive():
            return
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_server_main, args=(child,), daemon=True, name="FilmLab-AI")
        self.proc.start()
        child.close()

    def kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.join(5)
            except Exception:
                pass
        self.proc, self.conn = None, None

    def call(self, req, progress=None, stall=None):
        import time
        self._ensure()
        self.conn.send(req)
        last = time.time()
        limit = stall or self.stall
        while True:
            if self.conn.poll(0.5):
                try:
                    msg = self.conn.recv()
                except (EOFError, OSError):
                    self.kill()
                    raise RuntimeError("The local AI process stopped unexpectedly. Please try again.")
                if msg[0] == "progress":
                    last = time.time()
                    if progress:
                        progress(msg[1], msg[2])
                    continue
                if msg[0] == "error":
                    raise RuntimeError(msg[1])
                return msg[1]
            if not self.proc.is_alive():
                self.kill()
                raise RuntimeError("The local AI process stopped unexpectedly (out of memory?). Please try again.")
            if time.time() - last > limit:
                self.kill()
                raise RuntimeError("The local AI stopped responding, so it was restarted. Please try again.")

    # convenience wrappers with the same shape as LocalEditor / DepthEstimator
    def edit(self, img8, prompt, steps=4, seed=0, progress=None, keep_mask=None):
        return self.call(("edit", img8, prompt, int(steps), int(seed), keep_mask), progress)

    def segment(self, img8, point, progress=None):
        return self.call(("segment", img8, tuple(point)), progress, stall=180)

    def estimate(self, img8, progress=None):
        return self.call(("depth", img8), progress, stall=180)

    def unload(self):
        if self.proc is not None and self.proc.is_alive():
            try:
                self.call(("unload",), stall=60)
            except Exception:
                self.kill()
