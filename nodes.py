"""ComfyUI-TelaEngine nodes — MiniMax H3 through the Tela C++/CUDA engine in-process.

Nodes, mirroring the native workflow shape:

  * ``TelaH3LoadDiffusion`` — DIFFUSION MODEL loader/config: checkpoint + all
    engine optimisation options (quant, Spark, Spectral, qkv-chunk,
    swiglu-quant, cuda-graph, step-cache, vram-budget, raw extra_options).
    Outputs an opaque ``TELA_CONFIG`` value.
  * ``TelaH3LoadLoraStack`` — LoRA stack for Tela: appends (file, strength)
    LoRA entries to the config. Standard ComfyUI ``LoraLoaderModelOnly``
    nodes do NOT affect Tela (they only patch ComfyUI's own weights) — use
    this node instead.
  * ``TelaH3Sampler`` — the sampler face only (KSampler replacement): takes
    the config + conditioning + AV latent, synthesizes a Tela DiT request,
    runs the full Tela DiT with ``decode=off``, returns the denoised AV
    latent for the native ``VAEDecode``. Multi-clip joint conditioning
    windows per clip automatically; otherwise Tela's built-in windowing
    applies inside the engine.
  * ``TelaH3Preview`` — TAEH3 live preview source for the sampler (128px
    progress thumbs + an animated GIF per step).
  * ``TelaH3RefinerEncode`` — OBVPM 2K IC refine encode (upscale + per-clip
    in-context references + joint table).
  * ``TelaSamplerSelector`` / ``TelaSchedulerSelector`` — plain COMBO name
    pickers for the sampler's ``sampler_name`` / ``scheduler`` inputs.
  * ``TelaH3LatentInfo`` — H3 latent geometry readout (frames/size/MP).

Note on [tela:perf] items that are NOT options: ``quant_norm``, ``attn_gate``,
``mlp_gate`` and ``pdl`` are automatic kernel fusions the engine enables when
the active quant path/GPU supports them (they appear in the perf log). There
are no CLI toggles for them, so they are deliberately not exposed as widgets —
passing them would fail with "unknown option".
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import torch

import folder_paths
from comfy_api.latest import io
from comfy_api.latest._io import _DynamicGroup
from comfy.nested_tensor import NestedTensor
from comfy.utils import ProgressBar
from PIL import Image

from . import av_latent
from . import tela_binding
from .tela_binding import (
    STAGE_BLOCK,
    STAGE_DECODE_DONE,
    STAGE_DONE,
    STAGE_ENCODE_DONE,
    STAGE_SAMPLE_START,
    STAGE_STEP_X0,
    TelaError,
    TelaInputs,
    get_engine,
)
from .tela_request import (
    SAMPLER_NAMES,
    RequestSynthError,
    _expand_audio_mask,
    _expand_video_mask,
    pixel_frame_count,
    synthesize_request,
    write_request,
)

logger = logging.getLogger(__name__)

CATEGORY = "tela"


def _say(msg: str) -> None:
    """One-line diagnostic print to the terminal (used by the sampler and progress handler)."""
    try:
        print(f"[tela] {msg}", flush=True)
    except Exception:
        pass
SPATIAL_DOWNSCALE = 16
# Tela has no explicit "auto-windowing off" flag: plan_windows() auto-splits
# when single-pass does not fit the VRAM budget. A window-frames value larger
# than any clip forces plan_windows() to return one single-pass window.
SINGLE_PASS_WINDOW_FRAMES = 10_000_000
AUDIO_FRAME_RESCALE = 5.0 / 3.0
FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)
LATENT_CH = 24
AUDIO_CH = 32
AUDIO_STREAMS = 2
TELA_CONFIG_TYPE = "TELA_CONFIG"
TELA_PREVIEW_TYPE = "TELA_PREVIEW"

# The engine's TAEH3 decoder pack (sfumato-ai/TAEH3 on HuggingFace, ~10 MB).
TAEH3_REPO = "https://huggingface.co/sfumato-ai/TAEH3"
TAEH3_FILENAME = "taeh3_decoder_int8.safetensors"
TAEH3_HF_URL = TAEH3_REPO + "/resolve/main/" + TAEH3_FILENAME


def _tae_files():
    """(name, path) for every .safetensors in the vae_approx + vae folders."""
    out, seen = [], set()
    for key in ("vae_approx", "vae"):
        try:
            dirs = folder_paths.get_folder_paths(key) or []
        except Exception:
            dirs = []
        for d in dirs:
            p = Path(d)
            if not p.is_dir():
                continue
            for f in sorted(p.glob("*.safetensors")):
                if str(f) not in seen:
                    seen.add(str(f))
                    out.append((f.name, str(f)))
    return out


def _is_taeh3_file(path: str) -> bool:
    """Python mirror of the engine's is_taeh3_file / is_valid_tae_weight: the three
    decoder weights, each rank-4 [k, c, ...] — float dtype, or I8 with an F32
    ``<name>_scale`` of shape [k]."""
    try:
        import json as _json
        import struct as _struct
        with open(path, "rb") as f:
            n = _struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(n))

        def valid(name, k, c):
            e = header.get(name)
            if not isinstance(e, dict):
                return False
            shape = e.get("shape") or []
            if len(shape) != 4 or shape[0] != k or shape[1] != c:
                return False
            dtype = e.get("dtype")
            if dtype in ("F16", "BF16", "F32", "F64"):
                return True
            if dtype != "I8":
                return False
            se = header.get(name + "_scale")
            return (isinstance(se, dict) and se.get("dtype") == "F32"
                    and list(se.get("shape") or []) == [k])

        return (valid("decoder.1.weight", 256, 24)
                and valid("decoder.22.weight", 12, 64)
                and valid("decoder.13.conv.weight", 256, 128))
    except Exception:
        return False


def _vae_approx_dir() -> str:
    """First existing vae_approx folder (download target), or ''."""
    try:
        dirs = folder_paths.get_folder_paths("vae_approx") or []
    except Exception:
        dirs = []
    for d in dirs:
        if Path(d).is_dir():
            return str(d)
    return ""


def _download_taeh3(dest_dir: str) -> str:
    """Download the engine TAEH3 decoder pack into ``dest_dir`` and validate it.

    Streams to a ``.part`` file and atomically replaces the target, so a failed
    or interrupted download never leaves a broken file behind. Returns the path."""
    import urllib.request

    dest = Path(dest_dir) / TAEH3_FILENAME
    tmp = dest.with_suffix(".safetensors.part")
    _say(f"downloading TAEH3 decoder: {TAEH3_HF_URL} -> {dest}")
    try:
        with urllib.request.urlopen(TAEH3_HF_URL, timeout=120) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise TelaError(
            f"TAEH3 download failed ({exc}). Download {TAEH3_FILENAME} manually from "
            f"{TAEH3_REPO} into {dest_dir}."
        ) from exc
    if not _is_taeh3_file(str(tmp)):
        try:
            tmp.unlink()
        except OSError:
            pass
        raise TelaError(
            f"the downloaded file is not a valid TAEH3 decoder (expected {TAEH3_FILENAME} "
            f"from {TAEH3_REPO}); removed it. Download it manually into {dest_dir}."
        )
    os.replace(tmp, dest)
    _say(f"TAEH3 decoder ready: {dest}")
    return str(dest)


class TelaH3Preview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # TAEH3 only: 'auto', 'off', the canonical decoder name, and every
        # *validated* TAEH3 file in vae_approx/vae. ComfyUI-format taeh3 files
        # fail validation and never appear here.
        options = ["auto", "off", TAEH3_FILENAME]
        for name, path in _tae_files():
            if name not in options and _is_taeh3_file(path):
                options.append(name)
        return io.Schema(
            node_id="TelaH3Preview",
            display_name="Tela H3 Preview",
            category=CATEGORY,
            description=(
                "TAEH3 preview for the Tela sampler: pick the TAEH3 decoder and wire it into "
                "the sampler's preview input. Each sampling step, the decoded frames play "
                "as a live animation in the sampler's progress preview (128px). "
                "'auto' takes the first valid "
                f"TAEH3 in vae_approx/vae ({TAEH3_FILENAME} preferred); 'off' disables "
                "preview. If no decoder is found and auto_download_if_missing is on, the "
                f"node downloads {TAEH3_FILENAME} from {TAEH3_REPO} into vae_approx. Only "
                "real TAEH3 files are listed (ComfyUI-format taeh3 files are rejected by "
                "the engine). Leaving the sampler's preview input unconnected (or "
                "bypassing/muting this node) means preview off."
            ),
            inputs=[
                io.Combo.Input("tae", options=options, default="auto",
                               tooltip=f"TAEH3 decoder source. 'auto' = first valid TAEH3 in vae_approx/vae ({TAEH3_FILENAME} preferred). A listed file is used as-is. Missing decoder + auto_download_if_missing on = download from {TAEH3_REPO}."),
                io.Float.Input("fps", default=4.0, min=0.0, max=24.0, step=1.0,
                               tooltip="Preview/GIF playback fps (0 = engine default). Ignored for 'off'."),
                io.Boolean.Input("auto_download_if_missing", default=True,
                                 tooltip=f"On: if no valid TAEH3 decoder is found, download {TAEH3_FILENAME} (~10 MB) from {TAEH3_REPO} into vae_approx and use it."),
            ],
            outputs=[io.Custom(TELA_PREVIEW_TYPE).Output()],
        )

    @classmethod
    def execute(cls, tae: str, fps: float, auto_download_if_missing: bool = True):
        if tae == "off":
            opt = "preview=off"
        else:
            path = None
            files = _tae_files()
            if tae == "auto":
                # canonical decoder first, then any other valid TAEH3
                path = next((p for name, p in files
                             if name == TAEH3_FILENAME and _is_taeh3_file(p)), None)
                if path is None:
                    path = next((p for name, p in files if _is_taeh3_file(p)), None)
            else:
                found = next((p for name, p in files if name == tae), None)
                if found is not None and _is_taeh3_file(found):
                    path = found
            if path is None:
                if not auto_download_if_missing:
                    raise TelaError(
                        "no valid TAEH3 decoder found in the vae_approx/vae folders. "
                        "Enable auto_download_if_missing, or place "
                        f"{TAEH3_FILENAME} (from {TAEH3_REPO}) into models/vae_approx. "
                        "ComfyUI-format taeh3 files are not TAEH3 and are ignored."
                    )
                dest_dir = _vae_approx_dir()
                if not dest_dir:
                    raise TelaError(
                        "no vae_approx folder found to download the TAEH3 decoder into; "
                        f"place {TAEH3_FILENAME} (from {TAEH3_REPO}) into models/vae_approx manually."
                    )
                path = _download_taeh3(dest_dir)
            opt = f"preview={path}"
        if float(fps) > 0 and tae != "off":
            opt += f":fps={float(fps):g}"
        return io.NodeOutput(opt)


# --------------------------------------------------------------------------- #
# progress / preview plumbing
# --------------------------------------------------------------------------- #
PREVIEW_GIF_MAX = 128


def _downscale_preview_frames(frames):
    """Downscale [N,H,W,3] preview frames to PREVIEW_GIF_MAX (kept in memory)."""
    h, w = int(frames.shape[1]), int(frames.shape[2])
    if max(h, w) <= PREVIEW_GIF_MAX:
        return np.ascontiguousarray(frames)
    scale = PREVIEW_GIF_MAX / max(h, w)
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    out = []
    for i in range(int(frames.shape[0])):
        # BOX (area average): ~3x faster than LANCZOS on full-res TAE frames
        # and cleaner at 128px (no ringing); this runs inside the per-step
        # progress callback, so it must stay cheap.
        im = Image.fromarray(np.ascontiguousarray(frames[i])).resize((tw, th), Image.BOX)
        out.append(np.asarray(im))
    return np.stack(out) if out else frames


class _PreEncodedPreviewImage:
    """PIL-image stand-in whose save() writes pre-encoded animation bytes.

    ComfyUI's server encodes the preview tuple itself (single PIL frame,
    image.save(format=...)) — a plain PIL Image can never carry an animation
    through the progress channel. Pre-encode the animation here and let
    save() replay the bytes verbatim (max_size=None also skips
    ImageOps.contain, which would flatten the frames to one)."""

    def __init__(self, data: bytes):
        self._data = data

    def save(self, fp, format=None, **kwargs):
        fp.write(self._data)


def _preview_animation(frames, fps):
    """Encode [N,H,W,3] frames as (format, bytes) looping animation.

    APNG preferred (correct image/png MIME on the metadata channel, graceful
    still-frame on legacy clients); GIF fallback when Pillow lacks APNG save
    or silently writes a single frame."""
    fps_val = float(fps) if fps and float(fps) > 0 else 24.0
    dur_ms = int(round(1000.0 / fps_val))
    imgs = [Image.fromarray(np.ascontiguousarray(f)) for f in frames]
    if len(imgs) == 1:
        buf = BytesIO()
        imgs[0].save(buf, format="PNG")
        return "PNG", buf.getvalue()
    try:
        buf = BytesIO()
        imgs[0].save(buf, format="PNG", save_all=True, append_images=imgs[1:],
                     duration=dur_ms, loop=0, default_image=False)
        data = buf.getvalue()
        chk = Image.open(BytesIO(data))
        if getattr(chk, "n_frames", 1) > 1:
            return "PNG", data
    except Exception:
        pass
    buf = BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=dur_ms, loop=0)
    return "GIF", buf.getvalue()


class _ConsoleProgress:
    """One-line terminal progress bar redrawn in place.

    Shows completed steps, the last step's wall time, the total time spent in
    steps so far and the ETA from the mean step time. Written with a bare
    carriage return plus space padding (no ANSI, no Unicode), so it works in
    a plain Windows console; when stdout is not a TTY each update is written
    as a plain line instead.
    """

    BAR_WIDTH = 18

    def __init__(self, total_renders: int = 1, stream=None, clock=None):
        self._stream = stream
        self._clock = clock or time.perf_counter
        self._total_renders = max(1, int(total_renders or 1))
        self._render = 0
        self._active = False
        self._last_len = 0
        self._steps = 1
        self._done = 0
        self._t0 = 0.0
        self._t_last = 0.0
        self._last_sec = None
        self._total_sec = 0.0

    def _out(self):
        return self._stream if self._stream is not None else sys.stdout

    def _is_tty(self) -> bool:
        try:
            return bool(self._out().isatty())
        except Exception:
            return False

    def _write(self, text: str) -> None:
        try:
            out = self._out()
            out.write(text)
            out.flush()
        except Exception:
            pass

    @staticmethod
    def _fmt(sec) -> str:
        if sec is None:
            return "--"
        if sec < 60.0:
            return f"{sec:.2f}s"
        whole = int(round(sec))
        minutes, secs = divmod(whole, 60)
        if minutes < 60:
            return f"{minutes}m{secs:02d}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h{minutes:02d}m{secs:02d}s"

    def _prefix(self) -> str:
        if self._total_renders > 1:
            return f"[win {max(1, min(self._render, self._total_renders))}/{self._total_renders}] "
        return ""

    def _line(self, eta) -> str:
        frac = min(1.0, max(0.0, self._done / float(max(1, self._steps))))
        filled = int(round(frac * self.BAR_WIDTH))
        bar = "#" * filled + "." * (self.BAR_WIDTH - filled)
        pct = int(round(frac * 100.0))
        eta_txt = self._fmt(eta) if eta is not None else "--"
        return (f"[tela] {self._prefix()}[{bar}] {self._done}/{self._steps} {pct:3d}% | "
                f"last {self._fmt(self._last_sec)} | total {self._fmt(self._total_sec)} | eta {eta_txt}")

    def _redraw(self, line: str, end: bool = False) -> None:
        if self._is_tty():
            pad = " " * max(0, self._last_len - len(line))
            self._write("\r" + line + pad + ("\n" if end else ""))
            self._last_len = 0 if end else len(line)
        else:
            self._write(line + "\n")
        if end:
            self._active = False

    def start(self, steps) -> None:
        if self._active:
            self.close()
        self._render += 1
        self._steps = max(1, int(steps or 1))
        self._done = 0
        self._last_sec = None
        self._total_sec = 0.0
        self._t0 = self._t_last = self._clock()
        self._active = True
        self._last_len = 0
        self._redraw(self._line(None))

    def step(self, done, steps=None) -> None:
        if not self._active:
            self.start(steps or done)
        if steps:
            self._steps = max(1, int(steps))
        self._done = max(0, min(int(done), self._steps))
        now = self._clock()
        prev = self._t_last or self._t0
        self._last_sec = max(0.0, now - prev)
        self._total_sec = max(0.0, now - self._t0)
        self._t_last = now
        remaining = self._steps - self._done
        eta = (self._total_sec / self._done) * remaining if self._done > 0 and remaining > 0 else 0.0
        self._redraw(self._line(eta), end=self._done >= self._steps)

    def close(self) -> None:
        """Terminate an unfinished line (e.g. cancelled render) with newline."""
        if self._active:
            self._redraw(self._line(None), end=True)

    def summary(self, ev: dict) -> None:
        """One final line after STAGE_DONE: step stats + decode/render times."""
        parts = []
        if self._done > 0:
            avg = self._total_sec / self._done
            parts.append(f"{self._done} step(s) in {self._fmt(self._total_sec)} "
                         f"(avg {self._fmt(avg)}, last {self._fmt(self._last_sec)})")
        else:
            parts.append("0 steps")
        try:
            decode_ms = float(ev.get("decode_ms") or -1.0)
        except (TypeError, ValueError):
            decode_ms = -1.0
        if decode_ms >= 0.0:
            parts.append(f"decode {self._fmt(decode_ms / 1000.0)}")
        try:
            total_ms = float(ev.get("stage_ms") or 0.0)
        except (TypeError, ValueError):
            total_ms = 0.0
        if total_ms > 0.0:
            parts.append(f"render {self._fmt(total_ms / 1000.0)}")
        self._write(f"[tela] {self._prefix()}done: " + " | ".join(parts) + "\n")


def _make_progress_handler(total_steps: int, engine=None, total_renders: int = 1):
    """Build a Tela progress handler.

    Two channels:
      * ComfyUI's ``ProgressBar`` drives the web-UI node bar (and the TAE preview
        on STEP_X0 events, when a valid TAE model is loaded).
      * A one-line terminal progress bar (``_ConsoleProgress``), redrawn in
        place: bar + step X/Y + last step time + total step time + ETA.

    Progress granularity for the web bar is step*blocks+block from BLOCK events;
    the terminal bar advances per completed step (STEP_X0), where the wall time
    of the step is known. STEP_X0 events carry the engine's TAE-decoded preview.
    When the engine exposes the full multi-frame buffer, the step's (downscaled)
    frames are pre-encoded as a looping animation (APNG/GIF) and sent live
    through the progress preview via _PreEncodedPreviewImage — the server would
    otherwise encode a single still PIL frame itself. Without the buffer, a
    single 128px JPEG thumbnail from the event's mid frame is sent. Registering
    this handler also enables the engine-side preview fetch. ``total_renders``
    > 1 (outer windowing) labels the bars ``[win i/N]``. Ordinary handler
    exceptions are swallowed — a broken UI hook must never crash the render
    thread. ComfyUI's interrupt (InterruptProcessingException, raised by
    throw_exception_if_processing_interrupted at each engine event) is a
    BaseException: it propagates to the binding callback, which calls
    tela_cancel and re-raises it on the render thread.
    """
    pbar = ProgressBar(max(1, int(total_steps)))
    console = _ConsoleProgress(total_renders=total_renders)

    def handler(ev: dict) -> None:
        # Check every engine event (not just throttled ProgressBar updates) so
        # an interrupt cancels the run before more preview work is done.
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()
        try:
            stage = ev.get("stage")
            steps = int(ev.get("steps") or total_steps or 1)
            blocks = int(ev.get("blocks") or 0)
            step = int(ev.get("step") or 0)
            total = max(1, steps * blocks) if blocks > 0 else max(1, steps)
            if stage == STAGE_SAMPLE_START:
                if steps > 0:
                    pbar.update_absolute(0, total)
                console.start(steps)
            elif stage == STAGE_ENCODE_DONE:
                if steps > 0:
                    pbar.update_absolute(0, total)
            elif stage == STAGE_BLOCK:
                value = step * blocks + int(ev.get("block") or 0)
                pbar.update_absolute(min(value, total), total)
            elif stage == STAGE_STEP_X0:
                preview = None
                # Preferred: live animation from the engine's full frame buffer
                # (valid only during this callback; copy + downscale now). An
                # older tela.dll without the symbol falls back to the still.
                if engine is not None:
                    try:
                        frames, fps = engine.get_preview_frames()
                        if frames is not None and len(frames):
                            fmt, data = _preview_animation(_downscale_preview_frames(frames), fps)
                            preview = (fmt, _PreEncodedPreviewImage(data), None)
                    except Exception:
                        preview = None
                if preview is None:
                    rgb = ev.get("preview_rgb")
                    if rgb is not None:
                        try:
                            img = Image.fromarray(np.ascontiguousarray(rgb))
                            # Engine previews arrive at full decode resolution; cap the
                            # longest side to the thumbnail size before encoding.
                            if max(img.size) > 128:
                                scale = 128.0 / max(img.size)
                                img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
                            preview = ("JPEG", img, 128)
                        except Exception:
                            preview = None
                value = (step + 1) * blocks if blocks > 0 else step + 1
                pbar.update_absolute(min(value, total), total, preview)
                console.step(step + 1, steps)
            elif stage == STAGE_DECODE_DONE:
                pbar.update_absolute(total, total)
            elif stage == STAGE_DONE:
                pbar.update_absolute(total, total)
                console.summary(ev)
        except Exception:
            pass

    handler.console = console
    handler.close = console.close
    return handler


# --------------------------------------------------------------------------- #
# shared AV-latent repack (tela outputs -> ComfyUI MiniMaxH3AV nested latent)
# --------------------------------------------------------------------------- #
def build_av_latent(outputs, width: int, height: int, engine) -> dict:
    """Repack tela's video latent + audio latent into ComfyUI's MiniMaxH3AV nested latent."""
    if not outputs.latent or outputs.latent_floats == 0:
        raise TelaError("Tela returned no video latent (is decode=off set and the run successful?).")
    latent_h = height // SPATIAL_DOWNSCALE
    latent_w = width // SPATIAL_DOWNSCALE
    per_frame = LATENT_CH * latent_h * latent_w
    if per_frame <= 0 or outputs.latent_floats % per_frame != 0:
        raise TelaError(f"cannot infer video latent grid from {outputs.latent_floats} floats at {width}x{height}")
    latent_t = outputs.latent_floats // per_frame
    video_np = (tela_binding.c_float * outputs.latent_floats).from_address(outputs.latent)
    video = torch.from_numpy(np.array(video_np, dtype=np.float32)).reshape(LATENT_CH, latent_t, latent_h, latent_w)
    video = video.unsqueeze(0)  # [1, 24, T, H, W]

    audio = None
    audio_np, _ = engine.get_audio_latent()
    if audio_np is not None:
        audio = torch.from_numpy(audio_np)
        if audio.ndim == 3:            # [32, 2, T_a]
            audio = audio.unsqueeze(0)
        audio = audio.to(torch.float32)
    if audio is None:
        frame_count = sum(FRAMES_PER_TOKEN[i % len(FRAMES_PER_TOKEN)] for i in range(latent_t))
        audio_t = round(frame_count * AUDIO_FRAME_RESCALE)
        audio = torch.zeros(1, AUDIO_CH, AUDIO_STREAMS, audio_t, dtype=torch.float32)

    return {"samples": NestedTensor((video, audio))}


def _comfy_models_root() -> str:
    """ComfyUI's models root (parent of diffusion_models/), for Tela's models= option.

    Returns "" when COMFYUI_MODELS/TELA_MODELS is set (Tela finds roots itself
    and keeps its HF-cache fallback) or when no diffusion_models dir is known.
    """
    if os.environ.get("COMFYUI_MODELS", "").strip() or os.environ.get("TELA_MODELS", "").strip():
        return ""
    try:
        dirs = folder_paths.get_folder_paths("diffusion_models")
    except Exception:
        return ""
    for d in dirs or []:
        p = Path(d)
        if p.name == "diffusion_models" and p.is_dir():
            return str(p.parent)
    return ""


_PREQUANT_CACHE: dict[str, tuple[int, int, bool]] = {}


def _checkpoint_is_prequantized(path: str) -> bool:
    """True if the checkpoint file holds pre-quantized (W4A4/NVFP4) block tensors.

    The engine rejects fold-LoRAs on such self-contained checkpoints
    (validate_quantized_checkpoint in dit_weights.cpp): they must be applied as
    ``:branch`` instead. Mirrors the engine's own probe (detect_block_prefix):
    ``blocks.0.attn.qkv_proj.q_weight`` for W4A4, and ``.weight`` +
    ``.weight_scale`` + ``.weight_scale_2`` for NVFP4, tried under both
    ``model.diffusion_model.`` and the bare root. Only the safetensors header
    is read, so the check is fast.
    """
    if not path:
        return False
    try:
        p = Path(path)
        if not p.is_file():
            return False
        stat = p.stat()
        cached = _PREQUANT_CACHE.get(path)
        if cached and cached[0] == int(stat.st_mtime_ns) and cached[1] == stat.st_size:
            return cached[2]
        result = False
        with p.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if 0 < n <= 128 * 1024 * 1024:
                header = json.loads(f.read(n))
                for root in ("model.diffusion_model.", ""):
                    probe = root + "blocks.0.attn.qkv_proj"
                    if probe + ".q_weight" in header:
                        result = True
                        break
                    if probe + ".weight" in header and probe + ".weight_scale" in header \
                            and probe + ".weight_scale_2" in header:
                        result = True
                        break
        _PREQUANT_CACHE[path] = (int(stat.st_mtime_ns), stat.st_size, result)
        return result
    except Exception:
        return False


def _options_from_config(config: dict, steps: int) -> list[str]:
    """Assemble the tela_open/tela_set option list for a sampler run.

    ``reset=on`` goes first: tela_set merges options into the previous run's
    set (engine.cpp parse_with_auto_preset), so a toggle such as
    step-cache=off or an emptied LoRA stack would otherwise silently inherit
    the last run's values. Resetting makes every run self-contained.

    Unless the user set models= via extra_options (or env roots are in play),
    ComfyUI's own models root is passed automatically so Tela resolves the
    text encoder / VAEs / LoRAs / checkpoints under ComfyUI's folders without
    requiring COMFYUI_MODELS/TELA_MODELS env vars.

    On a pre-quantized (W4A4/NVFP4) checkpoint every LoRA gets the ``:branch``
    suffix — fold is rejected there by the engine.
    """
    opts: list[str] = ["reset=on"]
    ckpt = (config.get("checkpoint") or "").strip()
    if ckpt:
        opts.append(f"checkpoint={ckpt}")
    opts.extend(config.get("options") or [])
    if not any(o.startswith("models=") for o in opts):
        root = _comfy_models_root()
        if root:
            opts.append(f"models={root}")
    branch = ":branch" if _checkpoint_is_prequantized(ckpt) else ""
    for lora in config.get("loras") or []:
        # Prefer the resolved full path (set by the LoRA Stack) so subfolder loras
        # resolve; fall back to the bare name for hand-built configs.
        spec = (lora.get("path") or "").strip() or (lora.get("name") or "").strip()
        if spec:
            opts.append(f"lora={spec}:{'%g' % float(lora.get('strength', 1.0))}{branch}")
    opts.append(f"steps={int(steps)}")
    opts.append("decode=off")
    return opts


def _parse_manual_sigmas(text: str) -> torch.Tensor:
    """Parse a manual sigma list: floats separated by commas and/or whitespace."""
    values = []
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        try:
            values.append(float(tok))
        except ValueError as exc:
            raise TelaError(f"cannot parse sigma {tok!r} in manual sigmas") from exc
    if len(values) < 2:
        raise TelaError("manual sigmas need at least 2 values (e.g. '1.0,0.9,0.5,0.0')")
    return torch.tensor(values, dtype=torch.float32)


def _scheduler_names() -> list[str]:
    """ComfyUI's scheduler list (mirrors BasicScheduler). 'manual' is a separate toggle."""
    try:
        import comfy.samplers
        return list(comfy.samplers.SCHEDULER_NAMES)
    except Exception:
        return ["simple", "normal", "karras", "exponential", "ddim_uniform", "beta", "sgm_uniform", "linear_quadratic"]


def _scheduler_sigmas(scheduler: str, steps: int, shift: float, denoise: float = 1.0) -> torch.Tensor:
    """Build the sigma schedule with ComfyUI's own scheduler on the H3 AV flow grid.

    Uses comfy.samplers.calculate_sigmas over a ModelSamplingAV configured with the
    H3 video shift — identical to BasicScheduler, so the schedule matches ComfyUI's
    native H3 sampling. Denoise mirrors KSampler.set_steps: denoise >= 0.9999 -> full
    schedule; otherwise new_steps = steps/denoise and the tail (steps+1 sigmas) is kept,
    so the schedule runs from ~denoise down to 0.
    """
    import comfy.model_sampling
    import comfy.samplers
    ms = comfy.model_sampling.ModelSamplingAV()
    ms.set_parameters(shift=float(shift), audio_shift=float(shift) / 4.0, timesteps=1000, multiplier=1000)
    denoise = float(denoise)
    if denoise >= 0.9999:
        sig = comfy.samplers.calculate_sigmas(ms, scheduler, int(steps))
    elif denoise <= 0.0:
        sig = torch.zeros(0, dtype=torch.float32)
    else:
        new_steps = max(1, int(steps / denoise))
        sig = comfy.samplers.calculate_sigmas(ms, scheduler, new_steps)
        sig = sig[-(int(steps) + 1):]
    return sig.to(torch.float32)


def _diffusion_model_options() -> list[str]:
    try:
        return folder_paths.get_filename_list("diffusion_models")
    except Exception:
        return []


def _basis_cache_dir() -> str:
    """Where AdaLN basis / ported LoRA caches live (models/h3_adaln, temp fallback)."""
    try:
        d = os.path.join(folder_paths.models_dir, "h3_adaln")
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        import tempfile
        return os.path.join(tempfile.gettempdir(), "tela_h3_adaln")


# --------------------------------------------------------------------------- #
# Tela H3 2K IC Refiner Encode — the OBVPM 2K IC Refiner Encode face for the
# IC upscale refine. Plain CLIP / VAE inputs, so the node works directly with
# this pack's sampler and LoRA stack; the layout input is optional.
# --------------------------------------------------------------------------- #
OBVPM_JOINT_TYPE = "OBVPM_H3_JOINT"   # obvpm wiretypes.JOINT (mirrored, no import)
JOINT_COND_KEY = "obvpm_h3_joint"     # obvpm nodes_joint.COND_KEY (mirrored)


def _refiner_target_size(video_shape, megapixels):
    """(size, target_w_px, target_h_px, draft_w_px, draft_h_px, scale) for a draft
    video latent [B, C, T, H, W]: megapixel budget at the draft's aspect, sides
    rounded to the 32px canvas multiple (2.0 MP at 16:9 = 1920x1088)."""
    draft_w_px, draft_h_px = int(video_shape[4]) * 16, int(video_shape[3]) * 16
    scale = math.sqrt((float(megapixels) * 1024 * 1024) / (draft_w_px * draft_h_px))
    target_w_px = max(32, round(draft_w_px * scale / 32) * 32)
    target_h_px = max(32, round(draft_h_px * scale / 32) * 32)
    size = (int(video_shape[2]), target_h_px // 16, target_w_px // 16)
    return size, target_w_px, target_h_px, draft_w_px, draft_h_px, scale


def _frame_at_latent(k):
    """First pixel frame of latent step k (obvpm frames.FRAME_PER_TOKEN ladder)."""
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, len(FRAMES_PER_TOKEN))
    return full * sum(FRAMES_PER_TOKEN) + sum(FRAMES_PER_TOKEN[:rem])


def _decode_sampled_frames(vae, latent, every_px=12, chunk_steps=20):
    """Decode a draft video latent to presentation frames at 2 fps (every
    `every_px` pixel frames at 24 fps), like core's reference presentation.

    The H3 video VAE already tiles temporally inside a single decode() call
    (and streams finished chunk frames into a CPU output buffer), so decoding
    the whole latent in ONE call loads the model once and keeps global frame
    timestamps aligned.  The old per-20-step decode loop reloaded the 4.85 GB
    VAE for every chunk and sampled frames on shifted (non-global) grids.
    Returns [N, H, W, 3] f32 CPU at pixel frames 0, every_px, 2*every_px, ...
    """
    total_steps = int(latent.shape[2])
    h_px = int(latent.shape[3]) * 16
    w_px = int(latent.shape[4]) * 16
    if total_steps == 0:
        return torch.empty((0, h_px, w_px, 3))
    dec = vae.decode(latent)
    if dec.ndim == 5 and dec.shape[1] == 3 and dec.shape[3] == h_px and dec.shape[4] == w_px:
        seq = dec[0].permute(1, 2, 3, 0)            # [Tpx, H, W, 3]
    elif dec.ndim == 5 and dec.shape[-1] == 3 and dec.shape[2] == h_px and dec.shape[3] == w_px:
        seq = dec[0]                                # [Tpx, H, W, 3]
    elif dec.ndim == 4 and dec.shape[0] == 3 and dec.shape[2] == h_px and dec.shape[3] == w_px:
        seq = dec.permute(1, 2, 3, 0)
    elif dec.ndim == 4 and dec.shape[-1] == 3 and dec.shape[1] == h_px and dec.shape[2] == w_px:
        seq = dec
    else:
        raise TelaError(
            f"unexpected VAE decode shape {tuple(dec.shape)} (expected [1, 3, T, {h_px}, {w_px}] "
            f"or [1, T, {h_px}, {w_px}, 3])")
    frames = []
    for px in range(0, int(seq.shape[0]), int(every_px)):
        frames.append(seq[px].detach().cpu().float())
    del dec, seq
    if not frames:
        return torch.empty((0, h_px, w_px, 3))
    return torch.stack(frames)


def _resolve_presentation_video(path):
    raw = str(path or "").strip().strip('"')
    if not raw:
        return ""
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    roots = []
    try:
        import folder_paths
        for fn in ("get_output_directory", "get_input_directory"):
            try:
                roots.append(os.path.abspath(getattr(folder_paths, fn)()))
            except Exception:
                pass
    except Exception:
        pass
    if not roots:
        roots = [os.path.abspath("output"), os.path.abspath("input")]
    cands = []
    p = raw.replace("\\", "/").lstrip("/")
    for root in roots:
        cands.append(os.path.join(root, p.replace("/", os.sep)))
    cands.append(os.path.abspath(raw))
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return ""


def _presentation_frames_from_video(path, h_px, w_px, every_px=12, fps=24.0):
    """Read 2 fps presentation frames from an existing base MP4 (no VAE decode).

    The Studio workflow already decodes base takes to base_final.mp4; reusing
    those pixels for the IC text presentation avoids a full draft VAE decode
    (minutes on 8 GB cards).  Returns [N, H, W, 3] f32 CPU or raises ValueError
    so the caller can fall back to the latent VAE path.
    """
    import av
    import numpy as np
    abs_path = _resolve_presentation_video(path)
    if not abs_path:
        raise ValueError("video file not found: %r" % (path,))
    frames = []
    with av.open(abs_path) as container:
        if not container.streams.video:
            raise ValueError("video has no video stream: %s" % abs_path)
        stream = container.streams.video[0]
        try:
            src_fps = float(stream.average_rate or fps)
        except Exception:
            src_fps = float(fps)
        if abs(src_fps - float(fps)) <= 0.05:
            for i, frame in enumerate(container.decode(stream)):
                if i % int(every_px):
                    continue
                arr = frame.to_ndarray(format="rgb24")
                frames.append(torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0)
        else:
            count = 0
            next_t = 0.0
            for frame in container.decode(stream):
                t = float(frame.time) if frame.time is not None else count / max(src_fps, 1e-6)
                if t + 1e-4 < next_t:
                    continue
                arr = frame.to_ndarray(format="rgb24")
                frames.append(torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0)
                count += 1
                next_t = count / 2.0
    if not frames:
        raise ValueError("video has no decodable frames: %s" % abs_path)
    ten = torch.stack(frames)
    if tuple(int(x) for x in ten.shape[1:3]) != (int(h_px), int(w_px)):
        raise ValueError("video size %dx%d != draft %dx%d" % (
            int(ten.shape[2]), int(ten.shape[1]), int(w_px), int(h_px)))
    return ten


def _release_comfy_models():
    """Unload ComfyUI-managed GPU models + allocator cache between heavy stages.

    The 2K IC refiner runs a VAE decode, a 32B text encode (Qwen3-VL) and the
    latent upscaler in one node. On 8 GB cards those must not be co-resident:
    unload after each stage so the text encoder gets the GPU to itself.
    """
    try:
        import gc
        import comfy.model_management as mm
        try:
            mm.unload_all_models()
        except Exception:
            pass
        try:
            mm.soft_empty_cache()
        except Exception:
            pass
        gc.collect()
    except Exception:
        pass
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.synchronize()
            _torch.cuda.empty_cache()
    except Exception:
        pass


def _derive_owners(spans, total: int) -> list:
    """One owner clip index per latent step, from spans alone (fallback when a
    layout carries no owner_steps): the first span covering a step owns it;
    steps no span covers stay -1. Spans are clamped to [0, total)."""
    total = max(0, int(total))
    owners = [-1] * total
    for j, span in enumerate(spans or ()):
        cs, ce = max(0, int(span[0])), min(int(span[0]) + int(span[1]), total)
        for t in range(cs, max(cs, ce)):
            if owners[t] < 0:
                owners[t] = j
    return owners


def _refmod_block_tokens(block):
    """Reference tokens a block costs per sampling step (Fantastic formula)."""
    kind = block.get("kind")
    if kind == "audio":
        return 2 * int(block.get("ref_audio_t") or 0)
    t = 1 if kind == "image" else int(block.get("latent_t") or 1)
    h = int(block.get("latent_h") or 0)
    w = int(block.get("latent_w") or 0)
    return t * (h // 2) * (w // 2)


def _refmod_blocks(mods):
    """(blocks, total_tokens) for an H3_REF_MODS bundle; ([], 0) when absent.
    Duck-typed: a list of (mod, strength) pairs whose mods expose
    ref_block(strength); ready-made dict blocks pass through."""
    if not mods:
        return [], 0
    if not isinstance(mods, (list, tuple)):
        raise TelaError("RefMods input is not a bundle (expected a list of (mod, strength) pairs).")
    blocks = []
    for i, entry in enumerate(mods):
        if isinstance(entry, dict):
            block = entry
        else:
            try:
                mod, strength = entry
            except (TypeError, ValueError):
                raise TelaError(f"RefMod bundle entry {i + 1} is not a (mod, strength) pair.")
            if not hasattr(mod, "ref_block"):
                raise TelaError(
                    f"RefMod bundle entry {i + 1} ({type(mod).__name__}) has no ref_block(); "
                    "it did not come from a MiniMax H3 RefMod pack.")
            try:
                strength = float(strength)
            except (TypeError, ValueError):
                raise TelaError(f"RefMod bundle entry {i + 1} has a non-numeric strength.")
            block = mod.ref_block(strength)
        if block is None:
            continue
        if not isinstance(block, dict) or "kind" not in block:
            raise TelaError(f"RefMod bundle entry {i + 1} produced an invalid reference block.")
        blocks.append(block)
    return blocks, sum(_refmod_block_tokens(b) for b in blocks)


class TelaH3RefinerEncode(io.ComfyNode):
    """Upscale + per-clip in-context reference conditioning for the OBVPM IC refine."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3RefinerEncode",
            display_name="Tela H3 2K IC Refiner Encode",
            category=CATEGORY,
            description=(
                "Upscales the joint latent to a megapixel budget (at the draft's own "
                "aspect) and packs one ready conditioning for the in-context (IC) refine: each "
                "timeline clip contributes its own slice of the upscaled latent as an in-context "
                "reference block, and the obvpm joint table rides on the conditioning so the Tela "
                "sampler refines every window under the clip that owns it. The layout input is "
                "optional: without it the whole latent is refined as a single clip (plain "
                "single-pass IC refine). Feed the latent to the sampler and the layout onward; "
                "the IC LoRA (Open-H3-Regenerate-2K-IC) regenerates each segment from its draft "
                "reference. The prompt field (empty by default = draft-only refine) is encoded "
                "together with the draft presentation, so the node also serves text-guided IC "
                "LoRAs."
            ),
            inputs=[
                io.Latent.Input("latent",
                                tooltip="Joint AV latent from H3 Join Latents (video + audio), or any H3 AV latent. This is the draft being refined."),
                io.Custom(OBVPM_JOINT_TYPE).Input("layout", optional=True,
                                tooltip="Optional: layout from H3 Join Latents (clip spans in latent steps) for per-clip split conditioning. Leave unconnected to refine the whole latent as one clip."),
                io.LatentUpscaleModel.Input("upscale_model", optional=True,
                                tooltip="Optional when the megapixel budget already matches the draft size (skipped); otherwise the latent upscale model for the refine pass (e.g. from LatentUpscaleModelLoader)."),
                io.Float.Input("megapixels", default=2.0, min=0.1, max=16.0, step=0.01,
                                tooltip="Target size as a total-pixel budget: 1 MP = 1024x1024. The draft's aspect is preserved; sides round to the 32px canvas grid (2.0 MP at 16:9 = 1920x1088)."),
                io.Boolean.Input("debug", default=False,
                                tooltip="Verbose [debug] console logging: upscale stage, layout spans/owners, per-clip reference slices."),
                io.Custom("H3_REF_MODS").Input("mods", optional=True,
                                tooltip="RefMod bundle (Fantastic MiniMax H3 RefMod Stack). Optional: blocks are appended to every clip's conditioning minimax_refs next to its draft reference. Leave unconnected for plain draft-conditioned refine."),
                io.Clip.Input("clip",
                                tooltip="Text encoder (CLIPLoader, qwen3vl). Encodes the prompt field (empty = draft-only) together with the draft presentation (2 fps frames + audio label)."),
                io.Vae.Input("video_vae",
                                tooltip="Video VAE for decoding the draft presentation frames shown to the text encoder."),
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True,
                                tooltip="Prompt encoded together with the draft presentation (2 fps frames + audio label). Empty = draft-only IC refine (original behavior). Use for text-guided IC LoRAs."),
            ],
            outputs=[
                io.Conditioning.Output("conditioning",
                                tooltip="Ready per-clip IC conditioning with the joint table attached (first clip's refs also ride on top for compatibility)."),
                io.Latent.Output("latent",
                                tooltip="Upscaled joint AV latent (audio passthrough)."),
                io.Custom(OBVPM_JOINT_TYPE).Output("layout",
                                tooltip="The layout, unchanged (spans are in latent steps; the upscale is spatial). None when no layout was wired in."),
            ],
        )

    @classmethod
    def execute(cls, latent, layout=None, upscale_model=None, megapixels=2.0, debug=False, mods=None,
                clip=None, video_vae=None, prompt="", presentation_frames=None,
                presentation_video=None, cond_windows=None):
        import comfy.model_management
        import comfy.nested_tensor

        def _dbg(fmt, *args):
            if debug:
                _say("refiner [debug] " + (fmt % args if args else fmt))

        if latent is None:
            raise TelaError("TelaH3RefinerEncode: latent disconnected "
                            "(upstream node muted/bypassed?). Connect the draft latent.")
        if clip is None:
            raise TelaError("TelaH3RefinerEncode: no CLIP connected (needed to encode the prompt).")
        warnings = []

        mp = float(megapixels or 0.0)
        if mp <= 0:
            raise TelaError("TelaH3RefinerEncode: megapixels must be positive.")

        latents = latent["samples"]
        nested = getattr(latents, "is_nested", False)
        video = latents.tensors[0] if nested else latents   # DRAFT video latent (pre-upscale)
        audio = latents.tensors[1] if nested else None
        dtype = video.dtype
        total_steps = int(video.shape[2])
        audio_t = int(audio.shape[-1]) if audio is not None else 0
        _dbg("input: nested=%s video=%s %s audio=%s", nested, tuple(video.shape), dtype,
             tuple(audio.shape) if audio is not None else None)

        # ---- 1) target size from the megapixel budget (draft aspect preserved) ----
        size, target_w_px, target_h_px, draft_w_px, draft_h_px, scale = \
            _refiner_target_size(video.shape, mp)
        _dbg("target: %.2f MP draft %dx%d px scale=%.4f -> %dx%d px (%.2f MP) latent size=%s",
             mp, draft_w_px, draft_h_px, scale, target_w_px, target_h_px,
             target_w_px * target_h_px / (1024 * 1024), size)
        if target_w_px * target_h_px < draft_w_px * draft_h_px:
            warnings.append(f"target {target_w_px}x{target_h_px} is smaller than the draft "
                            f"{draft_w_px}x{draft_h_px} (downscale, not upscale)")
        # ---- 2) layout spans (clips -> [start, length] in latent steps) ----
        # No layout wired: refine the whole latent as one clip (single-pass IC).
        layout_out = layout
        if layout is None:
            layout = {"steps": [[0, total_steps]],
                      "clips": ["clip 0"],
                      "owner_steps": [0] * total_steps,
                      "wrap_tie": None}
        steps = [[int(s), int(n)] for s, n in (layout.get("steps") or [])]
        clips = list(layout.get("clips") or [])
        if not steps:
            raise TelaError("TelaH3RefinerEncode: the layout carries no clip steps.")
        owners = [int(o) for o in (layout.get("owner_steps") or [])]
        if len(owners) != total_steps:
            warnings.append(f"owners length {len(owners)} != latent T {total_steps} (derived from spans)")
            owners = _derive_owners(steps, total_steps)
        if len(clips) != len(steps):
            warnings.append(f"layout clips={len(clips)} != steps={len(steps)}")
        _covered = set()
        for _s, _n in steps:
            _covered.update(range(max(0, _s), min(_s + _n, total_steps)))
        if len(_covered) < total_steps:
            warnings.append(f"spans cover {len(_covered)}/{total_steps} latent steps "
                            "(uncovered steps get no clip reference)")
        for w in warnings:
            _say(f"refiner warn: {w}")

        _dbg("layout: clips=%s steps=%s owners unowned=%d", clips, steps,
             sum(1 for o in owners if o < 0))

        refmod_blocks, refmod_tokens = _refmod_blocks(mods)
        _dbg("mods: %d block(s), ~%d tokens", len(refmod_blocks), refmod_tokens)

        # ---- 3) presentation chunks: one video presentation per clip ----
        # The IC LoRA is trained on short draft-presentation clips.  A long
        # Studio extend chain must not be encoded as one 855-frame / 71-frame
        # 2 fps Qwen prompt (that was minutes of VAE + 32B encode).  Decode the
        # draft presentation once, then slice it into the layout's clip spans
        # BEFORE generating any conditions.
        every_px = 12
        total_px = _frame_at_latent(total_steps)
        h_px = int(video.shape[3]) * 16
        w_px = int(video.shape[4]) * 16
        expected_frames = len(range(0, total_px, every_px)) if total_px > 0 else 0
        sampled = None
        pres_source = "latent-vae"
        if presentation_frames is not None:
            try:
                pf = presentation_frames
                if not torch.is_tensor(pf) or pf.ndim != 4 or int(pf.shape[-1]) != 3:
                    raise ValueError("bad presentation_frames shape %s" % (getattr(pf, "shape", None),))
                if tuple(int(x) for x in pf.shape[1:3]) != (h_px, w_px):
                    raise ValueError("presentation_frames size %dx%d != draft %dx%d" % (
                        int(pf.shape[2]), int(pf.shape[1]), w_px, h_px))
                if expected_frames and int(pf.shape[0]) != expected_frames:
                    raise ValueError("presentation_frames has %d frame(s), expected %d" % (
                        int(pf.shape[0]), expected_frames))
                sampled = pf.detach().to(device="cpu", dtype=torch.float32)
                pres_source = "precomputed"
            except Exception as exc:
                _say(f"refiner presentation: precomputed frames ignored ({exc}); decoding latent")
                sampled = None
        if sampled is None and presentation_video:
            try:
                layout_dict = layout if isinstance(layout, dict) else {}
                crop_info = layout_dict.get("crop")
                if isinstance(crop_info, dict):
                    cf = crop_info.get("frames") or []
                    if len(cf) != 2 or int(cf[0]) != 0 or int(cf[1]) != total_px:
                        raise ValueError("layout crop %s is not the full video" % (cf,))
                keep = layout_dict.get("keep_frames")
                if keep is not None and (len(keep) != 2 or int(keep[0]) != 0 or int(keep[1]) != total_px):
                    raise ValueError("layout keep_frames %s is not the full video" % (keep,))
                cand = _presentation_frames_from_video(
                    presentation_video, h_px, w_px, every_px=every_px)
                if int(cand.shape[0]) != expected_frames:
                    raise ValueError("video supplied %d presentation frame(s), expected %d" % (
                        int(cand.shape[0]), expected_frames))
                sampled = cand
                pres_source = "base-video"
            except Exception as exc:
                _say(f"refiner presentation: base video ignored ({exc}); decoding latent")
                sampled = None
        if sampled is None:
            if video_vae is None:
                raise TelaError("TelaH3RefinerEncode: no video VAE connected "
                                "(needed to decode the draft presentation for the text encoder).")
            sampled = _decode_sampled_frames(video_vae, video)
            pres_source = "latent-vae"
        _release_comfy_models()

        # Optional explicit per-window conditioning (Studio 2K IC): each
        # window gets its own draft reference slice and presentation frames so
        # long timelines are refined like independent short IC clips.  Without
        # it, keep the legacy per-layout-clip conditioning.
        explicit_windows = None
        if cond_windows:
            tmp = []
            for w in cond_windows:
                if isinstance(w, (list, tuple)) and len(w) >= 2:
                    ws = int(w[0])
                    wl = int(w[1])
                    if wl > 0:
                        tmp.append((ws, wl))
            if tmp:
                explicit_windows = tmp
        cond_steps = explicit_windows if explicit_windows is not None else list(steps)
        if explicit_windows is not None:
            cond_labels = ["win%d:%d+%d" % (i, int(s), int(n))
                           for i, (s, n) in enumerate(cond_steps)]
        else:
            cond_labels = [clips[i] if i < len(clips) else "clip%d" % i
                           for i in range(len(cond_steps))]

        clip_frames = []
        clip_timestamps = []
        total_pxframes = int(sampled.shape[0]) if sampled is not None else 0
        for j, (s, n) in enumerate(cond_steps):
            cs, ce = max(0, int(s)), min(int(s) + int(n), int(total_steps))
            if ce > cs and total_px > 0 and total_pxframes > 0:
                lo_px = _frame_at_latent(cs)
                hi_px = total_px if ce >= total_steps else _frame_at_latent(ce)
                k0 = max(0, (lo_px + every_px - 1) // every_px)
                k1 = max(k0, (hi_px + every_px - 1) // every_px)
                k0 = min(k0, total_pxframes)
                k1 = min(max(k0, k1), total_pxframes)
                fr = sampled[k0:k1]
            else:
                fr = sampled[0:0]
            if int(fr.shape[0]) <= 0 and total_pxframes > 0:
                # Very short clip between two 2 fps sample points: keep the
                # nearest draft frame instead of emitting a video-less cond.
                lo_px = _frame_at_latent(cs) if ce > cs else 0
                k = max(0, min(total_pxframes - 1, lo_px // every_px))
                fr = sampled[k:k + 1]
            ts = [i / 2.0 for i in range(int(fr.shape[0]))]
            clip_frames.append(fr)
            clip_timestamps.append(ts)
        _dbg("presentation: source=%s global_frames=%d clips=%s", pres_source,
             total_pxframes, [int(f.shape[0]) for f in clip_frames])

        # ---- 3a) encode each clip presentation separately (chunked IC cond) ----
        clip_encoded = []
        for j, (s, n) in enumerate(cond_steps):
            items = []
            if audio is not None and audio_t:
                items.append({"type": "audio"})
            fr = clip_frames[j]
            nf = int(fr.shape[0])
            if nf:
                items.append({"type": "video", "data": fr,
                              "timestamps": clip_timestamps[j]})
            _say(f"refiner {'window' if explicit_windows is not None else 'clip'} "
                 f"{j + 1}/{len(cond_steps)}: presentation frames={nf} "
                 f"({cond_labels[j]}) source={pres_source}")
            tokens = clip.tokenize(prompt or "", minimax_ref_items=items)
            enc = clip.encode_from_tokens_scheduled(tokens)
            if not enc:
                raise TelaError("TelaH3RefinerEncode: text encoder returned no conditioning "
                                "for clip %d" % j)
            c_text, c_meta = enc[0]
            clip_encoded.append((c_text, dict(c_meta) if isinstance(c_meta, dict) else {}))
            del tokens, enc
        del sampled
        _release_comfy_models()

        # ---- 3b) upscale the draft latent AFTER the text encoder is released ----
        target = video
        if size != tuple(int(x) for x in video.shape[2:]):
            if upscale_model is None:
                raise TelaError("TelaH3RefinerEncode: upscale_model is disconnected "
                                "(upstream loader muted/bypassed?) but the target size differs "
                                "from the draft.")
            _dbg("upscale: running latent upscale %s -> %s", tuple(video.shape), size)
            comfy.model_management.load_models_gpu(
                [upscale_model],
                memory_required=upscale_model.model.memory_required(video.shape, size))
            upscaled = upscale_model.model(
                video.to(device=upscale_model.load_device, dtype=upscale_model.model_dtype()), size)
            target = upscaled.to(device=comfy.model_management.intermediate_device(), dtype=dtype)
            del upscaled
            _release_comfy_models()
            _dbg("upscale: done -> %s %s", tuple(target.shape), target.dtype)
        else:
            _dbg("upscale: skipped (already at target size)")
        out_latent = latent.copy()
        out_latent["samples"] = (comfy.nested_tensor.NestedTensor((target, audio))
                                 if nested else target)
        out_latent.pop("noise_mask", None)

        # ---- 4) in-context reference blocks (each cond's DRAFT slice) ----
        # Official Open-H3 2K IC condition: the DiT reference is the draft
        # (pre-upscale) latent, while the target is the upscaled latent.  Using
        # the upscaled 2K slice here quadrupled reference rows (~147k tokens vs
        # ~37k) and pushed the Tela renderer to ~9.5 GiB peak on an 8 GB card.
        conds = []
        for j, (s, n) in enumerate(cond_steps):
            cs, ce = max(0, s), min(s + n, total_steps)
            seg = video[:, :, cs:ce] if ce > cs else video[:, :, 0:0]
            _dbg("%s %d %s raw[%d:%d] clamped[%d:%d] draft-ref T/H/W=%d/%d/%d",
                 "window" if explicit_windows is not None else "clip", j,
                 cond_labels[j], s, s + n, cs, ce,
                 seg.shape[2], seg.shape[3], seg.shape[4])
            ref = {"kind": "video",
                   "latent": seg,
                   "latent_t": int(seg.shape[2]),
                   "latent_h": int(seg.shape[3]),
                   "latent_w": int(seg.shape[4]),
                   "ref_audio_t": 0,
                   "audio_latent": None}
            refs = [ref]
            if audio is not None and audio_t and total_steps:
                a_cs = round(cs * audio_t / total_steps)
                a_ce = round(ce * audio_t / total_steps)
                if a_ce > a_cs:
                    aseg = audio[:, :, :, a_cs:a_ce]
                    refs.append({"kind": "audio", "ref_audio_t": int(aseg.shape[-1]),
                                 "audio_latent": aseg})
            refs += refmod_blocks
            c_text, c_meta = clip_encoded[j] if j < len(clip_encoded) else clip_encoded[-1]
            meta = dict(c_meta)
            meta["minimax_refs"] = refs
            conds.append([[c_text, meta]])

        # ---- 5) joint table (obvpm COND_KEY) on the output conditioning ----
        if explicit_windows is not None:
            win_list = [[int(s), int(n), i] for i, (s, n) in enumerate(cond_steps)]
            win_owners = [0] * int(total_steps)
            for i, (s, n) in enumerate(cond_steps):
                for t in range(max(0, int(s)), min(int(total_steps), int(s) + int(n))):
                    if t < len(win_owners):
                        win_owners[t] = i
            table = {"clips": cond_labels,
                     "spans": [[int(s), int(n)] for s, n in cond_steps],
                     "conds": conds,
                     "owners": win_owners,
                     "windows": win_list,
                     "wrap_tie": layout.get("wrap_tie")}
        else:
            table = {"clips": cond_labels,
                     "spans": steps,
                     "conds": conds,
                     "owners": owners,
                     "wrap_tie": layout.get("wrap_tie")}
        top_text, top_meta_src = clip_encoded[0] if clip_encoded else ("", {})
        top_meta = dict(top_meta_src)
        top_meta[JOINT_COND_KEY] = table
        if conds:
            top_meta["minimax_refs"] = conds[0][0][1].get("minimax_refs") or []
        out = [[top_text, top_meta]]

        _say(f"refiner encode: {len(cond_steps)} "
             f"{'window' if explicit_windows is not None else 'clip'}(s) "
             f"{draft_w_px}x{draft_h_px} -> "
             f"{target_w_px}x{target_h_px} px | {total_steps} steps | table conds={len(conds)} "
             f"| presentation={pres_source} global_frames={total_pxframes} "
             f"| per-cond={[int(f.shape[0]) for f in clip_frames]}")
        return io.NodeOutput(out, out_latent, layout_out)


# --------------------------------------------------------------------------- #
# 1) Tela H3 Load Diffusion — checkpoint + optimisation config
# --------------------------------------------------------------------------- #
class TelaH3LoadDiffusion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3LoadDiffusion",
            display_name="Tela H3 Load Diffusion",
            category=CATEGORY,
            description=(
                "Tela diffusion-model loader/config: pick the checkpoint from your "
                "diffusion_models folder (same dropdown as Load Diffusion Model) plus engine "
                "optimisation options. quant_norm / attn_gate / mlp_gate / pdl are automatic "
                "engine fusions (no options exist for them)."
            ),
            inputs=[
                io.Combo.Input(
                    "checkpoint",
                    options=_diffusion_model_options(),
                    default="",
                    tooltip="Checkpoint under models/diffusion_models (dropdown, like Load Diffusion Model). "
                            "Leave empty to auto-resolve from a connected model hint / family.",
                ),
                io.Model.Input("model", optional=True, tooltip="Optional: a loaded diffusion model used as a checkpoint hint when the dropdown is empty."),
                io.Combo.Input("quant", options=["dit=int8", "dit=w4a8", "dit=w4a4", "dit=nvfp4", "dit=bf16"], default="dit=int8",
                               tooltip="DiT weight precision (quant=dit=...). Pre-quantized self-contained INT4 checkpoints need dit=w4a8 or dit=w4a4 (dit=nvfp4 for NVFP4 files); LoRAs on them are applied as :branch automatically."),
                io.Combo.Input("text_quant", options=["int8", "bf16", "int4", "auto"], default="int8", tooltip="Text encoder precision (quant=text=...)."),
                io.Combo.Input("spark", options=["off", "on"], default="on", tooltip="Spark-H3 sparse attention."),
                io.Float.Input("spark_topk", default=0.2, min=0.01, max=0.99, step=0.01, tooltip="Spark top-k fraction (only when spark is on)."),
                io.Float.Input("spark_warmup", default=0.2, min=0.0, max=1.0, step=0.01, tooltip="Spark warmup fraction (only when spark is on)."),
                io.Combo.Input("spectral", options=["off", "on"], default="off", tooltip="Spectral Tracing coarse-to-fine DCT diffusion. 'on' uses the default delta; advanced schedules (e.g. fixed:<schedule>) go in extra_options on engines that support them."),
                io.Combo.Input("qkv_chunk", options=["auto", "off", "1024", "2048", "4096"], default="auto", tooltip="QKV chunk rows (multiple of 64, or auto/off)."),
                io.Combo.Input("swiglu_quant", options=["on", "off"], default="on", tooltip="Quantized SwiGLU MLP path (swiglu-quant=...)."),
                io.Combo.Input("cuda_graph", options=["off", "auto", "on"], default="off", tooltip="CUDA graph capture; off pairs with streamed blocks on small-VRAM cards."),
                io.Combo.Input("step_cache", options=["off", "reuse", "tea", "taylor", "liteca"], default="off", tooltip="Step/block reuse cache (reuse-family options via extra_options). 'liteca' needs a recent tela.dll — older builds reject it."),
                io.String.Input("vram_budget", default="", tooltip="e.g. 3gb / 8gb / 3.6 (bare number = GiB); empty = engine default."),
                io.String.Input("extra_options", default="", tooltip="Raw Tela options, space-separated key=value (e.g. reuse-blocks=4 attn=fp8 window-frames=241 window-overlap=24 window-blend=pin)."),
            ],
            outputs=[io.Custom(TELA_CONFIG_TYPE).Output(display_name="tela")],
        )

    @classmethod
    def execute(
        cls,
        checkpoint: str,
        quant: str,
        text_quant: str,
        spark: str,
        spark_topk: float,
        spark_warmup: float,
        spectral: str,
        qkv_chunk: str,
        swiglu_quant: str,
        cuda_graph: str,
        step_cache: str,
        vram_budget: str,
        extra_options: str,
        model=None,
    ) -> io.NodeOutput:
        ckpt = (checkpoint or "").strip()
        if ckpt:
            # Resolve the dropdown selection to a full path so Tela uses it directly.
            try:
                ckpt = folder_paths.get_full_path_or_raise("diffusion_models", ckpt)
            except FileNotFoundError:
                raise TelaError(f"checkpoint not found under diffusion_models: {ckpt!r}")
        elif model is not None:
            ckpt = cls._resolve_checkpoint_hint(model)
        options = cls._build_options(
            quant=quant, text_quant=text_quant, spark=spark,
            spark_topk=spark_topk, spark_warmup=spark_warmup,
            spectral=spectral, qkv_chunk=qkv_chunk, swiglu_quant=swiglu_quant,
            cuda_graph=cuda_graph, step_cache=step_cache,
            vram_budget=vram_budget, extra_options=extra_options,
        )
        config = {"checkpoint": ckpt, "options": options, "loras": []}
        return io.NodeOutput(config)

    @classmethod
    def _build_options(cls, *, quant, text_quant, spark, spark_topk, spark_warmup,
                       spectral, qkv_chunk, swiglu_quant, cuda_graph, step_cache,
                       vram_budget, extra_options) -> list[str]:
        opts: list[str] = []
        opts.append(f"quant={quant}")
        opts.append(f"quant=text={text_quant}")
        opts.append(f"spark={spark}")
        if spark == "on":
            opts.append(f"spark-topk={spark_topk}")
            opts.append(f"spark-warmup={spark_warmup}")
        if spectral and spectral != "off":
            opts.append(f"spectral={spectral}")
        opts.append(f"qkv-chunk={qkv_chunk}")
        opts.append(f"swiglu-quant={swiglu_quant}")
        opts.append(f"cuda-graph={cuda_graph}")
        if step_cache and step_cache != "off":
            opts.append(f"step-cache={step_cache}")
        vb = vram_budget.strip()
        if vb:
            low = vb.lower()
            if low != "auto" and not low.endswith(("mb", "gb")):
                vb = f"{vb}gb"   # bare number = GiB (Tela wants auto / <n>mb / <n>gb)
            opts.append(f"vram-budget={vb}")
        if extra_options.strip():
            opts.extend(extra_options.split())
        return opts

    @classmethod
    def _resolve_checkpoint_hint(cls, model) -> str:
        """Best-effort checkpoint path from a ComfyUI MODEL object.

        ComfyUI stores the source file in ``cached_patcher_init`` (see
        comfy/sd.py load_diffusion_model: (loader, (unet_path, options))).
        A full path is returned so Tela can use it directly without search roots.
        """
        init = getattr(model, "cached_patcher_init", None)
        if isinstance(init, (tuple, list)) and len(init) == 2:
            args = init[1]
            if isinstance(args, (tuple, list)) and args and isinstance(args[0], (str, os.PathLike)):
                return str(args[0])
        for attr in ("model_path", "path", "filename", "checkpoint_path", "name"):
            val = getattr(model, attr, None)
            if isinstance(val, str) and val:
                return os.path.basename(val)
            cfg = getattr(model, "model_config", None)
            if cfg is not None:
                val = getattr(cfg, attr, None)
                if isinstance(val, str) and val:
                    return os.path.basename(val)
        return ""


# --------------------------------------------------------------------------- #
# 2) Tela H3 Load LoRA Stack — (file, strength, enabled) rows appended to config
# --------------------------------------------------------------------------- #
def _lora_file_options() -> list[str]:
    try:
        files = folder_paths.get_filename_list("loras")
    except Exception:
        files = []
    return files or ["none"]


def _lora_template() -> list:
    return [
        io.Combo.Input("lora_name", options=_lora_file_options(), tooltip="The name of the LoRA file to apply."),
        io.Float.Input("strength", default=1.0, min=-100.0, max=100.0, step=0.01,
                       tooltip="How strongly to apply this LoRA. 0 = off, negative inverts the effect."),
        io.Boolean.Input("enabled", default=True,
                         tooltip="Turn off to skip this LoRA without changing its file or strength."),
    ]


class TelaH3LoadLoraStack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3LoadLoraStack",
            display_name="Tela H3 Load LoRA Stack",
            category=CATEGORY,
            description=(
                "Append LoRA entries (file + strength + enabled) to a Tela config. This is the "
                "Tela equivalent of Load LoRA (Model): standard ComfyUI LoRA nodes only patch "
                "ComfyUI's weights and have no effect on the Tela engine. On curve-form "
                "(pruned) checkpoints, dense AdaLN adapters are ported automatically; on "
                "pre-quantized W4A4/NVFP4 checkpoints the sampler applies LoRAs as :branch."
            ),
            inputs=[
                io.Custom(TELA_CONFIG_TYPE).Input("tela", tooltip="Output of Tela H3 Load Diffusion / a previous LoRA Stack."),
                _DynamicGroup.Input(
                    "loras",
                    template=_lora_template(),
                    min=0,
                    max=20,
                    tooltip="Each row applies one LoRA to the model.",
                    group_name="LoRA",
                ),
            ],
            outputs=[io.Custom(TELA_CONFIG_TYPE).Output(display_name="tela")],
        )

    @classmethod
    def execute(cls, tela, loras: list[dict]) -> io.NodeOutput:
        config = dict(tela or {})
        entries = list(config.get("loras") or [])
        for row in loras or []:
            name = (row.get("lora_name") or "").strip()
            if not name or name == "none":
                continue
            if not row.get("enabled", True):
                continue
            strength = row.get("strength", 1.0)
            if strength is None or float(strength) == 0.0:
                continue
            # Resolve to a full path: Tela searches <root>/loras/<spec> non-recursively,
            # so loras in subfolders (e.g. "minimax\turbo\...") would not resolve by name.
            # An absolute spec is used as-is by Tela (parse.h resolve_model path branch).
            try:
                path = folder_paths.get_full_path_or_raise("loras", name)
            except FileNotFoundError:
                raise TelaError(f"LoRA file not found under loras: {name!r}")
            entry = {"name": name, "path": path, "strength": float(strength)}
            # Curve-form (pruned) checkpoint: dense AdaLN adapters would be skipped by the
            # engine as unmatched; port them to .diff/.diff_b in the table basis instead.
            ckpt = config.get("checkpoint") or ""
            if ckpt:
                try:
                    from .adaln_port import port_lora
                    cache = _basis_cache_dir()
                    scan = list(folder_paths.get_folder_paths("diffusion_models")) + [cache]
                    ported, report = port_lora(path, ckpt, float(strength), cache, scan)
                    if ported:
                        entry["path"] = ported
                        entry["strength"] = 1.0  # alpha/rank scale is baked into the diff
                        _say(f"adaln port: {name} -> {report}")
                except Exception as exc:
                    _say(f"adaln port skipped for {name}: {exc}")
            entries.append(entry)
        config["loras"] = entries
        return io.NodeOutput(config)


# --------------------------------------------------------------------------- #
# 3) Tela H3 Sampler — conditioning + latent -> Tela DiT -> latent
# --------------------------------------------------------------------------- #
_CONTROL_PLACEHOLDER = None


def _control_placeholder_path():
    """A tiny valid image file for the engine's required --control option.

    Tela's request mode carries the real encoded control latent in
    request.safetensors (control_latent/control_schedule), but the engine's
    option validation still requires a non-empty --control <image|video>
    value whenever --controlnet is set. The media itself is never decoded
    when inputs.request is supplied; a cached 32x32 black PNG satisfies the
    option check without touching the real control video.
    """
    global _CONTROL_PLACEHOLDER
    if _CONTROL_PLACEHOLDER and os.path.isfile(_CONTROL_PLACEHOLDER):
        return _CONTROL_PLACEHOLDER
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "tela_control_placeholder.png")
    try:
        if not os.path.isfile(path):
            from PIL import Image
            Image.new("RGB", (32, 32), (0, 0, 0)).save(path)
    except Exception:
        # Last resort: the request path never decodes control media; only the
        # option must be non-empty.
        path = os.path.join(tempfile.gettempdir(), "tela_control_placeholder")
    _CONTROL_PLACEHOLDER = path
    return path


def _split_controlnet_spec(spec):
    """Split a Tela controlnet option value into (path, (strength, start, end))."""
    text = str(spec or "").strip()
    if not text or text.lower() in ("off", "none"):
        return None
    sep = max(text.rfind("/"), text.rfind("\\"))
    start = sep + 1 if sep >= 0 else 0
    parts = text[start:].split(":")
    if not parts or not parts[0]:
        raise TelaError(f"invalid controlnet spec {spec!r}")
    path = text[:start] + parts[0]
    if len(parts) > 4:
        raise TelaError(f"invalid controlnet spec {spec!r}; wanted file[:strength[:start[:end]]]")
    vals = [1.0, 0.0, 1.0]
    for i, tok in enumerate(parts[1:4]):
        if tok.strip():
            try:
                vals[i] = float(tok)
            except ValueError as exc:
                raise TelaError(f"invalid controlnet number {tok!r} in {spec!r}") from exc
    return path, tuple(vals)


def _tela_opt_key(option):
    return str(option or "").split("=", 1)[0].strip().lower().replace("_", "-")


def _tela_opt_last(options, key):
    """Value of the last option with normalized key, or None when absent."""
    val = None
    for o in options:
        k, sep, v = str(o).partition("=")
        if k.strip().lower().replace("_", "-") == key:
            val = v.strip() if sep else ""
    return val


def _tela_drop_opts(options, keys):
    kept, dropped = [], []
    for o in options:
        (dropped if _tela_opt_key(o) in keys else kept).append(o)
    return kept, dropped


def _tela_opt_is_active(options, key):
    """True when `key` is set to something other than an off/empty sentinel."""
    val = _tela_opt_last(options, key)
    if val is None:
        return False
    return val.strip().lower() not in ("", "off", "none", "false", "0")


def _single_pass_options(options):
    """Drop context-window options and force one full-clip single-pass request.

    ControlNet and spectral reject raw window-frames in the engine and already
    refuse windowed renders themselves, so keep them free of the sentinel.
    """
    kept, _dropped = _tela_drop_opts(
        list(options), {"window-frames", "window-overlap", "window-blend", "window-rope"})
    if _tela_opt_is_active(kept, "controlnet") or _tela_opt_is_active(kept, "spectral"):
        return kept
    kept.append(f"window-frames={SINGLE_PASS_WINDOW_FRAMES}")
    return kept


def _resolve_context_mode(tela, has_multi_joint):
    """Return (ctx, ctx_mode, split_cond); single_pass overrides window planning."""
    ctx = tela.get("context_windows") if isinstance(tela, dict) else None
    ctx = ctx if isinstance(ctx, dict) else None
    ctx_mode = None
    if ctx is not None:
        ctx_mode = str(ctx.get("type") or "auto").strip().lower()
        if ctx_mode not in ("auto", "off", "comfy", "obvpm", "single_pass"):
            raise TelaError(f"Tela H3 Context Windows: unknown type {ctx_mode!r}")
        if ctx_mode == "auto":
            ctx_mode = "obvpm" if has_multi_joint else "comfy"
        elif ctx_mode == "single_pass":
            ctx_mode = "single"
    split_cond = bool(ctx.get("split_cond")) if (ctx_mode == "comfy" and ctx is not None) else False
    return ctx, ctx_mode, split_cond


def _synthesize_request(common, video_latent, audio_latent, noise_video=None, noise_audio=None):
    try:
        return synthesize_request(
            text_states=common["text_states"], tags=common["tags"],
            video_latent=video_latent, audio_latent=audio_latent,
            sigmas=common["sigma_tensor"], sampler_name=common["sampler_name"],
            seed=common["seed"], refs=common["refs"], keyframes=common["keyframes"],
            shift_video=common["video_shift"], shift_audio=common["audio_shift"],
            mask_video=common.get("mask_video"), mask_audio=common.get("mask_audio"),
            noise_video=noise_video, noise_audio=noise_audio,
            prefix_noise_aug=common.get("prefix_noise_aug", 0.0),
            control_latent=common.get("control_latent"),
            control_schedule=common.get("control_schedule"),
        )
    except RequestSynthError as exc:
        raise TelaError(f"cannot synthesize Tela request: {exc}") from exc


def _window_steps(seconds: float) -> int:
    if seconds <= 0:
        return 0
    from .windowing import steps_for_seconds
    return steps_for_seconds(seconds)


def _joint_anchored_windows(table, total_t: int, overlap_steps: int):
    """Auto windows for a multi-clip joint table, obvpm anchored-style.

    One window per clip run: it starts at the clip's raw span start and ends
    at the next clip's junction (the first step that clip owns, from the
    table's `owners`; spans are the fallback). Adjacent windows therefore
    overlap only over the held head both clips contain (identical rows:
    extend/prepend pins), never across a hard cut — spans touching at the
    junction means zero extension. A held head shorter than `overlap_steps`
    stretches the previous window into the next clip (capped at its span
    end), mirroring obvpm's anchored_windows. Returns (windows,
    window_owners) covering [0, total_t), or None when the table does not
    describe >1 clip.
    """
    if not table:
        return None
    conds = table.get("conds") or []
    if len(conds) < 2 or total_t <= 1:
        return None
    spans_raw = table.get("spans") or []
    spans: list = []
    for i in range(len(conds)):
        if i < len(spans_raw):
            s = int(spans_raw[i][0])
            spans.append((s, s + int(spans_raw[i][1])))
        else:
            spans.append(None)
    first_owned: dict[int, int] = {}
    owners = table.get("owners") or []
    if len(owners) == total_t:
        for t, o in enumerate(owners):
            o = int(o)
            if o >= 0 and o not in first_owned:
                first_owned[o] = t
    if not first_owned:
        for i, sp in enumerate(spans):
            if sp:
                first_owned[i] = max(0, min(sp[0], total_t))
    if len(first_owned) < 2:
        return None
    order = sorted(first_owned, key=lambda o: (first_owned[o], o))
    pairs: list[list[int]] = []               # [start_step, clip_index]
    for pos, clip in enumerate(order):
        if pos == 0:
            a = 0
        else:
            sp = spans[clip] if clip < len(spans) else None
            a = max(0, min(sp[0], total_t)) if sp else first_owned[clip]
        pairs.append([a, clip])
    clean: list[list[int]] = []
    for a, clip in pairs:
        if clean and a <= clean[-1][0]:
            a = first_owned[clip]
            if a <= clean[-1][0]:
                continue
        clean.append([a, clip])
    if len(clean) < 2:
        return None
    overlap_steps = max(0, int(overlap_steps))
    windows, win_owners = [], []
    for idx, (a, clip) in enumerate(clean):
        if idx + 1 < len(clean):
            nxt = clean[idx + 1][1]
            b = first_owned[nxt]
            held = b - clean[idx + 1][0]
            if 0 < held < overlap_steps:
                cap = spans[nxt][1] if nxt < len(spans) and spans[nxt] else total_t
                b = min(total_t, clean[idx + 1][0] + overlap_steps, cap)
        else:
            b = total_t
        if b <= a:
            b = min(total_t, a + 1)
        windows.append((a, b - a))
        win_owners.append(clip if 0 <= clip < len(conds) else 0)
    if len(windows) < 2:
        return None
    return windows, win_owners


# --------------------------------------------------------------------------- #
# Tela Sampler Selector / Tela Scheduler Selector — plain name pickers.
# Tela Basic Scheduler — ComfyUI-format SIGMAS output for external sampling.
# Tela H3 Context Windows — windowing settings carried on the Tela config.
# --------------------------------------------------------------------------- #
def _sigmas_to_tensor(sigmas):
    """Validate and normalize a SIGMAS input to a 1D float32 CPU tensor.

    Fewer than 2 values is valid (zero denoising steps): the sampler passes the
    input latent through unchanged, like stock ComfyUI does for an empty
    schedule (denoise=0, or SplitSigmas cutting past the last sigma) and for a
    single-sigma schedule.
    """
    if sigmas is None:
        raise TelaError(
            "TelaH3Sampler: sigmas input is not connected. Connect a SIGMAS source "
            "(Tela Basic Scheduler, a ComfyUI scheduler, SplitSigmas, ManualSigmas, ...)."
        )
    if not torch.is_tensor(sigmas):
        try:
            sigmas = torch.as_tensor(sigmas)
        except Exception as exc:
            raise TelaError(f"TelaH3Sampler: sigmas is not a tensor ({type(sigmas).__name__}).") from exc
    s = sigmas.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if not bool(torch.isfinite(s).all()):
        raise TelaError("TelaH3Sampler: sigmas contains non-finite values.")
    if not bool((s[1:] < s[:-1]).all()):
        raise TelaError("TelaH3Sampler: sigmas must be strictly descending.")
    return s


def _context_comfy_options(ctx: dict) -> list[str]:
    """Tela engine window options for a `comfy` (or auto->comfy) context config."""
    opts: list[str] = []
    length = int(ctx.get("context_length") or 0)
    if length <= 0:
        return opts
    overlap = max(0, int(ctx.get("context_overlap") or 0))
    opts.append(f"window-frames={length}")
    opts.append(f"window-overlap={overlap}")
    blend = str(ctx.get("window_blend") or "auto").strip().lower()
    if blend not in ("auto", "average", "pin", "warmup"):
        raise TelaError(f"Tela H3 Context Windows: unknown window_blend {blend!r}")
    seq = max(0, int(ctx.get("sequential_steps") or 0))
    carry = int(ctx.get("carry_frames") or 0)
    if blend == "pin":
        spec = f"pin:{carry}" if carry > 0 else "pin"
    elif blend == "warmup":
        if seq > 0:
            spec = f"warmup:{seq}" + (f":{carry}" if carry > 0 else "")
        elif carry > 0:
            spec = f"warmup::{carry}"
        else:
            spec = "warmup"
    else:
        spec = blend
    opts.append(f"window-blend={spec}")
    rope = str(ctx.get("window_rope") or "local").strip().lower()
    if rope not in ("local", "global"):
        raise TelaError(f"Tela H3 Context Windows: unknown window_rope {rope!r}")
    opts.append(f"window-rope={rope}")
    return opts


class TelaSamplerSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSamplerSelector",
            display_name="Tela Sampler Selector",
            category=CATEGORY,
            description="Select a Tela sampler name. Connect the output to Tela H3 Sampler's "
                        "tela_sampler input.",
            inputs=[
                io.Combo.Input("sampler_name", options=SAMPLER_NAMES, default="euler",
                               tooltip="Tela denoising sampler (index == Tela's Sampler enum)."),
            ],
            outputs=[io.Combo.Output("tela_sampler", options=SAMPLER_NAMES,
                                     tooltip="Sampler name for Tela H3 Sampler's tela_sampler input.")],
        )

    @classmethod
    def execute(cls, sampler_name: str):
        name = (sampler_name or "").strip()
        if name not in SAMPLER_NAMES:
            raise TelaError(f"unknown sampler {name!r}; choose from {SAMPLER_NAMES}")
        return io.NodeOutput(name)


class TelaSchedulerSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSchedulerSelector",
            display_name="Tela Scheduler Selector",
            category=CATEGORY,
            description="Select a sigma schedule name. Connect the output to Tela Basic Scheduler's "
                        "scheduler input.",
            inputs=[
                io.Combo.Input("scheduler", options=_scheduler_names(), default="simple",
                               tooltip="Sigma schedule (same list as ComfyUI's BasicScheduler)."),
            ],
            outputs=[io.Combo.Output("scheduler", options=_scheduler_names(),
                                     tooltip="Scheduler name for Tela Basic Scheduler's scheduler input.")],
        )

    @classmethod
    def execute(cls, scheduler: str):
        name = (scheduler or "").strip()
        if name not in _scheduler_names():
            raise TelaError(f"unknown scheduler {name!r}; choose from {_scheduler_names()}")
        return io.NodeOutput(name)


class TelaBasicScheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaBasicScheduler",
            display_name="Tela Basic Scheduler",
            category=CATEGORY,
            description=(
                "Standard ComfyUI SIGMAS schedule for Tela H3: the same scheduler / steps / denoise as the "
                "stock BasicScheduler, built on the H3 AV flow grid (shift = video_shift) without needing a "
                "MODEL input. Feed the SIGMAS output into Tela H3 Sampler's sigmas input, optionally through "
                "SplitSigmas / SplitSigmasDenoise or any other standard SIGMAS node."
            ),
            inputs=[
                io.Combo.Input("scheduler", options=_scheduler_names(), default="simple",
                               tooltip="Sigma schedule (same list as ComfyUI's BasicScheduler). 'simple' matches Tela's shifted knots."),
                io.Int.Input("steps", default=20, min=1, max=10000,
                             tooltip="Number of sampling steps (output has steps+1 sigmas)."),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="ComfyUI BasicScheduler semantics: 1.0 = full schedule; < 1.0 builds a longer schedule and keeps its tail."),
                io.Float.Input("video_shift", default=12.0, min=0.01, max=100.0, step=0.1,
                               tooltip="H3 video flow shift of the schedule grid. Must match the sampler's shift (standard MiniMax H3 uses 12)."),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, scheduler: str, steps: int, denoise: float, video_shift: float = 12.0):
        sched = (scheduler or "").strip()
        if sched not in _scheduler_names():
            raise TelaError(f"unknown scheduler {sched!r}; choose from {_scheduler_names()}")
        steps = int(steps)
        if steps < 1:
            raise TelaError("Tela Basic Scheduler: steps must be >= 1")
        try:
            sigma_tensor = _scheduler_sigmas(sched, steps, float(video_shift), float(denoise))
        except Exception as exc:
            raise TelaError(f"Tela Basic Scheduler: cannot build schedule: {exc}") from exc
        return io.NodeOutput(sigma_tensor.detach().to(device="cpu", dtype=torch.float32))


def _context_window_comfy_inputs() -> list:
    return [
        io.Int.Input("context_length", default=124, min=39, max=100000, step=17, optional=True,
                     tooltip="comfy: window length in pixel frames on the 17n+5 grid (124 default; Tela snaps to 17j+5, minimum 39)."),
        io.Int.Input("context_overlap", default=39, min=5, max=100000, step=17, optional=True,
                     tooltip="comfy: overlap in pixel frames (17n+5, smaller than context_length)."),
        io.Combo.Input("window_blend", options=["auto", "average", "pin", "warmup"], default="auto", optional=True,
                       tooltip="comfy: Tela native window blend mode (engine --window-blend). Request mode has no per-step MultiDiffusion, so the outer-window fallback always blends with linear overlap ramps; pin/warmup are not applied and are traced as ignored."),
        io.Int.Input("sequential_steps", default=0, min=0, max=1000, optional=True,
                     tooltip="comfy/warmup (Tela native windowed CLI): sequential warm-up steps; 0 = engine auto. Not applied by the request-mode outer-window fallback."),
        io.Int.Input("carry_frames", default=5, min=5, max=100000, step=17, optional=True,
                     tooltip="comfy/pin+warmup (Tela native windowed CLI): frames carried from the previous window (5, 22, 39, ...). Not applied by the request-mode outer-window fallback."),
        io.Combo.Input("window_rope", options=["local", "global"], default="local", optional=True,
                       tooltip="comfy (Tela native windowed CLI): window RoPE time clock (local resets per window, global one timeline). Not applied by the request-mode outer-window fallback (each outer window keeps its local clock)."),
        io.Float.Input("prefix_noise_aug", default=0.0, min=0.0, max=0.5, step=0.01, optional=True,
                       tooltip="comfy: asymmetric prefix noise augmentation (0..0.5, 0 = off). Pinned video rows (noise_mask 0 / hard continue anchor) use a pin timestep of 1 - min(aug, sigma) instead of 0.999; passed to Tela in the request (supported in request mode)."),
        io.Boolean.Input("split_cond", default=False, optional=True,
                         tooltip="comfy: split multiple CONDITIONING entries (Conditioning Combine) across context windows by window center. Each window renders as its own request with the conditioning of its region; regions meet with blend or cut. Usable only when the context plan has at least 2 windows."),
        io.Combo.Input("split_mode", options=["blend", "cut"], default="blend", optional=True,
                       tooltip="comfy + split_cond: how windows/regions meet: blend = the whole window grid is blended with linear overlap ramps (adjacent conditioning regions cross-blend over their window overlap); cut = hard cut at the next region's start (linear blend only inside a region, 4-tick audio crossfade)."),
    ]


def _context_window_obvpm_inputs() -> list:
    return [
        io.Float.Input("window_seconds", default=5.0, min=0.1, max=600.0, step=0.25, optional=True,
                       tooltip="obvpm: outer window length in seconds (rounded to clip-shaped 5k+2 latent steps, anchored per clip on joint timelines; regular sliding windows otherwise)."),
        io.Float.Input("overlap_seconds", default=1.25, min=0.0, max=600.0, step=0.25, optional=True,
                       tooltip="obvpm: outer window overlap in seconds."),
    ]


def _context_sel(sel: dict, key: str, default):
    v = sel.get(key) if isinstance(sel, dict) else None
    return default if v is None else v


class TelaH3ContextWindows(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        comfy = _context_window_comfy_inputs()
        obvpm = _context_window_obvpm_inputs()
        both = _context_window_comfy_inputs() + _context_window_obvpm_inputs()
        return io.Schema(
            node_id="TelaH3ContextWindows",
            display_name="Tela H3 Context Windows",
            category=CATEGORY,
            description=(
                "Context-window settings for Tela H3 Sampler; place between Tela H3 Load LoRA Stack and "
                "Tela H3 Sampler. The node only shows the settings of the selected type. type=off passes "
                "the config through untouched (as if this node were bypassed) and shows no extra settings. "
                "type=comfy uses Tela's H3 window plan (context_length / context_overlap frames) but "
                "renders it in request mode as outer windows: one request per window with shared noise, "
                "fused with linear overlap ramps (video and audio). Tela's request mode does not run "
                "per-step MultiDiffusion, so window_blend pin/warmup, sequential_steps, carry_frames and "
                "window_rope are parsed but not applied; prefix_noise_aug is passed to the engine. "
                "split_cond maps multiple conditioning entries across windows by center and joins "
                "regions with blend or cut. type=obvpm uses per-clip anchored outer windows on the OBVPM "
                "joint timeline (window length/overlap in seconds). type=auto (default) shows both groups "
                "and picks obvpm when the conditioning carries a multi-clip joint table, comfy otherwise. "
                "type=single_pass is for H3 Studio: segment-level chunking is kept (one task per prompt "
                "segment), but there is no chunking inside a segment ? each segment is rendered in one "
                "single-pass request (no context windows and no engine VRAM auto-windowing). Needs enough "
                "VRAM for the whole segment, otherwise the engine fails instead of splitting."
            ),
            inputs=[
                io.Custom(TELA_CONFIG_TYPE).Input("tela", tooltip="Tela config from Load Diffusion / LoRA Stack."),
                io.DynamicCombo.Input("type", options=[
                    io.DynamicCombo.Option("auto", both),
                    io.DynamicCombo.Option("off", []),
                    io.DynamicCombo.Option("comfy", comfy),
                    io.DynamicCombo.Option("obvpm", obvpm),
                    io.DynamicCombo.Option("single_pass", []),
                ], tooltip="off: pass the config through untouched (bypass this node; automation-friendly). auto: obvpm when the conditioning has a multi-clip OBVPM joint table, else comfy. comfy: request-mode outer windows on Tela's H3 window plan (linear overlap blend; per-step MultiDiffusion and pin/warmup are not active in request mode). obvpm: outer per-clip anchored windows on the joint timeline. single_pass: H3 Studio mode ? one task per prompt segment is kept, but there is no chunking inside a segment (single-pass render per segment). The node only shows the settings of the selected type."),
            ],
            outputs=[io.Custom(TELA_CONFIG_TYPE).Output(display_name="tela")],
        )

    @classmethod
    def execute(cls, tela, type="auto"):
        if not isinstance(tela, dict) or "options" not in tela:
            raise TelaError("TelaH3ContextWindows expects a tela config from Tela H3 Load Diffusion / LoRA Stack.")
        sel = type if isinstance(type, dict) else {"type": type}
        mode = str(sel.get("type") or "auto").strip().lower()
        if mode not in ("auto", "off", "comfy", "obvpm", "single_pass"):
            raise TelaError(
                f"Tela H3 Context Windows: unknown type {mode!r}; "
                "choose auto, off, comfy, obvpm or single_pass")
        cw = {"type": mode}
        if mode == "off":
            # Pass the config through untouched, as if this node were bypassed:
            # no windowing settings are attached, so the sampler behaves exactly
            # as it does without a Context Windows node on the config.
            return io.NodeOutput(dict(tela))
        if mode == "single_pass":
            cfg = dict(tela)
            cfg["context_windows"] = cw
            return io.NodeOutput(cfg)
        if mode in ("auto", "comfy"):
            cl = int(_context_sel(sel, "context_length", 124))
            co = int(_context_sel(sel, "context_overlap", 39))
            if cl < 39:
                raise TelaError("Tela H3 Context Windows: context_length must be >= 39 frames (17n+5 grid).")
            if co < 0 or co >= cl:
                raise TelaError("Tela H3 Context Windows: context_overlap must be >= 0 and smaller than context_length.")
            blend = str(_context_sel(sel, "window_blend", "auto")).strip().lower()
            if blend not in ("auto", "average", "pin", "warmup"):
                raise TelaError(f"Tela H3 Context Windows: unknown window_blend {blend!r}")
            rope = str(_context_sel(sel, "window_rope", "local")).strip().lower()
            if rope not in ("local", "global"):
                raise TelaError(f"Tela H3 Context Windows: unknown window_rope {rope!r}")
            pna = float(_context_sel(sel, "prefix_noise_aug", 0.0))
            if not (pna == pna and 0.0 <= pna <= 0.5):
                raise TelaError("Tela H3 Context Windows: prefix_noise_aug must be in [0, 0.5].")
            split_cond = bool(_context_sel(sel, "split_cond", False))
            split_mode = str(_context_sel(sel, "split_mode", "blend")).strip().lower()
            if split_mode not in ("blend", "cut"):
                raise TelaError(f"Tela H3 Context Windows: unknown split_mode {split_mode!r}; choose blend or cut")
            cw.update({
                "context_length": cl,
                "context_overlap": co,
                "window_blend": blend,
                "sequential_steps": max(0, int(_context_sel(sel, "sequential_steps", 0))),
                "carry_frames": max(5, int(_context_sel(sel, "carry_frames", 5))),
                "window_rope": rope,
                "prefix_noise_aug": pna,
                "split_cond": split_cond,
                "split_mode": split_mode,
            })
        if mode in ("auto", "obvpm"):
            ws = float(_context_sel(sel, "window_seconds", 5.0))
            ov = float(_context_sel(sel, "overlap_seconds", 1.25))
            if ws <= 0.0:
                raise TelaError("Tela H3 Context Windows: window_seconds must be > 0")
            if ov < 0.0 or ov >= ws:
                raise TelaError("Tela H3 Context Windows: overlap_seconds must be >= 0 and smaller than window_seconds.")
            cw.update({"window_seconds": ws, "overlap_seconds": ov})
        cfg = dict(tela)
        cfg["context_windows"] = cw
        return io.NodeOutput(cfg)


def _tela_model_patch_path(model_patch):
    """Best-effort source .safetensors path for a ModelPatchLoader MODEL_PATCH."""
    import json
    import os
    if model_patch is None:
        return None
    m = getattr(model_patch, "model", model_patch)
    for obj in (model_patch, m):
        for attr in ("path", "model_path", "source_path", "filepath", "filename"):
            try:
                v = getattr(obj, attr, None)
            except Exception:
                v = None
            if isinstance(v, (str, os.PathLike)):
                p = str(v)
                if p and os.path.isfile(p):
                    return os.path.abspath(p)
    try:
        probes = []
        if hasattr(m, "parameters"):
            probes.extend(list(m.parameters())[:16])
        if hasattr(m, "buffers"):
            probes.extend(list(m.buffers())[:16])
        for t in probes:
            st = getattr(t, "untyped_storage", None)
            if st is None:
                continue
            p = getattr(st(), "_comfy_source_path", None)
            if p and os.path.isfile(p):
                return os.path.abspath(p)
    except Exception:
        pass
    try:
        if type(m).__name__ != "MiniMaxH3FunControl":
            return None
        import folder_paths
        layers = getattr(m, "injection_layers", None)
        layers = [int(x) for x in layers] if layers is not None else None
        post_norm = bool(getattr(m, "inpaint_post_norm", False))
        use_curves = getattr(m, "use_adaln_curves", None)
        roots = []
        try:
            roots = list(folder_paths.get_folder_paths("model_patches"))
        except Exception:
            roots = []
        found = []
        for root in roots:
            if not root or not os.path.isdir(root):
                continue
            for dirpath, _dirs, files in os.walk(root):
                for name in files:
                    if not name.lower().endswith((".safetensors", ".sft")):
                        continue
                    p = os.path.abspath(os.path.join(dirpath, name))
                    try:
                        import struct
                        with open(p, "rb") as f:
                            n = struct.unpack("<Q", f.read(8))[0]
                            if n <= 0 or n > 128 * 1024 * 1024:
                                continue
                            hdr = json.loads(f.read(n).decode("utf-8"))
                    except Exception:
                        continue
                    if not isinstance(hdr, dict):
                        continue
                    if "control_blocks.0.after_proj.weight" not in hdr:
                        continue
                    meta = hdr.get("__metadata__") or {}
                    if layers is not None and "control_blocks_places" in meta:
                        try:
                            if [int(x) for x in json.loads(meta["control_blocks_places"])] != layers:
                                continue
                        except Exception:
                            continue
                    if bool(meta.get("inpaint_masked_pixel_mode") == "post_norm") != post_norm:
                        continue
                    if use_curves is not None:
                        if bool(meta.get("minimax_h3_fun_controlnet") == "adaln_basis") != bool(use_curves):
                            continue
                    found.append(p)
        found = sorted(set(found))
        if len(found) == 1:
            return found[0]
    except Exception:
        pass
    return None


class TelaH3Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3Sampler",
            display_name="Tela H3 Sampler",
            category=CATEGORY,
            description=(
                "Replace the H3 sampler: repack ComfyUI conditioning (text + minimax_refs / "
                "minimax_keyframes) and the AV latent into a Tela DiT request, run the full "
                "Tela DiT (decode=off), and return the denoised AV latent for the native VAEDecode. "
                "Supports T2VA, Ref2VA and FL2VA guides. The sampler is chosen on tela_sampler "
                "(Tela Sampler Selector) and the schedule comes in as a standard SIGMAS tensor "
                "(Tela Basic Scheduler, ComfyUI schedulers, SplitSigmas, ...). Windowing is "
                "configured by Tela H3 Context Windows on the tela config. An optional continue_latent "
                "(with Tela H3 Continue settings) locks a previous latent as a tail/head hard mask "
                "anchor or soft keyframe. MiniMax H3 has no CFG knob."
            ),
            inputs=[
                io.Custom(TELA_CONFIG_TYPE).Input("tela", tooltip="Tela config from Load Diffusion / LoRA Stack / Tela H3 Context Windows (checkpoint, optimisations, LoRAs, windows)."),
                io.Conditioning.Input("positive", tooltip="Positive conditioning (text + minimax_refs / minimax_keyframes / joint table)."),
                io.Latent.Input("latent_image", tooltip="MiniMax H3 AV latent. Full generation starts from noise; partial sigmas start from the input latent noised to the first sigma; noise_mask steps are preserved (pins)."),
                io.Int.Input("seed", default=0, min=0, max=2**32 - 1, tooltip="Noise seed."),
                io.Combo.Input("tela_sampler", options=SAMPLER_NAMES, default="euler", tooltip="Tela denoising sampler (connect Tela Sampler Selector output, or pick directly)."),
                io.Sigmas.Input("sigmas", tooltip="Standard descending SIGMAS tensor (e.g. Tela Basic Scheduler, a ComfyUI scheduler, SplitSigmas or ManualSigmas). Its step count is len(sigmas)-1; a partial schedule starts from the input latent noised to sigmas[0]. An empty or single-sigma schedule runs zero steps and returns the input latent unchanged."),
                io.Float.Input("video_shift", default=12.0, min=0.01, max=100.0, step=0.1, tooltip="Flow shift of the H3 video grid (= shift_video). Must match the video_shift used by the scheduler."),
                io.Float.Input("audio_shift", default=3.0, min=0.01, max=100.0, step=0.1, tooltip="Flow shift of the H3 audio grid (= shift_audio). audio_scale = video_shift / audio_shift (ComfyUI ModelSamplingAV)."),
                io.Custom(TELA_PREVIEW_TYPE).Input("preview", optional=True,
                    tooltip="Optional TAE preview from the Tela H3 Preview node (unconnected/bypassed = off). Each step's frames play as a live 128px animation in the progress preview."),
                io.Latent.Input("continue_latent", optional=True,
                    tooltip="Optional previous AV latent to continue (tail) or prepend (head), like tela --extend <latent>. Configure side/frames/audio with Tela H3 Continue; without it: tail, 39 frames, audio on, hard lock. Unconventional shapes are clamped or refused at run time."),
                io.Custom("MODEL_PATCH").Input("model_patch", optional=True,
                    tooltip="Optional MiniMax H3 Fun ControlNet MODEL_PATCH from H3StudioControlNetLoader (or legacy ModelPatchLoader, defaults strength=1/start=0/end=1). TelaH3Sampler resolves its checkpoint path and embedded strength/schedule."),
                io.Latent.Input("control_latent", optional=True,
                    tooltip="Optional H3 control latent (24,T,H,W) wrapped as LATENT for MiniMax H3 Fun ControlNet."),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(
        cls,
        tela,
        positive,
        latent_image,
        seed: int,
        tela_sampler: str,
        sigmas,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        preview: str = None,
        continue_latent=None,
        control_latent=None,
        model_patch=None,
        controlnet_strength: float = None,
        controlnet_start_percent: float = None,
        controlnet_end_percent: float = None,
    ) -> io.NodeOutput:
        if not isinstance(tela, dict) or "options" not in tela:
            raise TelaError("TelaH3Sampler expects a tela config from Tela H3 Load Diffusion / LoRA Stack.")
        sampler_name = (tela_sampler or "").strip()
        if sampler_name not in SAMPLER_NAMES:
            raise TelaError(f"unknown Tela sampler {tela_sampler!r}; choose from {SAMPLER_NAMES}")

        sigma_tensor = _sigmas_to_tensor(sigmas)
        if sigma_tensor.numel() < 2:
            # Stock ComfyUI semantics: an empty schedule (denoise=0, or a
            # SplitSigmas cut past the last sigma) and a single-sigma schedule
            # run zero denoising steps and return the input latent unchanged.
            _say(f"sampler: sigmas has {sigma_tensor.numel()} value(s) -> no denoising steps; latent passed through unchanged")
            return io.NodeOutput(dict(latent_image) if isinstance(latent_image, dict) else latent_image)

        n_conds = len(positive)
        if n_conds < 1:
            raise TelaError("TelaH3Sampler: positive conditioning is empty.")
        primary_info = positive[0][1] if len(positive[0]) > 1 and isinstance(positive[0][1], dict) else {}
        joint_table = primary_info.get("obvpm_h3_joint")
        has_joint_conds = bool(joint_table and joint_table.get("conds"))
        has_multi_joint = bool(has_joint_conds and len(joint_table["conds"]) > 1)
        ctx, ctx_mode, split_cond = _resolve_context_mode(tela, has_multi_joint)
        single_pass = ctx_mode == "single"
        if single_pass and n_conds > 1:
            raise TelaError(
                "TelaH3Sampler: single_pass renders the whole clip in one window and cannot "
                "split multiple conditionings across windows; pass one conditioning or disable single_pass.")
        if n_conds > 1 and not split_cond:
            raise TelaError(
                f"TelaH3Sampler expects a single conditioning, got {n_conds} entries "
                "(multi-entry conditioning needs Tela H3 Context Windows type=comfy/auto with split_cond "
                "enabled; scheduled/multi-keyframe CLIP conditioning is not supported)."
            )
        if n_conds > 1 and ctx_mode != "comfy":
            raise TelaError(
                "TelaH3Sampler: multiple conditionings need Tela H3 Context Windows type=comfy "
                "(or auto resolving to comfy) with split_cond enabled."
            )
        cond_parts_list = [cls._cond_parts(entry) for entry in positive]
        base_cond = cond_parts_list[0]
        cond_dict = base_cond["cond_dict"]
        text_states, tags = base_cond["text_states"], base_cond["tags"]
        refs, keyframes = base_cond["refs"], base_cond["keyframes"]

        video_latent, audio_latent, video_t, video_h, video_w, mask_video, mask_audio = cls._extract_latent(latent_image)
        extra_keyframes = []
        hard_anchor = None
        continue_note = ""
        if continue_latent is not None:
            (video_latent, audio_latent, mask_video, mask_audio,
             extra_keyframes, hard_anchor) = cls._apply_continue_anchor(
                video_latent, audio_latent, mask_video, mask_audio, continue_latent,
                tela.get("continue"), video_t, video_h, video_w)
            continue_note = f" continue={'soft' if extra_keyframes else 'hard'} keyframes={len(extra_keyframes)}"
        keyframes = list(keyframes) + list(extra_keyframes)
        # One-line trace of what actually reaches the DiT (prompt/ref-ignoring diagnosis).
        try:
            _say(
                f"cond dict_keys={sorted(cond_dict.keys())} text={tuple(text_states.shape)} "
                f"tags={'present' if cond_dict.get('minimax_token_tags') is not None else 'default'} "
                f"refs={len(refs)} kinds={[r.get('kind') for r in refs]} keyframes={len(keyframes)} "
                f"video_latent={tuple(video_latent.shape)} audio={None if audio_latent is None else tuple(audio_latent.shape)} "
                f"mask={'video+audio' if mask_video is not None and mask_audio is not None else ('video' if mask_video is not None else ('audio' if mask_audio is not None else 'none'))}"
                f"{continue_note}"
            )
        except Exception:
            pass

        steps_eff = int(sigma_tensor.shape[0]) - 1
        options = _options_from_config(tela, steps_eff)
        # Optional MiniMax H3 Fun ControlNet: engine option (loads the
        # checkpoint) + per-request control_latent/control_schedule tensors.
        # A MODEL_PATCH from ModelPatchLoader may be wired directly to the
        # sampler; resolve its checkpoint path and enable ControlNet from it.
        ctl_cfg = tela.get("controlnet") if isinstance(tela, dict) else None
        control_disabled = False
        if model_patch is not None:
            _inner_patch = model_patch
            if getattr(model_patch, "__h3studio_controlnet__", False):
                _inner_patch = getattr(model_patch, "patch", model_patch)
                controlnet_strength = getattr(model_patch, "strength", 1.0)
                controlnet_start_percent = getattr(model_patch, "start_percent", 0.0)
                controlnet_end_percent = getattr(model_patch, "end_percent", 1.0)
            if controlnet_strength is None:
                controlnet_strength = 1.0
            if controlnet_start_percent is None:
                controlnet_start_percent = 0.0
            if controlnet_end_percent is None:
                controlnet_end_percent = 1.0
            try:
                _st = float(controlnet_strength)
                _sa = float(controlnet_start_percent)
                _se = float(controlnet_end_percent)
            except (TypeError, ValueError) as exc:
                raise TelaError("TelaH3Sampler: invalid ControlNet strength/schedule inputs") from exc
            if not (math.isfinite(_st) and math.isfinite(_sa) and math.isfinite(_se)):
                raise TelaError("TelaH3Sampler: ControlNet strength/schedule inputs must be finite")
            if _st < 0.0:
                raise TelaError("TelaH3Sampler: controlnet_strength must be 0 or positive")
            if _sa < 0.0 or _se > 1.0 or _sa > _se:
                raise TelaError(
                    f"TelaH3Sampler: invalid ControlNet schedule ({_sa:g}..{_se:g}); "
                    "need 0 <= start <= end <= 1")
            if _st == 0.0:
                # 0 = off: don't load the patch; override any controlnet from
                # the tela config / extra_options.
                control_disabled = True
                ctl_cfg = None
            else:
                patch_path = _tela_model_patch_path(model_patch)
                if not patch_path:
                    raise TelaError(
                        "TelaH3Sampler: cannot resolve the ModelPatch source path from "
                        "model_patch; load the MiniMax H3 Fun ControlNet patch with ModelPatchLoader.")
                ctl_cfg = {
                    "path": patch_path,
                    "strength": _st,
                    "start_percent": _sa,
                    "end_percent": _se,
                }
        if not control_disabled and isinstance(ctl_cfg, dict):
            ctl_path = str(ctl_cfg.get("path") or "").strip()
            if ctl_path:
                try:
                    ctl_strength = float(ctl_cfg.get("strength", 1.0))
                    ctl_start = float(ctl_cfg.get("start_percent", ctl_cfg.get("start", 0.0)))
                    ctl_end = float(ctl_cfg.get("end_percent", ctl_cfg.get("end", 1.0)))
                except (TypeError, ValueError) as exc:
                    raise TelaError("TelaH3Sampler: invalid controlnet settings") from exc
                if not (math.isfinite(ctl_strength) and math.isfinite(ctl_start) and math.isfinite(ctl_end)):
                    raise TelaError("TelaH3Sampler: controlnet strength/schedule must be finite")
                if ctl_strength < 0.0 or ctl_start < 0.0 or ctl_end > 1.0 or ctl_start > ctl_end:
                    raise TelaError(
                        "TelaH3Sampler: invalid controlnet settings; need strength >= 0 and 0 <= start <= end <= 1")
                if ctl_strength == 0.0:
                    control_disabled = True
                else:
                    options.append(
                        f"controlnet={ctl_path}:{ctl_strength:g}:{ctl_start:g}:{ctl_end:g}")
        elif not control_disabled and isinstance(ctl_cfg, str) and ctl_cfg.strip():
            options.append(f"controlnet={ctl_cfg.strip()}")

        control_spec = _tela_opt_last(options, "controlnet")
        parsed_control = None
        if control_spec is not None and control_spec.strip().lower() not in ("off", "none", ""):
            parsed_control = _split_controlnet_spec(control_spec)
            if parsed_control is not None:
                strength_c, start_c, end_c = parsed_control[1]
                if not (math.isfinite(strength_c) and math.isfinite(start_c) and math.isfinite(end_c)):
                    raise TelaError("TelaH3Sampler: controlnet values must be finite")
                if strength_c < 0.0 or start_c < 0.0 or end_c > 1.0 or start_c > end_c:
                    raise TelaError(
                        "TelaH3Sampler: invalid controlnet schedule; need strength >= 0 and 0 <= start <= end <= 1")
                if strength_c == 0.0:
                    control_disabled = True
        if control_disabled:
            options, _ = _tela_drop_opts(options, {"controlnet", "control"})
            parsed_control = None
        control_latent_norm = None
        control_schedule = None
        if parsed_control is not None:
            # Tela's ControlNet path cannot use step caches, block reuse or
            # ref-cache; drop those options (from widgets or extra_options) so a
            # workflow reused for ControlNet does not fail engine configure.
            cache_keys = {
                "step-cache", "step-cache-thresh", "step-cache-alpha",
                "reuse", "reuse-blocks", "reuse-schedule", "reuse-anchor",
                "ref-cache",
            }
            options, dropped_cache = _tela_drop_opts(options, cache_keys)
            if dropped_cache:
                _say("tela ControlNet: ignoring " + ", ".join(dropped_cache)
                     + " (ControlNet requires step-cache/reuse/ref-cache off)")
            control_path = _tela_opt_last(options, "control")
            if not control_path or control_path.lower() in ("off", "none"):
                options.append(f"control={_control_placeholder_path()}")
            if not single_pass:
                wf = _tela_opt_last(options, "window-frames")
                if wf not in (None, "", "0", "off", "none", "false"):
                    raise TelaError(
                        "Tela ControlNet is not supported with Tela context windows "
                        "(window-frames); render single-pass without window-frames.")
            if control_latent is None:
                raise TelaError(
                    "TelaH3Sampler: a controlnet option is configured but no "
                    "control_latent was provided.")
            ctl = control_latent
            if isinstance(ctl, dict):
                ctl = ctl.get("samples", ctl)
                if isinstance(ctl, dict):
                    ctl = ctl.get("samples", ctl)
            if hasattr(ctl, "tensors"):
                tensors = getattr(ctl, "tensors", None)
                if tensors is not None and len(tensors) >= 1:
                    ctl = tensors[0]
            if not torch.is_tensor(ctl):
                raise TelaError("TelaH3Sampler: control_latent must be a torch.Tensor or LATENT with samples tensor.")
            if ctl.ndim == 5 and int(ctl.shape[0]) == 1:
                ctl = ctl[0]
            want = (24, video_t, video_h, video_w)
            if ctl.ndim != 4 or tuple(int(x) for x in ctl.shape) != want:
                raise TelaError(
                    f"TelaH3Sampler: control_latent shape {tuple(ctl.shape)} does not "
                    f"match target {want}.")
            control_latent_norm = ctl.detach().to(device="cpu", dtype=torch.float32).contiguous()
            control_schedule = parsed_control[1]
        elif control_latent is not None and not control_disabled:
            raise TelaError(
                "TelaH3Sampler: control_latent was provided but no controlnet file is "
                "configured (set tela['controlnet'] or extra_options controlnet=...).")

        if single_pass:
            options = _single_pass_options(options)
            _say("single_pass: context-window chunking disabled (forcing one single-pass render per request)")
        # Context windows.
        outer_windows = outer_owners = None
        window_t = overlap_steps = 0
        outer_cond_parts = None
        outer_assembly = "legacy"
        split_mode = "blend"
        if ctx_mode == "comfy":
            from .windowing import engine_plan_windows, select_cond_for_window
            cl = int(ctx.get("context_length", 124) or 124)
            co = int(ctx.get("context_overlap", 39) or 0)
            wins = engine_plan_windows(video_t, cl, co)
            blend_setting = str(ctx.get("window_blend") or "auto").strip().lower()
            rope_setting = str(ctx.get("window_rope") or "local").strip().lower()
            if len(wins) > 1:
                if n_conds > 1:
                    owners = [select_cond_for_window(s, l, video_t, n_conds) for s, l in wins]
                    used = sorted(set(owners))
                    if len(used) != n_conds:
                        _say(f"split_cond: only conditionings {used} of {n_conds} own windows of {len(wins)}")
                    outer_cond_parts = cond_parts_list
                    outer_owners = owners
                    split_mode = str(ctx.get("split_mode") or "blend").strip().lower()
                    outer_assembly = "cut" if split_mode == "cut" else "blend"
                else:
                    outer_cond_parts = [base_cond]
                    outer_owners = [0] * len(wins)
                    outer_assembly = "blend"
                outer_windows = wins
                window_t = int(wins[0][1])
                overlap_steps = int(wins[0][0] + wins[0][1] - wins[1][0]) if len(wins) > 1 else int(co)
                overlap_steps = max(0, overlap_steps)
                _say(f"comfy windows: {len(wins)} outer window(s) {wins}"
                     + (f", split_cond={len(cond_parts_list)} cond(s), mode={split_mode}" if n_conds > 1 else "")
                     + f" (request-mode outer fallback: per-step MultiDiffusion unavailable; "
                       f"window_blend={blend_setting}, window_rope={rope_setting}, "
                       f"sequential_steps={int(ctx.get('sequential_steps', 0) or 0)}, "
                       f"carry_frames={int(ctx.get('carry_frames', 5) or 5)} not applied; "
                       f"linear overlap blend"
                     + (", prefix_noise_aug passed to engine" if float(ctx.get('prefix_noise_aug', 0.0) or 0.0) > 0 else "")
                     + ")")
            elif n_conds > 1:
                raise TelaError(
                    "Tela H3 Context Windows: split_cond needs at least 2 context windows; "
                    f"target video has {video_t} latent steps and context_length={cl} frames gives one window.")
        elif ctx_mode == "off":
            # Explicit off on the Context Windows node: pass through untouched
            # (no outer windows; one request / engine default).
            pass
        elif ctx_mode == "obvpm":
            from .windowing import anchored_windows, clip_shaped
            explicit = (joint_table.get("windows")
                        if isinstance(joint_table, dict) else None)
            if explicit:
                outer_windows = [(int(w[0]), int(w[1])) for w in explicit]
                window_t = int(outer_windows[0][1]) if outer_windows else 0
                overlap_steps = (max(0, outer_windows[0][0] + outer_windows[0][1]
                                     - outer_windows[1][0]) if len(outer_windows) > 1
                                 else int(_window_steps(float(ctx.get("overlap_seconds", 1.25)))))
                if has_joint_conds:
                    outer_cond_parts = [cls._cond_parts_from_list(c) for c in joint_table["conds"]]
                    outer_owners = [int(w[2]) if len(w) > 2 else i
                                    for i, w in enumerate(explicit)]
                else:
                    outer_cond_parts = [base_cond]
                    outer_owners = [0] * len(explicit)
            else:
                window_t = clip_shaped(_window_steps(float(ctx.get("window_seconds", 5.0))))
                overlap_steps = _window_steps(float(ctx.get("overlap_seconds", 1.25)))
                if overlap_steps >= window_t:
                    raise TelaError("Tela H3 Context Windows: overlap_seconds must be shorter than window_seconds.")
                spans = joint_table.get("spans") if joint_table else None
                owners = joint_table.get("owners") if joint_table else None
                if not (spans and owners and len(owners) == video_t):
                    spans, owners = [[0, video_t]], [0] * video_t
                pairs = anchored_windows(video_t, window_t, overlap_steps, spans, owners)
                if pairs:
                    outer_windows = [(s, e - s) for s, e, _ in pairs]
                    if has_joint_conds:
                        outer_cond_parts = [cls._cond_parts_from_list(c) for c in joint_table["conds"]]
                        outer_owners = [int(j) for _, _, j in pairs]
                    else:
                        outer_cond_parts = [base_cond]
                        outer_owners = [0] * len(pairs)
        elif ctx_mode is None:
            # No Context Windows settings on the config (node absent or its
            # type=off bypass): keep the memory-safe default - auto-window
            # into clip-shaped 5s windows with 1.25s overlap, anchored per
            # clip on joint timelines. Explicit comfy/obvpm mode overrides
            # this; short latents that fit one window stay single-pass.
            from .windowing import anchored_windows, clip_shaped
            auto_win_t = clip_shaped(_window_steps(5.0))
            auto_ov = _window_steps(1.25)
            spans = joint_table.get("spans") if joint_table else None
            owners = joint_table.get("owners") if joint_table else None
            if not (spans and owners and len(owners) == video_t):
                spans, owners = [[0, video_t]], [0] * video_t
            auto_pairs = anchored_windows(video_t, auto_win_t, auto_ov, spans, owners)
            if len(auto_pairs) > 1:
                outer_windows = [(s, e - s) for s, e, _ in auto_pairs]
                window_t = auto_win_t
                overlap_steps = auto_ov
                if has_joint_conds:
                    outer_cond_parts = [cls._cond_parts_from_list(c) for c in joint_table["conds"]]
                    outer_owners = [int(j) for _, _, j in auto_pairs]
                else:
                    outer_cond_parts = [base_cond]
                    outer_owners = [0] * len(auto_pairs)
                ctx_mode = "obvpm-auto"
                _say(f"no Context Windows node: auto-windowing {video_t} latent steps "
                     f"into {len(outer_windows)} window(s) (5s/1.25s)")
        # Tela disables step/ref caches in windowed renders; our request-mode
        # outer windows are separate single requests, so strip those options
        # explicitly to match engine semantics and avoid cache VRAM overhead.
        if outer_windows:
            cache_keys = {
                "step-cache", "step-cache-thresh", "step-cache-alpha",
                "reuse", "reuse-blocks", "reuse-schedule", "reuse-anchor",
                "ref-cache",
            }
            options, dropped_cache = _tela_drop_opts(options, cache_keys)
            if dropped_cache:
                _say("windowed render: ignoring " + ", ".join(dropped_cache)
                     + " (step/ref caches are disabled across context windows)")
        # Explicit preview state every run: no preview node (or a bypassed/muted
        # one) means preview=off, not the engine's auto default.
        options.append(preview if preview else "preview=off")
        options.append(f"shift={float(video_shift):g}/{float(audio_shift):g}")
        sigma0 = float(sigma_tensor[0])
        spectral_on = any(
            o.startswith("spectral=") and o.split("=", 1)[1].strip().lower() != "off"
            for o in options
        )
        if spectral_on and sigma0 < 0.999:
            raise TelaError(
                f"spectral requires a pure-noise start (first sigma >= 0.999), but this schedule "
                f"starts at sigma0={sigma0:.4f} (denoise < 1). Turn spectral off, or use a full "
                f"(denoise = 1.0) schedule."
            )
        if spectral_on and (mask_video is not None or mask_audio is not None):
            raise TelaError(
                "spectral does not support a denoise mask (pinned prefix / held audio). "
                "Turn spectral off, or drop the mask."
            )

        common = {
            "text_states": text_states, "tags": tags, "refs": refs, "keyframes": keyframes,
            "extra_keyframes": extra_keyframes,
            "sigma_tensor": sigma_tensor, "sampler_name": sampler_name, "seed": seed,
            "video_shift": float(video_shift), "audio_shift": float(audio_shift),
            "mask_video": mask_video, "mask_audio": mask_audio,
            "control_latent": control_latent_norm,
            "control_schedule": control_schedule,
            "prefix_noise_aug": float(ctx.get("prefix_noise_aug", 0.0) or 0.0) if (ctx_mode == "comfy" and ctx is not None) else 0.0,
        }
        width = video_w * SPATIAL_DOWNSCALE
        height = video_h * SPATIAL_DOWNSCALE
        total_a = int(audio_latent.shape[2]) if audio_latent is not None else 0
        total_renders = len(outer_windows) if outer_windows else 1

        engine = None
        progress_handler = None
        try:
            # Free ComfyUI's GPU models so the engine's VRAM preflight has headroom on
            # small cards (ComfyUI reloads what it needs afterwards, e.g. the VAE for decode).
            try:
                import comfy.model_management
                if parsed_control is None:
                    comfy.model_management.unload_all_models()
                else:
                    import gc
                    import torch as _torch
                    try:
                        comfy.model_management.cleanup_models_gc()
                    except Exception:
                        pass
                    try:
                        comfy.model_management.unload_all_models()
                    except Exception:
                        pass
                    gc.collect()
                    # Release PyTorch's cached GPU blocks / workspaces (e.g. from
                    # the H3 VAE ControlNet encode in the timeline) before the
                    # Tela engine's VRAM preflight; otherwise free VRAM can be
                    # misreported as too small for the ControlNet checkpoint.
                    try:
                        comfy.model_management.soft_empty_cache()
                    except Exception:
                        pass
                    if _torch.cuda.is_available():
                        try:
                            _torch.cuda.synchronize()
                            _torch.cuda.empty_cache()
                            _torch.cuda.ipc_collect()
                        except Exception:
                            pass
                        try:
                            _torch._C._cuda_clearCublasWorkspaces()
                        except Exception:
                            pass
                        try:
                            free_b, total_b = _torch.cuda.mem_get_info()
                            alloc_b = _torch.cuda.memory_allocated()
                            res_b = _torch.cuda.memory_reserved()
                            _say(
                                f"tela ControlNet preflight: cuda free={free_b / (1024 ** 3):.2f} GiB "
                                f"/ total={total_b / (1024 ** 3):.2f} GiB "
                                f"torch alloc={alloc_b / (1024 ** 3):.2f} GiB "
                                f"reserved={res_b / (1024 ** 3):.2f} GiB")
                        except Exception:
                            pass
            except Exception:
                pass
            engine = get_engine(options)
            progress_handler = _make_progress_handler(steps_eff, engine, total_renders=total_renders)
            engine.set_progress(progress_handler)

            if outer_windows:
                _say(f"windowing ({ctx_mode}): {video_t} video steps -> {len(outer_windows)} window(s) "
                     f"{outer_windows} (overlap {overlap_steps})"
                     + (f", joint table {len(joint_table.get('conds', []))} clip(s)" if joint_table else ""))
                video, audio = cls._run_outer_windows(
                    engine, options, common, video_latent, audio_latent,
                    video_t, video_h, video_w, total_a, width, height,
                    outer_windows, outer_cond_parts, outer_owners, outer_assembly, split_mode,
                    engine_audio=(ctx_mode == "comfy"))
            else:
                video, audio = cls._render(engine, options, common, video_latent, audio_latent, width, height)
            # ComfyUI flow models undo noise scaling at the end of a partial schedule
            # (inverse_noise_scaling: x / (1 - sigma_last)), so a high-sigmas run can be
            # chained into a low-sigmas run. A schedule ending at sigma 0 is unchanged.
            sigma_last = float(sigma_tensor[-1].item())
            if 0.0 < sigma_last < 1.0:
                inv_scale = 1.0 / (1.0 - sigma_last)
                video = video * inv_scale
                audio = audio * inv_scale
            # A hard continue anchor must stay bit-exact: restore its rows after any
            # blend / inverse_noise_scaling (same idea as the engine's mask preserve).
            if hard_anchor is not None:
                t0, t1 = hard_anchor["t0"], hard_anchor["t1"]
                vk = hard_anchor.get("video_keep")
                if vk is None:
                    vk = list(range(int(t1) - int(t0)))
                if vk:
                    vi = torch.tensor(vk, device=video.device,
                                      dtype=torch.long) + int(t0)
                    video[0, :, vi] = video_latent[:, vi]
                if hard_anchor.get("has_audio"):
                    a0, a1 = hard_anchor["a0"], hard_anchor["a1"]
                    ak = hard_anchor.get("audio_keep")
                    if ak is None:
                        ak = list(range(int(a1) - int(a0)))
                    if ak:
                        ai = torch.tensor(ak, device=audio.device,
                                          dtype=torch.long) + int(a0)
                        audio[0, :, :, ai] = audio_latent[:, :, ai]
            latent = {"samples": NestedTensor((video, audio))}
        finally:
            if progress_handler is not None:
                try:
                    progress_handler.close()
                except Exception:
                    pass
            if engine is not None:
                engine.set_progress(None)
                try:
                    engine.free_vram()
                except Exception:
                    pass

        return io.NodeOutput(latent)

    # -- helpers ------------------------------------------------------------ #
    @classmethod
    def _render_outer_list(cls, engine, options, common, video_latent, audio_latent,
                           video_t, video_h, video_w, total_a, width, height,
                           wins, win_cond_parts, owners, engine_audio=False):
        """Render each outer window as its own request (shared full-video noise draw)."""
        from .windowing import audio_slice_bounds, engine_window_audio_bounds
        gen = torch.Generator().manual_seed(int(common["seed"]) & 0xFFFFFFFFFFFFFFFF)
        full_nv = torch.randn((LATENT_CH, video_t, video_h, video_w), generator=gen, dtype=torch.float32)
        full_na = (torch.randn((AUDIO_CH, AUDIO_STREAMS, total_a), generator=gen, dtype=torch.float32)
                   if total_a > 0 else None)
        mv_full = common.get("mask_video")
        ma_full = common.get("mask_audio")
        ctl_full = common.get("control_latent")
        results = []
        for idx, (s, l) in enumerate(wins):
            owner = int(owners[idx]) if owners is not None and idx < len(owners) else 0
            owner = max(0, min(owner, len(win_cond_parts) - 1))
            cp = win_cond_parts[owner]
            cw = dict(cls._window_common(common, cp) if cp is not None else common)
            if engine_audio:
                a0, a1 = engine_window_audio_bounds(s, l, video_t, total_a, idx, len(wins))
            else:
                a0, a1 = audio_slice_bounds(s, l, video_t, total_a)
            cw["keyframes"] = cls._window_keyframes(
                cw.get("keyframes") or [], s, l, video_t, a0, a1, total_a)
            if ctl_full is not None:
                cw["control_latent"] = ctl_full[:, s:s + l]
            v_slice = video_latent[:, s:s + l]
            a_slice = audio_latent[:, :, a0:a1] if (audio_latent is not None and a1 > a0) else None
            mv = mv_full[:, s:s + l] if mv_full is not None else None
            ma = ma_full[:, :, a0:a1] if (ma_full is not None and a1 > a0) else None
            nv = full_nv[:, s:s + l]
            na = full_na[:, :, a0:a1] if (full_na is not None and a1 > a0) else None
            skip_v = mv is not None and not bool((mv > 0.5).any())
            skip_a = (a_slice is None) or (ma is not None and not bool((ma > 0.5).any()))
            if skip_v and skip_a:
                v_out = v_slice.clone()
                a_out = a_slice.clone() if a_slice is not None else None
                skipped = True
            else:
                v_out, a_out = cls._render(engine, options, cw, v_slice, a_slice, width, height, mv, ma, nv, na)
                v_out = v_out[0]
                a_out = a_out[0] if a_out is not None else None
                skipped = False
            results.append({"s": s, "l": l, "a0": a0, "a1": a1, "v": v_out, "a": a_out,
                            "skipped": skipped, "owner": owner})
        return results

    @classmethod
    def _window_keyframes(cls, blocks, win_start, win_len, total_t, win_a0, win_a1, total_a):
        """Crop full-timeline keyframes to an outer window (engine pack_single_window rules)."""
        from .windowing import frame_at_latent
        if not blocks:
            return []
        total_frames = frame_at_latent(total_t)
        win_px_begin = frame_at_latent(win_start)
        win_px_end = frame_at_latent(win_start + win_len)
        out = []
        for blk in blocks:
            idx = int(blk.get("resolved_frame_index", blk.get("frame_index", 0)))
            z = blk.get("latent")
            zt = None
            kf_frames = None
            if z is not None:
                zt = z
                if zt.ndim == 5 and int(zt.shape[0]) == 1:
                    zt = zt[0]
                if zt.ndim != 4 or int(zt.shape[0]) != LATENT_CH:
                    raise TelaError(f"keyframe latent must be [24,t,h,w], got {tuple(zt.shape)}")
                t = int(zt.shape[1])
                if t == 1:
                    kf_frames = 1
                elif av_latent.valid_latent_t(t):
                    kf_frames = av_latent.output_frames(t)
                else:
                    raise TelaError(f"keyframe latent has invalid H3 time dimension {t}")
            za = blk.get("audio_latent")
            zat = None
            if za is not None:
                zat = za
                if zat.ndim == 4 and int(zat.shape[0]) == 1:
                    zat = zat[0]
                if zat.ndim != 3:
                    zat = None
            if kf_frames is None:
                if zat is None:
                    continue
                raise TelaError("windowed keyframe with audio only needs a video latent to resolve its span")
            resolved = av_latent.resolve_guide_frame_index(idx, total_frames, kf_frames)
            if resolved >= win_px_end or resolved + kf_frames <= win_px_begin:
                continue
            use_t = 0
            rel_px = 0
            v_crop = None
            if zt is not None:
                tok_begin = 0
                while (tok_begin < int(zt.shape[1])
                       and resolved + frame_at_latent(tok_begin) < win_px_begin):
                    tok_begin += 5
                if tok_begin < int(zt.shape[1]):
                    start_px = resolved + frame_at_latent(tok_begin)
                    if start_px < win_px_end:
                        avail = win_px_end - start_px
                        for k in range(int(zt.shape[1]) - tok_begin, 0, -1):
                            if frame_at_latent(k) <= avail:
                                use_t = k
                                break
                        if use_t > 0:
                            rel_px = start_px - win_px_begin
                            v_crop = zt[:, tok_begin:tok_begin + use_t].unsqueeze(0).contiguous()
            a_crop = None
            a_rel_frame = None
            if zat is not None and win_a1 > win_a0:
                cond_a0 = AUDIO_FRAME_RESCALE * float(resolved)
                j0 = max(0, int(math.ceil(float(win_a0) - cond_a0)))
                j1 = min(int(zat.shape[2]), int(math.ceil(float(win_a1) - cond_a0)))
                if j1 > j0:
                    a_crop = zat[:, :, j0:j1].unsqueeze(0).contiguous()
                    a_rel_frame = (cond_a0 + float(j0) - float(win_a0)) / AUDIO_FRAME_RESCALE
            if v_crop is None and a_crop is None:
                continue
            item = {"resolved_frame_index": int(rel_px), "latent": v_crop, "audio_latent": a_crop}
            if a_rel_frame is not None:
                item["audio_frame_index"] = float(a_rel_frame)
            out.append(item)
        return out

    @classmethod
    def _assemble_blended(cls, results, video_t, video_h, video_w, total_a, weighted_audio=True):
        """Blend outer-window results (video: pyramid ramps over actual overlaps)."""
        n = len(results)
        acc_v = torch.zeros(LATENT_CH, video_t, video_h, video_w, dtype=torch.float32)
        wsum_v = torch.zeros(1, video_t, 1, 1, dtype=torch.float32)
        acc_a = torch.zeros(AUDIO_CH, AUDIO_STREAMS, total_a, dtype=torch.float32)
        wsum_a = torch.zeros(1, 1, total_a, dtype=torch.float32)
        covered_a = torch.zeros(total_a, dtype=torch.uint8)
        for idx, r in enumerate(results):
            s, l = r["s"], r["l"]
            v = r["v"]
            left_ov = (results[idx - 1]["s"] + results[idx - 1]["l"] - s) if idx > 0 else 0
            right_ov = ((s + l) - results[idx + 1]["s"]) if idx + 1 < n else 0
            wts = [1.0] * l
            lo = min(max(int(left_ov), 0), l)
            for i_ in range(lo):
                wts[i_] = min(wts[i_], (i_ + 1) / (lo + 1))
            ro = min(max(int(right_ov), 0), l)
            for i_ in range(ro):
                wts[l - 1 - i_] = min(wts[l - 1 - i_], (i_ + 1) / (ro + 1))
            wv = torch.tensor(wts, dtype=torch.float32).view(1, l, 1, 1)
            acc_v[:, s:s + l] += v * wv
            wsum_v[:, s:s + l] += wv
            a = r["a"]
            a0, a1 = r["a0"], r["a1"]
            if a is not None and int(a.shape[2]) > 0 and a1 > a0:
                k = min(int(a.shape[2]), a1 - a0)
                if weighted_audio:
                    prev_a1 = results[idx - 1]["a1"] if idx > 0 else 0
                    next_a0 = results[idx + 1]["a0"] if idx + 1 < n else total_a
                    left_a = max(0, min(prev_a1, a0 + k) - a0) if idx > 0 else 0
                    right_a = max(0, (a0 + k) - max(next_a0, a0)) if idx + 1 < n else 0
                    awts = [1.0] * k
                    lo = min(left_a, k)
                    for i_ in range(lo):
                        awts[i_] = min(awts[i_], (i_ + 1) / (lo + 1))
                    ro = min(right_a, k)
                    for i_ in range(ro):
                        awts[k - 1 - i_] = min(awts[k - 1 - i_], (i_ + 1) / (ro + 1))
                    wa = torch.tensor(awts, dtype=torch.float32).view(1, 1, k)
                    acc_a[:, :, a0:a0 + k] += a[:, :, :k] * wa
                    wsum_a[:, :, a0:a0 + k] += wa
                else:
                    acc_a[:, :, a0:a0 + k] = a[:, :, :k]
                    covered_a[a0:a0 + k] = 1
        video = acc_v / wsum_v.clamp(min=1e-6)
        if weighted_audio:
            audio = acc_a / wsum_a.clamp(min=1e-6)
            covered_a = (wsum_a[0, 0] > 0).to(torch.uint8)
        else:
            audio = acc_a
        last = torch.zeros(AUDIO_CH, AUDIO_STREAMS, dtype=torch.float32)
        for t in range(total_a):
            if covered_a[t]:
                last = audio[:, :, t]
            else:
                audio[:, :, t] = last
        return video.unsqueeze(0), audio.unsqueeze(0)

    @classmethod
    def _assemble_cut(cls, results, video_t, video_h, video_w, total_a):
        """Blend windows inside each split-cond region, hard-cut between regions."""
        if not results:
            raise TelaError("TelaH3Sampler: no window results to assemble")
        regions = []
        for idx, r in enumerate(results):
            if regions and regions[-1]["owner"] == r["owner"]:
                regions[-1]["end"] = r["s"] + r["l"]
                regions[-1]["indices"].append(idx)
            else:
                regions.append({"start": r["s"], "end": r["s"] + r["l"],
                                "owner": r["owner"], "indices": [idx]})
        out_v = torch.zeros(LATENT_CH, video_t, video_h, video_w, dtype=torch.float32)
        out_a = torch.zeros(AUDIO_CH, AUDIO_STREAMS, total_a, dtype=torch.float32)
        from .windowing import frame_at_latent
        def tick_at(k):
            return max(0, min(total_a, int(round(frame_at_latent(k) * AUDIO_FRAME_RESCALE))))
        reg_audio = []
        reg_video = []
        reg_a_bounds = []
        for reg in regions:
            sub = [results[i] for i in reg["indices"]]
            rv, ra = cls._assemble_blended(sub, video_t, video_h, video_w, total_a, weighted_audio=True)
            rv = rv[0]
            ra = ra[0]
            start, end = reg["start"], reg["end"]
            a_start, a_end = tick_at(start), tick_at(end)
            reg_audio.append(ra)
            reg_video.append(rv)
            reg_a_bounds.append((a_start, a_end))
            reg["a_start"], reg["a_end"] = a_start, a_end
        for ri, reg in enumerate(regions):
            start = reg["start"]
            cut_start = start if ri > 0 else 0
            cut_end = regions[ri + 1]["start"] if ri + 1 < len(regions) else video_t
            if cut_end > reg["end"]:
                cut_end = reg["end"]
            if cut_end <= cut_start:
                continue
            out_v[:, cut_start:cut_end] = reg_video[ri][:, cut_start:cut_end]
            cut_a0 = reg["a_start"] if ri > 0 else 0
            cut_a1 = tick_at(regions[ri + 1]["start"]) if ri + 1 < len(regions) else total_a
            cut_a1 = min(cut_a1, reg["a_end"])
            if cut_a1 > cut_a0:
                ra = reg_audio[ri]
                seg = ra[:, :, cut_a0:cut_a1]
                if seg.shape[2] < cut_a1 - cut_a0:
                    pad = torch.zeros(AUDIO_CH, AUDIO_STREAMS, cut_a1 - cut_a0, dtype=torch.float32)
                    pad[:, :, :seg.shape[2]] = seg
                    seg = pad
                out_a[:, :, cut_a0:cut_a1] = seg
        # short audio crossfade at region cuts using the previous region's overlap tail
        for ri in range(1, len(regions)):
            cut_a = tick_at(regions[ri]["start"])
            prev_a0, prev_a1 = reg_a_bounds[ri - 1]
            curr_a0, curr_a1 = reg_a_bounds[ri]
            avail_prev = max(0, prev_a1 - cut_a)
            avail_curr = max(0, curr_a1 - cut_a)
            if avail_prev <= 0 or avail_curr <= 0:
                continue
            fade = min(4, avail_prev, avail_curr)
            if fade <= 0:
                continue
            prev_seg = reg_audio[ri - 1][:, :, cut_a:cut_a + fade]
            curr_seg = out_a[:, :, cut_a:cut_a + fade].clone()
            if prev_seg.shape[2] < fade:
                continue
            for k in range(fade):
                w_prev = 0.5 * (1.0 + math.cos(math.pi * (k + 0.5) / fade))
                out_a[:, :, cut_a + k] = w_prev * prev_seg[:, :, k] + (1.0 - w_prev) * curr_seg[:, :, k]
        return out_v.unsqueeze(0), out_a.unsqueeze(0)

    @classmethod
    def _run_outer_windows(cls, engine, options, common, video_latent, audio_latent,
                           video_t, video_h, video_w, total_a, width, height,
                           wins, win_cond_parts, owners, assembly="legacy", split_mode="blend",
                           engine_audio=False):
        results = cls._render_outer_list(
            engine, options, common, video_latent, audio_latent,
            video_t, video_h, video_w, total_a, width, height,
            wins, win_cond_parts or [None], owners, engine_audio=engine_audio)
        if assembly == "cut":
            return cls._assemble_cut(results, video_t, video_h, video_w, total_a)
        if assembly == "blend":
            return cls._assemble_blended(results, video_t, video_h, video_w, total_a, weighted_audio=True)
        return cls._assemble_blended(results, video_t, video_h, video_w, total_a, weighted_audio=False)

    @classmethod
    def _render(cls, engine, options, common, video_latent, audio_latent, width, height,
                mask_video=None, mask_audio=None, noise_video=None, noise_audio=None):
        """Synthesize + render one request; returns (video[1,24,T,H,W], audio[1,32,2,Ta]).

        mask_video/mask_audio override the common masks for this request (per-window
        slices); None means "use the common ones". noise_video/noise_audio override
        the target noise (windowed runs pass slices of one shared full-video draw so
        overlapping frames carry identical noise across window seams)."""
        cw = common
        if mask_video is not None or mask_audio is not None:
            cw = dict(common)
            cw["mask_video"] = mask_video
            cw["mask_audio"] = mask_audio
        tensors = _synthesize_request(cw, video_latent, audio_latent, noise_video, noise_audio)
        req_path = cls._write_temp_request(tensors)
        try:
            vt = int(tensors["video_t"].item())
            vw = int(tensors["video_w"].item())
            vh = int(tensors["video_h"].item())
            inputs, keepalive = cls._build_request_inputs(req_path, vw, vh, vt, common["seed"])
            outputs = engine.render(inputs)
            del keepalive
            av = build_av_latent(outputs, width, height, engine)
            return av["samples"].tensors[0], av["samples"].tensors[1]
        finally:
            cls._unlink(req_path)

    @classmethod
    def _run_windowed(cls, engine, options, common, video_latent, audio_latent,
                      video_t, video_h, video_w, total_a, window_t, overlap_steps, width, height,
                      joint_table=None, windows=None, window_owners=None):
        """Denoise the AV latent in sliding windows and blend (video: pyramid weights,
        audio: contiguous placement + tail fill). Softer than a hard cut; not OBVPM
        per-step blending (the engine cannot resume mid-sampling across requests).

        With a joint table (H3 Joint Conditioning), each window renders under the clip
        that owns its first step (table['owners']), i.e. per-window conditioning.
        Explicit `windows`/`window_owners` (auto mode) replace the regular grid and
        the owner lookup; each slice still goes through the engine, whose built-in
        windowing applies inside a slice when it does not fit."""
        from .windowing import plan_windows, audio_slice_bounds
        wins = windows if windows is not None else plan_windows(video_t, window_t, overlap_steps)
        n = len(wins)
        # One shared noise draw for every window (same seed/order as a single-pass run),
        # so overlapping frames get identical noise -> no temporal boil at window seams.
        gen = torch.Generator().manual_seed(int(common["seed"]) & 0xFFFFFFFFFFFFFFFF)
        full_nv = torch.randn((LATENT_CH, video_t, video_h, video_w), generator=gen, dtype=torch.float32)
        full_na = torch.randn((AUDIO_CH, AUDIO_STREAMS, total_a), generator=gen, dtype=torch.float32) if total_a > 0 else None
        acc_v = torch.zeros(LATENT_CH, video_t, video_h, video_w, dtype=torch.float32)
        wsum_v = torch.zeros(1, video_t, 1, 1, dtype=torch.float32)
        acc_a = torch.zeros(AUDIO_CH, AUDIO_STREAMS, total_a, dtype=torch.float32)
        covered_a = torch.zeros(total_a, dtype=torch.uint8)
        mv_full = common.get("mask_video")
        ma_full = common.get("mask_audio")
        ctl_full = common.get("control_latent")
        for idx, (s, l) in enumerate(wins):
            cw = dict(common)
            if joint_table and joint_table.get("conds"):
                conds = joint_table["conds"]
                if window_owners is not None and idx < len(window_owners):
                    owner = int(window_owners[idx])
                else:
                    owners = joint_table.get("owners") or []
                    owner = int(owners[s]) if s < len(owners) else 0
                if not 0 <= owner < len(conds):
                    owner = 0
                cw = cls._window_common(common, conds[owner])
            if ctl_full is not None:
                cw["control_latent"] = ctl_full[:, s:s + l]
            v_slice = video_latent[:, s:s + l]
            a0, a1 = audio_slice_bounds(s, l, video_t, total_a)
            a_slice = audio_latent[:, :, a0:a1] if a1 > a0 else None
            mv = mv_full[:, s:s + l] if mv_full is not None else None
            ma = ma_full[:, :, a0:a1] if ma_full is not None and a1 > a0 else None
            nv = full_nv[:, s:s + l]
            na = full_na[:, :, a0:a1] if (full_na is not None and a1 > a0) else None
            v, a = cls._render(engine, options, cw, v_slice, a_slice, width, height, mv, ma, nv, na)
            v = v[0]
            # Blend ramps follow the ACTUAL overlap with each neighbour (anchored
            # windows overlap only over held heads; the regular grid is uniform).
            left_ov = (wins[idx - 1][0] + wins[idx - 1][1] - s) if idx > 0 else 0
            right_ov = ((s + l) - wins[idx + 1][0]) if idx + 1 < n else 0
            wts = [1.0] * l
            lo = min(max(int(left_ov), 0), l)
            for i_ in range(lo):
                wts[i_] = min(wts[i_], (i_ + 1) / (lo + 1))
            ro = min(max(int(right_ov), 0), l)
            for i_ in range(ro):
                wts[l - 1 - i_] = min(wts[l - 1 - i_], (i_ + 1) / (ro + 1))
            wv = torch.tensor(wts, dtype=torch.float32).view(1, l, 1, 1)
            acc_v[:, s:s + l] += v * wv
            wsum_v[:, s:s + l] += wv
            if a is not None:
                a = a[0]
                k = min(a.shape[2], a1 - a0)
                if k > 0:
                    acc_a[:, :, a0:a0 + k] = a[:, :, :k]
                    covered_a[a0:a0 + k] = 1
        video = acc_v / wsum_v.clamp(min=1e-6)
        audio = acc_a
        last = torch.zeros(AUDIO_CH, AUDIO_STREAMS, dtype=torch.float32)
        for t in range(total_a):
            if covered_a[t]:
                last = audio[:, :, t]
            else:
                audio[:, :, t] = last
        return video.unsqueeze(0), audio.unsqueeze(0)

    @classmethod
    def _window_common(cls, common, cond):
        """Per-window conditioning overrides from a cond-parts dict (or legacy cond list)."""
        if isinstance(cond, dict) and "text_states" in cond:
            cp = cond
        else:
            cp = cls._cond_parts_from_list(cond)
        cw = dict(common)
        cw["text_states"] = cp["text_states"]
        cw["tags"] = cp["tags"]
        cw["refs"] = cp["refs"]
        cw["keyframes"] = list(cp["keyframes"]) + list(common.get("extra_keyframes") or [])
        cw["cond_dict"] = cp["cond_dict"]
        return cw

    @staticmethod
    def _extract_entry(entry):
        """Extract (text_states, tags, info) from one ComfyUI conditioning entry [tensor, info]."""
        if not isinstance(entry, (list, tuple)) or len(entry) < 1:
            raise TelaError("TelaH3Sampler expects conditioning entries [text_states, info].")
        tensor = entry[0]
        info = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        if not torch.is_tensor(tensor):
            raise TelaError("TelaH3Sampler expects conditioning entries [text_states, info].")
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            text_states = tensor.squeeze(0)
        elif tensor.ndim == 2:
            text_states = tensor
        else:
            raise TelaError(f"TelaH3Sampler expects a single text conditioning [1, L, 5120], got {tuple(tensor.shape)}")
        tags = info.get("minimax_token_tags")
        if tags is None:
            tags = torch.ones(text_states.shape[0], dtype=torch.long)
        else:
            tags = tags.reshape(-1)
        return text_states, tags, info

    @classmethod
    def _cond_parts(cls, entry):
        text_states, tags, info = cls._extract_entry(entry)
        return {
            "text_states": text_states,
            "tags": tags,
            "refs": info.get("minimax_refs") or [],
            "keyframes": info.get("minimax_keyframes") or [],
            "cond_dict": info,
        }

    @classmethod
    def _cond_parts_from_list(cls, cond_list):
        if not isinstance(cond_list, (list, tuple)) or len(cond_list) != 1:
            raise TelaError(
                f"TelaH3Sampler expects a single conditioning entry, got {0 if not cond_list else len(cond_list)}.")
        return cls._cond_parts(cond_list[0])

    @staticmethod
    def _extract_text(positive):
        if len(positive) != 1:
            raise TelaError(
                f"TelaH3Sampler expects a single conditioning, got {len(positive)} entries "
                "(multi-entry conditioning needs Tela H3 Context Windows split_cond; "
                "scheduled/multi-keyframe CLIP conditioning is not supported)."
            )
        text_states, tags, _ = TelaH3Sampler._extract_entry(positive[0])
        return text_states, tags

    @classmethod
    def _apply_continue_anchor(cls, video_latent, audio_latent, mask_video, mask_audio,
                               continue_latent, cont_cfg, video_t, video_h, video_w):
        """Apply a tela --extend anchor (tail/head) to the target latent clean/mask or keyframes."""
        try:
            src_video, src_audio, _, src_vh, src_vw, _, _ = cls._extract_latent(continue_latent)
        except Exception as exc:
            raise TelaError(f"TelaH3Sampler: continue_latent is not a valid AV latent: {exc}") from exc
        if src_vh != video_h or src_vw != video_w:
            raise TelaError(
                f"continue_latent geometry {src_vw}x{src_vh} does not match target {video_w}x{video_h} latent")
        cfg = cont_cfg if isinstance(cont_cfg, dict) else {}
        side = str(cfg.get("side") or "tail").strip().lower()
        if side not in ("tail", "head"):
            raise TelaError(f"TelaH3Continue: unknown side {side!r}; choose tail or head")
        frames_req = int(cfg.get("frames", 39) or 0)
        at = int(cfg.get("at", 0) or 0)
        audio_on = bool(cfg.get("audio", True))
        soft = bool(cfg.get("soft", False))
        from_tail = side == "tail"
        silent_src = bool(isinstance(continue_latent, dict) and continue_latent.get("tela_no_audio"))
        use_audio = bool(audio_on and not silent_src and src_audio is not None and int(src_audio.shape[2]) > 0)
        try:
            sl = av_latent.slice_av_latent(src_video, src_audio if use_audio else None,
                                           frames_req, from_tail, audio_on)
        except av_latent.AVLatentError as exc:
            raise TelaError(f"continue_latent: {exc}") from exc
        anchor_video = sl["video"]
        anchor_audio = sl["audio"] if audio_on else None
        anchor_frames = int(sl["frames"])
        anchor_t = int(sl["t"])
        try:
            target_frames = av_latent.output_frames(int(video_t))
        except av_latent.AVLatentError as exc:
            raise TelaError(f"continue_latent: target latent length is not a valid H3 grid: {exc}") from exc
        if at == 0:
            resolved = 0 if side == "tail" else (target_frames - anchor_frames)
        else:
            resolved = at if at >= 0 else target_frames + at
        try:
            resolved = av_latent.resolve_guide_frame_index(resolved, target_frames, anchor_frames)
        except av_latent.AVLatentError as exc:
            raise TelaError(f"continue_latent: {exc}") from exc
        has_audio = (anchor_audio is not None and int(anchor_audio.shape[2]) > 0 and audio_on)
        hard_anchor = None
        extra_keyframes = []
        if soft:
            kf = {"resolved_frame_index": int(resolved), "latent": anchor_video.unsqueeze(0)}
            if has_audio:
                kf["audio_latent"] = anchor_audio.unsqueeze(0)
            extra_keyframes.append(kf)
        else:
            try:
                av_latent.validate_mask_bridge_span(resolved, anchor_frames, target_frames, has_audio)
            except av_latent.AVLatentError as exc:
                raise TelaError(f"continue_latent: {exc}") from exc
            if has_audio:
                want_audio = (anchor_frames // 3) * 5
                if int(anchor_audio.shape[2]) != want_audio:
                    raise TelaError(
                        f"continue_latent: audio anchor has {int(anchor_audio.shape[2])} ticks, "
                        f"expected {want_audio} for {anchor_frames} frames")
                if audio_latent is None:
                    raise TelaError("continue_latent with audio requires a target AV latent with audio")
            t0 = (resolved // 17) * 5
            if t0 < 0 or t0 + anchor_t > video_t:
                raise TelaError("continue_latent: video anchor exceeds target latent length")
            if anchor_t != int(anchor_video.shape[1]):
                raise TelaError("continue_latent: anchor video latent length mismatch")
            clean_video = video_latent.clone()
            eff_mask_video = mask_video.clone() if mask_video is not None else torch.ones_like(video_latent)
            seg_mask = eff_mask_video[:, t0:t0 + anchor_t]
            if bool((seg_mask < 0.5).any()):
                old = video_latent[:, t0:t0 + anchor_t]
                pinned = (seg_mask < 0.5).expand_as(old)
                if not torch.allclose(old[pinned], anchor_video.expand_as(old)[pinned], atol=1e-5, rtol=1e-4):
                    raise TelaError("continue_latent conflicts with existing pinned video frames (noise_mask)")
            clean_video[:, t0:t0 + anchor_t] = anchor_video
            # Soft-hold profile for the video anchor (ramp/edge/hold);
            # default 0 / 0 / 0 keeps the legacy hard hold bit-for-bit.
            try:
                v_ramp = max(0, int(cfg.get("mask_ramp_frames", 0) or 0))
                v_edge = max(0.0, min(1.0, float(cfg.get("mask_ramp_edge", 0.0) or 0.0)))
                v_hold = max(0.0, min(1.0, float(cfg.get("mask_hold", 0.0) or 0.0)))
            except (TypeError, ValueError):
                v_ramp, v_edge, v_hold = 0, 0.0, 0.0
            if anchor_t <= 0:
                prof = []
            elif v_ramp <= 0 or v_edge == v_hold:
                prof = [v_hold] * anchor_t
            else:
                starts_v = [pixel_frame_count(k) for k in range(anchor_t)]
                ends_v = starts_v[1:] + [int(anchor_frames)]
                if side == "tail":   # extend: join at the window's end
                    dist_v = [int(anchor_frames) - e for e in ends_v]
                else:                # prepend: join at the window's start
                    dist_v = starts_v
                prof = [v_edge + (v_hold - v_edge) * min(1.0, max(0.0, d / float(v_ramp)))
                        for d in dist_v]
            prof_t = torch.tensor(prof, device=eff_mask_video.device,
                                  dtype=eff_mask_video.dtype)
            eff_mask_video[:, t0:t0 + anchor_t] = prof_t.view(1, anchor_t, 1, 1)
            video_keep = [i for i, v in enumerate(prof) if float(v) == 0.0]
            audio_keep = []
            clean_audio = audio_latent.clone() if audio_latent is not None else None
            eff_mask_audio = mask_audio.clone() if mask_audio is not None else None
            a0 = a1 = 0
            if has_audio:
                if eff_mask_audio is None:
                    eff_mask_audio = torch.ones_like(audio_latent)
                a0 = (resolved // 51) * 85
                atk = int(anchor_audio.shape[2])
                if clean_audio is None or a0 < 0 or a0 + atk > int(clean_audio.shape[2]):
                    raise TelaError("continue_latent: audio anchor exceeds target audio latent")
                if eff_mask_audio is not None:
                    aseg = eff_mask_audio[:, :, a0:a0 + atk]
                    if bool((aseg < 0.5).any()):
                        old = clean_audio[:, :, a0:a0 + atk]
                        pinned = (aseg < 0.5).expand_as(old)
                        if not torch.allclose(old[pinned], anchor_audio.expand_as(old)[pinned], atol=1e-5, rtol=1e-4):
                            raise TelaError("continue_latent conflicts with existing pinned audio frames")
                clean_audio[:, :, a0:a0 + atk] = anchor_audio
                eff_mask_audio[:, :, a0:a0 + atk] = 0.0
                # Optional half-cosine release ramp on the anchored audio's
                # trailing ticks (facing the generated region), scaled to the
                # requested audio denoise level.  Used by H3 Studio extend so
                # its handover matches H3MCtxApplyPins(masked_audio_feather=8)
                # instead of switching hard 0 -> audio_denoise at the seam.
                try:
                    af = max(0, min(int(cfg.get("audio_feather", 0) or 0), atk))
                    at = max(0.0, min(1.0, float(cfg.get("audio_mask_target", 1.0))))
                except (TypeError, ValueError):
                    af, at = 0, 1.0
                if af > 0 and at > 0.0:
                    i = torch.arange(1, af + 1,
                                     device=eff_mask_audio.device,
                                     dtype=eff_mask_audio.dtype)
                    ramp = (0.5 - 0.5 * torch.cos(torch.pi * i / float(af))) * at
                    eff_mask_audio[:, :, a0 + atk - af:a0 + atk] = \
                        ramp.view(1, 1, af)
                audio_keep = [i for i in range(atk)
                              if float(eff_mask_audio[0, 0, a0 + i]) == 0.0]
                a1 = a0 + atk
            if not bool((eff_mask_video > 0.5).any()):
                raise TelaError("continue_latent anchor covers 100% of target video; no frames left to generate")
            video_latent, audio_latent = clean_video, clean_audio
            mask_video, mask_audio = eff_mask_video, eff_mask_audio
            hard_anchor = {"t0": int(t0), "t1": int(t0 + anchor_t),
                           "a0": int(a0), "a1": int(a1), "has_audio": bool(has_audio),
                           "video_keep": video_keep, "audio_keep": audio_keep}
        return video_latent, audio_latent, mask_video, mask_audio, extra_keyframes, hard_anchor

    @staticmethod
    def _extract_latent(latent_image):
        samples = latent_image["samples"]
        if not samples.is_nested or len(samples.tensors) != 2:
            raise TelaError("TelaH3Sampler expects a MiniMax H3 AV latent (nested video+audio).")
        video = samples.tensors[0]                         # [1, 24, T, H, W]
        audio = samples.tensors[1]                         # [1, 32, 2, T40]
        if video.ndim == 5 and video.shape[0] == 1:
            video = video.squeeze(0)                       # [1,24,T,H,W] -> [24,T,H,W]
        if audio.ndim == 4 and audio.shape[0] == 1:
            audio = audio.squeeze(0)                       # [1,32,2,T] -> [32,2,T]
        if video.ndim != 4 or video.shape[0] != 24:
            raise TelaError(f"TelaH3Sampler expects batch-1 video latent [1, 24, T, H, W], got {tuple(video.shape)}")
        if audio.ndim != 3 or audio.shape[0] != 32 or audio.shape[1] != 2:
            raise TelaError(f"TelaH3Sampler expects batch-1 audio latent [1, 32, 2, T], got {tuple(audio.shape)}")
        # Denoise mask (OBVPM pins / H3 Joint Audio Mask write latent["noise_mask"]):
        # 1 = generate, 0 = preserve. None -> fully open.
        mask_video = None
        mask_audio = None
        noise_mask = latent_image.get("noise_mask") if isinstance(latent_image, dict) else None
        if noise_mask is not None:
            tensors = getattr(noise_mask, "tensors", None)
            if tensors is not None and len(tensors) >= 2:
                raw_video, raw_audio = tensors[0], tensors[1]
            elif isinstance(noise_mask, torch.Tensor):
                raw_video, raw_audio = noise_mask, None
            else:
                raw_video = raw_audio = None
            # Canonicalize to the engine shapes ([24,T,H,W] / [32,2,Ta]) once, so the
            # windowing slicing and the spectral guard see one form regardless of how
            # the mask was written ([1,1,T,H,W], [2,Ta], ...).
            try:
                if raw_video is not None:
                    mask_video = _expand_video_mask(raw_video, int(video.shape[1]), int(video.shape[2]), int(video.shape[3]))
                if raw_audio is not None:
                    mask_audio = _expand_audio_mask(raw_audio, int(audio.shape[2]))
            except RequestSynthError as exc:
                raise TelaError(str(exc)) from exc
        return video, audio, int(video.shape[1]), int(video.shape[2]), int(video.shape[3]), mask_video, mask_audio

    @staticmethod
    def _write_temp_request(tensors) -> str:
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".safetensors", prefix="tela_req_")
        os.close(fd)
        write_request(tensors, path)
        return path

    @staticmethod
    def _unlink(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    @staticmethod
    def _build_request_inputs(req_path: str, video_w: int, video_h: int, video_t: int, seed: int):
        keepalive: list = []
        inp = TelaInputs()
        path_b = req_path.encode("utf-8")
        inp.request = path_b
        keepalive.append(path_b)
        inp.width = video_w * SPATIAL_DOWNSCALE
        inp.height = video_h * SPATIAL_DOWNSCALE
        inp.frames = pixel_frame_count(video_t)
        inp.seed = int(seed)
        inp.cfg_scale = 0.0   # request mode: no uncond layout exists yet (B3)
        inp.prompt = b""
        return inp, keepalive



def _latent_video(latent):
    """Video stream [B, C, T, H, W] from an AV latent (dict / nested) or a bare video latent."""
    samples = latent.get("samples") if isinstance(latent, dict) else latent
    if getattr(samples, "is_nested", False):
        return samples.tensors[0]
    return samples


class TelaH3LatentInfo(io.ComfyNode):
    """H3 latent geometry readout for upscale/resize setup: pixel frames/width/height from a
    latent, plus the same aspect converted to a megapixel budget (convenient for feeding a
    latent upscale node)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3LatentInfo",
            display_name="Tela H3 Latent Info",
            category=CATEGORY,
            description="Reads H3 pixel frames/width/height from a latent. With megapixels > 0, "
                        "width_megapixels/height_megapixels give the same aspect at that total-pixel "
                        "budget (1 MP = 1024x1024, sides rounded to 32px) — feed them into a latent "
                        "upscale/resize node.",
            inputs=[
                io.Latent.Input("latent", tooltip="AV latent or video latent [B, C, T, H, W]"),
                io.Float.Input("megapixels", default=0.0, min=0.0, max=64.0, step=0.01,
                               tooltip="Target megapixels for the converted size (1 MP = 1024x1024). 0 = unchanged."),
            ],
            outputs=[
                io.Int.Output("frames", tooltip="Pixel frame count at 24 fps, (T-2)//5*17+5"),
                io.Int.Output("width", tooltip="Latent width in pixels (latent_w * 16)"),
                io.Int.Output("height", tooltip="Latent height in pixels (latent_h * 16)"),
                io.Int.Output("width_megapixels", tooltip="Width at the megapixels budget (unchanged when 0)"),
                io.Int.Output("height_megapixels", tooltip="Height at the megapixels budget (unchanged when 0)"),
            ],
        )

    @classmethod
    def execute(cls, latent, megapixels=0.0):
        if latent is None:
            raise ValueError("TelaH3LatentInfo: latent input is disconnected. Connect a latent source.")
        video = _latent_video(latent)
        t = int(video.shape[2])
        if t < 2 or (t - 2) % 5:
            raise ValueError(f"H3 video latent needs 5n+2 temporal slices, got T={t}")
        frames = (t - 2) // 5 * 17 + 5
        width = int(video.shape[4]) * 16
        height = int(video.shape[3]) * 16
        mp = float(megapixels or 0.0)
        if mp > 0:
            scale = ((mp * 1024 * 1024) / (width * height)) ** 0.5
            width_mp = max(32, round(width * scale / 32) * 32)
            height_mp = max(32, round(height * scale / 32) * 32)
        else:
            width_mp, height_mp = width, height
        logger.info("[TelaEngine] latent info: T=%d -> %dx%d · %d frames · %.2f MP -> %dx%d",
                    t, width, height, frames, mp, width_mp, height_mp)
        return io.NodeOutput(frames, width, height, width_mp, height_mp)


# --------------------------------------------------------------------------- #
# Tela AV latent handoff: tela_av_latent_v1 save/load + continue settings
# --------------------------------------------------------------------------- #
def _resolve_output_path(path: str) -> str:
    p = os.path.expanduser(str(path or "").strip())
    if not p:
        raise TelaError("empty output path")
    if not os.path.isabs(p):
        base = None
        try:
            base = folder_paths.get_output_directory()
        except Exception:
            base = getattr(folder_paths, "output_directory", None)
        if not base:
            base = os.getcwd()
        p = os.path.join(base, p)
    return os.path.abspath(p)


class TelaH3SaveAVLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3SaveAVLatent",
            display_name="Tela H3 Save AV Latent",
            category=CATEGORY,
            description="Save the sampler's AV latent as Tela's lossless tela_av_latent_v1 .safetensors "
                        "(video + audio) for `tela decode`, `--extend <latent>` or `--canvas <latent>`.",
            inputs=[
                io.Latent.Input("latent", tooltip="AV latent (nested video+audio) from Tela H3 Sampler."),
                io.String.Input("path", default="tela_latents/tela_av_latent.safetensors",
                                tooltip="Absolute path, or path relative to ComfyUI's output directory. Overwritten atomically."),
            ],
            outputs=[io.String.Output("path", tooltip="Full path of the written tela_av_latent_v1 file.")],
        )

    @classmethod
    def execute(cls, latent, path):
        if latent is None:
            raise TelaError("Tela H3 Save AV Latent: latent input is disconnected.")
        samples = latent.get("samples") if isinstance(latent, dict) else latent
        audio = None
        if getattr(samples, "is_nested", False):
            tensors = samples.tensors
            if len(tensors) != 2:
                raise TelaError("Tela H3 Save AV Latent expects a nested AV latent (video + audio).")
            video = tensors[0]
            audio = tensors[1]
        else:
            video = samples
        if video.ndim == 5 and int(video.shape[0]) == 1:
            video = video[0]
        if audio is not None:
            if audio.ndim == 4 and int(audio.shape[0]) == 1:
                audio = audio[0]
            elif audio.ndim != 3:
                raise TelaError(f"Tela H3 Save AV Latent: unexpected audio latent shape {tuple(audio.shape)}")
        if audio is not None and isinstance(latent, dict) and latent.get("tela_no_audio"):
            audio = None
        out_path = _resolve_output_path(path)
        try:
            written = av_latent.save_av_latent(out_path, video, audio)
        except av_latent.AVLatentError as exc:
            raise TelaError(f"Tela H3 Save AV Latent: {exc}") from exc
        _say(f"saved AV latent: {written}")
        return io.NodeOutput(written)


class TelaH3LoadAVLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3LoadAVLatent",
            display_name="Tela H3 Load AV Latent",
            category=CATEGORY,
            description="Load a Tela tela_av_latent_v1 .safetensors (e.g. written by `tela render --decode=off` "
                        "or Tela H3 Save AV Latent) into a ComfyUI AV latent.",
            inputs=[
                io.String.Input("path", default="tela_latents/tela_av_latent.safetensors",
                                tooltip="Absolute path, or path relative to ComfyUI's output directory."),
            ],
            outputs=[io.Latent.Output(tooltip="AV latent (nested video+audio) ready for Tela H3 Sampler / VAEDecode.")],
        )

    @classmethod
    def execute(cls, path):
        in_path = _resolve_output_path(path)
        try:
            d = av_latent.load_av_latent(in_path)
        except av_latent.AVLatentError as exc:
            raise TelaError(f"Tela H3 Load AV Latent: {exc}") from exc
        video = d["video"].unsqueeze(0)   # [1,24,T,h,w]
        audio = d["audio"]
        silent = audio is None
        if silent:
            ticks = int(av_latent.expected_audio_t(int(video.shape[2])))
            if ticks <= 0:
                ticks = 1
            audio = torch.zeros(AUDIO_CH, AUDIO_STREAMS, ticks, dtype=torch.float32)
        audio = audio.unsqueeze(0)        # [1,32,2,A]
        _say(f"loaded AV latent: {in_path} (T={int(video.shape[2])}, frames={d['info']['frames']}, "
             f"audio_t={'silent' if silent else int(audio.shape[3])})")
        out = {"samples": NestedTensor((video.contiguous(), audio.contiguous()))}
        if silent:
            out["tela_no_audio"] = True
        return io.NodeOutput(out)


class TelaH3Continue(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaH3Continue",
            display_name="Tela H3 Continue",
            category=CATEGORY,
            description="Continuation settings for Tela H3 Sampler's optional continue_latent input "
                        "(tail = new clip continues after the previous clip, head = new clip precedes it). "
                        "Place after Tela H3 Context Windows; optional: without this node the sampler uses "
                        "tail / 39 frames / audio on / hard lock.",
            inputs=[
                io.Custom(TELA_CONFIG_TYPE).Input("tela", tooltip="Tela config from Load Diffusion / LoRA Stack / Context Windows."),
                io.Combo.Input("side", options=["tail", "head"], default="tail",
                               tooltip="tail: put the tail of continue_latent at the start of the new clip and generate after it. head: put its head at the end of the new clip and generate before it."),
                io.Int.Input("frames", default=39, min=0, max=100000,
                             tooltip="Anchor length in pixel frames (0 = whole source clip). Hard lock: 5+17k frames video-only, 39+51k with audio."),
                io.Int.Input("at", default=0, min=-100000, max=100000,
                             tooltip="Anchor placement in target pixel frames; 0 = default (tail: start, head: end), negative counts from the end."),
                io.Boolean.Input("audio", default=True,
                                 tooltip="Include the anchor's audio (locks audio ticks too; hard lock needs 39+51k length and 51-aligned start)."),
                io.Boolean.Input("soft", default=False,
                                 tooltip="Soft keyframe conditioning instead of a hard clean mask lock; allows arbitrary anchor length/offset."),
            ],
            outputs=[io.Custom(TELA_CONFIG_TYPE).Output(display_name="tela")],
        )

    @classmethod
    def execute(cls, tela, side="tail", frames=39, at=0, audio=True, soft=False):
        if not isinstance(tela, dict) or "options" not in tela:
            raise TelaError("TelaH3Continue expects a tela config from Tela H3 Load Diffusion / LoRA Stack.")
        side = str(side or "tail").strip().lower()
        if side not in ("tail", "head"):
            raise TelaError(f"Tela H3 Continue: unknown side {side!r}; choose tail or head")
        frames = int(frames)
        if frames < 0:
            raise TelaError("Tela H3 Continue: frames must be >= 0 (0 = whole source clip)")
        cfg = dict(tela)
        cfg["continue"] = {
            "side": side,
            "frames": frames,
            "at": int(at),
            "audio": bool(audio),
            "soft": bool(soft),
        }
        return io.NodeOutput(cfg)
