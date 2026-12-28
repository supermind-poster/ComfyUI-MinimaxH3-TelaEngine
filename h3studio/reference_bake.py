"""Bake reference-image encodings once for a whole multi-chunk run.

Why: a long driver used to call MiniMaxH3ReferenceToVideo.execute() for every
take, which re-ran the reference VAE encode (and reference presentation) on
the same scene/speaker pictures each time.  Besides costing time, tiny
per-encode differences in the DiT reference latents accumulate as a slow
colour / identity drift along the extend chain.

ReferenceBake mirrors what RefMods do: encode the reference pictures once,
then attach those exact same ``minimax_refs`` latent tensors to every chunk's
conditioning.  Only the text prompt (which changes per chunk in a podcast or
director timeline) is re-encoded through Qwen for each take.

When the real core MiniMax H3 node is not available (unit tests with fake
registries, or an older ComfyUI), bake_images() returns None and the drivers
fall back to the original per-chunk ReferenceToVideo call.
"""

import importlib
import math


def _core_module(reg):
    cls = (reg or {}).get("MiniMaxH3ReferenceToVideo")
    mod_name = getattr(cls, "__module__", None) if cls else None
    if not mod_name:
        return None
    try:
        mod = importlib.import_module("comfy_extras.nodes_minimax_h3")
    except Exception:
        return None
    # Only use the baked path with the real core node, never with a test fake.
    if mod_name != getattr(mod, "__name__", "") and not mod_name.endswith("nodes_minimax_h3"):
        return None
    if getattr(mod, "MiniMaxH3ReferenceToVideo", None) is not cls:
        return None
    for attr in ("_resize", "_encode_ref_audio", "adapt_canvas",
                 "_empty_av_latent", "CANVAS_MULTIPLE", "FPS",
                 "REF_IMAGE_SHORT_EDGE"):
        if not hasattr(mod, attr):
            return None
    return mod


class ReferenceBake:
    """Immutable baked reference presentation + DiT latent blocks."""

    def __init__(self, mod, items, blocks, width, height, ref_image_size):
        self.mod = mod
        self.items = items
        self.blocks = blocks
        self.width = int(width)
        self.height = int(height)
        self.ref_image_size = str(ref_image_size or "full")

    @property
    def count(self):
        return len(self.blocks)

    def describe(self):
        return "%d image ref(s) @ %dx%d" % (self.count, self.width, self.height)

    def condition(self, reg, clip, prompt, width, height, length,
                  vae=None, audio_vae=None, ref_videos=None,
                  ref_video_audios=None, ref_audios=None,
                  ref_image_size=None):
        """Tokenize prompt + baked image refs (+ optional dynamic video/audio refs)."""
        mod = self.mod
        mode = (self.ref_image_size if ref_image_size in (None, "")
                else str(ref_image_size))
        if (int(width), int(height)) != (self.width, self.height) or \
                mode != self.ref_image_size:
            raise ValueError(
                "H3 reference bake was made for %dx%d (%s) but this chunk asks "
                "for %dx%d (%s); keep width/height/ref_image_size constant "
                "across chunks or disable baking."
                % (self.width, self.height, self.ref_image_size, width, height,
                   mode))

        items = [dict(it) for it in self.items]      # same image tensors
        blocks = [dict(b) for b in self.blocks]      # same latent tensors

        # Dynamic references (repaint control video, etc.) are encoded per
        # chunk just as core ReferenceToVideo does; the baked images keep
        # their exact tensors and precede them in the same order.
        if ref_videos or ref_audios:
            frame_count = int(mod.temporal_shape(int(length))[0])
            video_audios = ref_video_audios or {}
            for name, video_frames in (ref_videos or {}).items():
                if video_frames is None:
                    continue
                soundtrack = video_audios.get(
                    "ref_video_audio_" + name.rsplit("_", 1)[-1])
                vh, vw = video_frames.shape[1], video_frames.shape[2]
                cw, ch = mod.adapt_canvas(vw, vh)
                if vw * vh < cw * ch:
                    cw = max(mod.CANVAS_MULTIPLE,
                             round(vw / mod.CANVAS_MULTIPLE) * mod.CANVAS_MULTIPLE)
                    ch = max(mod.CANVAS_MULTIPLE,
                             round(vh / mod.CANVAS_MULTIPLE) * mod.CANVAS_MULTIPLE)
                frames = mod._resize(video_frames, cw, ch, "disabled")
                if frames.shape[0] > frame_count:
                    frames = frames[:frame_count]
                n = frames.shape[0]
                if n < 5:
                    raise ValueError("MiniMax H3 reference videos need at least "
                                     "5 frames (~0.2s at 24 fps)")
                while n % 17 != 5:
                    n -= 1
                frames = frames[:n]
                if soundtrack is not None:
                    items.append({"type": "audio"})
                sample_idx = list(range(0, frames.shape[0], mod.FPS // 2))
                items.append({"type": "video", "data": frames[sample_idx],
                              "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
                if vae is None:
                    continue
                z = vae.encode(frames)
                audio_latent, ref_audio_t = (None, 0)
                if soundtrack is not None and audio_vae is not None:
                    audio_latent, ref_audio_t = mod._encode_ref_audio(
                        audio_vae, soundtrack)
                blocks.append({
                    "kind": "video_audio" if ref_audio_t else "video",
                    "latent_t": z.shape[2], "latent_h": ch // 16,
                    "latent_w": cw // 16, "ref_audio_t": ref_audio_t,
                    "latent": z, "audio_latent": audio_latent,
                })
            for audio in (ref_audios or {}).values():
                if audio is None:
                    continue
                items.append({"type": "audio"})
                if audio_vae is not None:
                    audio_latent, ref_audio_t = mod._encode_ref_audio(
                        audio_vae, audio)
                    blocks.append({"kind": "audio",
                                   "ref_audio_t": ref_audio_t,
                                   "audio_latent": audio_latent})

        tokens = clip.tokenize(prompt, minimax_ref_items=items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if blocks:
            helper = getattr(mod, "node_helpers", None)
            if helper is not None and hasattr(helper, "conditioning_set_values"):
                cond = helper.conditioning_set_values(
                    cond, {"minimax_refs": [dict(b) for b in blocks]})
            else:
                out = []
                for entry in cond:
                    emb = entry[0]
                    meta = (dict(entry[1]) if len(entry) > 1
                            and isinstance(entry[1], dict) else {})
                    meta["minimax_refs"] = [dict(b) for b in blocks]
                    out.append([emb, meta])
                cond = out
        latent = mod._empty_av_latent(int(width), int(height), int(length))[0]
        return cond, latent


def _full_native_frame(mod, img):
    """Keep the input pixels 1:1, padding only up to the 32px VAE grid.

    No downscale, no resample: dimensions already on the canvas grid stay
    untouched; otherwise the right/bottom edge is replicate-padded so the
    VAE gets a valid size without blurring or shrinking the reference.
    """
    h, w = int(img.shape[1]), int(img.shape[2])
    m = int(mod.CANVAS_MULTIPLE)
    pw = (-w) % m
    ph = (-h) % m
    frame = img[:1]
    if pw or ph:
        import torch
        x = frame.movedim(-1, 1)               # [1, C, H, W]
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
        frame = x.movedim(1, -1).contiguous()
    return frame, w + pw, h + ph


def bake_images(reg, vae, audio_vae, width, height, ref_images,
                ref_image_size="full"):
    """Encode ref_images dict once -> ReferenceBake, or None if unavailable.

    ref_image_size:
      full  - keep the source pixels at native resolution (default): no
              downscale, only replicate-pad to the 32px VAE canvas grid.
      max   - core 'max' mode: short edge up to 2048px (never upscaled).
      match - core 'match' mode: shrink to the generation pixel area.
    """
    mod = _core_module(reg)
    if mod is None or not ref_images:
        return None
    mode = str(ref_image_size or "full").strip().lower()
    if mode in ("source", "native", "original", "input"):
        mode = "full"
    if mode not in ("full", "max", "match"):
        mode = "full"
    items, blocks = [], []
    for img in ref_images.values():
        if img is None:
            continue
        h, w = img.shape[1], img.shape[2]
        if mode == "full":
            resized, tw, th = _full_native_frame(mod, img)
        else:
            if mode == "match":
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, mod.REF_IMAGE_SHORT_EDGE / min(w, h))
            tw = max(mod.CANVAS_MULTIPLE,
                     round(w * scale / mod.CANVAS_MULTIPLE) * mod.CANVAS_MULTIPLE)
            th = max(mod.CANVAS_MULTIPLE,
                     round(h * scale / mod.CANVAS_MULTIPLE) * mod.CANVAS_MULTIPLE)
            resized = mod._resize(img[:1], tw, th, "disabled")
        items.append({"type": "image", "data": resized})
        if vae is not None:
            z = vae.encode(resized)
            blocks.append({"kind": "image", "latent_h": th // 16,
                           "latent_w": tw // 16, "latent": z})
    if not items:
        return None
    bake = ReferenceBake(mod, items, blocks, width, height, mode)
    print("[H3RefBake] encoded %s once at %s; every chunk reuses the same tensors"
          % (bake.describe(), mode), flush=True)
    return bake
