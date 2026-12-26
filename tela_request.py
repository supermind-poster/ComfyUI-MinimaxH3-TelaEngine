"""Synthesize a Tela MiniMax H3 DiT request (``request.safetensors``) from ComfyUI tensors.

The request-synthesis path: a ComfyUI sampler node collects the text conditioning and
the AV latent, and this module repacks them into the exact tensor format tela's
``engine::request::read`` expects, so ``tela_render`` can run the full DiT (with all
optimisations) on ComfyUI's conditioning instead of re-encoding from raw prompt/refs.

It replicates tela's ``engine::pack`` (``build_sequence``): logical-order segments +
positions, which tela's ``layout::regroup`` permutes into engine order at read time.

Supported (B1 + B2):
  * T2VA — text + target audio/video.
  * Ref2VA — ``minimax_refs`` blocks (image / video / video+soundtrack / standalone
    audio) become ``ref_img`` / ``ref_audio`` segments with patchified cond rows.
  * FL2VA / guides — ``minimax_keyframes`` become ``cond`` / ``cond_audio`` segments.

NOT yet: CFG (``text_uncond`` pass — B3). The request carries no uncond layout, so the
node guards ``cfg > 1``.

Validation points that need a real GPU run to confirm (flagged inline):
  * text-embedding compatibility (ComfyUI raw Qwen3-VL-32B fp32 -> bf16; matches tela
    only when no PlatoKey is loaded — true for the default 32B encoder).
  * exact RoPE ``positions`` (spatial_axis / frame_span replication — unit-checked
    against ComfyUI's PackedLayout on CPU).
  * audio_scale / forced-audio convention.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import torch
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

# --- tela model constants (native/src/models/h3/config.h) ----------------------
LATENT_CHANNELS = 24
PATCH = 2
VIDEO_IN = LATENT_CHANNELS * PATCH * PATCH   # 96 floats per video DiT row
AUDIO_IN = 32
AUDIO_STREAMS = 2
TEXT_DIM = 5120
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
AUDIO_SCALE = SHIFT_VIDEO / SHIFT_AUDIO       # 4.0
VISUAL_AUG = 0.999
AUDIO_AUG = 1.0

# layout::Kind (native/src/models/h3/layout.h)
KIND_TEXT = 0
KIND_COND = 1
KIND_COND_AUDIO = 2
KIND_REF_IMG = 3
KIND_REF_AUDIO = 4
KIND_AUDIO = 5
KIND_VIDEO = 6

# temporal grid
FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

# Sampler names (native/src/models/common/sampler.h) — index == tela Sampler enum.
SAMPLER_NAMES = [
    "lcm", "euler", "piflow", "res_multistep", "res_2s", "er_sde",
    "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde",
]
# Samplers that consume per-step noise (needs_step_noise in sampler.h).
NEEDS_STEP_NOISE = {"lcm", "er_sde", "euler_ancestral", "dpmpp_2m_sde", "dpmpp_3m_sde"}


class RequestSynthError(RuntimeError):
    pass


# --- geometry helpers ----------------------------------------------------------
def spatial_axis(dim: int, h: int, w: int) -> np.ndarray:
    """tela layout::spatial_axis — RoPE spatial coordinate for one patch axis."""
    ratio = dim / float(np.sqrt(h * w))
    n = dim // PATCH
    if n <= 0:
        raise RequestSynthError(f"latent axis {dim} does not split into {PATCH}x{PATCH} patches")
    return np.array([(i * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0 for i in range(n)], dtype=np.float64)


def frame_span(k: int) -> float:
    return FRAME_RESCALE * FRAMES_PER_TOKEN[k % 5]


def time_span(t: int) -> float:
    """Total RoPE time span of t latent video frames (tela time_span)."""
    return float(sum(frame_span(k) for k in range(t)))


def pixel_frame_count(video_t: int) -> int:
    return sum(FRAMES_PER_TOKEN[k % 5] for k in range(video_t))


def audio_t_for_frames(frames: int) -> int:
    return int(round(frames * FRAME_RESCALE))


def _cpu_float(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def patchify(latent: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """[24, t, h, w] channel-major -> [t*(h/2)*(w/2), 96], pixel-in-patch order c*4+dy*2+dx.

    Vectorized equivalent of tela's pack.cpp patchify (and ComfyUI's patchify_video):
    reshape to (c, t, h/2, 2, w/2, 2) then permute to (t, h/2, w/2, c, dy, dx).
    """
    latent = _cpu_float(latent)
    if latent.ndim != 4 or latent.shape[0] != LATENT_CHANNELS:
        raise RequestSynthError(f"video latent must be [{LATENT_CHANNELS}, t, h, w], got {tuple(latent.shape)}")
    if (latent.shape[1], latent.shape[2], latent.shape[3]) != (t, h, w):
        raise RequestSynthError(f"video latent shape {tuple(latent.shape)} != expected (24, {t}, {h}, {w})")
    if h % PATCH or w % PATCH:
        raise RequestSynthError(f"latent {h}x{w} does not split into {PATCH}x{PATCH} patches")
    rows_h, rows_w = h // PATCH, w // PATCH
    x = latent.reshape(LATENT_CHANNELS, t, rows_h, PATCH, rows_w, PATCH)
    x = x.permute(1, 2, 4, 0, 3, 5)
    return x.reshape(t * rows_h * rows_w, VIDEO_IN).contiguous()


def audio_rows(latent: torch.Tensor, steps: int) -> torch.Tensor:
    """[32, 2, steps] -> [2*steps, 32], stream-major (row = stream*steps + k)."""
    latent = _cpu_float(latent)
    if latent.ndim != 3 or latent.shape[0] != AUDIO_IN or latent.shape[1] != AUDIO_STREAMS:
        raise RequestSynthError(f"audio latent must be [{AUDIO_IN}, {AUDIO_STREAMS}, t], got {tuple(latent.shape)}")
    if latent.shape[2] != steps:
        raise RequestSynthError(f"audio latent steps {latent.shape[2]} != {steps}")
    return latent.permute(1, 2, 0).reshape(AUDIO_STREAMS * steps, AUDIO_IN).contiguous()


def augment_rows(rows: torch.Tensor, aug: float, seed: int) -> torch.Tensor:
    """Cond-row noise augmentation, mirroring tela pack.cpp augment() / ComfyUI _cond_*_rows.

    Each item restarts the same RNG stream (fresh generator per call), like both engines.
    Values differ bit-wise from tela's philox stream; statistically equivalent.
    """
    if aug >= 1.0 or rows.numel() == 0:
        return rows
    gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    noise = torch.randn(rows.shape, generator=gen, dtype=torch.float32)
    return (aug * rows + (1.0 - aug) * noise).contiguous()


# --- sigma schedules -----------------------------------------------------------
def shifted_sigmas(steps: int, shift: float = SHIFT_VIDEO) -> torch.Tensor:
    """Shifted flow-match schedule (steps+1 points, descending 1 -> 0).

    Replicates tela's ``build_default_knots`` non-piflow branch
    (native/src/models/h3/pipeline.cpp:224-232) and ComfyUI's ``time_snr_shift``
    (comfy/model_sampling.py:300-303): for i in 0..steps-1, t = 1 - i/steps,
    sigma = shift*t / (1 + (shift-1)*t), then append 0.
    """
    if steps < 1:
        raise RequestSynthError("steps must be >= 1")
    sigmas = []
    for i in range(steps):
        t = 1.0 - i / steps
        sigmas.append(shift * t / (1.0 + (shift - 1.0) * t))
    sigmas.append(0.0)
    return torch.tensor(sigmas, dtype=torch.float32)


def piflow_sigmas(steps: int, shift: float = SHIFT_VIDEO, final_step_scale: float = 0.5) -> torch.Tensor:
    """tela's ``shifted_schedule`` (sampler.cu:374) as used for the piflow branch:
    raw t runs linearly from 1 to end_t = scale/(steps-1+scale), then shift-map, append 0."""
    if steps < 1:
        raise RequestSynthError("steps must be >= 1")
    if steps == 1:
        raw = [1.0]
    else:
        end_t = final_step_scale / (steps - 1 + final_step_scale)
        raw = [1.0 + (end_t - 1.0) * (i / (steps - 1)) for i in range(steps)]
    sigmas = [shift * t / (1.0 + (shift - 1.0) * t) for t in raw]
    sigmas.append(0.0)
    return torch.tensor(sigmas, dtype=torch.float32)


def sigmas_for_sampler(steps: int, sampler_name: str, shift: float = SHIFT_VIDEO) -> torch.Tensor:
    if sampler_name == "piflow":
        return piflow_sigmas(steps, shift=shift)
    return shifted_sigmas(steps, shift=shift)


# Backwards-compatible alias.
default_sigmas = shifted_sigmas


def noise_count_for(sampler_name: str, sigmas: torch.Tensor) -> int:
    """Exact replica of tela model::noise_count (sampler.cu:285): non-noise samplers -> 0;
    noise samplers -> len-1 when the terminal sigma is > 0, else len-2."""
    if sampler_name not in SAMPLER_NAMES:
        raise RequestSynthError(f"unknown sampler {sampler_name!r}; choose from {SAMPLER_NAMES}")
    if sampler_name not in NEEDS_STEP_NOISE:
        return 0
    return int(sigmas.shape[0]) - 1 if float(sigmas[-1]) > 0.0 else int(sigmas.shape[0]) - 2


# --- conditioning block normalization -------------------------------------------
def _squeeze_batch_video(z) -> torch.Tensor:
    z = _cpu_float(z)
    if z.ndim == 5 and z.shape[0] == 1:
        z = z.squeeze(0)
    if z.ndim != 4 or z.shape[0] != LATENT_CHANNELS:
        raise RequestSynthError(f"reference video latent must be [1, 24, t, h, w] or [24, t, h, w], got {tuple(z.shape)}")
    return z


def _squeeze_batch_audio(z) -> torch.Tensor:
    z = _cpu_float(z)
    if z.ndim == 4 and z.shape[0] == 1:
        z = z.squeeze(0)
    if z.ndim != 3 or z.shape[0] != AUDIO_IN or z.shape[1] != AUDIO_STREAMS:
        raise RequestSynthError(f"reference audio latent must be [1, 32, 2, t] or [32, 2, t], got {tuple(z.shape)}")
    return z


def _expand_video_mask(mask, t, h, w):
    """ComfyUI ``noise_mask`` video part -> engine ``mask_video`` [24, t, h, w] f32.

    Accepts [T,H,W] / [1,T,H,W] / [1,1,T,H,W] (OBVPM writes the last) and
    already-expanded [24,T,H,W] / batched [1,24,T,H,W] / [1,1,24,T,H,W].
    1 = generate, 0 = preserve: the engine builds the start from noise/clean
    per mask and returns preserved regions unchanged (steps::mask_input /
    mask_output). None -> empty (engine treats an empty mask as fully open)."""
    if mask is None:
        return torch.zeros((0,), dtype=torch.float32)
    m = _cpu_float(mask)
    # Drop leading batch/stream singleton dims, but never the T axis: for T=1
    # the unbatched canonical form is [1,H,W] and must stay 3-D.
    while m.ndim > 3 and m.shape[0] == 1:
        m = m.squeeze(0)
    if m.ndim == 4 and tuple(m.shape) == (LATENT_CHANNELS, t, h, w):
        return m.contiguous()
    if m.ndim == 3 and tuple(m.shape) == (t, h, w):
        return m.unsqueeze(0).expand(LATENT_CHANNELS, -1, -1, -1).contiguous()
    raise RequestSynthError(f"video denoise mask {tuple(m.shape)} != latent ({t}, {h}, {w})")


def _expand_audio_mask(mask, t):
    """ComfyUI ``noise_mask`` audio part -> engine ``mask_audio`` [32, 2, t] f32.

    Accepts [t] / [1,t] / [1,1,t] (scalar per step), [2,t] / [1,2,t] (per-stream,
    as OBVPM pins write it), and already-expanded [32,2,t] / batched
    [1,32,2,t] / [1,1,32,2,t] (some nodes hand back the full engine shape)."""
    if mask is None:
        return torch.zeros((0,), dtype=torch.float32)
    m = _cpu_float(mask)
    while m.ndim > 1 and m.shape[0] == 1:
        m = m.squeeze(0)
    if m.ndim == 3 and tuple(m.shape) == (AUDIO_IN, AUDIO_STREAMS, t):
        return m.contiguous()
    if m.ndim == 2 and tuple(m.shape) == (AUDIO_STREAMS, t):
        return m.unsqueeze(0).expand(AUDIO_IN, AUDIO_STREAMS, t).contiguous()
    if m.ndim != 1 or int(m.shape[0]) != t:
        raise RequestSynthError(f"audio denoise mask {tuple(m.shape)} != audio latent steps ({t},)")
    return m.expand(AUDIO_IN, AUDIO_STREAMS, -1).contiguous()


def normalize_refs(blocks) -> list[dict]:
    """Normalize ComfyUI ``minimax_refs`` blocks (MiniMaxH3ReferenceToVideo output).

    Accepts raw blocks (batched latents [1,...]) or already-normalized ones.
    Returns canonical dicts with squeezed float32 CPU latents:
      image:       {kind, latent [24,1,h,w]}
      video:       {kind, latent [24,t,h,w], audio_latent [32,2,rt] | None}
      audio:       {kind, audio_latent [32,2,rt]}
    """
    out: list[dict] = []
    for blk in blocks or []:
        kind = blk.get("kind")
        audio_z = blk.get("audio_latent")
        audio_z = _squeeze_batch_audio(audio_z) if audio_z is not None and int(audio_z.shape[-1]) > 0 else None
        if kind == "image":
            if blk.get("latent") is None:
                raise RequestSynthError("image reference block has no latent tensor")
            out.append({"kind": "image", "latent": _squeeze_batch_video(blk["latent"])})
        elif kind in ("video", "video_audio"):
            if blk.get("latent") is None:
                raise RequestSynthError("video reference block has no latent tensor")
            out.append({"kind": "video", "latent": _squeeze_batch_video(blk["latent"]), "audio_latent": audio_z})
        elif kind == "audio":
            if audio_z is not None:
                out.append({"kind": "audio", "audio_latent": audio_z})
        else:
            raise RequestSynthError(f"unknown minimax_refs block kind {kind!r}")
    return out


def normalize_keyframes(blocks) -> list[dict]:
    """Normalize ComfyUI ``minimax_keyframes`` blocks (ImageToVideo / AddGuide output)."""
    out: list[dict] = []
    for blk in blocks or []:
        idx = blk.get("resolved_frame_index", blk.get("frame_index", 0))
        item = {"resolved_frame_index": int(idx), "latent": None, "audio_latent": None}
        if blk.get("audio_frame_index") is not None:
            item["audio_frame_index"] = float(blk["audio_frame_index"])
        if blk.get("latent") is not None:
            item["latent"] = _squeeze_batch_video(blk["latent"])
        if blk.get("audio_latent") is not None and int(blk["audio_latent"].shape[-1]) > 0:
            item["audio_latent"] = _squeeze_batch_audio(blk["audio_latent"])
        out.append(item)
    return out


# --- layout synthesis ------------------------------------------------------------
def build_layout_and_cond(
    *,
    text_rows: int,
    audio_t: int,
    video_t: int, video_h: int, video_w: int,
    refs: list[dict],
    keyframes: list[dict],
    seed: int,
):
    """Build (segments[i32 [N,6]], positions[f64 [rows,3]], cond_video[f32 [R,96]],
    cond_audio[f32 [R,32]]) in LOGICAL order — tela's regroup permutes at read time.

    Mirrors tela pack.cpp build_sequence (non-remake) and ComfyUI PackedLayout:
    [text | cond(keyframes) | refs (images, guide audio+video, standalone audio)
     | audio | video], with the target timeline starting after all ref spans.
    """
    segments: list[list[int]] = []
    positions: list[list[float]] = []
    cond_video_parts: list[torch.Tensor] = []
    cond_audio_parts: list[torch.Tensor] = []
    row = 0

    axes_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def axes(h: int, w: int):
        if (h, w) not in axes_cache:
            if h % PATCH or w % PATCH:
                raise RequestSynthError(f"latent {h}x{w} does not split into {PATCH}x{PATCH} patches")
            axes_cache[(h, w)] = (spatial_axis(h, h, w), spatial_axis(w, h, w))
        return axes_cache[(h, w)]

    def add_segment(kind: int, n: int, t: int, h: int, w: int) -> int:
        nonlocal row
        if n <= 0:
            raise RequestSynthError("internal: zero-row segment")
        segments.append([row, row + n, kind, t, h, w])
        begin = row
        row += n
        return begin

    def emit_video_positions(t: int, h: int, w: int, cursor: float) -> None:
        row_at, col_at = axes(h, w)
        span_sum = 0.0
        for k in range(t):
            tc = cursor + span_sum
            for i in range(h // PATCH):
                ri = float(row_at[i])
                for j in range(w // PATCH):
                    positions.append([tc, ri, float(col_at[j])])
            span_sum += frame_span(k)

    def emit_audio_positions(steps: int, cursor: float, w_low: float, w_high: float) -> None:
        for wv in (w_low, w_high):
            for k in range(steps):
                positions.append([cursor + float(k), 0.0, wv])

    def add_video_segment(kind: int, latent: torch.Tensor, cursor: float, aug: float) -> None:
        _, lt, lh, lw = (int(latent.shape[0]), int(latent.shape[1]), int(latent.shape[2]), int(latent.shape[3]))
        add_segment(kind, lt * (lh // PATCH) * (lw // PATCH), lt, lh // PATCH, lw // PATCH)
        emit_video_positions(lt, lh, lw, cursor)
        cond_video_parts.append(augment_rows(patchify(latent, lt, lh, lw), aug, seed))

    def add_audio_segment(kind: int, latent: torch.Tensor, cursor: float, w_low: float, w_high: float) -> None:
        steps = int(latent.shape[2])
        add_segment(kind, AUDIO_STREAMS * steps, 0, 0, 0)
        emit_audio_positions(steps, cursor, w_low, w_high)
        cond_audio_parts.append(augment_rows(audio_rows(latent, steps), AUDIO_AUG, seed + 1))

    # --- text ------------------------------------------------------------------
    add_segment(KIND_TEXT, text_rows, 0, 0, 0)
    for i in range(text_rows):
        positions.append([float(i), 0.0, 0.0])

    _, target_col_at = axes(video_h, video_w)
    target_w_low, target_w_high = float(target_col_at[0]), float(target_col_at[-1])

    # --- target cursor: after all ref spans (keyframes anchor ON the target timeline)
    target_cursor = float(text_rows)
    for blk in refs:
        if blk["kind"] == "image":
            target_cursor += 1.0
        elif blk["kind"] == "audio":
            target_cursor += float(blk["audio_latent"].shape[2])
        elif blk["kind"] == "video":
            rt = int(blk["audio_latent"].shape[2]) if blk.get("audio_latent") is not None else 0
            target_cursor += max(float(rt), time_span(int(blk["latent"].shape[1])))

    # --- keyframes (cond / cond_audio) ------------------------------------------
    for kf in keyframes:
        base = target_cursor + FRAME_RESCALE * kf["resolved_frame_index"]
        if kf.get("latent") is not None:
            z = kf["latent"]
            if (int(z.shape[2]), int(z.shape[3])) != (video_h, video_w):
                raise RequestSynthError(
                    f"keyframe latent geometry {z.shape[2]}x{z.shape[3]} != target {video_h}x{video_w}")
            add_video_segment(KIND_COND, z, base, VISUAL_AUG)
        if kf.get("audio_latent") is not None:
            a_idx = kf.get("audio_frame_index", kf["resolved_frame_index"])
            base_a = target_cursor + FRAME_RESCALE * float(a_idx)
            add_audio_segment(KIND_COND_AUDIO, kf["audio_latent"], base_a, target_w_low, target_w_high)

    # --- references ---------------------------------------------------------------
    cursor = float(text_rows)
    for blk in refs:
        if blk["kind"] == "image":
            add_video_segment(KIND_REF_IMG, blk["latent"], cursor, VISUAL_AUG)
            cursor += 1.0
        elif blk["kind"] == "audio":
            add_audio_segment(KIND_REF_AUDIO, blk["audio_latent"], cursor, target_w_low, target_w_high)
            cursor += float(blk["audio_latent"].shape[2])
        elif blk["kind"] == "video":
            z = blk["latent"]
            rt = int(blk["audio_latent"].shape[2]) if blk.get("audio_latent") is not None else 0
            if blk.get("audio_latent") is not None:
                _, guide_col_at = axes(int(z.shape[2]), int(z.shape[3]))
                add_audio_segment(KIND_REF_AUDIO, blk["audio_latent"], cursor,
                                  float(guide_col_at[0]), float(guide_col_at[-1]))
            add_video_segment(KIND_REF_IMG, z, cursor, VISUAL_AUG)
            cursor += max(float(rt), time_span(int(z.shape[1])))

    # --- target audio + video -------------------------------------------------------
    if audio_t > 0:
        add_segment(KIND_AUDIO, AUDIO_STREAMS * audio_t, 0, 0, 0)
        emit_audio_positions(audio_t, target_cursor, target_w_low, target_w_high)
    add_segment(KIND_VIDEO, video_t * (video_h // PATCH) * (video_w // PATCH),
                video_t, video_h // PATCH, video_w // PATCH)
    emit_video_positions(video_t, video_h, video_w, target_cursor)

    seg_t = torch.tensor(segments, dtype=torch.int32).reshape(len(segments), 6)
    pos_t = torch.tensor(positions, dtype=torch.float64).reshape(-1, 3)
    if pos_t.shape[0] != row:
        raise RequestSynthError(f"position count {pos_t.shape[0]} != row count {row}")
    cond_video = (torch.cat(cond_video_parts, dim=0) if cond_video_parts
                  else torch.zeros((0, VIDEO_IN), dtype=torch.float32))
    cond_audio = (torch.cat(cond_audio_parts, dim=0) if cond_audio_parts
                  else torch.zeros((0, AUDIO_IN), dtype=torch.float32))
    return seg_t, pos_t, cond_video.contiguous(), cond_audio.contiguous()


# --- request assembly ----------------------------------------------------------
def synthesize_request(
    *,
    text_states: torch.Tensor,      # [text_rows, 5120] (ComfyUI conditioning, batch squeezed)
    tags: torch.Tensor,             # [text_rows] int (1=text, 0=vision)
    video_latent: torch.Tensor,     # [24, t, h, w] (target AV latent video stream; values unused, shape only)
    audio_latent: Optional[torch.Tensor],  # [32, 2, t] or None
    sigmas: torch.Tensor,           # [steps+1] strictly descending
    sampler_name: str,
    seed: int,
    refs=None,                      # raw or normalized minimax_refs blocks
    keyframes=None,                 # raw or normalized minimax_keyframes blocks
    shift_video: float = SHIFT_VIDEO,   # flow shift of the video grid (sigma_shift widget)
    shift_audio: float = SHIFT_AUDIO,   # flow shift of the audio grid (audio_shift widget)
    mask_video: Optional[torch.Tensor] = None,   # [T,H,W] (or [24,T,H,W]) denoise mask, 1=generate 0=preserve
    mask_audio: Optional[torch.Tensor] = None,   # [Ta] (or [32,2,Ta]) denoise mask
    noise_video: Optional[torch.Tensor] = None,  # override target noise (windowed runs share one full-video draw)
    noise_audio: Optional[torch.Tensor] = None,  # override target audio noise
    prefix_noise_aug: float = 0.0,   # 0..0.5 asymmetric prefix noise augmentation for pinned frames
    control_latent: Optional[torch.Tensor] = None,  # [24, t, h, w] VAE-normalized control hint
    control_schedule: Optional[tuple] = None,       # (strength, start, end)
) -> dict[str, torch.Tensor]:
    """Assemble the full request tensor dict (see request.cpp read()).

    The target latent seeds the start: sampling begins at ``sigma0*noise + (1-sigma0)*latent``
    (ComfyUI's flow ``CONST.noise_scaling``). For a full generation (sigma0 == 1, the normal
    T2VA/Ref2VA case) the latent term drops out, so it starts from pure noise; for a partial
    schedule (sigma0 < 1, img2img/refine) it starts from the noised input latent.
    """
    if sampler_name not in SAMPLER_NAMES:
        raise RequestSynthError(f"unknown sampler {sampler_name!r}; choose from {SAMPLER_NAMES}")

    text_states = _cpu_float(text_states)
    if text_states.ndim != 2 or text_states.shape[1] != TEXT_DIM:
        raise RequestSynthError(f"text states must be [rows, {TEXT_DIM}], got {tuple(text_states.shape)}")
    text_rows = int(text_states.shape[0])
    if text_rows == 0:
        raise RequestSynthError("text conditioning is empty")
    tags = tags.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if tags.shape[0] != text_rows:
        raise RequestSynthError(f"tag count {tags.shape[0]} != text rows {text_rows}")
    if bool((tags < 0).any()) or bool((tags > 1).any()):
        raise RequestSynthError("text tags must be 0 (vision) or 1 (text)")

    video_latent = _cpu_float(video_latent)
    if video_latent.ndim != 4 or video_latent.shape[0] != LATENT_CHANNELS:
        raise RequestSynthError(f"video latent must be [{LATENT_CHANNELS}, t, h, w], got {tuple(video_latent.shape)}")
    video_t, video_h, video_w = int(video_latent.shape[1]), int(video_latent.shape[2]), int(video_latent.shape[3])
    if video_t <= 0 or video_h % PATCH or video_w % PATCH:
        raise RequestSynthError(f"target latent {video_t}x{video_h}x{video_w} invalid (h/w must be even)")

    control = None
    schedule = None
    if control_latent is not None:
        control = _cpu_float(control_latent)
        if control.ndim == 5 and int(control.shape[0]) == 1:
            control = control.squeeze(0)
        want_shape = (LATENT_CHANNELS, video_t, video_h, video_w)
        if control.ndim != 4 or tuple(control.shape) != want_shape:
            raise RequestSynthError(
                f"control latent must be {list(want_shape)}, got {tuple(control.shape)}")
        if not bool(torch.isfinite(control).all()):
            raise RequestSynthError("control latent must be finite")
        if control_schedule is None:
            raise RequestSynthError("control_schedule is required with control_latent")
        try:
            schedule = tuple(float(x) for x in control_schedule)
        except (TypeError, ValueError):
            raise RequestSynthError("control_schedule must be (strength, start, end)")
        if len(schedule) != 3 or not all(math.isfinite(x) for x in schedule):
            raise RequestSynthError("control_schedule must be 3 finite numbers (strength, start, end)")
        strength, start, end = schedule
        if strength < 0.0 or not (0.0 <= start <= end <= 1.0):
            raise RequestSynthError(
                "control_schedule invalid: strength must be >= 0 and 0 <= start <= end <= 1")

    if audio_latent is not None:
        audio_latent = _cpu_float(audio_latent)
        if audio_latent.ndim != 3 or audio_latent.shape[0] != AUDIO_IN or audio_latent.shape[1] != AUDIO_STREAMS:
            raise RequestSynthError(f"audio latent must be [{AUDIO_IN}, {AUDIO_STREAMS}, t], got {tuple(audio_latent.shape)}")
        audio_t = int(audio_latent.shape[2])
    else:
        audio_t = audio_t_for_frames(pixel_frame_count(video_t))

    sigmas = sigmas.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
    if sigmas.shape[0] < 2 or not bool(torch.isfinite(sigmas).all()) or not bool((sigmas[1:] < sigmas[:-1]).all()):
        raise RequestSynthError("sigmas must be >= 2 finite strictly-descending values")

    shift_video = float(shift_video)
    shift_audio = float(shift_audio)
    if shift_video <= 0 or shift_audio <= 0:
        raise RequestSynthError("shift_video and shift_audio must be > 0")
    prefix_noise_aug = float(prefix_noise_aug)
    if not (prefix_noise_aug == prefix_noise_aug and 0.0 <= prefix_noise_aug <= 0.5):
        raise RequestSynthError("prefix_noise_aug must be finite and in [0, 0.5]")
    # ComfyUI ModelSamplingAV.audio_scale == shift / audio_shift (comfy/model_sampling.py:365).
    audio_scale = shift_video / shift_audio

    norm_refs = normalize_refs(refs)
    norm_kfs = normalize_keyframes(keyframes)

    seg_t, pos_t, cond_video, cond_audio = build_layout_and_cond(
        text_rows=text_rows, audio_t=audio_t,
        video_t=video_t, video_h=video_h, video_w=video_w,
        refs=norm_refs, keyframes=norm_kfs, seed=int(seed),
    )

    # Target noise — VALIDATION POINT: tela uses philox Box-Muller; a seeded torch draw is
    # equally valid as a starting point but differs bit-wise from tela's own noise.
    # Windowed runs pass a pre-drawn full-video draw sliced per window so overlapping
    # frames share identical noise (temporal coherence across windows).
    gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    if noise_video is not None:
        nv = noise_video.to(dtype=torch.float32)
        if tuple(nv.shape) != (LATENT_CHANNELS, video_t, video_h, video_w):
            raise RequestSynthError(f"noise_video override must be [{LATENT_CHANNELS}, {video_t}, {video_h}, {video_w}], got {tuple(nv.shape)}")
    else:
        nv = torch.randn((LATENT_CHANNELS, video_t, video_h, video_w), generator=gen, dtype=torch.float32)
    if noise_audio is not None:
        na = noise_audio.to(dtype=torch.float32)
        if tuple(na.shape) != (AUDIO_IN, AUDIO_STREAMS, audio_t):
            raise RequestSynthError(f"noise_audio override must be [{AUDIO_IN}, {AUDIO_STREAMS}, {audio_t}], got {tuple(na.shape)}")
    else:
        na = torch.randn((AUDIO_IN, AUDIO_STREAMS, audio_t), generator=gen, dtype=torch.float32)
    noise_video, noise_audio = nv, na

    sigma0 = float(sigmas[0])
    # img2img/refine: start from the input AV latent noised up to sigma0. ComfyUI's flow
    # noise_scaling (CONST.noise_scaling) is x = sigma*noise + (1-sigma)*latent_image, so the
    # input latent IS the clean target. At sigma0 == 1 (full generation) the input term drops
    # out, so this stays bit-identical to a from-noise start for T2VA/Ref2VA generation.
    clean_video = video_latent
    clean_audio = audio_latent if audio_latent is not None else torch.zeros_like(noise_audio)
    # The engine's internal audio space is audio_scale-multiplied (pack.cpp
    # pre-scales clean_audio and builds the initial audio from it; the sampler
    # unscales the output by 1/audio_scale). Request mode uploads the buffers
    # raw, so scale here: at sigma0 == 1 the blend is pure noise either way
    # (generation unaffected), but refine/masked starts were 1/audio_scale too
    # quiet in the clean component -> level/timbre jump at pin seams.
    clean_audio = clean_audio * float(audio_scale)
    video = sigma0 * noise_video + (1.0 - sigma0) * clean_video
    audio = sigma0 * noise_audio + (1.0 - sigma0) * clean_audio

    n_count = noise_count_for(sampler_name, sigmas)
    if n_count > 0:
        step_noise_video = torch.stack([torch.randn_like(noise_video, generator=gen) for _ in range(n_count)])
        step_noise_audio = torch.stack([torch.randn_like(noise_audio, generator=gen) for _ in range(n_count)])
    else:
        step_noise_video = noise_video.new_zeros((0, LATENT_CHANNELS, video_t, video_h, video_w))
        step_noise_audio = noise_audio.new_zeros((0, AUDIO_IN, AUDIO_STREAMS, audio_t))

    # Default guidance: linear CFG mode 0, no extras (12 floats, request.cpp guidance_fields).
    guidance = torch.zeros(12, dtype=torch.float32)

    tensors: dict[str, torch.Tensor] = {
        "segments": seg_t,
        "positions": pos_t,
        "tags": tags.to(torch.uint8).contiguous(),
        "text": text_states.to(torch.bfloat16).contiguous(),
        "cond_video": cond_video,
        "cond_audio": cond_audio,
        "visual_aug": torch.tensor(VISUAL_AUG, dtype=torch.float32),
        "audio_aug": torch.tensor(AUDIO_AUG, dtype=torch.float32),
        "video": video.contiguous(),
        "video_t": torch.tensor(video_t, dtype=torch.int32),
        "video_h": torch.tensor(video_h, dtype=torch.int32),
        "video_w": torch.tensor(video_w, dtype=torch.int32),
        "audio": audio.contiguous(),
        "audio_t": torch.tensor(audio_t, dtype=torch.int32),
        "audio_scale": torch.tensor(audio_scale, dtype=torch.float32),
        "noise_video": noise_video.contiguous(),
        "noise_audio": noise_audio.contiguous(),
        "clean_video": clean_video.contiguous(),
        "clean_audio": clean_audio.contiguous(),
        "mask_video": _expand_video_mask(mask_video, video_t, video_h, video_w),
        "mask_audio": _expand_audio_mask(mask_audio, audio_t),
        "step_noise_video": step_noise_video.contiguous(),
        "step_noise_audio": step_noise_audio.contiguous(),
        "sigmas": sigmas,
        "sampler": torch.tensor(list(sampler_name.encode("ascii")), dtype=torch.uint8),
        "shift_video": torch.tensor(shift_video, dtype=torch.float32),
        "shift_audio": torch.tensor(shift_audio, dtype=torch.float32),
        "guidance": guidance,
    }
    if prefix_noise_aug > 0.0:
        tensors["prefix_noise_aug"] = torch.tensor(prefix_noise_aug, dtype=torch.float32)
    if control is not None:
        tensors["control_latent"] = control.contiguous()
        tensors["control_schedule"] = torch.tensor(schedule, dtype=torch.float32)
    return tensors


def synthesize_t2va_request(**kwargs) -> dict[str, torch.Tensor]:
    """Backwards-compatible T2VA entry point (no refs / keyframes)."""
    kwargs.pop("refs", None)
    kwargs.pop("keyframes", None)
    return synthesize_request(**kwargs)


def write_request(tensors: dict[str, torch.Tensor], path: str) -> None:
    """Write the request as a safetensors file tela's engine::request::read can load.

    Scalars are 0-dim tensors (tela Reader::scalar expects an empty shape).
    """
    save_file(tensors, path, metadata={"format": "pt"})
