"""Tela AV latent format (``tela_av_latent_v1``) + H3 latent grid helpers.

Mirrors tela's ``models/h3/av_latent.{h,cpp}`` and the H3 frame/tick helpers
used by ``--extend`` / ``--canvas`` / ``tela decode``:

* a ``tela_av_latent_v1`` safetensors file holds ``video`` [24,T,H,W] f32,
  optional ``audio`` [32,2,A] f32 and optional ``audio_state`` (same shape),
  with metadata ``format=tela_av_latent_v1`` and ``family=h3``;
* H3 valid video latent lengths are ``T == 1`` or ``T = 5n + 2`` and map to
  ``frames = 5 + 17n`` pixel frames (``1`` frame for ``T == 1``);
* audio ticks are ``round(frames / 24 * 40)``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LATENT_CHANNELS = 24
AUDIO_IN = 32
AUDIO_STREAMS = 2
PATCH = 2
FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
FORMAT = "tela_av_latent_v1"
FAMILY = "h3"
_INT_MAX = 2**31 - 1
_MAX_VALID_T = ((_INT_MAX - 5) // 17) * 5 + 2


class AVLatentError(ValueError):
    """Invalid tela_av_latent_v1 data or H3 latent grid argument."""


def valid_latent_t(t: int) -> bool:
    return 1 <= t <= _MAX_VALID_T and (t == 1 or (t - 2) % 5 == 0)


def valid_latent_hw(h: int, w: int) -> bool:
    return (h >= PATCH and w >= PATCH and h % PATCH == 0 and w % PATCH == 0
            and h <= _INT_MAX // 16 and w <= _INT_MAX // 16)


def latent_frames(frames: int) -> int:
    """Pixel frames -> H3 latent steps (engine::latent_frames)."""
    if frames <= 0:
        return 0
    if frames == 1:
        return 1
    if frames <= 5:
        return 2
    return ((frames - 5) // 17) * 5 + 2


def output_frames(latent_t: int) -> int:
    """H3 latent steps -> pixel frames (Decoder::output_frames on valid grids)."""
    if latent_t <= 0:
        raise AVLatentError("latent_t must be positive")
    if latent_t == 1:
        return 1
    if not valid_latent_t(latent_t):
        raise AVLatentError(f"invalid H3 latent time dimension {latent_t} (wanted 1 or 5n+2)")
    return 5 + 17 * ((latent_t - 2) // 5)


def snap_guide_frames(raw_frames: int) -> int:
    """Snap a requested anchor length to 1 or 5+17k frames (engine::snap_guide_frames)."""
    if raw_frames <= 0:
        raise AVLatentError("frame count must be positive")
    if raw_frames < 5:
        return 1
    return ((raw_frames - 5) // 17) * 17 + 5


def snap_window_tokens(frames: int) -> int:
    """Snap window frames to 5k+2 latent steps (engine::snap_window_tokens)."""
    j = max(2, (int(frames) - 5 + 8) // 17)
    return 5 * j + 2


def audio_ticks_for_frames(frames: int) -> int:
    """Pixel frames -> H3 audio latent ticks (engine::audio_ticks_for_frames)."""
    if frames <= 1:
        return 0
    return int(np.rint(float(frames) / 24.0 * 40.0))


def expected_audio_t(video_t: int) -> int:
    """Audio latent ticks matching a valid H3 video latent length."""
    return audio_ticks_for_frames(output_frames(video_t))


def _as_cpu_f32(t: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise AVLatentError(f"{name} must be a torch tensor")
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def validate_video(video: torch.Tensor, name: str = "video") -> torch.Tensor:
    video = _as_cpu_f32(video, name)
    if video.ndim != 4 or video.shape[0] != LATENT_CHANNELS:
        raise AVLatentError(f"{name} must have shape [{LATENT_CHANNELS},T,H,W], got {tuple(video.shape)}")
    t, h, w = int(video.shape[1]), int(video.shape[2]), int(video.shape[3])
    if not valid_latent_t(t):
        raise AVLatentError(f"{name} has invalid H3 latent time dimension {t} (wanted 1 or 5n+2)")
    if not valid_latent_hw(h, w):
        raise AVLatentError(f"{name} has invalid spatial dimensions {w}x{h}")
    if not bool(torch.isfinite(video).all()):
        raise AVLatentError(f"{name} contains non-finite values")
    return video


def validate_audio(audio: torch.Tensor, name: str = "audio") -> torch.Tensor:
    audio = _as_cpu_f32(audio, name)
    if audio.ndim != 3 or audio.shape[0] != AUDIO_IN or audio.shape[1] != AUDIO_STREAMS or audio.shape[2] <= 0:
        raise AVLatentError(f"{name} must have shape [{AUDIO_IN},{AUDIO_STREAMS},A], got {tuple(audio.shape)}")
    if not bool(torch.isfinite(audio).all()):
        raise AVLatentError(f"{name} contains non-finite values")
    return audio


def save_av_latent(path: str | os.PathLike, video: torch.Tensor, audio: torch.Tensor | None = None,
                   audio_state: torch.Tensor | None = None, *, family: str = FAMILY,
                   metadata_json: str | None = None) -> str:
    """Write a ``tela_av_latent_v1`` safetensors file (atomic replace)."""
    video = validate_video(video)
    tensors = {"video": video}
    metadata = {"format": FORMAT}
    if family:
        metadata["family"] = str(family)
    if metadata_json:
        metadata["tela"] = str(metadata_json)
    if audio is not None:
        audio = validate_audio(audio, "audio")
        tensors["audio"] = audio
    if audio_state is not None:
        audio_state = validate_audio(audio_state, "audio_state")
        if audio is not None and audio_state.shape[2] != audio.shape[2]:
            raise AVLatentError("audio_state ticks differ from audio ticks")
        tensors["audio_state"] = audio_state
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, p)
    return str(p)


def load_av_latent(path: str | os.PathLike) -> dict:
    """Read a ``tela_av_latent_v1`` safetensors file.

    Returns ``{"video": [24,T,H,W] f32, "audio": [32,2,A] f32 | None,
    "audio_state": [32,2,A] f32 | None, "info": {...}, "metadata": dict}``.
    """
    p = Path(path)
    if not p.is_file():
        raise AVLatentError(f"Tela AV latent not found: {p}")
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            keys = set(f.keys())
            if "video" not in keys:
                raise AVLatentError(f"{p.name}: missing 'video' tensor")
            video = f.get_tensor("video")
            audio = f.get_tensor("audio") if "audio" in keys else None
            audio_state = f.get_tensor("audio_state") if "audio_state" in keys else None
    except AVLatentError:
        raise
    except Exception as exc:
        raise AVLatentError(f"cannot read {p}: {exc}") from exc
    fmt = metadata.get("format")
    if fmt is not None and fmt != FORMAT:
        raise AVLatentError(f"{p.name}: unsupported format metadata {fmt!r} (wanted {FORMAT!r})")
    fam = metadata.get("family")
    if fam is not None and fam != FAMILY:
        raise AVLatentError(f"{p.name}: unsupported family metadata {fam!r} (this pack handles {FAMILY!r})")
    video = validate_video(video)
    t, h, w = int(video.shape[1]), int(video.shape[2]), int(video.shape[3])
    frames = output_frames(t)
    info = {
        "t": t, "h": h, "w": w, "frames": frames,
        "width": w * 16, "height": h * 16,
        "audio_t": 0, "has_audio_state": False,
    }
    if audio is not None:
        audio = validate_audio(audio, "audio")
        info["audio_t"] = int(audio.shape[2])
    if audio_state is not None:
        audio_state = validate_audio(audio_state, "audio_state")
        if info["audio_t"] and int(audio_state.shape[2]) != info["audio_t"]:
            raise AVLatentError("audio_state ticks differ from audio ticks")
        info["audio_t"] = int(audio_state.shape[2])
        info["has_audio_state"] = True
    return {"video": video, "audio": audio, "audio_state": audio_state, "info": info, "metadata": metadata}


def resolve_guide_frame_index(frame_index: int, total_frames: int, guide_frames: int) -> int:
    if total_frames <= 0 or guide_frames <= 0:
        raise AVLatentError("total_frames and guide_frames must be positive")
    resolved = frame_index if frame_index >= 0 else total_frames + frame_index
    if resolved < 0 or resolved + guide_frames > total_frames:
        raise AVLatentError(
            f"anchor frame_index {frame_index} (resolved {resolved}) with {guide_frames} frames "
            f"exceeds target {total_frames} frames")
    return resolved


def validate_mask_bridge_span(resolved: int, guide_frames: int, total_frames: int, has_audio: bool) -> None:
    """Mirror Tela's hard extend anchor grid checks (5+17k / 39+51k)."""
    if guide_frames < 5 or (guide_frames - 5) % 17 != 0:
        raise AVLatentError(
            f"locked anchor needs frame length 5+17k (5, 22, 39, ...), got {guide_frames}; "
            "use soft mode for other lengths")
    if resolved < 0 or resolved + guide_frames > total_frames:
        raise AVLatentError("locked anchor span is outside the target range")
    if resolved % 17 != 0:
        raise AVLatentError(
            f"locked anchor start offset {resolved} must be divisible by 17 (5-latent boundary); use soft mode")
    if has_audio:
        if resolved % 51 != 0:
            raise AVLatentError(
                f"locked audio+video anchor start offset {resolved} must be divisible by 51; "
                "use audio off or soft mode")
        if guide_frames < 39 or (guide_frames - 39) % 51 != 0:
            raise AVLatentError(
                f"locked audio+video anchor needs length 39+51k (39, 90, 141, ...), got {guide_frames}; "
                "use audio off or soft mode")


def slice_av_latent(video: torch.Tensor, audio: torch.Tensor | None, requested_frames: int,
                    from_tail: bool, include_audio: bool) -> dict:
    """Slice an H3 AV latent anchor like tela av_latent::slice.

    ``requested_frames <= 0`` means the whole clip. Returns dict with video,
    audio, audio_t, t, frames, audio_start, start_t.
    """
    video = validate_video(video)
    t = int(video.shape[1])
    h, w = int(video.shape[2]), int(video.shape[3])
    frames = output_frames(t)
    if requested_frames < 0:
        raise AVLatentError("requested frame count must be non-negative")
    if requested_frames > 0:
        # Same raw->snapped sequence as av_latent::plan_slice: min then snap.
        raw = min(frames, int(requested_frames))
        snapped = snap_guide_frames(raw)
    else:
        snapped = snap_guide_frames(frames)
    slice_t = latent_frames(snapped)
    if slice_t <= 0 or slice_t > t:
        raise AVLatentError("anchor slice length exceeds source latent")
    if from_tail and t > 1 and slice_t == 1:
        raise AVLatentError("cannot tail-slice 1 frame from a multi-frame video latent")
    start_t = (t - slice_t) if from_tail else 0
    if start_t < 0 or start_t % 5 != 0:
        raise AVLatentError("anchor slice start is not on a 5-latent H3 phase boundary")
    out = video[:, start_t:start_t + slice_t].contiguous()
    out_audio = None
    audio_t = 0
    audio_start = 0
    if include_audio and audio is not None:
        audio = validate_audio(audio)
        if int(audio.shape[2]) > 0 and snapped > 1:
            want_ticks = audio_ticks_for_frames(snapped)
            if want_ticks <= 0 or want_ticks > int(audio.shape[2]):
                raise AVLatentError(
                    f"anchor audio has {int(audio.shape[2])} ticks, need at least {want_ticks} for {snapped} frames")
            audio_t = want_ticks
            audio_start = (int(audio.shape[2]) - want_ticks) if from_tail else 0
            out_audio = audio[:, :, audio_start:audio_start + audio_t].contiguous()
    return {
        "video": out, "audio": out_audio, "audio_t": audio_t,
        "t": slice_t, "frames": snapped, "start_t": start_t, "audio_start": audio_start,
        "h": h, "w": w,
    }
