"""Pure take-cut rules for H3 Studio (non-destructive trim/split/delete).

A prompt clip keeps its full H3-grid generation length (``gen_length``) and an
optional list of playback parts (``take_parts``) in local take-content frames:
``[{"id": str, "start": int, "end": int}, ...]`` (half-open, sorted).

* ``take_parts is None`` -> legacy full range ``[0, gen_length)``.
* ``take_parts == []``   -> zero-output clip (all parts deleted); the prompt
  clip, its take and the other parts stay alive and can be restored.
* Played length is the sum of part lengths; the next extend anchor uses the
  end of the last active part (the cut), not the original take end.

No torch/comfy imports at module import time; ``slice_mctx_at_cut`` imports
torch lazily so the pure rules are testable without a GPU.
"""

try:
    from . import grid as g
    from . import extend as extend_mod
except ImportError:  # standalone tests / direct module import
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import grid as g
    import extend as extend_mod

PART_KEYS = ("id", "start", "end")


def _gen_length(clip):
    gl = clip.get("gen_length")
    if gl is None:
        gl = clip.get("length")
    if gl is None:
        gl = int(clip.get("end", 0) or 0) - int(clip.get("start", 0) or 0)
    return max(0, int(gl))


def normalize_parts(parts, gen_length):
    """Normalize take parts -> sorted/clamped list, or None for legacy full."""
    if parts is None:
        return None
    gen_length = max(0, int(gen_length))
    out = []
    seen = set()
    for i, p in enumerate(parts or []):
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or ("pt_%d" % (i + 1)))
        if pid in seen:
            continue
        try:
            start = int(p.get("start", 0) or 0)
            end = int(p.get("end", 0) or 0)
        except (TypeError, ValueError):
            continue
        start = max(0, min(gen_length, start))
        end = max(0, min(gen_length, end))
        if end <= start:
            continue
        seen.add(pid)
        out.append({"id": pid, "start": start, "end": end})
    out.sort(key=lambda p: (p["start"], p["end"], p["id"]))
    return out


def canonical_parts(parts, gen_length):
    """Return None for the exact full-range legacy value, else normalized parts."""
    norm = normalize_parts(parts, gen_length)
    if norm is not None and len(norm) == 1 and \
            norm[0]["start"] == 0 and norm[0]["end"] == int(gen_length):
        return None
    return norm


def played_length(clip):
    gl = _gen_length(clip)
    parts = clip.get("take_parts")
    if parts is None:
        return gl
    norm = normalize_parts(parts, gl) or []
    return sum(int(p["end"]) - int(p["start"]) for p in norm)


def anchor_end(clip):
    """Effective playback end (end of last active part), or None if zero-output."""
    gl = _gen_length(clip)
    parts = clip.get("take_parts")
    if parts is None:
        return gl if gl > 0 else None
    norm = normalize_parts(parts, gl) or []
    if not norm:
        return None
    return max(int(p["end"]) for p in norm)


def content_offset(clip_kind):
    """Delivered-frame index of the clip's content frame 0."""
    if str(clip_kind) == "extend":
        return int(extend_mod.PIN_WINDOW) - int(extend_mod.PIN_HEAD_TRIM)
    return 0


def _grid_for(join):
    if str(join or "cut").lower() == "extend":
        return 0, int(g.FRAMES_PER_GROUP)
    return int(g.FRAME_BASE), int(g.FRAMES_PER_GROUP)


def legal_cut_frame(frame, join, gen_length):
    """Nearest legal latent-grade cut boundary for this clip's grid."""
    base, step = _grid_for(join)
    gl = max(0, int(gen_length))
    f = float(frame or 0)
    if gl < base:
        return gl
    max_k = (gl - base) // step
    k = int((f - base) / float(step) + 0.5)
    k = max(0, min(max_k, k))
    return base + k * step


def snap_cut_frame(frame, join, gen_length, enabled):
    gl = max(0, int(gen_length))
    if enabled:
        return legal_cut_frame(frame, join, gl)
    try:
        f = int(round(float(frame)))
    except (TypeError, ValueError):
        f = 0
    return max(0, min(gl, f))


def anchor_cut_frame(parent_kind, anchor_end_frame):
    if anchor_end_frame is None:
        raise ValueError("anchor_cut_frame: zero-output parent has no anchor")
    return int(anchor_end_frame) + content_offset(parent_kind)


def transition_ok(parent_clip, child_anchor):
    """True when the 13-frame soft-hold transition matches the parent's cut."""
    if child_anchor is None:
        return False
    gl = _gen_length(parent_clip)
    parts = parent_clip.get("take_parts")
    if parts is None:
        end = gl
        start = 0
    else:
        norm = normalize_parts(parts, gl) or []
        if not norm:
            return False
        last = max(norm, key=lambda p: int(p["end"]))
        end = int(last["end"])
        start = int(last["start"])
    return (end == int(child_anchor) and
            (end - start) >= int(extend_mod.OVERLAP))


def validate_extend_parent(parent_clip, parent_kind):
    """Validate that a parent's active cut can feed a 39-frame extend anchor.

    Returns (anchor_end, anchor_cut). Raises ValueError with nearest legal cut.
    """
    ae = anchor_end(parent_clip)
    if ae is None:
        raise ValueError("extend parent has zero output (all take parts deleted)")
    gl = _gen_length(parent_clip)
    join = "extend" if str(parent_kind) == "extend" else "cut"
    if str(parent_kind) == "extend":
        ok = (ae % g.FRAMES_PER_GROUP == 0)
    else:
        ok = (ae >= extend_mod.PIN_WINDOW and
              (ae - extend_mod.PIN_WINDOW) % g.FRAMES_PER_GROUP == 0)
    if not ok:
        nearest = legal_cut_frame(ae, join, gl)
        if str(parent_kind) != "extend" and nearest < extend_mod.PIN_WINDOW:
            nearest = extend_mod.PIN_WINDOW
        raise ValueError(
            "extend parent cut end %d is off the H3 anchor grid (nearest legal cut: %d)"
            % (ae, nearest))
    return ae, anchor_cut_frame(parent_kind, ae)


def slice_mctx_at_cut(prev_mctx, anchor_end_frame, parent_kind):
    """Return prev_mctx with raw video/audio prefixes ending at the anchor cut.

    Core H3MCtxPinSpec can slice at_frame directly, but Tela's continue_latent
    always takes the source tail: this slice makes the desired anchor window
    the tail of a prefix copy.  Raw prefix length:
      * root/cut parent: ``anchor_end`` frames;
      * extend parent:   ``PIN_WINDOW + anchor_end`` raw frames (content
        local frame 0 is raw frame PIN_WINDOW = 39).
    """
    if not isinstance(prev_mctx, dict):
        raise ValueError("slice_mctx_at_cut: invalid prev_mctx")
    kind = str(parent_kind)
    ae = int(anchor_end_frame)
    raw_prefix = ae + (int(extend_mod.PIN_WINDOW) if kind == "extend" else 0)
    if raw_prefix <= 0 or raw_prefix % g.FRAMES_PER_GROUP != g.FRAME_BASE:
        raise ValueError("slice_mctx_at_cut: raw prefix %d not on 17k+5 grid" % raw_prefix)
    video = prev_mctx.get("video_latent")
    audio = prev_mctx.get("audio_latent")
    if video is None:
        raise ValueError("slice_mctx_at_cut: prev_mctx has no video_latent")
    rows = int(g.frames_to_latents(raw_prefix))
    try:
        v_t = int(video.shape[2]) if video.ndim == 5 else int(video.shape[1])
    except Exception as exc:
        raise ValueError("slice_mctx_at_cut: invalid video latent shape") from exc
    if rows > v_t:
        raise ValueError("slice_mctx_at_cut: prefix needs %d rows, source has %d"
                         % (rows, v_t))
    import torch
    if video.ndim == 5:
        v_out = video[:, :, :rows].clone()
    else:
        v_out = video[:, :rows].clone()
    a_out = None
    ticks = int(g.audio_total(raw_prefix))
    if audio is not None:
        try:
            a_t = int(audio.shape[-1])
        except Exception:
            a_t = 0
        if ticks > a_t:
            ticks = a_t
        a_out = audio[..., :ticks].clone()
    meta = dict(prev_mctx.get("meta") or {})
    pinned_head = int(meta.get("pinned_head_frames", 0) or 0)
    pinned_tail = int(meta.get("pinned_tail_frames", 0) or 0)
    delivered = max(0, raw_prefix - pinned_head - pinned_tail)
    meta["raw_frames"] = str(raw_prefix)
    meta["raw_steps"] = str(rows)
    meta["delivered_frames"] = str(delivered)
    meta["width"] = str(int(v_out.shape[-1]) * 16)
    meta["height"] = str(int(v_out.shape[-2]) * 16)
    out = dict(prev_mctx)
    out["video_latent"] = v_out
    out["audio_latent"] = a_out
    out["meta"] = meta
    return out
