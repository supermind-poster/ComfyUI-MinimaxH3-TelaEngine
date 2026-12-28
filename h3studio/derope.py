# -*- coding: utf-8 -*-
"""Self-contained frame-hold de-rope helpers for H3 Studio Stage 2.

The H3 VAE compresses four pixel frames per latent token (17 frames -> 5
tokens, layout 1+4+4+4+4).  Fast motion therefore smears/ropes.  De-rope
holds hot frames on a longer temporal grid, lets the partial-denoise pass
regenerate the motion there, and recovers the original frame clock at decode
by selecting the first frame of every hold group (exact frame selection, no
interpolation).

This module only contains pure tensor/math helpers; the driver nodes pass
their own sampler settings through untouched.
"""
from __future__ import annotations

import bisect
import math

import numpy as np
import torch

FPS = 24.0
AUDIO_LATENT_FPS = 40.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAMES_PER_GROUP = 17
LATENTS_PER_GROUP = 5
LATENT_BASE = 2

# Balanced defaults from the de-rope motion pipeline (not user widgets).
DEFAULT_Q = 0.75
DEFAULT_D_MAX = 4
DEFAULT_BRIDGE = 8
DEFAULT_ABSTAIN_CONTRAST = 1.05


def frame_at_latent(k):
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, 5)
    return full * FRAMES_PER_GROUP + sum(FRAME_PER_TOKEN[:rem])


def latent_steps_for_frames(frame_count):
    f = int(frame_count)
    if f <= 5:
        return LATENT_BASE
    k = int(math.ceil((f - 5) / float(FRAMES_PER_GROUP)))
    return k * LATENTS_PER_GROUP + LATENT_BASE


def legal_target_frames(n):
    n = max(5, int(n))
    rem = (n - 5) % FRAMES_PER_GROUP
    return n if rem == 0 else n + (FRAMES_PER_GROUP - rem)


def frame_token(f, t_lat):
    f = int(f)
    t_lat = int(t_lat)
    for t in range(t_lat - 1, -1, -1):
        if frame_at_latent(t) <= f:
            return t
    return 0


def _video_array(video):
    if torch.is_tensor(video):
        a = video.detach().float().cpu().numpy()
    else:
        a = np.asarray(video, dtype=np.float32)
    if a.ndim == 4:
        a = a[None]
    if a.ndim != 5:
        raise ValueError("derope: expected video latent [B,C,T,h,w], got %s"
                         % (tuple(a.shape),))
    return a


def derive_holds(video_latent, q=DEFAULT_Q, d_max=DEFAULT_D_MAX,
                 ramp=True, bridge=DEFAULT_BRIDGE,
                 abstain_contrast=DEFAULT_ABSTAIN_CONTRAST):
    """Per-world-frame hold counts (1..d_max), snapped to the 17k+5 grid.

    Returns (holds, info).  The planned hold map has exactly one entry per
    world frame; ``sum(holds)`` is the dilated frame count and is always on
    the H3 17k+5 grid.  The tail pad is folded into the final hold, exactly
    like H3 Time Smear, so H3ExactRecover can invert it losslessly.
    """
    v = _video_array(video_latent)
    t_lat = int(v.shape[2])
    world_frames = frame_at_latent(t_lat)
    if t_lat < 1 or world_frames < 5:
        holds = [1] * max(1, world_frames)
        return holds, {"tokens": t_lat, "world_frames": len(holds),
                       "dilated_frames": sum(holds), "abstained": True}
    order = 3 if t_lat >= 4 else 1
    if t_lat > order:
        j = np.abs(np.diff(v, n=order, axis=2)).mean(axis=(0, 1, 3, 4))
    else:
        j = np.zeros(0, dtype=np.float64)
    lead = order // 2
    if j.size == 0:
        prof = np.zeros(t_lat, dtype=np.float64)
    else:
        prof = np.pad(j.astype(np.float64),
                      (lead, max(0, t_lat - len(j) - lead)), mode="edge")
        prof = prof[:t_lat]
    for ph in range(5):
        seg = prof[ph::5]
        if seg.size:
            m = float(seg.mean())
            if m > 0:
                prof[ph::5] = seg / m
    prof = np.nan_to_num(prof, nan=0.0, posinf=0.0, neginf=0.0)
    mean = float(prof.mean()) if prof.size else 0.0
    peak = float(prof.max()) if prof.size else 0.0
    contrast = peak / mean if mean > 0 else 0.0
    if (not prof.size or peak <= 0.0
            or (abstain_contrast and contrast < float(abstain_contrast))):
        holds = [1] * world_frames
        dilated = legal_target_frames(sum(holds))
        holds[-1] += dilated - sum(holds)
        return holds, {"tokens": t_lat, "world_frames": world_frames,
                       "dilated_frames": dilated, "abstained": True,
                       "contrast": contrast, "profile": prof.tolist()}
    thr = float(np.quantile(prof, float(q)))
    tok_d = np.where(prof >= thr, int(d_max), 1).astype(int)
    if bridge:
        hot = np.where(tok_d == int(d_max))[0]
        for a, b in zip(hot[:-1], hot[1:]):
            if 1 < b - a <= int(bridge):
                tok_d[a:b + 1] = int(d_max)
    if ramp and int(tok_d.max()) > 1:
        for _ in range(int(tok_d.max()) - 1):
            left = np.concatenate([[1], tok_d[:-1]])
            right = np.concatenate([tok_d[1:], [1]])
            tok_d = np.maximum(tok_d, np.maximum(left, right) - 1)
    holds = [int(tok_d[min(max(frame_token(f, t_lat), 0), t_lat - 1)])
             for f in range(world_frames)]
    dilated = legal_target_frames(sum(holds))
    raw_sum = sum(holds)
    holds[-1] += dilated - raw_sum
    return holds, {"tokens": t_lat, "world_frames": world_frames,
                   "dilated_frames": dilated, "abstained": False,
                   "contrast": contrast, "raw_frames": raw_sum,
                   "max_hold": int(max(holds)),
                   "profile": prof.tolist()}


def _token_centers(t_lat):
    out = []
    for t in range(int(t_lat)):
        a = frame_at_latent(t)
        b = frame_at_latent(t + 1) - 1
        out.append((a + b) / 2.0)
    return out


def dilate_video(video_latent, holds):
    """Expand a video latent onto the dilated token clock (lerp in between).

    Exact token-centre hits are copied verbatim; inserted token-times are the
    lerp of their bracketing base tokens, matching the proven latent temporal
    insertion math.
    """
    if not torch.is_tensor(video_latent):
        raise ValueError("derope.dilate_video: expected a torch tensor")
    v = video_latent
    squeezed = False
    if v.ndim == 4:
        v = v.unsqueeze(0)
        squeezed = True
    if v.ndim != 5:
        raise ValueError("derope.dilate_video: expected [B,C,T,h,w], got %s"
                         % (tuple(v.shape),))
    holds = [int(h) for h in holds]
    t_base = int(v.shape[2])
    world_frames = frame_at_latent(t_base)
    if len(holds) != world_frames:
        raise ValueError("derope.dilate_video: hold map covers %d frames, latent has %d"
                         % (len(holds), world_frames))
    dilated_frames = int(sum(holds))
    t_dil = latent_steps_for_frames(dilated_frames)
    if frame_at_latent(t_dil) != dilated_frames:
        raise ValueError("derope.dilate_video: dilated length %d is off the 17k+5 grid"
                         % dilated_frames)
    idx = [i for i, h in enumerate(holds) for _ in range(h)]
    cb = _token_centers(t_base)
    out = torch.empty((v.shape[0], v.shape[1], t_dil, v.shape[3], v.shape[4]),
                      dtype=v.dtype, device=v.device)
    for n in range(t_dil):
        a = frame_at_latent(n)
        b = frame_at_latent(n + 1) - 1
        fs = idx[a:min(b + 1, dilated_frames)]
        if not fs:
            fs = [idx[-1] if idx else 0]
        target = float(sum(fs)) / float(len(fs))
        j = bisect.bisect_left(cb, target)
        if j < len(cb) and cb[j] == target:
            out[:, :, n] = v[:, :, j]
            continue
        if j <= 0:
            out[:, :, n] = v[:, :, 0]
        elif j >= len(cb):
            out[:, :, n] = v[:, :, len(cb) - 1]
        else:
            lo, hi = j - 1, j
            w = (target - cb[lo]) / (cb[hi] - cb[lo]) if cb[hi] != cb[lo] else 0.0
            w = float(max(0.0, min(1.0, w)))
            out[:, :, n] = ((1.0 - w) * v[:, :, lo].float()
                            + w * v[:, :, hi].float()).to(v.dtype)
    if squeezed:
        out = out[0]
    return out


def _world_position_map(holds):
    """Per dilated frame: (world frame, offset-in-hold, hold count)."""
    wf, off, hh = [], [], []
    for f, h in enumerate(holds):
        h = int(h)
        for r in range(h):
            wf.append(f)
            off.append(r)
            hh.append(h)
    return wf, off, hh


def stretch_audio(audio_latent, holds):
    """Stretch an audio latent onto the same dilated clock (lerp along time)."""
    if not torch.is_tensor(audio_latent):
        raise ValueError("derope.stretch_audio: expected a torch tensor")
    a = audio_latent
    holds = [int(h) for h in holds]
    world_frames = len(holds)
    dilated_frames = int(sum(holds))
    a_orig = int(a.shape[-1])
    if a_orig <= 0:
        raise ValueError("derope.stretch_audio: empty audio latent")
    a_dil = int(round(dilated_frames / FPS * AUDIO_LATENT_FPS))
    wf, off, hh = _world_position_map(holds)
    d_count = len(wf)
    dev = a.device
    j = torch.arange(a_dil, dtype=torch.float32, device=dev)
    tf = j * (FPS / AUDIO_LATENT_FPS)
    d = tf.floor().long().clamp_(0, max(0, d_count - 1))
    u = (tf - d.float()).clamp_(0.0, 1.0)
    wf_t = torch.tensor(wf, dtype=torch.float32, device=dev)
    off_t = torch.tensor(off, dtype=torch.float32, device=dev)
    hh_t = torch.tensor(hh, dtype=torch.float32, device=dev)
    world_pos = wf_t[d] + (off_t[d] + u) / hh_t[d].clamp(min=1.0)
    src_pos = (world_pos * (float(a_orig) / float(max(1, world_frames)))).clamp_(
        0.0, float(max(0, a_orig - 1)))
    lo = src_pos.floor().long()
    hi = (lo + 1).clamp(max=max(0, a_orig - 1))
    w = (src_pos - lo.float()).clamp_(0.0, 1.0)
    flat = a.reshape(-1, a_orig).float()
    out = flat[:, lo] * (1.0 - w) + flat[:, hi] * w
    return out.reshape(*a.shape[:-1], a_dil).to(a.dtype)


def dilate_layout(layout, holds, world_steps=None):
    """Remap a Tela/OBVPM joint layout onto the dilated token clock.

    The world-frame keep_frames/play range is intentionally left untouched:
    it describes the recovered 24 fps output window.
    """
    out = dict(layout or {})
    holds = [int(h) for h in holds]
    world_frames = len(holds)
    dilated_frames = int(sum(holds))
    t_world = int(world_steps or out.get("total_steps")
                  or len(out.get("owner_steps") or []))
    t_dil = latent_steps_for_frames(dilated_frames)
    owner_src = list(out.get("owner_steps") or [])
    if len(owner_src) != t_world:
        owner_src = [0] * t_world
    group_starts = []
    cur = 0
    dil_frame_to_world = []
    for f, h in enumerate(holds):
        group_starts.append(cur)
        dil_frame_to_world.extend([f] * int(h))
        cur += int(h)
    group_starts.append(cur)
    owners_dil = []
    for n in range(t_dil):
        a = min(frame_at_latent(n), max(0, dilated_frames - 1))
        b = min(frame_at_latent(n + 1) - 1, max(0, dilated_frames - 1))
        center = (a + b) / 2.0
        d = int(round(center))
        f = dil_frame_to_world[min(max(d, 0), max(0, dilated_frames - 1))]
        tok = frame_token(f, t_world)
        owners_dil.append(int(owner_src[min(max(tok, 0), max(0, t_world - 1))]))
    steps_src = out.get("steps") or [[0, t_world]]

    def _tok_for_frame(fr):
        fr = int(fr)
        if fr <= 0:
            return 0
        if fr >= world_frames:
            return t_dil
        d = group_starts[min(fr, len(group_starts) - 1)]
        lo, hi = 0, t_dil
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if frame_at_latent(mid) <= d:
                lo = mid
            else:
                hi = mid
        return lo

    steps_dil = []
    for item in steps_src:
        s = int(item[0])
        n = int(item[1])
        f0 = frame_at_latent(max(s, 0))
        f1 = frame_at_latent(max(s + n, 0))
        d0 = _tok_for_frame(f0)
        d1 = _tok_for_frame(f1)
        steps_dil.append([int(d0), int(max(0, d1 - d0))])
    a_orig = int(out.get("total_ticks") or 0)
    a_dil = int(round(dilated_frames / FPS * AUDIO_LATENT_FPS))
    ticks_src = out.get("ticks") or []
    ticks_dil = []
    if ticks_src and a_orig > 0:
        scale = a_dil / float(a_orig)
        for t, m in ticks_src:
            ticks_dil.append([int(round(int(t) * scale)),
                              max(0, int(round(int(m) * scale)))])
    else:
        ticks_dil = [list(t) for t in ticks_src]
    owner_ticks_src = list(out.get("owner_ticks") or [])
    if owner_ticks_src and a_orig > 0:
        owner_ticks_dil = []
        last = int(owner_ticks_src[0])
        for j in range(a_dil):
            idx = int(j * a_orig / float(a_dil))
            if idx < len(owner_ticks_src):
                last = int(owner_ticks_src[idx])
            owner_ticks_dil.append(last)
    else:
        owner_ticks_dil = [0] * a_dil
    out["steps"] = steps_dil
    out["owner_steps"] = owners_dil
    out["total_steps"] = int(t_dil)
    out["total_frames"] = int(dilated_frames)
    out["ticks"] = ticks_dil
    out["owner_ticks"] = owner_ticks_dil
    out["total_ticks"] = int(a_dil)
    out["crop"] = {"steps": [0, int(t_dil)],
                   "frames": [0, int(dilated_frames)],
                   "ticks": [0, int(a_dil)]}
    return out


def recover_indices(holds, lo=0, hi=None):
    """Dilated frame indices of the first frame in each hold group (world clock)."""
    holds = [int(h) for h in holds]
    starts = []
    cur = 0
    for h in holds:
        starts.append(cur)
        cur += h
    a = max(0, int(lo or 0))
    b = len(starts) if hi is None else min(len(starts), int(hi))
    return starts[a:b]


def select_frame_blocks(blocks, indices):
    """Yield only the chosen global frame rows out of streamed frame blocks.

    ``blocks`` yields tensors [n, H, W, C]; ``indices`` are sorted global frame
    indices.  Slices stay contiguous inside each source block so the decoder
    keeps streaming without ever holding the whole dilated clip in memory.
    """
    idx = sorted(int(i) for i in indices)
    pos = 0
    nidx = len(idx)
    g = 0
    for block in blocks:
        n = int(block.shape[0])
        end = g + n
        i = pos
        while i < nidx and idx[i] < g:
            i += 1
        while i < nidx and idx[i] < end:
            j = i
            while (j + 1 < nidx and idx[j + 1] == idx[j] + 1
                   and idx[j + 1] < end):
                j += 1
            a = idx[i] - g
            b = idx[j] - g + 1
            yield block[a:b]
            i = j + 1
        pos = i
        g = end
