# -*- coding: utf-8 -*-
"""H3 Timeline: standalone all-in-one driver node.

Replaces Director / Podcast / Avatar / MultiAvatar / Repaint / Generate with
one timeline:

* IC Video track (clips or infinite static image) -> aligned Video_0 guide.
* Unlimited IC audio tracks + speaker voices -> mixed aligned Audio_0.
* Optional scene + per-speaker masks/crops + reference pictures.
* Prompt track clips with cut / extend / prepend joins and exact durations.
* Outputs latent bundles consumed by H3DecodeTakes / H3AutoCut.

This module intentionally does NOT import the old driver node modules.
"""
import json
import math
import os
import sys
import time
from contextlib import nullcontext

from . import (derope, extend, latent_store, prep_store, project_store,
               reference_bake, refmod_support, refs_store, sampler, take_cuts, take_edl,
               tela_support, timeline_model as um)

FPS = 24.0
MIX_SR = um.MIX_SR
STAGE1_PREFIX = "segment"
STAGE2_PREFIX = "refined"


def _registry():
    from nodes import NODE_CLASS_MAPPINGS
    return NODE_CLASS_MAPPINGS


def _output_root():
    try:
        import folder_paths
        return os.path.abspath(folder_paths.get_output_directory())
    except Exception:
        return os.path.abspath("output")


def _resolve_local(path):
    p = str(path or "").strip().strip('"')
    if not p:
        return ""
    if os.path.isfile(p):
        return os.path.abspath(p)
    try:
        import folder_paths
        for root in (folder_paths.get_input_directory(),
                     folder_paths.get_output_directory()):
            cand = os.path.join(root, p.replace("\\", "/").lstrip("/"))
            if os.path.isfile(cand):
                return os.path.abspath(cand)
    except Exception:
        pass
    return ""


def _align_dim(value, fallback=1280):
    """Snap a pixel side to the nearest multiple of 32 (clamped 32..4096).

    TelaEngine rejects latents with odd latent h/w; H3's 16px spatial grid
    means that is exactly a pixel side that is not a multiple of 32. H3 node
    widgets also declare step=32, but typed values and external callers can
    still bypass the spinner, so the backend aligns before building any
    latent (e.g. 1144x640 -> 1152x640, 1280x720 -> 1280x736).
    """
    try:
        v = float(value)
        if not math.isfinite(v):
            v = float(fallback)
    except (TypeError, ValueError):
        v = float(fallback)
    v = max(32.0, min(4096.0, v))
    return int(min(4096.0, max(32.0, math.floor(v / 32.0 + 0.5) * 32.0)))


def _load_image_tensor(path):
    if not path:
        return None
    try:
        from PIL import Image
        import numpy as np
        import torch
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)
    except Exception:
        return None


def _load_audio_wave(path, sr=MIX_SR):
    """Read any audio file with PyAV -> float32 stereo tensor [1,2,N] at sr."""
    if not path:
        return None
    try:
        import av
        import numpy as np
        import torch
        with av.open(path) as c:
            if not c.streams.audio:
                return None
            stream = c.streams.audio[0]
            res = av.audio.resampler.AudioResampler(
                format="fltp", layout="stereo", rate=int(sr))
            chunks = []
            for frame in c.decode(stream):
                for rf in res.resample(frame):
                    chunks.append(np.asarray(rf.to_ndarray(), dtype=np.float32))
            for rf in res.resample(None):
                chunks.append(np.asarray(rf.to_ndarray(), dtype=np.float32))
        if not chunks:
            return None
        w = np.concatenate(chunks, axis=1)
        if w.ndim == 1:
            w = w[None, :]
        if w.shape[0] == 1:
            w = np.repeat(w, 2, axis=0)
        elif w.shape[0] > 2:
            w = w[:2]
        return torch.from_numpy(np.ascontiguousarray(w[:2])).unsqueeze(0)
    except Exception:
        return None


def _audio_loader(path):
    w = _load_audio_wave(path)
    if w is None:
        return None
    if isinstance(w, dict):
        return w
    return {"waveform": w, "sample_rate": MIX_SR}


def _source_path(path):
    """Resolve a media path, stripping pasted 'Copy as path' quotes."""
    raw = str(path or "").strip()
    while len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
        raw = raw[1:-1].strip()
    return _resolve_local(raw) or raw


def _decode_video_window(path, start, count):
    """Decode frames from a video at 24 fps via the shared pixel decoder."""
    if not path or int(count) <= 0:
        return None
    try:
        path = _source_path(path)
        if not path:
            return None
        reg = _registry()
        cls = reg.get("H3MCtxFromFrames")
        mod_name = getattr(cls, "__module__", None) if cls else None
        if not mod_name:
            return None
        mod = sys.modules.get(mod_name)
        if mod is None:
            import importlib
            mod = importlib.import_module(mod_name)
        frames, _audio = mod.decode_window(path, int(start), int(count))
        return frames
    except Exception:
        return None


def _decode_video_audio(path, start_frame, count):
    """Decode embedded video soundtrack for a 24-fps frame window -> AUDIO|None."""
    if not path or int(count) <= 0:
        return None
    try:
        path = _source_path(path)
        if not path:
            return None
        reg = _registry()
        cls = reg.get("H3MCtxFromFrames")
        mod_name = getattr(cls, "__module__", None) if cls else None
        if not mod_name:
            return None
        mod = sys.modules.get(mod_name)
        if mod is None:
            import importlib
            mod = importlib.import_module(mod_name)
        fn = getattr(mod, "_decode_audio_range", None)
        if not callable(fn):
            return None
        start = int(start_frame)
        return fn(path, start / FPS, (start + int(count)) / FPS)
    except Exception:
        return None


def _ic_video_audio_window(state, start_frame, n_frames):
    """IC Video embedded soundtrack mixed over a timeline window (local 0-based)."""
    if state.get("ic_video_off") or state.get("audio_muted"):
        return None
    pieces = um.ic_video_plan_window(state, start_frame, n_frames)
    if not pieces:
        return None
    import torch
    n_frames = int(n_frames)
    want = max(0, int(round(n_frames / FPS * MIX_SR)))
    if want <= 0:
        return None
    buf = torch.zeros(2, want, dtype=torch.float32)
    touched = False
    for off, count, info in pieces:
        if info.get("kind") != "video":
            continue
        audio = _decode_video_audio(
            info.get("source"), int(info.get("source_frame", 0)), int(count))
        if not isinstance(audio, dict) or audio.get("waveform") is None:
            continue
        wave = audio["waveform"]
        if not torch.is_tensor(wave):
            wave = torch.as_tensor(wave)
        w = wave.detach().float()
        while w.ndim > 2:
            w = w[0]
        if w.ndim == 1:
            w = w.unsqueeze(0)
        if w.shape[0] == 1:
            w = w.repeat(2, 1)
        elif w.shape[0] > 2:
            w = w[:2]
        sr_in = int(audio.get("sample_rate") or MIX_SR)
        if sr_in != MIX_SR and int(w.shape[-1]) > 1:
            n_out = max(1, int(round(int(w.shape[-1]) * MIX_SR / float(sr_in))))
            idx = torch.arange(n_out, dtype=torch.float32) * (sr_in / float(MIX_SR))
            idx = idx.clamp(0, int(w.shape[-1]) - 1)
            i0 = idx.floor().long()
            i1 = (i0 + 1).clamp(max=int(w.shape[-1]) - 1)
            frac = idx - i0.float()
            w = w[:, i0] * (1.0 - frac) + w[:, i1] * frac
        dst = int(round(max(0, int(off)) / FPS * MIX_SR))
        if dst >= want:
            continue
        take = min(int(w.shape[-1]), want - dst)
        if take > 0:
            buf[:, dst:dst + take] += w[:, :take]
            touched = True
    if not touched:
        return None
    peak = float(buf.abs().max()) if buf.numel() else 0.0
    if peak > 0.98:
        buf = buf * (0.98 / peak)
    return {"waveform": buf.unsqueeze(0), "sample_rate": MIX_SR}


def _resize_frames(frames, width, height):
    """Resize every frame [N,H,W,C] -> [N,height,width,3] (batched)."""
    import torch
    if frames is None:
        return None
    if int(frames.shape[0]) <= 0:
        return frames[..., :3].float()
    if int(frames.shape[1]) == int(height) and int(frames.shape[2]) == int(width):
        return frames[..., :3].float()
    out = []
    for i in range(0, int(frames.shape[0]), 16):
        part = frames[i:i + 16, ..., :3].float().permute(0, 3, 1, 2)
        part = torch.nn.functional.interpolate(
            part, size=(int(height), int(width)), mode="bilinear",
            align_corners=False)
        out.append(part.permute(0, 2, 3, 1))
    return torch.cat(out, dim=0)


def _guide_dims(width, height, max_short=0):
    """Target guide size preserving width:height, capped by short edge (0=off)."""
    w, h = int(width), int(height)
    cap = int(max_short or 0)
    if cap <= 0 or min(w, h) <= cap:
        return w, h
    k = cap / float(min(w, h))
    gw = max(2, int(round(w * k / 2.0)) * 2)
    gh = max(2, int(round(h * k / 2.0)) * 2)
    short = min(gw, gh)
    if short > cap:
        k2 = cap / float(short)
        gw = max(2, int(round(gw * k2 / 2.0)) * 2)
        gh = max(2, int(round(gh * k2 / 2.0)) * 2)
    return gw, gh


def _ic_frames(state, start_frame, n_frames, width, height, hold_edges=False):
    """IC Video aligned window -> IMAGE [n,H,W,3] or None if track empty.

    When video clips set ``max_short`` the aligned guide batch is produced at
    that capped short edge (same aspect as the target); MiniMaxH3AddGuide
    resizes the guide to the latent resolution internally. ``0`` keeps the
    previous full target width x height behaviour.

    hold_edges=True is used for Fun ControlNet: keep the control frames at the
    full target resolution (ignore max_short) and clamp the first/last real
    frame into any uncovered leading/trailing timeline gap, matching the core
    MiniMaxH3FunControlNetApply control-video clamping.
    """
    if state.get("ic_video_off"):
        return None
    import torch
    pieces = um.ic_video_plan_window(state, start_frame, n_frames)
    if not pieces:
        return None
    caps = [int(info.get("max_short") or 0) for _, _, info in pieces
            if info.get("kind") == "video"]
    if hold_edges or not caps or any(c <= 0 for c in caps):
        cap = 0
    else:
        cap = max(caps)
    gw, gh = _guide_dims(width, height, cap)
    out = torch.zeros((int(n_frames), int(gh), int(gw), 3),
                      dtype=torch.float32)
    first_filled = None
    last_filled = None
    for off, count, info in pieces:
        off = max(0, int(off))
        count = min(int(count), int(n_frames) - off)
        if count <= 0:
            continue
        if info["kind"] == "image":
            img = _load_image_tensor(info["source"])
            if img is None:
                raise RuntimeError(
                    "H3 Timeline: IC Video image not found/unreadable: %r"
                    % (info.get("source"),))
            one = _resize_frames(img[:1], gw, gh)
            out[off:off + count] = one[0:1].expand(count, -1, -1, -1)
            if first_filled is None:
                first_filled = off
            last_filled = off + count
        else:
            frames = _decode_video_window(info["source"], info["source_frame"], count)
            if frames is None:
                raise RuntimeError(
                    "H3 Timeline: cannot decode IC Video source %r at frames %d..%d "
                    "(missing file or unsupported video; silently encoding black "
                    "frames would break repaint/denoise)"
                    % (info.get("source"), int(info.get("source_frame", 0)),
                       int(info.get("source_frame", 0)) + int(count) - 1))
            frames = _resize_frames(frames[:count], gw, gh)
            got = min(count, int(frames.shape[0]))
            if got > 0:
                out[off:off + got] = frames[:got]
                if first_filled is None:
                    first_filled = off
                last_filled = off + got
    if hold_edges and first_filled is not None:
        if first_filled > 0:
            out[:first_filled] = out[first_filled:first_filled + 1].expand(
                first_filled, -1, -1, -1)
        total = int(n_frames)
        if last_filled is not None and last_filled < total:
            out[last_filled:] = out[last_filled - 1:last_filled].expand(
                total - last_filled, -1, -1, -1)
    return out


def _audio_source_latent(audio_vae, audio, frames):
    """Encode an AUDIO slice into the source-audio latent stream for target."""
    if audio is None:
        return None
    import torch
    wave = audio["waveform"]
    if not torch.is_tensor(wave):
        wave = torch.as_tensor(wave)
    sr_in = int(audio.get("sample_rate") or MIX_SR)
    w = wave.detach().float()
    while w.ndim > 2:
        w = w[0]
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    elif w.shape[0] > 2:
        w = w[:2]
    sr_out = int(getattr(audio_vae, "audio_sample_rate", 16000))
    if sr_in != sr_out and int(w.shape[-1]) > 1:
        n = max(1, int(round(int(w.shape[-1]) * sr_out / float(sr_in))))
        idx = torch.arange(n, dtype=torch.float32) * (sr_in / float(sr_out))
        idx = idx.clamp(0, int(w.shape[-1]) - 1)
        i0 = idx.floor().long()
        i1 = (i0 + 1).clamp(max=int(w.shape[-1]) - 1)
        frac = idx - i0.float()
        w = w[:, i0] * (1.0 - frac) + w[:, i1] * frac
    want = int(round(frames / 24.0 * sr_out))
    cut = w[..., :want].float()
    if int(cut.shape[-1]) < want:
        cut = torch.cat([cut, torch.zeros(
            cut.shape[:-1] + (want - int(cut.shape[-1]),),
            dtype=cut.dtype, device=cut.device)], dim=-1)
    # w is [2, T] -> VAE wants [B, T, C]
    lat = audio_vae.encode(cut.transpose(0, 1).unsqueeze(0))
    if lat.ndim == 3:
        lat = lat.unsqueeze(0)
    want_at = int(round(frames / 24.0 * 40))
    got = int(lat.shape[-1])
    if got > want_at:
        lat = lat[..., :want_at]
    elif got < want_at:
        lat = torch.cat([lat, lat[..., -1:].expand(
            lat.shape[:-1] + (want_at - got,))], dim=-1)
    return {"samples": lat}


def _condition_refs(reg, ref_bake, clip, prompt, width, height, length,
                    ref_map, vae, audio_vae, ref_videos=None,
                    ref_video_audios=None, ref_audios=None):
    if ref_bake is not None:
        return ref_bake.condition(
            reg, clip, prompt, width, height, length, vae=vae,
            audio_vae=audio_vae, ref_videos=ref_videos,
            ref_video_audios=ref_video_audios, ref_audios=ref_audios)
    cond, latent = reg["MiniMaxH3ReferenceToVideo"].execute(
        clip, prompt, width, height, length, "max", vae, audio_vae,
        ref_images=(ref_map or None), ref_videos=ref_videos,
        ref_video_audios=ref_video_audios, ref_audios=ref_audios)
    return cond, latent


def _condition_refmods(reg, clip, prompt, width, height, length, media,
                       vae, audio_vae, source_frames=None, source_audio=None):
    """Condition a clip with real RefMods + its own prompt media through
    Fantastic H3 RefMod Text Encode so labels/items/latents all agree."""
    enc = reg.get("MiniMaxH3FantasticRefModTextEncode")
    if enc is None:
        raise RuntimeError(
            "RefMods need the Fantastic H3 RefMod Text Encode node from "
            "ComfyUI-Fantastic-MiniMaxH3-PromptBuilder to be installed.")
    node = enc() if isinstance(enc, type) else enc
    refs = {}
    pics = list(media.get("pictures") or [])
    own_vids = list(media.get("videos") or [])
    own_vauds = list(media.get("video_audios") or [])
    auds = list(media.get("audios") or [])
    if source_frames is not None:
        vids = [source_frames] + own_vids
        own_va = (own_vauds if len(own_vauds) == len(own_vids)
                  else [None] * len(own_vids))
        v_auds = [source_audio] + own_va
    else:
        vids = own_vids
        v_auds = (own_vauds if len(own_vauds) == len(vids)
                  else [None] * len(vids))
    if pics:
        refs["pictures"] = pics
    if vids:
        refs["videos"] = vids
        refs["video_audios"] = v_auds
    if auds:
        refs["audios"] = auds
    references = refs or None
    out = node.encode(
        clip, prompt, width, height, length, ref_image_size="max",
        mods=list(media.get("mods") or []), references=references,
        vae=vae, audio_vae=audio_vae)
    return out[0], out[2]


REF_VIDEO_DEFAULT_SECONDS = um.REF_VIDEO_DEFAULT_SECONDS
REF_VIDEO_DEFAULT_SHORT = um.REF_VIDEO_DEFAULT_SHORT


def _decode_ref_video(path, seconds=None, max_short=None):
    """Decode first ``seconds`` (default 8s) with optional short-edge cap."""
    try:
        sec = (REF_VIDEO_DEFAULT_SECONDS if seconds in (None, "")
               else float(seconds))
    except (TypeError, ValueError):
        sec = REF_VIDEO_DEFAULT_SECONDS
    sec = max(um.REF_VIDEO_MIN_SECONDS, min(um.REF_VIDEO_MAX_SECONDS, sec))
    count = max(5, int(round(sec * 24.0)))
    frames = _decode_video_window(path, 0, count)
    if frames is None or int(frames.shape[0]) < 5:
        return None
    import torch
    frames = frames[:count].float()
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    try:
        cap = (REF_VIDEO_DEFAULT_SHORT if max_short in (None, "")
               else int(round(float(max_short))))
    except (TypeError, ValueError):
        cap = REF_VIDEO_DEFAULT_SHORT
    cap = max(0, min(um.MAX_VIDEO_SHORT, cap))
    h, w = int(frames.shape[1]), int(frames.shape[2])
    short = min(h, w)
    if cap > 0 and short > cap:
        k = cap / float(short)
        nh = max(2, int(round(h * k / 2.0)) * 2)
        nw = max(2, int(round(w * k / 2.0)) * 2)
        x = frames.permute(0, 3, 1, 2)
        x = torch.nn.functional.interpolate(
            x, size=(nh, nw), mode="bilinear", align_corners=False)
        frames = x.permute(0, 2, 3, 1).contiguous()
    return frames


def _load_clip_videos(clip):
    """Clip-owned prompt video references -> ([frames...], [soundtrack|None...])."""
    videos, sounds = [], []
    for v in ((clip or {}).get("videos") or [])[:3]:
        if not isinstance(v, dict):
            continue
        raw = str(v.get("path") or "").strip()
        if not raw:
            continue
        path = _resolve_local(raw)
        if not path:
            continue
        seconds = v.get("seconds", REF_VIDEO_DEFAULT_SECONDS)
        if seconds in (None, ""):
            seconds = REF_VIDEO_DEFAULT_SECONDS
        else:
            try:
                seconds = float(seconds)
            except (TypeError, ValueError):
                seconds = REF_VIDEO_DEFAULT_SECONDS
        max_short = v.get("max_short", REF_VIDEO_DEFAULT_SHORT)
        if max_short in (None, ""):
            max_short = REF_VIDEO_DEFAULT_SHORT
        else:
            try:
                max_short = int(round(float(max_short)))
            except (TypeError, ValueError):
                max_short = REF_VIDEO_DEFAULT_SHORT
        frames = _decode_ref_video(path, seconds, max_short)
        if frames is None:
            continue
        videos.append(frames)
        audio = None
        araw = str(v.get("audio") or "").strip()
        if araw:
            apath = _resolve_local(araw)
            if apath:
                wave = _load_audio_wave(apath)
                if wave is not None:
                    audio = {"waveform": wave, "sample_rate": MIX_SR}
        sounds.append(audio)
    return videos, sounds


def _load_clip_audios(clip):
    """Clip-owned standalone prompt audio references -> [AUDIO dict...]."""
    audios = []
    for a in ((clip or {}).get("audios") or [])[:3]:
        if not isinstance(a, dict):
            continue
        raw = str(a.get("path") or "").strip()
        if not raw:
            continue
        path = _resolve_local(raw)
        if not path:
            continue
        wave = _load_audio_wave(path)
        if wave is None:
            continue
        audios.append({"waveform": wave, "sample_rate": MIX_SR})
    return audios


def _load_clip_pictures(clip):
    """Clip-owned reference pictures -> ([tensor...], {ref_image_N: tensor})."""
    pictures, ref_map = [], {}
    for r in (clip or {}).get("refs") or []:
        if len(pictures) >= um.MAX_REFS:
            break
        if not isinstance(r, dict):
            continue
        raw = str(r.get("path") or "").strip()
        if not raw:
            continue
        path = _resolve_local(raw)
        if not path:
            continue
        img = _load_image_tensor(path)
        if img is None:
            continue
        pictures.append(img)
        ref_map["ref_image_%d" % len(pictures)] = img
    return pictures, ref_map


def _build_clip_media(reg, state, vae, audio_vae, width, height,
                      global_ref_map, global_ref_bake):
    """Per-clip prompt media: own pictures/videos/audios/RefMods override fallback."""
    out = {}
    for clip in state.get("prompts") or []:
        own_refs = clip.get("refs") or []
        own_videos = clip.get("videos") or []
        own_audios = clip.get("audios") or []
        own_refmods = clip.get("refmods") or []
        if own_refs or own_videos or own_audios or own_refmods:
            pictures, ref_map = _load_clip_pictures(clip)
            videos, video_audios = _load_clip_videos(clip)
            audios = _load_clip_audios(clip)
            mods = (refmod_support.build_bundle(own_refmods)
                    if own_refmods else [])
            rbake = None
            if ref_map and not mods:
                rbake = reference_bake.bake_images(
                    reg, vae, audio_vae, width, height, ref_map)
            out[clip["id"]] = {
                "own": True, "pictures": pictures, "ref_map": ref_map,
                "videos": videos, "video_audios": video_audios,
                "audios": audios, "mods": mods, "ref_bake": rbake,
            }
        else:
            out[clip["id"]] = {
                "own": False, "pictures": None, "ref_map": global_ref_map,
                "videos": [], "video_audios": [], "audios": [],
                "mods": [], "ref_bake": global_ref_bake,
            }
    return out


def prepare_reference_crops(state, refs_generated_folder):
    out_dir = project_store.out_abs(str(refs_generated_folder or "refs/_generated"))
    return um.build_reference_pictures(state, out_dir)


def _load_ref_map(refs):
    out = {}
    for r in refs or []:
        img = _load_image_tensor(r.get("path"))
        if img is not None:
            out[r["tag"]] = img
    return out


def _task_public(task):
    return {k: v for k, v in task.items() if not k.startswith("_")}


def _nonce_seed_offset(nonce):
    """Deterministic extra seed offset so 'regenerate' makes a fresh take."""
    if not nonce:
        return 0
    import hashlib
    h = hashlib.sha256(str(nonce).encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 1000000


def _release_segment_memory():
    """Drop per-segment temporaries/PyTorch cache without unloading models.

    Long timelines are sampled one segment at a time; between segments we
    collect Python refs and release cached CUDA blocks so memory does not
    grow with the number of completed takes.  Core/Tela models stay loaded
    for the next segment (the Tela batch session keeps its engine resident).
    """
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import comfy.model_management as _mm
        _mm.soft_empty_cache()
    except Exception:
        pass


def _clip_sig(clip):
    return {k: clip.get(k) for k in (
        "id", "label", "prompt", "join", "prepend", "overlap", "denoise",
        "audio_mode", "mode", "refs", "videos", "audios", "refmods")}


def _media_sig(state):
    return {k: state.get(k) for k in (
        "ic_video_off", "audio_muted",
        "global_prompt", "audio_mode", "scene", "speakers", "refs",
        "ic_video", "ic_audio_tracks")}


def _cache_schema(kind, media_sig):
    """Cache schema tag; v6 only for IC Video repaint projects (source-latent only)."""
    suffix = "v6" if (media_sig or {}).get("ic_video") else "v3"
    return "%s_%s" % (kind, suffix)


def _control_settings(state):
    raw = state.get("controlnet") if isinstance(state.get("controlnet"), dict) else {}
    def num(key, default, lo, hi):
        v = float(raw.get(key, default))
        if not math.isfinite(v):
            v = default
        return max(lo, min(hi, v))
    in_ref, in_latent, in_controlnet = um.control_flags(raw)
    return {
        "strength": num("strength", 1.0, 0.0, 10.0),
        "start_percent": num("start_percent", 0.0, 0.0, 1.0),
        "end_percent": num("end_percent", 1.0, 0.0, 1.0),
        "mode": um._as_control_mode(raw.get("mode")),
        "in_ref": in_ref,
        "in_latent": in_latent,
        "in_controlnet": in_controlnet,
        "anchor_audio": bool(raw.get("anchor_audio", False)),
    }


_HED_NET_CACHE = None


def _get_hed_net():
    """Load the HED soft-edge network from comfyui_controlnet_aux (cached CPU)."""
    global _HED_NET_CACHE
    if _HED_NET_CACHE is not None:
        return _HED_NET_CACHE
    try:
        from custom_controlnet_aux.hed import HEDdetector
    except Exception:
        base = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "comfyui_controlnet_aux")
        src = os.path.join(base, "src")
        if os.path.isdir(src) and src not in sys.path:
            sys.path.insert(0, src)
        from custom_controlnet_aux.hed import HEDdetector
    det = HEDdetector.from_pretrained()
    net = det.netNetwork.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    _HED_NET_CACHE = net
    return net


def _free_gpu_for_control_preprocess():
    try:
        import gc
        import comfy.model_management as mm
        try:
            mm.unload_all_models()
        except Exception:
            pass
        gc.collect()
        try:
            mm.soft_empty_cache()
        except Exception:
            pass
    except Exception:
        pass


def _canny_control_frames(frames, low_threshold=0.1, high_threshold=0.2,
                          batch_size=4):
    """Convert RGB IC frames [N,H,W,3] (0..1) into Canny edge maps."""
    import torch
    from kornia.filters import canny
    frames = frames if torch.is_tensor(frames) else torch.as_tensor(frames)
    frames = frames.detach().float().cpu()
    if frames.ndim != 4 or int(frames.shape[0]) <= 0:
        raise ValueError("control frames must be [N,H,W,C]")
    n, h, w, c = (int(frames.shape[0]), int(frames.shape[1]),
                  int(frames.shape[2]), int(frames.shape[3]))
    if c < 3:
        raise ValueError("control frames need at least 3 RGB channels")
    frames = frames[..., :3]
    out = torch.empty((n, h, w, 3), dtype=torch.float32)
    devices = []
    try:
        import comfy.model_management as mm
        devices.append(mm.get_torch_device())
    except Exception:
        pass
    if torch.cuda.is_available() and torch.device("cuda") not in devices:
        devices.append(torch.device("cuda"))
    devices.append(torch.device("cpu"))

    def run(dev):
        for start in range(0, n, max(1, int(batch_size))):
            part = frames[start:start + max(1, int(batch_size))]
            x = part.permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32)
            with torch.no_grad():
                _mag, edges = canny(x, low_threshold, high_threshold)
            e = edges[:, :1].to(dtype=torch.float32)
            e = e.expand(-1, 3, -1, -1).permute(0, 2, 3, 1)
            out[start:start + part.shape[0]] = e.cpu()
        return out

    last_exc = None
    for dev in devices:
        try:
            return run(dev)
        except Exception as exc:
            last_exc = exc
            if str(dev).startswith("cuda"):
                print("[H3StudioTimeline] Canny preprocess on %s failed: %s; "
                      "falling back" % (dev, exc))
                try:
                    import comfy.model_management as mm
                    mm.soft_empty_cache()
                except Exception:
                    pass
    raise RuntimeError("Canny control preprocess failed: %s" % last_exc)


def _hed_control_frames(frames, resolution=512, batch_size=2):
    """Convert RGB IC frames [N,H,W,3] (0..1) into HED soft-edge maps.

    Batched GPU inference (with CPU fallback). The output matches the HED
    preprocessor used by the official MiniMax H3 Fun ControlNet template:
    per-frame soft edges resized to the control frame resolution, repeated
    to 3 channels.
    """
    import torch
    import torch.nn.functional as F
    frames = frames if torch.is_tensor(frames) else torch.as_tensor(frames)
    frames = frames.detach().float().cpu()
    if frames.ndim != 4 or int(frames.shape[0]) <= 0:
        raise ValueError("control frames must be [N,H,W,C]")
    n, h, w, c = (int(frames.shape[0]), int(frames.shape[1]),
                  int(frames.shape[2]), int(frames.shape[3]))
    if c < 3:
        raise ValueError("control frames need at least 3 RGB channels")
    frames = frames[..., :3]
    net = _get_hed_net()
    short = float(min(h, w))
    res = max(64, int(resolution or 512))
    k = float(res) / max(1.0, short)
    ht = max(64, int(round(h * k)))
    wt = max(64, int(round(w * k)))
    hp = int(math.ceil(ht / 64.0) * 64)
    wp = int(math.ceil(wt / 64.0) * 64)
    out = torch.empty((n, h, w, 3), dtype=torch.float32)
    bs = max(1, int(batch_size))

    def run(dev):
        net.to(dev)
        with torch.no_grad():
            for start in range(0, n, bs):
                chunk = frames[start:start + bs]
                x = chunk.permute(0, 3, 1, 2).to(device=dev, dtype=torch.float32) * 255.0
                if (ht, wt) != (h, w):
                    x = F.interpolate(x, size=(ht, wt), mode="bilinear",
                                      align_corners=False)
                x = F.pad(x, (0, wp - wt, 0, hp - ht), mode="replicate")
                outs = net(x)
                acc = None
                for o in outs:
                    o = F.interpolate(o, size=(hp, wp), mode="bilinear",
                                      align_corners=False)
                    acc = o if acc is None else acc + o
                edge = torch.sigmoid(acc / float(len(outs)))
                edge = edge[:, :, :ht, :wt]
                edge = F.interpolate(edge, size=(h, w), mode="bilinear",
                                     align_corners=False)
                edge = edge[:, 0].clamp(0.0, 1.0).unsqueeze(-1).expand(-1, -1, -1, 3)
                out[start:start + chunk.shape[0]] = edge.cpu()
        net.to(torch.device("cpu"))
        return out

    devices = []
    try:
        import comfy.model_management as mm
        devices.append(mm.get_torch_device())
    except Exception:
        pass
    if torch.cuda.is_available() and torch.device("cuda") not in devices:
        devices.append(torch.device("cuda"))
    devices.append(torch.device("cpu"))
    last_exc = None
    for dev in devices:
        try:
            if str(dev).startswith("cuda"):
                _free_gpu_for_control_preprocess()
            return run(dev)
        except Exception as exc:
            last_exc = exc
            try:
                net.to(torch.device("cpu"))
            except Exception:
                pass
            if str(dev).startswith("cuda"):
                print("[H3StudioTimeline] HED preprocess on %s failed: %s; "
                      "falling back to CPU" % (dev, exc))
                try:
                    import comfy.model_management as mm
                    mm.soft_empty_cache()
                except Exception:
                    pass
    raise RuntimeError("HED control preprocess failed: %s" % last_exc)


def _preprocess_control_frames(control_frames, mode):
    """Turn raw IC Video frames into the control signal Fun ControlNet expects.

    Union v1 was trained on Canny / Depth / HED / MLSD / Pose maps, not raw
    RGB video. ``hed`` (default) and ``canny`` derive a proper hint map from
    the IC Video track; ``raw`` passes frames through for callers that already
    put a preprocessed control clip on the IC Video track.
    """
    mode = um._as_control_mode(mode)
    if mode == "raw":
        return control_frames
    import torch
    frames = control_frames if torch.is_tensor(control_frames) else torch.as_tensor(control_frames)
    if frames.ndim != 4 or int(frames.shape[0]) <= 0:
        raise ValueError("control frames must be a non-empty IMAGE batch "
                         "[N,H,W,C], got shape %s" % (tuple(frames.shape),))
    if mode == "canny":
        return _canny_control_frames(frames)
    try:
        return _hed_control_frames(frames)
    except Exception as exc:
        print("[H3StudioTimeline] control preprocess HED unavailable (%s); "
              "using Canny edges instead" % exc)
        return _canny_control_frames(frames)


def _slice_control_video(control_video, start_frame, frame_count):
    """Slice an IMAGE batch to the task's raw timeline window [start, start+n).

    A shorter control video keeps its last frame for the remaining target
    frames (matching core MiniMaxH3FunControlNetApply); missing frames before
    timeline 0 are padded with the first frame. Starting past the end of the
    control video is an error instead of a silent freeze.
    """
    import torch
    if control_video is None:
        raise ValueError("H3 Timeline: control_video is not connected.")
    if not torch.is_tensor(control_video):
        control_video = torch.as_tensor(control_video)
    if control_video.ndim != 4 or int(control_video.shape[0]) <= 0:
        raise ValueError(
            "H3 Timeline: control_video must be a non-empty IMAGE batch "
            "[N,H,W,C], got shape %s" % (tuple(control_video.shape),))
    start = int(start_frame)
    count = max(1, int(frame_count))
    total = int(control_video.shape[0])
    if start < 0:
        pad = -start
        if pad >= total:
            raise ValueError(
                "H3 Timeline: control_video has %d frame(s), too short to "
                "cover the negative task window start %d." % (total, start))
        parts = [control_video[:1].expand(pad, -1, -1, -1)]
        rem = count - pad
        if rem > 0:
            parts.append(control_video[:min(total, rem)])
        frames = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return frames[:count]
    if start >= total:
        raise ValueError(
            "H3 Timeline: control_video has %d frame(s) but this task's raw "
            "window starts at timeline frame %d; render/provide control "
            "frames covering the whole timeline." % (total, start))
    return control_video[start:min(total, start + count)]


def _control_video_signature(control_video):
    import hashlib
    import torch
    if control_video is None:
        return None
    if not torch.is_tensor(control_video):
        control_video = torch.as_tensor(control_video)
    if control_video.ndim != 4 or int(control_video.shape[0]) <= 0:
        raise ValueError(
            "H3 Timeline: control_video must be a non-empty IMAGE batch "
            "[N,H,W,C], got shape %s" % (tuple(control_video.shape),))
    n, h, w, c = (int(x) for x in control_video.shape)
    idx_n = torch.linspace(0, max(0, n - 1), steps=min(n, 12)).round().long()
    idx_h = torch.linspace(0, max(0, h - 1), steps=min(h, 64)).round().long()
    idx_w = torch.linspace(0, max(0, w - 1), steps=min(w, 64)).round().long()
    sample = (control_video.index_select(0, idx_n.to(control_video.device))
              .index_select(1, idx_h.to(control_video.device))
              .index_select(2, idx_w.to(control_video.device)))
    if sample.shape[-1] > 3:
        sample = sample[..., :3]
    arr = sample.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    digest = hashlib.sha256(arr.tobytes()).hexdigest()[:32]
    return {
        "shape": [n, h, w, c],
        "dtype": str(control_video.dtype),
        "sample_sha": digest,
    }


def _task_control_frames(state, task, control_video, width, height):
    """Control frames for one task: the IC Video track window by default.

    The timeline's IC Video track is the Fun ControlNet control source, so no
    separate IMAGE input is needed: its raw timeline window
    ``[raw_source_start, +raw_frames)`` is decoded at the target resolution
    with first/last-frame clamping. A hidden ``control_video`` override is
    still accepted for API callers.
    """
    import torch
    raw_start = int(task.get("raw_source_start", 0))
    raw_frames = max(1, int(task.get("raw_frames", 1)))
    if control_video is not None:
        return _slice_control_video(control_video, raw_start, raw_frames)
    frames = _ic_frames(state, raw_start, raw_frames, width, height, hold_edges=True)
    if frames is None:
        raise ValueError(
            "H3 Timeline: Fun ControlNet uses the IC Video track as its control "
            "video, but the IC Video track is empty, muted/off, or disabled.")
    if not torch.is_tensor(frames):
        frames = torch.as_tensor(frames)
    if frames.ndim != 4 or int(frames.shape[0]) <= 0:
        raise ValueError(
            "H3 Timeline: IC Video control frames must be a non-empty IMAGE "
            "batch [N,H,W,C], got shape %s" % (tuple(frames.shape),))
    return frames


def _model_patch_signature(model_patch):
    """Stable cache signature for a loaded MODEL_PATCH without hashing all GBs."""
    import hashlib
    import torch
    if model_patch is None:
        return None
    m = getattr(model_patch, "model", model_patch)
    cfg = {"cls": "%s.%s" % (type(m).__module__, type(m).__name__)}
    if hasattr(m, "injection_layers"):
        try:
            cfg["injection_layers"] = [int(x) for x in m.injection_layers]
        except Exception:
            pass
    for attr in ("control_in_dim", "inpaint_post_norm", "use_adaln_curves"):
        if hasattr(m, attr):
            try:
                v = getattr(m, attr)
                cfg[attr] = bool(v) if attr != "control_in_dim" else int(v)
            except Exception:
                pass
    try:
        params = list(m.parameters()) if hasattr(m, "parameters") else []
        if params:
            p = params[0]
            flat = p.detach().reshape(-1)
            if flat.numel() > 0:
                idx = torch.linspace(
                    0, flat.numel() - 1,
                    steps=min(256, flat.numel())).to(flat.device).long()
                vals = flat.index_select(0, idx).detach().to(
                    device="cpu", dtype=torch.float32).contiguous().numpy()
                cfg["first_param_shape"] = [int(x) for x in p.shape]
                cfg["param_sha"] = hashlib.sha256(vals.tobytes()).hexdigest()[:32]
    except Exception:
        pass
    return cfg


_SAFETENSORS_HEADER_CACHE = {}


def _read_safetensors_header(path):
    """Return (metadata, header_dict) without loading tensor data."""
    import json
    key = os.path.abspath(str(path))
    cached = _SAFETENSORS_HEADER_CACHE.get(key)
    if cached is not None:
        return cached
    out = ({}, None)
    try:
        with open(key, "rb") as f:
            raw = f.read(8)
            if len(raw) == 8:
                n = int.from_bytes(raw, "little")
                if 0 < n <= 256 * 1024 * 1024:
                    hdr = json.loads(f.read(n).decode("utf-8"))
                    if isinstance(hdr, dict):
                        out = (hdr.get("__metadata__") or {}, hdr)
    except Exception:
        out = ({}, None)
    _SAFETENSORS_HEADER_CACHE[key] = out
    return out


def _model_patch_path(model_patch):
    """Best-effort source .safetensors path for a loaded MODEL_PATCH.

    The Tela engine takes the ControlNet checkpoint path directly (not the
    ComfyUI model patch module). ModelPatchLoader exposes the file only
    through its loaded tensors/header, so this checks explicit attributes,
    storage annotations, and finally matches a H3 Fun ControlNet file in the
    model_patches roots by its header metadata.
    """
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
        import json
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
                    meta, hdr = _read_safetensors_header(p)
                    if not hdr or "control_blocks.0.after_proj.weight" not in hdr:
                        continue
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


def _is_minimax_h3_fun_control_patch(model_patch):
    m = getattr(model_patch, "model", model_patch)
    if type(m).__name__ == "MiniMaxH3FunControl":
        return True
    return (hasattr(m, "injection_layers") and hasattr(m, "control_in_dim")
            and type(m).__module__.startswith("comfy.ldm.minimax"))


def _latent_video_tensor(latent):
    samples = latent.get("samples") if isinstance(latent, dict) else latent
    if samples is None:
        return None
    tensors = getattr(samples, "tensors", None)
    if tensors is not None and len(tensors) >= 1:
        video = tensors[0]
    else:
        try:
            video = samples[0]
        except Exception:
            video = samples
    if hasattr(video, "ndim") and int(video.ndim) == 5 and int(video.shape[0]) == 1:
        video = video[0]
    return video


def _tela_control_latent(vae, control_frames, prep, width, height):
    """Encode one task's control frames to the target H3 latent for Tela.

    Mirrors core MiniMaxH3FunControlPatch.prepare_control_latent: clamp/pad
    control frames to the H3 pixel grid, fit_cover to the target resolution,
    then VAE-encode into VAE-normalized f32 [24, T, H, W].
    """
    import torch
    lat = prep.get("masked") or prep.get("latent")
    video = _latent_video_tensor(lat)
    if video is None or getattr(video, "ndim", None) != 4 or int(video.shape[0]) != 24:
        raise RuntimeError(
            "H3 Timeline: cannot determine target AV latent shape for Tela ControlNet.")
    vt, vh, vw = int(video.shape[1]), int(video.shape[2]), int(video.shape[3])
    if vt == 1:
        frame_count = 1
    elif vt >= 2 and (vt - 2) % 5 == 0:
        frame_count = 5 + 17 * ((vt - 2) // 5)
    else:
        raise RuntimeError(
            "H3 Timeline: invalid target latent time dimension %d for Tela ControlNet." % vt)
    frames = control_frames
    if not torch.is_tensor(frames):
        frames = torch.as_tensor(frames)
    if frames.ndim != 4 or int(frames.shape[0]) <= 0:
        raise ValueError(
            "H3 Timeline: control frames must be a non-empty IMAGE batch "
            "[N,H,W,C], got shape %s" % (tuple(frames.shape),))
    frames = frames[..., :3].detach()
    if int(frames.shape[-1]) < 3:
        raise ValueError("H3 Timeline: control frames need at least 3 RGB channels.")
    frames = frames.movedim(-1, 1).to(dtype=torch.float32)
    idx = torch.arange(frame_count, device=frames.device).clamp(
        max=int(frames.shape[0]) - 1)
    frames = frames.index_select(0, idx)
    try:
        import comfy.utils as _cu
    except Exception as exc:
        raise RuntimeError(
            "H3 Timeline: comfy.utils is required to resize Tela ControlNet frames.") from exc
    # H3 fun ControlNet's _fit_frames: common_upscale(frames, width, height,
    # "bilinear", "center") on [N, 3, H, W].
    frames = _cu.common_upscale(frames, vw * 16, vh * 16, "bilinear", "center")
    with torch.no_grad():
        z = vae.encode(frames.movedim(1, -1)).to(torch.float32)
    if hasattr(z, "ndim") and int(z.ndim) == 5 and int(z.shape[0]) == 1:
        z = z[0]
    want = (24, vt, vh, vw)
    if tuple(int(x) for x in z.shape) != want:
        raise RuntimeError(
            "H3 Timeline: Tela ControlNet VAE latent shape %s does not match target %s"
            % (tuple(int(x) for x in z.shape), want))
    return z.detach().to(device="cpu", dtype=torch.float32).contiguous()


class H3StudioMonolith:
    """Legacy all-in-one executor (kept as implementation base / API compat).

    The graph-facing nodes are the planner (H3StudioTimeline), the
    conditioning node (H3StudioPlanConditioning) and the sampler helper
    (H3StudioPlanSampler).  This class keeps the proven prep/sample helpers.
    """

    CATEGORY = "H3 Studio/Timeline"
    FUNCTION = "generate"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("plan", "count", "sequence")
    OUTPUT_TOOLTIPS = (
        "Parsed timeline + generation tasks as JSON.",
        "Number of sampled/decoded latent takes.",
        "Latent bundle sequence for H3DecodeTakes.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "timeline_data": ("STRING", {
                    "default": "{}", "multiline": True,
                    "tooltip": "Timeline state JSON owned by the "
                               "H3 Timeline widget."}),
                "chunk_seconds": ("FLOAT", {
                    "default": 12.0, "min": 0.2, "max": 60.0, "step": 0.5,
                    "tooltip": "Max length in seconds of one sampled chunk. "
                               "Prompt clips longer than this are split into "
                               "automatic extend-chained chunks (each chunk is "
                               "one latent take, stitched seamlessly). Smaller "
                               "= less VRAM per sample but more seams; larger "
                               "= fewer chunks (H3 trained range ~5-15s; e.g. "
                               "15s clip with 12s -> 2 chunks, with 16s -> 1)."}),
                "audio_mode": (["exact", "resample"], {
                    "default": "exact",
                    "tooltip": "exact: keep source/IC Audio track; "
                               "resample: re-render sound for lip sync."}),
                "denoise": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0,
                                      "step": 0.05,
                                      "tooltip": "Resample strength: higher "
                                                 "restyles harder, lower keeps "
                                                 "more of the IC Video/source "
                                                 "latent (0.3-0.6 = stronger "
                                                 "source preservation)."}),
                "width": ("INT", {"default": 1280, "min": 32, "max": 4096,
                                  "step": 32}),
                "height": ("INT", {"default": 720, "min": 32, "max": 4096,
                                   "step": 32}),
                "base_folder": ("STRING", {"default": "timeline"}),
                "filename_prefix": ("STRING", {"default": "take"}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51}),
            },
            "optional": {
                **sampler.sampler_inputs(),
                "model": ("MODEL",), "clip": ("CLIP",),
                "vae": ("VAE",), "audio_vae": ("VAE",),
                "model_patch": ("MODEL_PATCH", {
                    "tooltip": "Optional MiniMax H3 Fun ControlNet model patch "
                               "(e.g. Union 2.0 or v1, loaded with ModelPatchLoader). "
                               "Uses the timeline IC Video track as the control source; "
                               "controlnet.mode selects HED soft-edge / Canny preprocessing "
                               "or raw preprocessed control frames (default HED)."}),
                "sampling": ("H3_SAMPLING", {
                    "tooltip": "Optional external sampling settings (wire from "
                               "H3 Studio Sampling or Tela H3 Studio Sampling). "
                               "Overrides the hidden legacy sampling widgets on "
                               "this node."}),
            },
        }

    # ------------------------------------------------------------------ prep
    def _prepare_task(self, reg, task, state, clip, vae, audio_vae,
                      width, height, ref_map, ref_bake, media, waves, turns,
                      audio_loader, audio_cache, in_ref=False, in_latent=True,
                      anchor_audio=False):
        import comfy.nested_tensor
        length = int(task["latent_frames"])
        raw_frames = int(task["raw_frames"])
        raw_start = int(task["raw_source_start"])
        prompt = str(task.get("prompt") or "")
        if not prompt.strip():
            active = (um.active_speakers_from_turns(
                turns, task["start"], task["length"]) if turns else [])
            prompt = um.auto_chunk_prompt(state, active)
        muted = bool(state.get("audio_muted"))
        in_ref = bool(in_ref)
        in_latent = bool(in_latent)
        control_only = not in_latent
        anchor_audio = bool(anchor_audio)
        raw_slice = None if muted else um.mix_audio_window(
            state, raw_start, raw_frames, audio_loader, cache=audio_cache)
        delivered_slice = None if muted else um.mix_audio_window(
            state, int(task["delivered_start"]), int(task["delivered_length"]),
            audio_loader, cache=audio_cache)
        # IC Video clips may already carry their own soundtrack. Fallback:
        # use it as the aligned audio guide when no explicit IC Audio track /
        # speaker voice covers the task window (unless audio is muted).
        # Anchor option: also keep the embedded soundtrack as reference audio
        # ref_audio_1 even when in_latent is off).
        embedded_raw = None
        if not muted:
            if raw_slice is None or anchor_audio:
                embedded_raw = _ic_video_audio_window(state, raw_start, raw_frames)
            if raw_slice is None:
                raw_slice = embedded_raw
            if delivered_slice is None:
                delivered_slice = _ic_video_audio_window(
                    state, int(task["delivered_start"]),
                    int(task["delivered_length"]))
        # in_latent: IC Video is encoded into the target latent (and used
        # as image guide). Without it, IC Video pixels must NOT enter the
        # target latent or image guide; the ControlNet path decodes them
        # only to derive the hint (HED / Canny / raw).
        ic_frames = _ic_frames(
            state, raw_start, raw_frames, width, height) if in_latent else None
        ic_repaint = ic_frames is not None
        # in_ref: decode THIS segment's content window slice of the shared
        # IC Video track as a prompt reference video (never into the target
        # latent / image guide). Can combine with in_latent.
        ic_ref_frames = None
        if in_ref:
            try:
                ref_cap = int(round(float(getattr(
                    um, "REF_VIDEO_MAX_SECONDS", 15.0)) * 24.0))
            except Exception:
                ref_cap = 360
            ref_len = min(int(task.get("length") or raw_frames), max(5, ref_cap))
            ic_ref_frames = _ic_frames(
                state, int(task.get("start", raw_start)), ref_len, width, height)
        if media and media.get("mods"):
            cond, latent = _condition_refmods(
                reg, clip, prompt, width, height, length, media, vae, audio_vae,
                source_frames=ic_ref_frames)
        else:
            ref_map = (media.get("ref_map")
                       if media and media.get("own") else ref_map)
            ref_bake = (media.get("ref_bake")
                        if media and media.get("own") else ref_bake)
            vids = list(media.get("videos") or []) if media else []
            v_auds = list(media.get("video_audios") or []) if media else []
            auds = list(media.get("audios") or []) if media else []
            ref_videos = {}
            ref_video_audios = {}
            # IC Video in_ref always occupies <Video 1> / ref_video_1
            # so every segment can cite the same tag; clip-owned videos then
            # shift to ref_video_2.. (their soundtracks keep matching indices).
            video_idx = 1
            if ic_ref_frames is not None:
                ref_videos["ref_video_1"] = ic_ref_frames
                video_idx = 2
            for i, f in enumerate(vids):
                idx = video_idx + i
                ref_videos["ref_video_%d" % idx] = f
                if i < len(v_auds) and v_auds[i] is not None:
                    ref_video_audios["ref_video_audio_%d" % idx] = v_auds[i]
            ref_videos = ref_videos or None
            ref_video_audios = ref_video_audios or None
            ref_audios_map = {}
            aoff = 0
            ref_audio_anchor = None
            if anchor_audio and embedded_raw is not None:
                ref_audio_anchor = embedded_raw
            elif ic_repaint and raw_slice is not None:
                ref_audio_anchor = raw_slice
            if ref_audio_anchor is not None:
                ref_audios_map["ref_audio_1"] = ref_audio_anchor
                aoff = 1
            for i, a in enumerate(auds):
                ref_audios_map["ref_audio_%d" % (aoff + i + 1)] = a
            ref_audios = ref_audios_map or None
            cond, latent = _condition_refs(
                reg, ref_bake, clip, prompt, width, height, length,
                ref_map, vae, audio_vae, ref_videos=ref_videos,
                ref_video_audios=ref_video_audios, ref_audios=ref_audios)
        if ic_repaint:
            empty = reg["EmptyMiniMaxH3LatentAV"].execute(
                width, height, length)[0]
            mctx = reg["H3MCtxFromFrames"]().build(
                ic_frames, vae, audio_vae, empty, 24.0, "tail", length,
                "cover", audio=raw_slice)[0]
            latent = {"samples": comfy.nested_tensor.NestedTensor(
                (mctx["video_latent"], mctx["audio_latent"]))}
        elif raw_slice is not None:
            src_lat = _audio_source_latent(audio_vae, raw_slice, length)
            if src_lat is not None:
                video, _old = latent["samples"].unbind()
                latent = {"samples": comfy.nested_tensor.NestedTensor(
                    (video, src_lat["samples"]))}
        audio_denoise = (0.0 if task["audio_mode"] == "exact"
                         else 0.5) if raw_slice is not None else 1.0
        is_extend = task["chain_kind"] == "extend"
        if ic_repaint:
            if is_extend:
                pin_frames = int(task.get("pin_frames", extend.PIN_WINDOW))
                new_audio = (extend.slice_audio_frames(
                    raw_slice, pin_frames, max(1, length - pin_frames))
                    if raw_slice is not None else None)
                if new_audio is not None:
                    cond = reg["MiniMaxH3AddGuide"].execute(
                        cond, latent, pin_frames, vae, audio_vae,
                        image=None, audio=new_audio)[0]
            elif raw_slice is not None:
                cond = reg["MiniMaxH3AddGuide"].execute(
                    cond, latent, 0, vae, audio_vae,
                    image=None, audio=raw_slice)[0]
        elif ic_frames is not None or raw_slice is not None:
            cond = reg["MiniMaxH3AddGuide"].execute(
                cond, latent, 0, vae, audio_vae,
                image=ic_frames, audio=raw_slice)[0]
        if task.get("prepend_start") is not None and raw_frames >= 39:
            ps = int(task["prepend_start"])
            pframes = None if control_only else _ic_frames(
                state, ps, 39, width, height)
            paudio = um.mix_audio_window(state, ps, 39, audio_loader,
                                         cache=audio_cache)
            if pframes is not None or paudio is not None:
                cond = reg["MiniMaxH3AddGuide"].execute(
                    cond, latent, max(0, raw_frames - 39), vae, audio_vae,
                    image=pframes, audio=paudio)[0]
        if is_extend:
            masked = None
        else:
            masked = reg["H3JointAudioMask"]().mask(
                latent, audio_denoise, prompt=None, unique_id=None)[0]
        prep = {
            "index": int(task["index"]),
            "spec": _task_public(task),
            "prompt_text": prompt,
            "cond": cond,
            "latent": latent,
            "masked": masked,
            "is_extend": is_extend,
            "pin_frames": int(task["pin_frames"]),
            "length": length,
            "audio_denoise": audio_denoise,
        }
        return prep, raw_slice, delivered_slice

    def _sample_task(self, reg, prep, task, prev_mctx, model, denoise,
                     seed, steps, cfg, sampler_name, scheduler, sigmas,
                     tela=None, vae=None, audio_vae=None, preview=None,
                     tela_control=None, video_shift=12.0, audio_shift=3.0):
        # Current TelaEngine: TelaH3Sampler takes tela_sampler + SIGMAS and
        # optional continue_latent; tela_support builds the sigma tensor and
        # sample_extend uses Tela's native hard continue anchor for extends.
        if tela is not None:
            ctl_latent = tela_control.get("latent") if isinstance(tela_control, dict) else None
            ctl_cfg = tela_control.get("settings") if isinstance(tela_control, dict) else None
            if prep.get("is_extend"):
                if prev_mctx is None:
                    raise RuntimeError(
                        "H3 Timeline: extend task %d needs the previous "
                        "take's mctx, but it was not loaded"
                        % int(prep.get("index", 0) + 1))
                cut_anchor = task.get("anchor_cut") is not None
                return tela_support.sample_extend(
                    reg, tela, prep, prev_mctx, denoise=denoise, seed=seed,
                    steps=steps, sampler_name=sampler_name,
                    scheduler=scheduler, sigmas=sigmas, preview=preview,
                    vae=vae, audio_vae=audio_vae,
                    video_shift=video_shift, audio_shift=audio_shift,
                    anchor_end=(task.get("anchor_end") if cut_anchor else None),
                    parent_kind=(task.get("parent_kind") if cut_anchor else None),
                    anchor_cut=(task.get("anchor_cut") if cut_anchor else None),
                    control_latent=ctl_latent, controlnet=ctl_cfg)
            masked = prep.get("masked")
            resampled = tela_support.sample(
                reg, tela, prep["cond"], masked, denoise=denoise, seed=seed,
                steps=steps, sampler_name=sampler_name, scheduler=scheduler,
                sigmas=sigmas, preview=preview, video_shift=video_shift,
                audio_shift=audio_shift,
                control_latent=ctl_latent, controlnet=ctl_cfg)
            return resampled, prep["cond"], []

        cond = prep["cond"]
        pins = []
        if prep.get("is_extend"):
            if prev_mctx is None:
                raise RuntimeError(
                    "H3 Timeline: extend task %d needs the previous take's "
                    "mctx, but it was not loaded" % int(prep.get("index", 0) + 1))
            pin_frames = int(prep.get("pin_frames", extend.PIN_WINDOW))
            cut_anchor = task.get("anchor_cut") is not None
            pin_specs = reg["H3MCtxPinSpec"]().build(
                prev_mctx, str(pin_frames),
                "at_frame" if cut_anchor else "tail",
                int(task.get("anchor_cut") or 0) if cut_anchor else 0,
                "before", 0, 0, "masked",
                mask_ramp_frames=extend.MASK_RAMP_FRAMES,
                mask_ramp_edge=extend.MASK_RAMP_EDGE,
                mask_hold=extend.MASK_HOLD)[0]
            # freeze_audio=False keeps H3MCtxApplyPins's half-cosine audio
            # release ramp at the end of the pin window; scale it to the
            # requested audio denoise instead of overwriting it with a flat
            # 0 -> audio_denoise step at the delivered seam (audible click).
            cond, masked, pins = reg["H3MCtxApplyPins"]().apply(
                conditioning=cond, latent=prep["latent"],
                snap_window_down_to_available=False, freeze_audio=False,
                pin_specs=pin_specs, video_vae=vae, audio_vae=audio_vae,
                masked_audio_feather=8,
                audio_denoise=prep.get("audio_denoise", 0.0),
                dynprompt=None, unique_id=None)
            masked = extend.scale_audio_mask(
                masked, prep.get("audio_denoise", 0.0))
        else:
            masked = prep.get("masked")
        resampled = sampler.sample(
            reg, model, cond, cond, masked, denoise=denoise, seed=seed,
            steps=steps, cfg=cfg, sampler_name=sampler_name,
            scheduler=scheduler, sigmas=sigmas)
        return resampled, cond, pins

    # -------------------------------------------------------------- generate
    def generate(self, timeline_data, chunk_seconds=12.0, audio_mode="exact",
                 denoise=0.85, width=1280, height=720,
                 base_folder="timeline", filename_prefix="take", crf=18,
                 seed=0, steps=20, cfg=1.0, sampler_name="euler",
                 scheduler="simple", sigmas="", model=None, clip=None,
                 vae=None, audio_vae=None, tela=None, preview=None,
                 sampling=None, model_patch=None, control_video=None,
                 overlap_frames=39, video_shift=12.0, audio_shift=3.0):
        # External sampling node (H3StudioSampling / TelaH3StudioSampling)
        # overrides the legacy hidden widgets when wired.
        if isinstance(sampling, dict):
            if sampling.get("seed") is not None:
                seed = sampling["seed"]
            if sampling.get("steps") is not None:
                steps = sampling["steps"]
            if sampling.get("cfg") is not None:
                cfg = sampling["cfg"]
            if sampling.get("sampler_name"):
                sampler_name = sampling["sampler_name"]
            if sampling.get("scheduler"):
                scheduler = sampling["scheduler"]
            if "sigmas" in sampling:
                sigmas = sampling.get("sigmas")
            if sampling.get("denoise") is not None:
                denoise = sampling["denoise"]
            if sampling.get("video_shift") is not None:
                video_shift = sampling["video_shift"]
            if sampling.get("audio_shift") is not None:
                audio_shift = sampling["audio_shift"]
        # Never let a non-32-aligned pixel size reach H3/Tela: latent h/w must
        # be even for TelaEngine (odd latent = hard RequestSynthError).
        width = _align_dim(width, 1280)
        height = _align_dim(height, 720)
        if tela is not None:
            smp = tela_support.normalize(seed, steps, cfg, sampler_name,
                                         scheduler, sigmas)
        else:
            smp = sampler.normalize(seed, steps, cfg, sampler_name,
                                    scheduler, sigmas)
        state = um.normalize_state(timeline_data)
        base_folder = project_store.norm_base_folder(base_folder) or "project"
        layout = project_store.ensure_project_layout(base_folder)
        state = refs_store.ingest_media(state, base_folder)
        project_index = project_store.next_project_index(base_folder)
        prep_folder = layout["stage_one_preps_folder"]
        latent_folder = layout["stage_one_latents_folder"]
        conds_folder = layout["stage_one_conds_folder"]
        segment_folder = layout["stage_one_segments_folder"]
        tasks = um.plan_timeline_tasks(state, chunk_seconds,
                                       overlap_frames=overlap_frames)
        control_cfg = _control_settings(state)
        patch_inner, _patch_strength, _patch_start, _patch_end = _unwrap_control_patch(model_patch)
        if _patch_strength is not None:
            control_cfg["strength"] = float(_patch_strength)
            control_cfg["start_percent"] = float(_patch_start)
            control_cfg["end_percent"] = float(_patch_end)
        control_inputs = model_patch is not None or control_video is not None
        if control_inputs and model_patch is None:
            raise ValueError(
                "H3 Timeline: MiniMax H3 Fun ControlNet needs model_patch "
                "(MODEL_PATCH from ModelPatchLoader); the control video comes "
                "from the timeline IC Video track.")
        if control_inputs and control_cfg["start_percent"] > control_cfg["end_percent"]:
            raise ValueError(
                "H3 Timeline: controlnet start_percent (%.3f) must be <= "
                "end_percent (%.3f)." % (
                    control_cfg["start_percent"], control_cfg["end_percent"]))
        if control_inputs and model is None and tela is None:
            raise ValueError(
                "H3 Timeline: Fun ControlNet requires the model or tela input.")
        control_active = bool(control_inputs and control_cfg["strength"] > 0.0
                              and control_cfg["in_controlnet"])
        if (control_cfg["in_controlnet"]
                and not control_cfg["in_ref"] and not control_cfg["in_latent"]
                and not control_active):
            raise ValueError(
                "H3 Timeline: IC Video is routed only to in_controlnet, but "
                "model_patch is not connected (or controlnet strength is 0). "
                "Connect a MiniMax H3 Fun ControlNet MODEL_PATCH with strength "
                "> 0, or also enable in_ref / in_latent.")
        if (control_active and control_video is None
                and (state.get("ic_video_off") or not state.get("ic_video"))):
            raise ValueError(
                "H3 Timeline: MiniMax H3 Fun ControlNet uses the IC Video track "
                "as its control video, but the IC Video track is empty, muted/off "
                "or disabled.")
        lines = []
        count = 0
        cached = {}
        generated_set = set()
        error_map = {}
        gpu = ((model is not None or tela is not None)
               and all(x is not None for x in (clip, vae, audio_vae))
               and bool(tasks))
        if gpu:
            reg = _registry()
            control_sig = None
            tela_control_cfg = None
            if control_active:
                if tela is not None:
                    if not _is_minimax_h3_fun_control_patch(patch_inner):
                        raise RuntimeError(
                            "H3 Timeline: Tela ControlNet expects a MiniMax H3 Fun "
                            "ControlNet model_patch loaded with ModelPatchLoader "
                            "(e.g. Union 2.0 or v1).")
                    ctl_path = _model_patch_path(model_patch)
                    if not ctl_path:
                        raise RuntimeError(
                            "H3 Timeline: cannot resolve the ControlNet source file "
                            "path from model_patch for the Tela sampler path. Load it "
                            "with ModelPatchLoader from models/model_patches.")
                    tela_control_cfg = {
                        "path": str(ctl_path),
                        "strength": float(control_cfg["strength"]),
                        "start_percent": float(control_cfg["start_percent"]),
                        "end_percent": float(control_cfg["end_percent"]),
                    }
                else:
                    if reg.get("MiniMaxH3FunControlNetApply") is None:
                        raise RuntimeError(
                            "H3 Timeline: core node MiniMaxH3FunControlNetApply "
                            "is not available; update ComfyUI to 0.35+ for "
                            "MiniMax H3 Fun ControlNet.")
                control_sig = {
                    "strength": float(control_cfg["strength"]),
                    "start_percent": float(control_cfg["start_percent"]),
                    "end_percent": float(control_cfg["end_percent"]),
                    "mode": control_cfg["mode"],
                    "in_ref": bool(control_cfg["in_ref"]),
                    "in_latent": bool(control_cfg["in_latent"]),
                    "in_controlnet": bool(control_cfg["in_controlnet"]),
                    "anchor_audio": bool(control_cfg["anchor_audio"]),
                    "video": ((_control_video_signature(control_video)
                               if control_video is not None
                               else {"source": "ic_video"})),
                    "patch": _model_patch_signature(patch_inner),
                }
                if tela_control_cfg is not None:
                    control_sig["path"] = tela_control_cfg["path"]
            refs = prepare_reference_crops(state, layout["refs_generated_folder"])
            ref_map = _load_ref_map(refs)
            ref_bake = reference_bake.bake_images(
                reg, vae, audio_vae, width, height, ref_map) if ref_map else None
            clip_media = _build_clip_media(
                reg, state, vae, audio_vae, width, height, ref_map, ref_bake)
            audio_cache = {}
            waves = ([] if state.get("audio_muted") else
                     um.speaker_voice_waves(state, _audio_loader,
                                            cache=audio_cache)
                     if any(sp.get("voice") for sp in state["speakers"])
                     else [])
            turns = um.diarize_waves(waves) if waves else []
            run = state.get("run") or {}
            run_mode = str(run.get("mode") or "all")
            run_ids = set(run.get("ids") or [])
            run_nonce = str(run.get("nonce") or "")
            if run_mode not in ("all", "selected", "regenerate"):
                run_mode = "all"
            if run_mode in ("selected", "regenerate") and not run_ids:
                run_mode = "all"
            media_sig = _media_sig(state)
            clips_by_id = {c["id"]: c for c in state["prompts"]}

            # Regenerate mode: selected prompt clips + every downstream extend
            # task in the same chain are forced to a fresh take with a new seed
            # offset; hard-cut neighbours stay untouched.
            regen_force = set()
            if run_mode == "regenerate":
                for task in tasks:
                    if task["prompt_id"] in run_ids:
                        regen_force.add(int(task["index"]))

            nonce_offset = _nonce_seed_offset(run_nonce)
            for task in tasks:
                idx = int(task["index"])
                cid = task["chain_id"]
                clip_obj = clips_by_id.get(task["prompt_id"]) or {}
                forced_regen = idx in regen_force
                seed_offset = nonce_offset if forced_regen else 0
                task["seed_offset"] = seed_offset
                task_denoise = max(0.0, min(1.0,
                    float(task["denoise"])
                    if task.get("denoise") is not None else float(denoise)))
                task["_eff_denoise"] = task_denoise
                task_sig = {k: task.get(k) for k in (
                    "index", "prompt_id", "prompt_index", "label",
                    "chain_kind", "join", "prepend", "start", "end",
                    "length", "target_frames", "raw_frames", "latent_frames",
                    "pin_frames", "head_trim", "play_start", "play_frames",
                    "raw_source_start", "delivered_start", "delivered_length",
                    "prepend_start", "prompt", "denoise")}
                sig = {
                    "schema": _cache_schema("h3timeline_latent_cache", media_sig),
                    "clip": _clip_sig(clip_obj),
                    "media": media_sig,
                    "width": int(width), "height": int(height),
                    "chunk_seconds": float(chunk_seconds),
                    "audio_mode": task["audio_mode"],
                    "denoise": task_denoise,
                    "smp": smp, "tela": tela is not None,
                    "task": task_sig,
                }
                if control_sig is not None:
                    sig["control"] = control_sig
                fp = project_store.stable_hash(sig)
                task["fingerprint"] = fp
                task["_prep_sig"] = {
                    "schema": _cache_schema("h3timeline_prep", media_sig),
                    "clip": _clip_sig(clip_obj),
                    "media": media_sig,
                    "width": int(width), "height": int(height),
                    "chunk_seconds": float(chunk_seconds),
                    "audio_mode": task["audio_mode"],
                    "tela": tela is not None,
                    "task": task_sig,
                    "control": {"in_ref": bool(control_cfg["in_ref"]),
                                "in_latent": bool(control_cfg["in_latent"]),
                                "in_controlnet": bool(control_cfg["in_controlnet"]),
                                "anchor_audio": bool(control_cfg["anchor_audio"])},
                }
                rel = latent_store.bundle_rel_path(
                    latent_folder, latent_store.save_prefix(filename_prefix, idx))
                task["latent_rel"] = rel
                task["width"] = int(width)
                task["height"] = int(height)
                meta = latent_store.read_bundle_meta(rel)
                task["_meta"] = meta
                bundle_ok = bool(meta) and _bundle_matches_task(meta, task)
                # Generated takes are sticky: an existing bundle is reused
                # regardless of prompt/media/sampling/model changes. Only
                # missing takes and explicit regenerate (or deleted takes)
                # are sampled.
                if run_mode == "regenerate":
                    want = forced_regen or not bundle_ok
                else:
                    want = not bundle_ok
                task["_want_sample"] = bool(want)

            # Only the same prompt clip's own continuation chunks follow a
            # sampled task; neighbouring segments in the extend chain stay
            # cached and are never automatically regenerated. The user can
            # explicitly regenerate a child if they want a fresh anchor.
            prev_task = None
            for task in tasks:
                idx = int(task["index"])
                want = task.pop("_want_sample", False)
                if (not want and task["chain_kind"] == "extend"
                        and prev_task is not None
                        and prev_task.get("cached") is False
                        and prev_task["chain_id"] == task["chain_id"]
                        and prev_task["prompt_id"] == task["prompt_id"]):
                    want = True
                task["cached"] = not want
                if task["cached"]:
                    cached[idx] = task["latent_rel"]
                prev_task = task

            clips_manifest = []
            for pclip in state["prompts"]:
                idxs = [t["index"] for t in tasks if t["prompt_id"] == pclip["id"]]
                clips_manifest.append({
                    "id": pclip["id"], "label": pclip["label"],
                    "kind": "prompt", "start": pclip["start"],
                    "end": pclip["end"], "length": pclip["length"],
                    "join": pclip.get("join", "cut"),
                    "prepend": bool(pclip.get("prepend")), "chunks": idxs,
                    "refs": len(pclip.get("refs") or []),
                    "refmods": len(pclip.get("refmods") or []),
                })
            settings_snapshot = {
                "width": int(width), "height": int(height),
                "chunk_seconds": float(chunk_seconds),
                "audio_mode": audio_mode, "denoise": float(denoise),
                "base_folder": str(base_folder), "project_name": str(base_folder),
                "project_index": int(project_index),
                "crf": int(crf), "tela": tela is not None,
                **{k: smp.get(k) for k in ("seed", "steps", "cfg",
                                           "sampler_name", "scheduler", "sigmas")},
            }
            if control_active:
                settings_snapshot["controlnet"] = {
                    "enabled": True,
                    "strength": float(control_cfg["strength"]),
                    "start_percent": float(control_cfg["start_percent"]),
                    "end_percent": float(control_cfg["end_percent"]),
                    "mode": control_cfg["mode"],
                    "in_ref": bool(control_cfg["in_ref"]),
                    "in_latent": bool(control_cfg["in_latent"]),
                    "in_controlnet": bool(control_cfg["in_controlnet"]),
                    "anchor_audio": bool(control_cfg["anchor_audio"]),
                    "source": ("control_video_override" if control_video is not None
                               else "ic_video"),
                }
            run_id = project_store.new_run_id()

            def flush_project(status="running", error=None):
                records = []
                for task in tasks:
                    idx = int(task["index"])
                    extra = {
                        "kind": "timeline",
                        "prompt_id": task["prompt_id"],
                        "prompt_index": task["prompt_index"],
                        "start": task["start"], "end": task["end"],
                        "length": task["length"],
                        "chain_kind": task["chain_kind"],
                        "join": task["join"],
                        "target_frames": task["target_frames"],
                        "raw_frames": task["raw_frames"],
                        "play_start": task["play_start"],
                        "play_frames": task["play_frames"],
                        "pin_frames": task["pin_frames"],
                        "fingerprint": task.get("fingerprint"),
                    }
                    records.append(project_store.inspect_chunk(
                        idx, task["latent_rel"], meta=task.get("_meta"),
                        cached=(idx in cached),
                        generated=(idx in generated_set),
                        error=error_map.get(idx), extra=extra))
                last_run = {
                    "run_id": run_id, "status": status,
                    "cached_chunks": len(cached),
                    "generated_chunks": len(generated_set),
                    "error_chunks": len(error_map),
                    "error": str(error) if error else None,
                }
                proj = project_store.make_project(
                    "timeline", base_folder, state, settings_snapshot,
                    records, clips=clips_manifest, last_run=last_run,
                    project_index=project_index)
                try:
                    project_store.save_project(base_folder, proj,
                                               project_index=project_index)
                except Exception as exc:
                    print("[H3StudioTimeline] project save skipped: %s" % exc)
                return proj

            flush_project("running")

            prepared = {}
            for task in tasks:
                if task["cached"]:
                    continue
                idx = int(task["index"])
                pkey = project_store.stable_hash(task["_prep_sig"])
                task["prep_key"] = pkey
                save_name = latent_store.save_prefix(filename_prefix, idx)
                loaded = prep_store.load_prep(prep_folder, save_name, pkey)
                if loaded is not None and isinstance(loaded.get("prep"), dict):
                    prep = loaded["prep"]
                    prep["index"] = idx
                    prep["spec"] = _task_public(task)
                    raw_slice = loaded.get("raw_slice")
                    delivered_slice = loaded.get("delivered_slice")
                else:
                    media = clip_media.get(task["prompt_id"]) or {}
                    prep, raw_slice, delivered_slice = self._prepare_task(
                        reg, task, state, clip, vae, audio_vae, width, height,
                        ref_map, ref_bake, media, waves, turns,
                        _audio_loader, audio_cache,
                        in_ref=bool(control_cfg["in_ref"]),
                        in_latent=bool(control_cfg["in_latent"]),
                        anchor_audio=bool(control_cfg["anchor_audio"]))
                    try:
                        prep_store.save_prep(
                            prep_folder, save_name, pkey, prep, raw_slice,
                            delivered_slice,
                            extra_meta={"stage": "timeline", "index": idx})
                    except Exception as exc:
                        print("[H3StudioTimeline] prep save skipped: %s" % exc)
                task["resolved_prompt"] = prep.get("prompt_text", task.get("prompt"))
                prepared[idx] = (prep, raw_slice, delivered_slice)
            if tela is not None:
                for k in list(prepared.keys()):
                    p, rs, ds = prepared[k]
                    prepared[k] = (latent_store.to_cpu_tree(p),
                                   latent_store.to_cpu_tree(rs),
                                   latent_store.to_cpu_tree(ds))
            # ControlNet: derive the control signal (HED / Canny / raw) and,
            # on the Tela path, VAE-encode every task's control frames before
            # the Tela batch session keeps its engine resident (the VAE must
            # not load while the engine holds VRAM on small cards). Core path
            # keeps the prepared frames in RAM (float16) and passes them to
            # MiniMaxH3FunControlNetApply per task.
            tela_control_latents = {}
            core_control_frames = {}
            if control_active:
                for task in tasks:
                    if task.get("cached"):
                        continue
                    idx = int(task["index"])
                    control_frames = _task_control_frames(
                        state, task, control_video, width, height)
                    control_frames = _preprocess_control_frames(
                        control_frames, control_cfg["mode"])
                    if tela is not None:
                        prep_c, _rs, _ds = prepared[idx]
                        ctl_latent = _tela_control_latent(
                            vae, control_frames, prep_c, width, height)
                        tela_control_latents[idx] = (
                            ctl_latent, int(control_frames.shape[0]))
                    else:
                        core_control_frames[idx] = control_frames.to(
                            dtype=__import__("torch").float16)
                try:
                    import gc
                    import torch as _torch
                    import comfy.model_management as _mm
                    _mm.unload_all_models()
                    gc.collect()
                    _mm.soft_empty_cache()
                    if _torch.cuda.is_available():
                        _torch.cuda.synchronize()
                        _torch.cuda.empty_cache()
                        _torch.cuda.ipc_collect()
                        try:
                            _torch._C._cuda_clearCublasWorkspaces()
                        except Exception:
                            pass
                except Exception:
                    pass
            ctx = (tela_support.batch_session(reg) if tela is not None
                   else nullcontext())
            prev_by_chain = {}
            try:
                with ctx:
                    for task in tasks:
                        idx = int(task["index"])
                        cid = task["chain_id"]
                        rel = task["latent_rel"]
                        if task["cached"]:
                            if task.get("has_next"):
                                b = latent_store.load_bundle(rel, reg=reg)
                                bm = b.get("meta") or {}
                                prev_by_chain[cid] = latent_store.make_prev_mctx(
                                    reg, b["video"], b["audio"],
                                    bm.get("pins") or [], bm.get("token"))
                            lines.append(rel)
                            count += 1
                            continue
                        if task["chain_kind"] == "root":
                            prev_by_chain[cid] = None
                        prev_mctx = prev_by_chain.get(cid)
                        prep, raw_slice, delivered_slice = prepared[idx]
                        try:
                            task_model = model
                            control_frames_n = 0
                            tela_control = None
                            if control_active:
                                if tela is not None:
                                    ctl_latent, control_frames_n = tela_control_latents[idx]
                                    tela_control = {
                                        "latent": ctl_latent,
                                        "settings": tela_control_cfg,
                                    }
                                else:
                                    control_frames = core_control_frames.pop(idx, None)
                                    if control_frames is None:
                                        control_frames = _task_control_frames(
                                            state, task, control_video, width, height)
                                        control_frames = _preprocess_control_frames(
                                            control_frames, control_cfg["mode"])
                                    else:
                                        control_frames = control_frames.to(
                                            dtype=__import__("torch").float32)
                                    control_frames_n = int(control_frames.shape[0])
                                    task_model = reg["MiniMaxH3FunControlNetApply"].execute(
                                        model=model, model_patch=patch_inner, vae=vae,
                                        strength=float(control_cfg["strength"]),
                                        start_percent=float(control_cfg["start_percent"]),
                                        end_percent=float(control_cfg["end_percent"]),
                                        control_video=control_frames)[0]
                            resampled, cond, pins = self._sample_task(
                                reg, prep, task, prev_mctx, task_model,
                                denoise=task.get("_eff_denoise", float(denoise)),
                                seed=smp["seed"] + idx + int(task.get("seed_offset", 0)),
                                steps=smp["steps"],
                                cfg=smp["cfg"],
                                sampler_name=smp["sampler_name"],
                                scheduler=smp["scheduler"], sigmas=smp["sigmas"],
                                tela=tela, vae=vae, audio_vae=audio_vae,
                                preview=preview, tela_control=tela_control,
                                video_shift=video_shift, audio_shift=audio_shift)
                            save_audio_mode = (
                                task["audio_mode"] if raw_slice is not None
                                else "resample")
                            extra = {
                                "stage": "timeline", "task_index": idx,
                                "prompt_index": task["prompt_index"],
                                "prompt_id": task["prompt_id"],
                                "prompt_label": task["label"],
                                "chain_kind": task["chain_kind"],
                                "join": task["join"],
                                "target_frames": task["target_frames"],
                                "raw_frames": task["raw_frames"],
                                "play_start": task["play_start"],
                                "play_frames": task["play_frames"],
                                "pin_frames": task["pin_frames"],
                                "cache_key": task["fingerprint"],
                                "prompt": prep.get("prompt_text", task.get("prompt")),
                            }
                            if control_active:
                                extra["controlnet"] = {
                                    "strength": float(control_cfg["strength"]),
                                    "start_percent": float(control_cfg["start_percent"]),
                                    "end_percent": float(control_cfg["end_percent"]),
                                    "mode": control_cfg["mode"],
                                    "in_ref": bool(control_cfg["in_ref"]),
                                    "in_latent": bool(control_cfg["in_latent"]),
                                    "in_controlnet": bool(control_cfg["in_controlnet"]),
                                    "anchor_audio": bool(control_cfg["anchor_audio"]),
                                    "control_frames": int(control_frames_n),
                                }
                            rel, next_mctx, meta = latent_store.save_avatar_take(
                                reg, resampled, cond, pins, raw_slice,
                                delivered_slice, save_audio_mode, latent_folder,
                                latent_store.save_prefix(filename_prefix, idx),
                                crf, extra=extra, project_base=base_folder,
                                segment_folder=segment_folder,
                                conds_folder=conds_folder,
                                project_index=project_index)
                            task["_meta"] = meta
                            task["latent_rel"] = rel
                            prev_by_chain[cid] = next_mctx
                            generated_set.add(idx)
                            lines.append(rel)
                            count += 1
                            flush_project("running")
                        except Exception as exc:
                            error_map[idx] = str(exc)
                            flush_project("error", error=exc)
                            raise
                flush_project("complete")
                _write_take_cuts_sidecar(base_folder, state, tasks)
            except Exception as exc:
                flush_project("error", error=exc)
                raise

        out_plan = {
            "version": 1,
            "kind": "timeline",
            "duration_frames": int(state.get("duration_frames") or 0),
            "tasks": [_task_public(t) for t in tasks],
            "cached_chunks": len(cached),
            "generated_chunks": len(generated_set),
            "latent_only": bool(gpu),
            "project": project_store.project_rel_path(base_folder, project_index),
        }
        return (json.dumps(out_plan, ensure_ascii=False, default=str),
                int(count), "\n".join(lines))


def _sampling_denoise_input():
    return ("FLOAT", {
        "default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05,
        "tooltip": "Resample strength: higher restyles harder, lower keeps "
                   "more of the IC Video/source latent (0.3-0.6 = stronger "
                   "source preservation)."})


class H3StudioSampling:
    """Shared sampling settings for H3 Studio drivers (PlanSampler / Upscale)."""

    CATEGORY = "H3 Studio"
    FUNCTION = "build"
    RETURN_TYPES = ("H3_SAMPLING",)
    RETURN_NAMES = ("sampling",)
    RETURN_TOOLTIPS = (
        "Shared sampling settings dict for H3StudioPlanSampler.sampling and "
        "H3StudioPlanUpsampler.sampling.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xffffffffffffffff,
                    "tooltip": "Base seed; task/segment i uses seed + i."}),
                "steps": ("INT", {
                    "default": 20, "min": 1, "max": 200,
                    "tooltip": "Sampling steps (ignored when custom sigmas are set)."}),
                "cfg": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1,
                    "tooltip": "Classifier-free guidance (core path only; Tela H3 has no CFG)."}),
                "sampler_name": (list(dict.fromkeys(
                    list(sampler.SAMPLER_NAMES) + list(tela_support.TELA_SAMPLER_NAMES))), {
                    "default": "euler", "tooltip": "Sampler algorithm."}),
                "scheduler": (list(sampler.SCHEDULERS), {
                    "default": "simple",
                    "tooltip": "Sigma schedule (ignored when custom sigmas are set)."}),
                "sigmas": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "Optional custom sigma schedule (comma-separated descending values); "
                               "overrides steps/scheduler/denoise."}),
                "denoise": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Denoise strength (1.0 = full schedule)."}),
                "audio_denoise": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Audio denoise mask (0 = keep draft audio latent unchanged)."}),
                "video_shift": ("FLOAT", {
                    "default": 12.0, "min": 0.01, "max": 100.0, "step": 0.1,
                    "tooltip": "H3 video flow shift (Tela sampling schedule)."}),
                "audio_shift": ("FLOAT", {
                    "default": 3.0, "min": 0.01, "max": 100.0, "step": 0.1,
                    "tooltip": "H3 audio flow shift (Tela sampling schedule)."}),
            },
        }

    def build(self, seed=0, steps=20, cfg=1.0, sampler_name="euler",
              scheduler="simple", sigmas="", denoise=0.85,
              audio_denoise=0.0, video_shift=12.0, audio_shift=3.0):
        return ({
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "sigmas": "" if sigmas is None else str(sigmas),
            "denoise": float(denoise),
            "audio_denoise": max(0.0, min(1.0, float(audio_denoise))),
            "video_shift": float(video_shift),
            "audio_shift": float(audio_shift),
        },)


def _fit_frame_at_latent(k):
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, 5)
    return full * 17 + sum((1, 4, 4, 4, 4)[:rem])


def _fit_raw_steps_for_seconds(seconds):
    frames = max(0.0, float(seconds)) * 24.0
    k = 1
    while _fit_frame_at_latent(k) < frames:
        k += 1
    if k > 1 and frames - _fit_frame_at_latent(k - 1) < _fit_frame_at_latent(k) - frames:
        k -= 1
    return max(1, int(k))


def _fit_clip_shaped(length):
    j = max(1, int(round((int(length) - 2) / 5.0)))
    return j * 5 + 2


def _fit_window_steps(seconds):
    return _fit_clip_shaped(_fit_raw_steps_for_seconds(seconds))


def _fit_static_windows(total, length, overlap):
    total = int(total)
    length = int(length)
    overlap = int(overlap)
    if total <= length:
        return [(0, total)]
    g = 5
    last = ((total - length) // g) * g
    stride = max(g, ((length - overlap) // g) * g)
    units = last // g
    gaps = int(math.ceil(units / max(1, stride // g)))
    if gaps == 0:
        return [(0, total)]
    base, extra = divmod(units, gaps)
    starts = [0]
    for i in range(gaps):
        starts.append(starts[-1] + (base + (1 if i < extra else 0)) * g)
    windows = [(st, st + length) for st in starts]
    windows[-1] = (starts[-1], total)
    return windows


def _fit_anchored_windows(total, length, overlap, spans, owners):
    first_owned = {}
    for t, j in enumerate(owners or ()):
        j = int(j)
        if j >= 0 and j not in first_owned:
            first_owned[j] = t
    if not first_owned:
        return [(s, e, 0) for s, e in _fit_static_windows(total, length, overlap)]
    span_end = {}
    for i in first_owned:
        if i < len(spans or ()):
            span_end[i] = int(spans[i][0]) + int(spans[i][1])
    start = {}
    for i in first_owned:
        if i < len(spans or ()):
            start[i] = max(0, int(spans[i][0]))
        else:
            start[i] = first_owned[i]
    order = sorted(first_owned, key=lambda i: (start[i], i))
    out = []
    g = 5
    for pos, i in enumerate(order):
        a0 = start[i]
        later = [first_owned[j] for j in order[pos + 1:] if first_owned[j] > a0]
        b0 = min(later) if later else total
        nxt = order[pos + 1] if pos + 1 < len(order) else None
        if nxt is not None and b0 - start[nxt] < overlap:
            k = max(overlap, b0 - start[nxt])
            while (start[nxt] + k - a0) % g != 2:
                k += 1
            cap = span_end.get(nxt, total)
            b0 = min(start[nxt] + k, cap, total)
        b0 = min(b0, total)
        if b0 <= a0:
            continue
        for s0, e0 in _fit_static_windows(b0 - a0, length, overlap):
            out.append((a0 + s0, a0 + e0, i))
    return out or [(s0, e0, 0) for s0, e0 in _fit_static_windows(total, length, overlap)]


def _fit_target_latent_hw(draft_hw, megapixels):
    dh, dw = int(draft_hw[0]), int(draft_hw[1])
    draft_h_px, draft_w_px = dh * 16, dw * 16
    if draft_h_px <= 0 or draft_w_px <= 0:
        return dh, dw
    scale = math.sqrt((float(megapixels) * 1024.0 * 1024.0) /
                      float(draft_h_px * draft_w_px))
    tw = max(32, int(round(draft_w_px * scale / 32.0)) * 32) // 16
    th = max(32, int(round(draft_h_px * scale / 32.0)) * 32) // 16
    return max(2, th), max(2, tw)


def _plan_2k_ic_windows(tela_cfg, draft_hw, layout, target_hw=None,
                        megapixels=2.0, free_mib=None, total_mib=None,
                        auto_vram=False):
    """Plan explicit per-window 2K IC conditioning from the configured window.

    By default (auto_vram=False) window length/overlap come strictly from the
    user's TelaH3ContextWindows settings (defaults 5s / 1.25s); no VRAM
    estimate or automatic shrinking is applied.  Pass auto_vram=True to opt
    into the optional low-VRAM heuristic.  Returns (tela_cfg, windows, note).
    """
    if not isinstance(tela_cfg, dict):
        return tela_cfg, None, None
    ctx = tela_cfg.get("context_windows")
    if ctx is not None and not isinstance(ctx, dict):
        return tela_cfg, None, None
    mode = str((ctx or {}).get("type") or "obvpm").strip().lower()
    if mode not in ("auto", "obvpm"):
        return tela_cfg, None, None
    orig_ws = float((ctx or {}).get("window_seconds", 5.0) or 0.0)
    if orig_ws <= 0.0:
        return tela_cfg, None, None
    orig_ov = float((ctx or {}).get("overlap_seconds", 1.25) or 0.0)
    layout = layout if isinstance(layout, dict) else {}
    total_steps = int(layout.get("total_steps") or len(layout.get("owner_steps") or []))
    if total_steps <= 0:
        return tela_cfg, None, None
    spans = layout.get("steps") or [[0, total_steps]]
    owners = list(layout.get("owner_steps") or [])
    if len(owners) != total_steps:
        owners = [0] * total_steps
        spans = [[0, total_steps]]
    dh, dw = int(draft_hw[0]), int(draft_hw[1])
    if target_hw is None:
        th, tw = _fit_target_latent_hw((dh, dw), megapixels)
    else:
        th, tw = int(target_hw[0]), int(target_hw[1])
    chosen_ws = orig_ws
    chosen_ov = orig_ov
    chosen_est = None
    chosen_rows = None
    budget = float("inf")
    if auto_vram:
        draft_patch = max(1, (dh // 2) * (dw // 2))
        target_patch = max(1, (th // 2) * (tw // 2))
        if free_mib is None and total_mib is None:
            try:
                import torch
                if torch.cuda.is_available():
                    fb, tb = torch.cuda.mem_get_info()
                    free_mib = float(fb) / (1024.0 * 1024.0)
                    total_mib = float(tb) / (1024.0 * 1024.0)
            except Exception:
                pass
        budgets = []
        if total_mib is not None:
            budgets.append(float(total_mib) * 0.48)
        if free_mib is not None:
            budgets.append(float(free_mib) - 500.0)
        budget = max(1800.0, min(budgets)) if budgets else float("inf")
        candidates = [w for w in (orig_ws, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0)
                      if w <= orig_ws + 1e-9]
        for ws in candidates:
            win_steps = _fit_window_steps(ws)
            frames = _fit_frame_at_latent(win_steps)
            nf = max(1, int(math.ceil(frames / 12.0)) + 1)
            text_rows = 150.0 + 270.0 * nf
            audio_rows = 4.0 * round(frames / 24.0 * 40.0)
            total_rows = (text_rows + win_steps * (draft_patch + target_patch)
                          + audio_rows)
            est = total_rows * 0.046
            if est <= budget or ws == candidates[-1]:
                chosen_ws, chosen_est, chosen_rows = ws, est, total_rows
                break
        desired_ov = min(orig_ov if orig_ov > 0 else 1.25,
                         max(0.25, float(chosen_ws) * 0.25))
    else:
        desired_ov = orig_ov
    win_t = _fit_window_steps(chosen_ws)
    if desired_ov > 0.0:
        ov_steps = _fit_raw_steps_for_seconds(desired_ov)
    else:
        ov_steps = 0
    ov_steps = max(0, min(int(ov_steps), max(1, win_t - 1)))
    if auto_vram:
        min_stride = min(10, max(5, win_t - 5))
        while (ov_steps > 0
               and max(5, ((win_t - ov_steps) // 5) * 5) < min_stride):
            ov_steps -= 1
        chosen_ov = round(float(ov_steps) * (17.0 / 5.0) / 24.0, 3)
    pairs = _fit_anchored_windows(total_steps, win_t, ov_steps, spans, owners)
    windows = [(int(s0), int(e0 - s0)) for s0, e0, _ in pairs if e0 > s0]
    if not windows:
        windows = [(0, total_steps)]
    cfg = dict(tela_cfg)
    new_ctx = dict(ctx or {"type": "obvpm"})
    new_ctx["type"] = "obvpm"
    new_ctx["window_seconds"] = float(chosen_ws)
    new_ctx["overlap_seconds"] = float(chosen_ov)
    cfg["context_windows"] = new_ctx
    note = ("2K IC per-window plan: 2K %dx%d / draft %dx%d latent, window %.2fs"
            " (%.2fs overlap) -> %d window(s) for %d steps"
            % (th, tw, dh, dw, chosen_ws, chosen_ov, len(windows), total_steps))
    if auto_vram:
        budget_txt = "unlimited" if budget == float("inf") else "%.0f MiB" % budget
        note += (", est peak %.0f MiB / %.0f rows (budget %s)"
                 % (chosen_est or 0.0, chosen_rows or 0.0, budget_txt))
        if chosen_ws < orig_ws - 1e-9:
            note = "2K IC VRAM fit: " + note
    return cfg, windows, note


ADDGUIDE_GUIDE_CHUNK_FRAMES = 22
ADDGUIDE_GUIDE_STRIDE_FRAMES = 17
ADDGUIDE_GUIDE_CHUNK_STEPS = 7


def _release_stage_models():
    """Unload ComfyUI models + allocator cache between heavy 2K stages."""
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
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _read_video_frame_range(path, start_frame, count):
    """Read [start_frame, start_frame+count) frames at 24 fps from an MP4."""
    if not path or int(count) <= 0:
        raise ValueError("empty video path or frame count")
    import av
    import numpy as np
    import torch
    start = int(start_frame)
    count = int(count)
    frames = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("video has no video stream: %s" % path)
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            if i < start:
                continue
            if i >= start + count:
                break
            arr = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0)
    if len(frames) != count:
        raise ValueError("video %s has %d frame(s) at %d, expected %d"
                         % (path, len(frames), start, count))
    return torch.stack(frames, dim=0)


def _addguide_guide_chunks(total_frames):
    """Global 2K AddGuide keyframe chunks [(start_frame, frames, lat_start, lat_steps)].

    H3 AddGuide accepts valid clip lengths 17k+5 only.  22 frames (7 latent
    steps) keeps the 2K VAE encode input small enough for 8 GB cards; chunks
    overlap by 5 frames so adjacent chunks stay on the 17-frame grid and crop
    cleanly per Tela context window.
    """
    total_frames = int(total_frames)
    if total_frames < 5:
        return []
    if total_frames < ADDGUIDE_GUIDE_CHUNK_FRAMES:
        return [(0, 5, 0, 2)]
    last = total_frames - ADDGUIDE_GUIDE_CHUNK_FRAMES
    starts = list(range(0, last + 1, ADDGUIDE_GUIDE_STRIDE_FRAMES))
    if not starts or starts[-1] != last:
        starts.append(last)
    out = []
    for st in starts:
        lat_start = ((int(st) // ADDGUIDE_GUIDE_STRIDE_FRAMES) * 5
                     if int(st) % ADDGUIDE_GUIDE_STRIDE_FRAMES == 0 else None)
        out.append((int(st), ADDGUIDE_GUIDE_CHUNK_FRAMES, lat_start,
                    ADDGUIDE_GUIDE_CHUNK_STEPS))
    return out


def _addguide_window_guide_steps(f0, f1, chunks):
    """Guide latent rows (in steps) Tela keeps for a window [f0, f1) frames."""
    total = 0
    f0 = int(f0)
    f1 = int(f1)
    for st, nf, _lat_start, lat_steps in chunks:
        resolved = int(st)
        if resolved >= f1 or resolved + int(nf) <= f0:
            continue
        tok_begin = 0
        while (tok_begin < int(lat_steps)
               and resolved + _fit_frame_at_latent(tok_begin) < f0):
            tok_begin += 5
        if tok_begin >= int(lat_steps):
            continue
        start_px = resolved + _fit_frame_at_latent(tok_begin)
        if start_px >= f1:
            continue
        avail = f1 - start_px
        use_t = 0
        for k in range(int(lat_steps) - tok_begin, 0, -1):
            if _fit_frame_at_latent(k) <= avail:
                use_t = k
                break
        total += int(use_t)
    return int(total)


def _plan_2k_addguide_windows(tela_cfg, total_steps, draft_hw, target_hw=None,
                              megapixels=2.0, free_mib=None, total_mib=None,
                              auto_vram=False):
    """Plan explicit 2K AddGuide windows from the configured context window.

    By default (auto_vram=False) window length/overlap come strictly from
    TelaH3ContextWindows (defaults 5s / 1.25s); no VRAM estimate or automatic
    shrinking is applied.  Pass auto_vram=True to opt into the optional
    low-VRAM heuristic.  Returns (tela_cfg, windows, note).
    """
    if not isinstance(tela_cfg, dict):
        return tela_cfg, None, None
    ctx = tela_cfg.get("context_windows")
    if ctx is not None and not isinstance(ctx, dict):
        return tela_cfg, None, None
    mode = str((ctx or {}).get("type") or "obvpm").strip().lower()
    if mode not in ("auto", "obvpm"):
        return tela_cfg, None, None
    orig_ws = float((ctx or {}).get("window_seconds", 5.0) or 0.0)
    if orig_ws <= 0.0:
        return tela_cfg, None, None
    orig_ov = float((ctx or {}).get("overlap_seconds", 1.25) or 0.0)
    total_steps = int(total_steps)
    if total_steps <= 0:
        return tela_cfg, None, None
    dh, dw = int(draft_hw[0]), int(draft_hw[1])
    if target_hw is None:
        th, tw = _fit_target_latent_hw((dh, dw), float(megapixels))
    else:
        th, tw = int(target_hw[0]), int(target_hw[1])
    chosen_ws = orig_ws
    chosen_ov = orig_ov
    chosen_est = None
    chosen_rows = None
    budget = float("inf")
    if auto_vram:
        target_patch = max(1, (th // 2) * (tw // 2))
        total_frames = _fit_frame_at_latent(total_steps)
        chunks = _addguide_guide_chunks(total_frames)
        if free_mib is None and total_mib is None:
            try:
                import torch
                if torch.cuda.is_available():
                    fb, tb = torch.cuda.mem_get_info()
                    free_mib = float(fb) / (1024.0 * 1024.0)
                    total_mib = float(tb) / (1024.0 * 1024.0)
            except Exception:
                pass
        budgets = []
        if total_mib is not None:
            budgets.append(float(total_mib) * 0.48)
        if free_mib is not None:
            budgets.append(float(free_mib) - 500.0)
        budget = max(1800.0, min(budgets)) if budgets else float("inf")
        candidates = []
        for w in (orig_ws, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.25, 2.0,
                  1.75, 1.5, 1.25, 1.0, 0.75):
            if w <= orig_ws + 1e-9 and all(abs(w - c) > 1e-9 for c in candidates):
                candidates.append(w)
        if not candidates:
            candidates = [orig_ws]
        chosen_t = total_steps
        for ws in candidates:
            win_t = _fit_window_steps(ws)
            if win_t >= total_steps:
                win_t = total_steps
            win_frames = _fit_frame_at_latent(win_t)
            guide_steps = _addguide_window_guide_steps(0, win_frames, chunks)
            text_rows = 512.0
            audio_rows = 4.0 * round(win_frames / 24.0 * 40.0)
            total_rows = (text_rows + (win_t + guide_steps) * target_patch
                          + audio_rows)
            est = total_rows * 0.048
            if est <= budget or ws == candidates[-1]:
                chosen_ws, chosen_est, chosen_rows, chosen_t = ws, est, total_rows, win_t
                break
        desired_ov = min(orig_ov if orig_ov > 0 else 1.25,
                         max(0.25, float(chosen_ws) * 0.25))
    else:
        chosen_t = min(_fit_window_steps(orig_ws), total_steps)
        desired_ov = orig_ov
    win_t = min(int(chosen_t), total_steps)
    if desired_ov > 0.0:
        ov_steps = _fit_raw_steps_for_seconds(desired_ov)
    else:
        ov_steps = 0
    ov_steps = max(0, min(int(ov_steps), max(1, win_t - 1)))
    if auto_vram:
        min_stride = min(10, max(5, win_t - 5))
        while (ov_steps > 0
               and max(5, ((win_t - ov_steps) // 5) * 5) < min_stride):
            ov_steps -= 1
        chosen_ov = round(float(ov_steps) * (17.0 / 5.0) / 24.0, 3)
    pairs = _fit_static_windows(total_steps, win_t, ov_steps)
    windows = [(int(s0), int(e0 - s0)) for s0, e0 in pairs if e0 > s0]
    if not windows:
        windows = [(0, total_steps)]
    cfg = dict(tela_cfg)
    new_ctx = dict(ctx or {"type": "obvpm"})
    new_ctx["type"] = "obvpm"
    new_ctx["window_seconds"] = float(chosen_ws)
    new_ctx["overlap_seconds"] = float(chosen_ov)
    cfg["context_windows"] = new_ctx
    note = ("2K AddGuide per-window plan: 2K %dx%d latent, guide %df clips, "
            "window %.2fs (%.2fs overlap) -> %d window(s) for %d steps"
            % (th, tw, ADDGUIDE_GUIDE_CHUNK_FRAMES, chosen_ws, chosen_ov,
               len(windows), total_steps))
    if auto_vram:
        budget_txt = "unlimited" if budget == float("inf") else "%.0f MiB" % budget
        note += (", est peak %.0f MiB / %.0f rows (budget %s)"
                 % (chosen_est or 0.0, chosen_rows or 0.0, budget_txt))
        if chosen_ws < orig_ws - 1e-9:
            note = "2K AddGuide VRAM fit: " + note
    return cfg, windows, note


def _decode_latent_chunk_frames(vae, video, lat_start, lat_steps):
    """Decode one draft latent slice to [frames, H, W, 3] float CPU frames."""
    import torch
    if vae is None:
        raise ValueError("2K AddGuide needs the video VAE to decode draft guide frames.")
    lat_start = int(lat_start)
    lat_steps = int(lat_steps)
    if video.ndim == 5:
        part = video[:, :, lat_start:lat_start + lat_steps]
    elif video.ndim == 4:
        part = video[:, lat_start:lat_start + lat_steps]
    else:
        raise ValueError("unexpected draft video latent shape %s" % (tuple(video.shape),))
    h_px = int(video.shape[-2]) * 16
    w_px = int(video.shape[-1]) * 16
    dec = vae.decode(part)
    if dec.ndim == 5 and dec.shape[1] == 3 and dec.shape[3] == h_px and dec.shape[4] == w_px:
        seq = dec[0].permute(1, 2, 3, 0)
    elif dec.ndim == 5 and dec.shape[-1] == 3 and dec.shape[2] == h_px and dec.shape[3] == w_px:
        seq = dec[0]
    elif dec.ndim == 4 and dec.shape[1] == 3 and dec.shape[2] == h_px and dec.shape[3] == w_px:
        seq = dec.permute(1, 2, 3, 0)
    elif dec.ndim == 4 and dec.shape[-1] == 3 and dec.shape[1] == h_px and dec.shape[2] == w_px:
        seq = dec
    else:
        raise ValueError("unexpected VAE decode shape %s (draft %dx%d)"
                         % (tuple(dec.shape), w_px, h_px))
    want = _fit_frame_at_latent(lat_steps)
    if int(seq.shape[0]) < want:
        raise ValueError("VAE decode returned %d frame(s), expected %d"
                         % (int(seq.shape[0]), want))
    return seq[:want].detach().cpu().float()


def _addguide_base_video_path(base_video, layout, total_px):
    raw = str(base_video or "").strip()
    if not raw or "\n" in raw:
        return ""
    layout = layout if isinstance(layout, dict) else {}
    crop = layout.get("crop")
    if isinstance(crop, dict):
        cf = crop.get("frames") or []
        if len(cf) != 2 or int(cf[0]) != 0 or int(cf[1]) != int(total_px):
            return ""
    keep = layout.get("keep_frames")
    if keep is not None and (len(keep) != 2 or int(keep[0]) != 0
                             or int(keep[1]) != int(total_px)):
        return ""
    abs_path = _source_path(raw)
    return abs_path if os.path.isfile(abs_path) else ""


def _build_2k_addguide_inputs(reg, clip, prompt, video, audio, layout, vae,
                              audio_vae, megapixels, base_video="", windows=None):
    """Prompt + empty latent + AddGuide(source video) for mode 2k_addguide.

    Mirrors the LMS Repair workflow: text prompt (no Qwen video references),
    empty target latent, source video passed as MiniMaxH3AddGuide keyframes.
    The video stream of the target is zero; the draft audio is kept as the
    target audio (masked by audio_denoise=0 like 2k/2k_ic), matching the
    example workflow where the original soundtrack is re-attached on output.
    """
    import torch
    import comfy.nested_tensor
    if video is None or audio is None:
        raise ValueError("2K AddGuide: joint latent must carry video + audio streams.")
    if clip is None:
        raise ValueError("2K AddGuide requires a CLIP/text encoder to encode the prompt.")
    add_cls = reg.get("MiniMaxH3AddGuide") if reg else None
    if add_cls is None:
        raise RuntimeError("H3StudioPlanUpsampler: missing MiniMaxH3AddGuide for mode 2k_addguide.")
    total_steps = int(video.shape[2])
    total_frames = _fit_frame_at_latent(total_steps)
    dh, dw = int(video.shape[3]), int(video.shape[4])
    th, tw = _fit_target_latent_hw((dh, dw), float(megapixels))
    try:
        import comfy.model_management as _mm
        dev = _mm.intermediate_device()
    except Exception:
        dev = video.device
    if video.ndim == 5:
        target_shape = (int(video.shape[0]), int(video.shape[1]),
                        total_steps, int(th), int(tw))
    elif video.ndim == 4:
        target_shape = (int(video.shape[0]), total_steps, int(th), int(tw))
    else:
        raise ValueError("2K AddGuide: unexpected draft video latent shape %s"
                         % (tuple(video.shape),))
    empty_video = torch.zeros(target_shape, dtype=video.dtype, device=dev)
    target_latent = {"samples": comfy.nested_tensor.NestedTensor(
        (empty_video, audio))}

    # Prompt-only text conditioning (MiniMaxH3ReferenceToVideo with no refs).
    prompt_s = str(prompt or "")
    tokens = clip.tokenize(prompt_s, minimax_ref_items=[])
    enc = clip.encode_from_tokens_scheduled(tokens)
    if not enc and not prompt_s.strip():
        # Empty prompt is allowed (guide-only repair); some CLIP wrappers
        # return no rows for an empty string, so fall back to a single space.
        tokens = clip.tokenize(" ", minimax_ref_items=[])
        enc = clip.encode_from_tokens_scheduled(tokens)
    if not enc:
        raise ValueError("2K AddGuide: text encoder returned no conditioning for the prompt.")
    text, meta = enc[0]
    cond_meta = dict(meta) if isinstance(meta, dict) else {}
    cond = [[text, cond_meta]]
    del tokens, enc
    _release_stage_models()

    chunks = _addguide_guide_chunks(total_frames)
    if not chunks:
        raise ValueError("2K AddGuide: latent is too short for an H3 guide clip "
                         "(need at least 5 frames).")
    base_abs = _addguide_base_video_path(base_video, layout, total_frames)
    source_label = "base-video" if base_abs else "latent-vae"
    base_failed = False
    for st, nf, lat_start, lat_steps in chunks:
        frames = None
        if base_abs:
            try:
                frames = _read_video_frame_range(base_abs, st, nf)
            except Exception as exc:
                if not base_failed:
                    print("[H3StudioPlanUpsampler] 2K AddGuide base video unreadable "
                          "(%s); decoding draft latent for guide." % exc)
                base_failed = True
                base_abs = ""
        if frames is None:
            if lat_start is None:
                ls = 0
                while ls < total_steps and _fit_frame_at_latent(ls) < int(st):
                    ls += 1
                lat_start = ls
                lat_steps = max(1, min(int(lat_steps), total_steps - ls))
            frames = _decode_latent_chunk_frames(vae, video, lat_start, lat_steps)
            if int(frames.shape[0]) < int(nf):
                raise ValueError("2K AddGuide: draft decode produced %d frame(s), expected %d"
                                 % (int(frames.shape[0]), int(nf)))
            frames = frames[:int(nf)]
            source_label = "latent-vae"
        if frames.ndim != 4 or int(frames.shape[-1]) != 3:
            raise ValueError("2K AddGuide: guide frames must be [N,H,W,3], got %s"
                             % (tuple(frames.shape),))
        res = add_cls.execute(cond, target_latent, int(st), vae=vae,
                              audio_vae=audio_vae,
                              image=frames.detach().cpu().float(), audio=None)
        res_args = getattr(res, "args", res)
        cond = res_args[0]
        del frames
    _release_stage_models()
    if windows:
        table = {
            "clips": ["addguide"],
            "spans": [[int(s), int(l)] for s, l in windows],
            "owners": [0] * int(total_steps),
            "windows": [[int(s), int(l), 0] for s, l in windows],
        }
        entry0 = cond[0] if cond else None
        if isinstance(entry0, (list, tuple)) and len(entry0) > 1 and isinstance(entry0[1], dict):
            m0 = dict(entry0[1])
            m0["obvpm_h3_joint"] = table
            cond = [[entry0[0], m0]] + list(cond[1:])
    print("[H3StudioPlanUpsampler] 2K AddGuide encode: prompt-only cond, empty %dx%d latent, "
          "%d guide clip(s) x%df (%s), %d frames"
          % (int(tw) * 16, int(th) * 16, len(chunks), ADDGUIDE_GUIDE_CHUNK_FRAMES,
             source_label, total_frames))
    return cond, target_latent


def _core_audio_bounds(start, length, total_t, total_a):
    f0 = _fit_frame_at_latent(int(start))
    f1 = _fit_frame_at_latent(int(start) + int(length))
    a0 = max(0, min(int(total_a), int(round(f0 * (5.0 / 3.0)))))
    a1 = max(a0, min(int(total_a), int(round(f1 * (5.0 / 3.0)))))
    return a0, a1


def _core_slice_window(masked_latent, start, length):
    import comfy.nested_tensor
    samples = masked_latent.get("samples") if isinstance(masked_latent, dict) else masked_latent
    tensors = getattr(samples, "tensors", None)
    if tensors is None:
        tensors = tuple(samples)
    v, a = tensors[0], tensors[1]
    total_t = int(v.shape[2]) if v.ndim == 5 else int(v.shape[1])
    total_a = int(a.shape[-1])
    a0, a1 = _core_audio_bounds(start, length, total_t, total_a)
    vs = v[:, :, start:start + length] if v.ndim == 5 else v[:, start:start + length]
    as_ = a[..., a0:a1]
    win = {"samples": comfy.nested_tensor.NestedTensor((vs, as_))}
    nm = masked_latent.get("noise_mask") if isinstance(masked_latent, dict) else None
    if nm is not None:
        nt = getattr(nm, "tensors", None)
        if nt is None and isinstance(nm, (tuple, list)):
            nt = nm
        if nt is not None and len(nt) >= 2:
            mv, ma = nt[0], nt[1]
            mvs = mv[:, :, start:start + length] if mv.ndim == 5 else mv[:, start:start + length]
            mas = ma[..., a0:a1]
            win["noise_mask"] = comfy.nested_tensor.NestedTensor((mvs, mas))
    return win, a0, a1


def _core_blend_windows(results, ref_video, ref_audio):
    import torch
    if not results:
        raise ValueError("PlanUpsampler: no window results to blend")
    fv = ref_video.detach().float()
    fa = ref_audio.detach().float() if ref_audio is not None else None
    if fv.ndim == 5:
        acc_v = torch.zeros_like(fv)
        wsum = torch.zeros((1, 1, fv.shape[2], 1, 1), dtype=torch.float32)
    else:
        acc_v = torch.zeros_like(fv)
        wsum = torch.zeros((1, fv.shape[1], 1, 1), dtype=torch.float32)
    total_a = int(fa.shape[-1]) if fa is not None else 0
    acc_a = torch.zeros_like(fa) if fa is not None else None
    covered_a = torch.zeros(total_a, dtype=torch.bool) if total_a else None
    n = len(results)
    for idx, r in enumerate(results):
        s, l = int(r["s"]), int(r["l"])
        v = r["v"].detach().float()
        if fv.ndim == 5 and v.ndim == 4:
            v = v.unsqueeze(0)
        if fv.ndim == 4 and v.ndim == 5:
            v = v.squeeze(0)
        left_ov = (results[idx - 1]["s"] + results[idx - 1]["l"] - s) if idx > 0 else 0
        right_ov = ((s + l) - results[idx + 1]["s"]) if idx + 1 < n else 0
        wts = [1.0] * l
        lo = min(max(int(left_ov), 0), l)
        for i_ in range(lo):
            wts[i_] = min(wts[i_], (i_ + 1) / (lo + 1))
        ro = min(max(int(right_ov), 0), l)
        for i_ in range(ro):
            wts[l - 1 - i_] = min(wts[l - 1 - i_], (i_ + 1) / (ro + 1))
        wt = torch.tensor(wts, dtype=torch.float32)
        if fv.ndim == 5:
            wv = wt.view(1, 1, l, 1, 1)
            acc_v[:, :, s:s + l] += v * wv
            wsum[:, :, s:s + l] += wv
        else:
            wv = wt.view(1, l, 1, 1)
            acc_v[:, s:s + l] += v * wv
            wsum[:, s:s + l] += wv
        a = r.get("a")
        a0, a1 = int(r.get("a0", 0)), int(r.get("a1", 0))
        if a is not None and acc_a is not None and a1 > a0:
            a = a.detach().float()
            if acc_a.ndim == 4 and a.ndim == 3:
                a = a.unsqueeze(0)
            if acc_a.ndim == 3 and a.ndim == 4:
                a = a.squeeze(0)
            k = min(int(a.shape[-1]), a1 - a0)
            if k > 0:
                acc_a[..., a0:a0 + k] = a[..., :k]
                covered_a[a0:a0 + k] = True
    if fv.ndim == 5:
        video = acc_v / wsum.clamp(min=1e-6)
    else:
        video = acc_v / wsum.clamp(min=1e-6)
    if acc_a is None:
        return video, None
    last = torch.zeros_like(acc_a[..., 0])
    for t in range(total_a):
        if bool(covered_a[t]):
            last = acc_a[..., t]
        else:
            acc_a[..., t] = last
    return video, acc_a


def _core_extract_latent_result(res):
    if isinstance(res, (tuple, list)) and res and isinstance(res[0], dict):
        return res[0]
    args = getattr(res, "args", None)
    if args and isinstance(args[0], dict):
        return args[0]
    return res


def _core_sample_windows(reg, model, masked_full, windows, cond_for_window, smp,
                         seed_value, denoise):
    results = []
    fv, fa = None, None
    if isinstance(masked_full, dict):
        samples = masked_full.get("samples")
        tensors = getattr(samples, "tensors", None)
        if tensors is None:
            tensors = tuple(samples)
        fv, fa = tensors[0], tensors[1]
    for wi, (s, l) in enumerate(windows):
        cond_w = cond_for_window(wi, int(s), int(l))
        win, a0, a1 = _core_slice_window(masked_full, int(s), int(l))
        res = sampler.sample(
            reg, model, cond_w, cond_w, win, denoise=float(denoise),
            seed=int(seed_value), steps=int(smp["steps"]), cfg=float(smp["cfg"]),
            sampler_name=str(smp["sampler_name"]), scheduler=str(smp["scheduler"]),
            sigmas=smp.get("sigmas"))
        lat = _core_extract_latent_result(res)
        samples = lat.get("samples") if isinstance(lat, dict) else lat
        tensors = getattr(samples, "tensors", None)
        if tensors is None:
            tensors = tuple(samples)
        results.append({"s": int(s), "l": int(l), "a0": int(a0), "a1": int(a1),
                        "v": tensors[0], "a": tensors[1]})
    return _core_blend_windows(results, fv, fa)


class H3StudioPlanUpsampler:
    """Stage 2 plan/condition + sample (core or Tela) -> refined latent bundles.

    A direct split of the old all-in-one Upscale Sampler: this node conditions
    and samples Stage 2 (modes 2k / 2k_ic / 2k_addguide) for either the core H3
    model or TelaEngine, then saves one ``.h3latent.safetensors`` bundle per
    refined continuous segment.  H3DecodeTakes decodes those bundles to MP4
    takes and H3AutoCut assembles the final file.
    """

    CATEGORY = "H3 Studio/Upscale"
    FUNCTION = "upsample"
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("sequence", "count", "plan")
    RETURN_TOOLTIPS = (
        "Refined latent bundle sequence (one .h3latent.safetensors per continuous segment).",
        "Number of refined continuous segments.",
        "Upscale plan summary JSON.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sequence": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Base latent bundle sequence from H3StudioPlanSampler.sequence."}),
                "plan": ("H3_PLAN", {
                    "tooltip": "Timeline plan from H3StudioTimeline (output names/settings)."}),
                "mode": (["2k", "2k_ic", "2k_addguide"], {
                    "default": "2k",
                    "tooltip": "2k = upscaled draft + saved base conditioning; "
                               "2k_ic = 2K IC refiner (per-window draft references); "
                               "2k_addguide = prompt + empty latent + source video via MiniMaxH3AddGuide. "
                               "Works with core model or Tela config."}),
                "megapixels": ("FLOAT", {
                    "default": 2.0, "min": 0.1, "max": 16.0, "step": 0.01,
                    "tooltip": "Refine target pixel budget (1 MP = 1024x1024; 2.0 MP @ 16:9 = 1920x1088)."}),
                "auto_vram_windows": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "OFF = respect TelaH3ContextWindows exactly and let Tela report OOM if VRAM is short. "
                               "ON = optional low-VRAM heuristic shrinks windows (uses empirical MiB/row estimates; "
                               "not needed on 24/32 GB cards)."}),
                "de_rope": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Temporal frame-hold de-rope (motion smear/roping repair). "
                               "ON = hold fast motion on a dilated latent grid and recover exact 24 fps at decode. "
                               "Spatial upscaling still happens only when megapixels differs from the draft size."}),
                "sampling": ("H3_SAMPLING", {
                    "tooltip": "H3StudioSampling settings (the only source of seed, steps, "
                               "sampler, scheduler, sigmas, denoises and shifts)."}),
                "clip": ("CLIP", {"tooltip": "H3 text encoder (2K IC / 2K AddGuide)."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
                "prompt": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Optional prompt for 2K IC / 2K AddGuide."}),
            },
            "optional": {
                "model": ("MODEL", {
                    "tooltip": "Core H3 model with refiner LoRAs; use this or tela."}),
                "tela": ("TELA_CONFIG", {
                    "tooltip": "Tela refiner config: Load Diffusion -> LoRA stack -> Context Windows. "
                               "Use this or model; there is only one Tela input."}),
                "upscale_model": ("LATENT_UPSCALE_MODEL", {
                    "tooltip": "Latent upscale model for 2k / 2k_ic when target differs from draft."}),
                "preview": ("TELA_PREVIEW", {
                    "tooltip": "Optional Tela H3 Preview from the refine config."}),
                "base_video": ("STRING", {
                    "tooltip": "Optional Stage 1 base video path (2K IC presentation / 2K AddGuide source frames); "
                               "falls back to decoding the draft latent."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def upsample(self, sequence, plan=None, mode="2k", megapixels=2.0,
                 auto_vram_windows=False, de_rope=False, sampling=None,
                 clip=None, vae=None, audio_vae=None, prompt="",
                 model=None, tela=None, upscale_model=None, preview=None,
                 base_video="", crf=19, window_seconds=5.0):
        import torch
        import comfy.nested_tensor
        if not isinstance(sampling, dict):
            raise ValueError(
                "H3StudioPlanUpsampler: connect the H3StudioSampling node to the required "
                "`sampling` input.")
        if plan is None:
            raise ValueError("H3StudioPlanUpsampler: wire the Timeline plan from H3StudioTimeline.")
        if isinstance(plan, str):
            plan = json.loads(plan)
        plan_settings = plan.get("settings") if isinstance(plan, dict) and isinstance(plan.get("settings"), dict) else {}
        project_base = project_store.norm_base_folder(plan_settings.get("base_folder") or "project") or "project"
        project_index = int(plan_settings.get("project_index") or 1)
        project_layout = project_store.project_layout(project_base)
        upscale_folder, upscale_prefix = _output_slot(plan_settings, "upscale")
        segment_folder = str(plan_settings.get("stage_two_segments_folder")
                             or project_layout["stage_two_segments_folder"])
        conds_folder = str(plan_settings.get("stage_two_conds_folder")
                           or project_layout["stage_two_conds_folder"])
        raw_mode = str(mode or "").strip().lower()
        if raw_mode in ("2k_addguide", "2k-addguide", "addguide", "add_guide"):
            mode_norm = "2k_addguide"
        elif raw_mode in ("2k_ic", "2k-ic", "ic", "control"):
            mode_norm = "2k_ic"
        else:
            mode_norm = "2k"
        seed = int(sampling.get("seed") if sampling.get("seed") is not None else 0)
        steps = int(sampling.get("steps") if sampling.get("steps") is not None else 20)
        cfg = float(sampling.get("cfg") if sampling.get("cfg") is not None else 1.0)
        sampler_name = str(sampling.get("sampler_name") or "euler")
        scheduler = str(sampling.get("scheduler") or "simple")
        sigmas = "" if sampling.get("sigmas") is None else str(sampling.get("sigmas"))
        denoise = float(sampling.get("denoise") if sampling.get("denoise") is not None else 1.0)
        audio_denoise = float(sampling.get("audio_denoise") if sampling.get("audio_denoise") is not None else 0.0)
        video_shift = float(sampling.get("video_shift") if sampling.get("video_shift") is not None else 12.0)
        audio_shift = float(sampling.get("audio_shift") if sampling.get("audio_shift") is not None else 3.0)
        if not str(sequence or "").strip():
            raise ValueError(
                "H3StudioPlanUpsampler: sequence is empty. Generate the base Studio takes "
                "(H3StudioPlanSampler.sequence) before upscaling.")
        use_tela = tela is not None
        if not use_tela and model is None:
            raise ValueError(
                "H3StudioPlanUpsampler: connect either TELA_CONFIG (tela) or MODEL (core H3).")
        if vae is None or audio_vae is None:
            raise ValueError("H3StudioPlanUpsampler: vae and audio_vae are required.")
        if mode_norm == "2k_ic" and clip is None:
            raise ValueError("H3StudioPlanUpsampler: 2K IC needs clip (text encoder).")
        if mode_norm == "2k_addguide" and clip is None:
            raise ValueError("H3StudioPlanUpsampler: 2K AddGuide needs clip (text encoder; prompt optional).")
        reg = _registry()
        for need in ("TelaH3JointLatent", "TelaH3JointAudioMask"):
            if reg.get(need) is None:
                raise RuntimeError("H3StudioPlanUpsampler: missing node %s." % need)
        if use_tela:
            if reg.get("TelaH3Sampler") is None:
                raise RuntimeError("H3StudioPlanUpsampler: missing TelaH3Sampler.")
        if mode_norm == "2k_ic":
            if reg.get("TelaH3RefinerEncode") is None:
                raise RuntimeError("H3StudioPlanUpsampler: missing TelaH3RefinerEncode for 2K IC.")
        elif mode_norm == "2k_addguide":
            if reg.get("MiniMaxH3AddGuide") is None:
                raise RuntimeError("H3StudioPlanUpsampler: missing MiniMaxH3AddGuide for 2K AddGuide.")
        elif not use_tela:
            if reg.get("TelaH3JointConditioning") is None and reg.get("H3StudioJointConditioning") is None:
                pass

        joint_latents, layouts = reg["TelaH3JointLatent"]().build(
            sequence, vae=vae, audio_vae=audio_vae)
        if not joint_latents:
            raise ValueError("H3StudioPlanUpsampler: sequence produced no joint latents.")

        def _unpack(lat):
            samples = lat.get("samples") if isinstance(lat, dict) else lat
            tensors = getattr(samples, "tensors", None)
            if tensors is not None and len(tensors) >= 2:
                return tensors[0], tensors[1]
            if isinstance(samples, (tuple, list)) and len(samples) >= 2:
                return samples[0], samples[1]
            return samples, None

        def _target_size(video):
            dw = int(video.shape[4]) * 16
            dh = int(video.shape[3]) * 16
            scale = math.sqrt((float(megapixels) * 1024.0 * 1024.0) / float(dw * dh))
            tw = max(32, int(round(dw * scale / 32.0)) * 32)
            th = max(32, int(round(dh * scale / 32.0)) * 32)
            return (int(video.shape[2]), th // 16, tw // 16)

        def _upscale_2k_latent(lat):
            video, audio = _unpack(lat)
            if audio is None:
                raise ValueError("H3StudioPlanUpsampler: joint AV latent has no audio stream.")
            size = _target_size(video)
            target = video
            if size != tuple(int(x) for x in video.shape[2:]):
                if upscale_model is None:
                    raise ValueError(
                        "H3StudioPlanUpsampler (2K): target %.2f MP differs from the draft "
                        "size but upscale_model is not connected." % float(megapixels))
                comfy.model_management.load_models_gpu(
                    [upscale_model],
                    memory_required=upscale_model.model.memory_required(video.shape, size))
                upscaled = upscale_model.model(
                    video.to(device=upscale_model.load_device,
                             dtype=upscale_model.model_dtype()), size)
                target = upscaled.to(device=comfy.model_management.intermediate_device(),
                                     dtype=video.dtype)
            out = dict(lat)
            out["samples"] = comfy.nested_tensor.NestedTensor((target, audio))
            out.pop("noise_mask", None)
            return out

        def _save_segment(sampled, layout, idx, derope_info=None, original_audio=None):
            video, audio = _unpack(sampled)
            if video is None or audio is None:
                raise ValueError("H3StudioPlanUpsampler: sampled latent has no AV streams.")
            if video.ndim == 4:
                video = video.unsqueeze(0)
            if audio.ndim == 3:
                audio = audio.unsqueeze(0)
            raw_steps = int(video.shape[2])
            dilated_frames = _fit_frame_at_latent(raw_steps)
            if derope_info:
                raw_frames = int(derope_info.get("world_frames") or dilated_frames)
                keep = derope_info.get("keep_frames")
                if keep is not None and len(keep) == 2:
                    lo = max(0, min(raw_frames, int(keep[0])))
                    hi = max(lo, min(raw_frames, int(keep[1])))
                else:
                    lo, hi = 0, raw_frames
            else:
                raw_frames = dilated_frames
                lo, hi = 0, raw_frames
                keep = layout.get("keep_frames") if isinstance(layout, dict) else None
                if keep is not None and len(keep) == 2:
                    lo = max(0, min(raw_frames, int(keep[0])))
                    hi = max(lo, min(raw_frames, int(keep[1])))
            play_frames = max(1, hi - lo)
            prefix = latent_store.new_take_prefix(upscale_prefix, {"label": "upscaled"}, "upscaled")
            extra = {
                "h3studio_upscale_bundle": True,
                "raw_frames": int(raw_frames), "raw_steps": int(raw_steps),
                "target_frames": int(raw_frames),
                "play_start": int(lo), "play_frames": int(play_frames),
                "pinned_head_frames": 0, "pinned_tail_frames": 0,
                "delivered_frames": int(raw_frames),
                "chain_kind": "cut", "mode": mode_norm,
                "decode_window_seconds": float(window_seconds),
                "upscale_segment": int(idx),
            }
            if derope_info:
                extra["derope"] = {
                    "enabled": True,
                    "holds": [int(h) for h in derope_info.get("holds") or []],
                    "world_frames": int(raw_frames),
                    "dilated_frames": int(dilated_frames),
                    "dilated_steps": int(raw_steps),
                    "keep_frames": [int(lo), int(hi)],
                }
            extra["project_index"] = int(project_index)
            save_kw = dict(
                pins=[], kind="save", crf=int(crf), extra=extra,
                project_base=project_base, segment_folder=segment_folder,
                conds_folder=conds_folder, project_index=project_index)
            if derope_info:
                save_kw["audio_mode"] = "exact"
                save_kw["delivered_audio"] = original_audio
            else:
                save_kw["audio_mode"] = "resample"
            rel, meta = latent_store.save_bundle(
                reg, upscale_folder, prefix, video=video, audio=audio,
                **save_kw)
            return rel, meta

        def _tela_sampling(ref_cfg, draft_hw, layout, lat, idx, draft_video, draft_audio):
            call_tela = ref_cfg
            cond_windows = None
            if mode_norm == "2k_ic":
                call_tela, cond_windows, plan_note = _plan_2k_ic_windows(
                    ref_cfg, draft_hw, layout, megapixels=float(megapixels),
                    auto_vram=bool(auto_vram_windows))
                if plan_note:
                    print("[H3StudioPlanUpsampler] " + plan_note)
                res = reg["TelaH3RefinerEncode"]().execute(
                    latent=lat, layout=layout, upscale_model=upscale_model,
                    megapixels=float(megapixels), debug=False, mods=None,
                    clip=clip, video_vae=vae, prompt=str(prompt or ""),
                    presentation_video=presentation_video,
                    cond_windows=cond_windows)
                res_args = getattr(res, "args", res)
                cond = res_args[0]
                up_latent = res_args[1]
                lay_out = res_args[2] if len(res_args) > 2 and res_args[2] is not None else layout
            elif mode_norm == "2k_addguide":
                call_tela, ag_windows, plan_note = _plan_2k_addguide_windows(
                    ref_cfg, int(draft_video.shape[2]),
                    (int(draft_video.shape[3]), int(draft_video.shape[4])),
                    megapixels=float(megapixels),
                    auto_vram=bool(auto_vram_windows))
                if plan_note:
                    print("[H3StudioPlanUpsampler] " + plan_note)
                cond, up_latent = _build_2k_addguide_inputs(
                    reg, clip, str(prompt or ""), draft_video, draft_audio,
                    layout, vae, audio_vae, float(megapixels),
                    base_video=("" if de_rope else base_video), windows=ag_windows)
                lay_out = layout
            else:
                up_latent = _upscale_2k_latent(lat)
                cond = reg["TelaH3JointConditioning"]().build(layout, clip=clip, prompt=str(prompt or ""))[0]
                lay_out = layout
            masked = reg["TelaH3JointAudioMask"]().mask(up_latent, float(audio_denoise))[0]
            sampled = tela_support.sample(
                reg, call_tela, cond, masked, denoise=float(denoise),
                seed=int(seed) + idx, steps=int(steps),
                sampler_name=str(sampler_name), scheduler=str(scheduler),
                sigmas=eff_sigmas, video_shift=float(video_shift),
                audio_shift=float(audio_shift), preview=preview)
            return sampled, lay_out

        def _core_addguide_window_conds(draft_video, draft_audio, layout, windows,
                                        total_frames, draft_hw, th, tw):
            prompt_s = str(prompt or "")
            tokens = clip.tokenize(prompt_s, minimax_ref_items=[])
            enc = clip.encode_from_tokens_scheduled(tokens)
            if not enc and not prompt_s.strip():
                tokens = clip.tokenize(" ", minimax_ref_items=[])
                enc = clip.encode_from_tokens_scheduled(tokens)
            if not enc:
                raise ValueError("H3StudioPlanUpsampler: text encoder returned no conditioning for the prompt.")
            text, meta = enc[0]
            base_meta = dict(meta) if isinstance(meta, dict) else {}
            _release_stage_models()
            base_abs = _addguide_base_video_path("" if de_rope else base_video,
                                                 layout, total_frames)
            add_cls = reg["MiniMaxH3AddGuide"]
            out = []
            for wi, (s, l) in enumerate(windows):
                f0 = _fit_frame_at_latent(int(s))
                f1 = _fit_frame_at_latent(int(s) + int(l))
                win_frames = max(0, f1 - f0)
                a0, a1 = _core_audio_bounds(s, l, draft_video.shape[2], draft_audio.shape[-1])
                win_vid = torch.zeros((int(draft_video.shape[0]), int(draft_video.shape[1]),
                                       int(l), int(th), int(tw)),
                                      dtype=draft_video.dtype, device=draft_video.device)
                win_lat = {"samples": comfy.nested_tensor.NestedTensor(
                    (win_vid, draft_audio[..., a0:a1]))}
                cond_w = [[text, dict(base_meta)]]
                for st, nf, _ls, steps_local in _addguide_guide_chunks(win_frames):
                    frames = None
                    if base_abs:
                        try:
                            frames = _read_video_frame_range(base_abs, f0 + int(st), int(nf))
                        except Exception:
                            frames = None
                    if frames is None:
                        gstart = f0 + int(st)
                        lat_start = None
                        if gstart % 17 == 0:
                            lat_start = (gstart // 17) * 5
                        else:
                            for kk in range(int(draft_video.shape[2]) + 1):
                                if _fit_frame_at_latent(kk) == gstart:
                                    lat_start = kk
                                    break
                        if lat_start is None:
                            raise ValueError("PlanUpsampler: guide frame start %d is off the H3 grid" % gstart)
                        frames = _decode_latent_chunk_frames(
                            vae, draft_video, int(lat_start), int(steps_local))
                        if int(frames.shape[0]) < int(nf):
                            raise ValueError("PlanUpsampler: draft decode gave %d frame(s), need %d"
                                             % (int(frames.shape[0]), int(nf)))
                        frames = frames[:int(nf)]
                    res = add_cls.execute(cond_w, win_lat, int(st), vae=vae,
                                          audio_vae=audio_vae,
                                          image=frames.detach().cpu().float(), audio=None)
                    cond_w = getattr(res, "args", res)[0]
                out.append(cond_w)
            _release_stage_models()
            return out

        def _core_sampling(lat, layout, idx, draft_video, draft_audio, draft_hw):
            nonlocal base_video
            fake_cfg = {"options": [], "context_windows": {
                "type": "obvpm", "window_seconds": 5.0, "overlap_seconds": 1.25}}
            smp_seed = int(seed) + int(idx)
            try:
                smp = sampler.normalize(smp_seed, steps, cfg, sampler_name, scheduler, sigmas)
            except Exception as exc:
                raise ValueError("H3StudioPlanUpsampler core sampling: %s" % exc)
            if mode_norm == "2k_ic":
                _cfg, windows, _note = _plan_2k_ic_windows(
                    fake_cfg, draft_hw, layout, megapixels=float(megapixels),
                    auto_vram=bool(auto_vram_windows))
                res = reg["TelaH3RefinerEncode"]().execute(
                    latent=lat, layout=layout, upscale_model=upscale_model,
                    megapixels=float(megapixels), debug=False, mods=None,
                    clip=clip, video_vae=vae, prompt=str(prompt or ""),
                    presentation_video=presentation_video, cond_windows=windows)
                res_args = getattr(res, "args", res)
                cond = res_args[0]
                up_latent = res_args[1]
                table = cond[0][1].get("obvpm_h3_joint") if cond and isinstance(cond[0], (list, tuple)) and len(cond[0]) > 1 else {}
                win_list = table.get("windows") if isinstance(table, dict) else None
                if win_list:
                    windows = [(int(w[0]), int(w[1])) for w in win_list]
                conds = table.get("conds") if isinstance(table, dict) else None
                def _cond_ic(wi, s, l):
                    if conds and wi < len(conds):
                        return conds[wi]
                    return cond
                masked = reg["TelaH3JointAudioMask"]().mask(up_latent, float(audio_denoise))[0]
                packed = _core_sample_windows(reg, model, masked, windows, _cond_ic, smp,
                                              smp_seed, denoise)
                return packed, layout
            if mode_norm == "2k_addguide":
                th, tw = _fit_target_latent_hw(draft_hw, float(megapixels))
                _cfg, windows, _note = _plan_2k_addguide_windows(
                    fake_cfg, int(draft_video.shape[2]), draft_hw,
                    megapixels=float(megapixels),
                    auto_vram=bool(auto_vram_windows))
                total_frames = _fit_frame_at_latent(int(draft_video.shape[2]))
                win_conds = _core_addguide_window_conds(
                    draft_video, draft_audio, layout, windows, total_frames,
                    draft_hw, th, tw)
                target_video = torch.zeros(
                    (int(draft_video.shape[0]), int(draft_video.shape[1]),
                     int(draft_video.shape[2]), int(th), int(tw)),
                    dtype=draft_video.dtype, device=draft_video.device)
                target_lat = {"samples": comfy.nested_tensor.NestedTensor(
                    (target_video, draft_audio))}
                masked = reg["TelaH3JointAudioMask"]().mask(target_lat, float(audio_denoise))[0]
                def _cond_ag(wi, s, l):
                    return win_conds[wi]
                packed = _core_sample_windows(reg, model, masked, windows, _cond_ag, smp,
                                              smp_seed, denoise)
                return packed, layout
            # plain 2k core
            _cfg, windows, _note = _plan_2k_ic_windows(
                fake_cfg, draft_hw, layout, megapixels=float(megapixels),
                auto_vram=bool(auto_vram_windows))
            up_latent = _upscale_2k_latent(lat)
            cond = reg["TelaH3JointConditioning"]().build(
                layout, clip=clip, prompt=str(prompt or ""))[0]
            table = cond[0][1].get("obvpm_h3_joint") if cond and isinstance(cond[0], (list, tuple)) and len(cond[0]) > 1 else {}
            conds = table.get("conds") if isinstance(table, dict) else None
            owners = table.get("owners") if isinstance(table, dict) else None
            total_steps = int(draft_video.shape[2])
            def _cond_2k(wi, s, l):
                if conds:
                    o = 0
                    if owners and 0 <= s < len(owners):
                        try:
                            o = int(owners[s])
                        except Exception:
                            o = 0
                    return conds[max(0, min(o, len(conds) - 1))]
                return cond
            masked = reg["TelaH3JointAudioMask"]().mask(up_latent, float(audio_denoise))[0]
            packed = _core_sample_windows(reg, model, masked, windows, _cond_2k, smp,
                                          smp_seed, denoise)
            return packed, layout

        eff_sigmas = sigmas
        presentation_video = None
        if mode_norm == "2k_ic" and not de_rope and len(joint_latents) == 1:
            bv = str(base_video or "").strip()
            if bv and "\n" not in bv:
                presentation_video = bv
        out_lines = []
        out_meta = []
        for idx, (lat, layout) in enumerate(zip(joint_latents, layouts)):
            draft_video, draft_audio = _unpack(lat)
            if draft_audio is None:
                raise ValueError("H3StudioPlanUpsampler: joint AV latent has no audio stream.")
            draft_hw = (int(draft_video.shape[3]), int(draft_video.shape[4]))
            derope_info = None
            original_audio = None
            lat_sample = lat
            layout_sample = layout
            video_sample = draft_video
            audio_sample = draft_audio
            if de_rope:
                world_steps = int(draft_video.shape[2])
                world_frames = _fit_frame_at_latent(world_steps)
                holds, dinfo = derope.derive_holds(draft_video)
                if len(holds) != world_frames:
                    raise RuntimeError(
                        "H3StudioPlanUpsampler: de-rope hold map covers %d frame(s), "
                        "latent has %d" % (len(holds), world_frames))
                dil_video = derope.dilate_video(draft_video, holds)
                dil_audio = derope.stretch_audio(draft_audio, holds)
                lat_sample = {"samples": comfy.nested_tensor.NestedTensor((dil_video, dil_audio))}
                layout_sample = derope.dilate_layout(layout, holds, world_steps=world_steps)
                video_sample = dil_video
                audio_sample = dil_audio
                keep = layout.get("keep_frames") if isinstance(layout, dict) else None
                if keep is not None and len(keep) == 2:
                    klo = max(0, min(world_frames, int(keep[0])))
                    khi = max(klo, min(world_frames, int(keep[1])))
                else:
                    klo, khi = 0, world_frames
                if khi <= klo:
                    klo, khi = 0, world_frames
                derope_info = {"holds": holds, "world_frames": world_frames,
                               "keep_frames": [int(klo), int(khi)]}
                audio_dec = reg.get("VAEDecodeAudio")
                if audio_dec is None:
                    raise RuntimeError(
                        "H3StudioPlanUpsampler: de-rope needs VAEDecodeAudio to keep the original soundtrack.")
                try:
                    aw = audio_dec().execute(vae=audio_vae, samples={"samples": draft_audio})[0]
                except Exception as exc:
                    raise RuntimeError(
                        "H3StudioPlanUpsampler: de-rope original-audio decode failed: %s" % exc)
                original_audio = aw
                print("[H3StudioPlanUpsampler] de-rope: %d world frame(s) -> %d dilated frame(s) "
                      "(%d latent steps, max hold x%d)"
                      % (world_frames, int(sum(holds)), int(dil_video.shape[2]),
                         int(max(holds) if holds else 1)))
            if use_tela:
                sampled, lay_out = _tela_sampling(
                    tela, draft_hw, layout_sample, lat_sample, idx,
                    video_sample, audio_sample)
            else:
                sampled, lay_out = _core_sampling(
                    lat_sample, layout_sample, idx, video_sample, audio_sample, draft_hw)
            rel, smeta = _save_segment(sampled, lay_out, idx,
                                       derope_info=derope_info,
                                       original_audio=original_audio)
            out_lines.append(rel)
            out_meta.append({"latent": rel, "frames": smeta.get("play_frames"),
                             "raw_frames": smeta.get("raw_frames"),
                             "play_start": smeta.get("play_start", 0)})
        summary = {
            "kind": "h3studio_upscale", "skipped": False, "mode": mode_norm,
            "backend": "tela" if use_tela else "core",
            "megapixels": float(megapixels), "segments": len(out_lines),
            "sequence": str(sequence), "output_sequence": "\n".join(out_lines),
            "latents": out_meta, "de_rope": bool(de_rope),
            "base_video": str(base_video or ""),
            "project_name": project_base, "project_index": project_index,
            "base_folder": upscale_folder, "filename_prefix": upscale_prefix,
        }
        print("[H3StudioPlanUpsampler] %s refine (%s): %d segment(s) -> %d bundle(s)"
              % (mode_norm, "tela" if use_tela else "core", len(out_lines), len(out_lines)))
        return ("\n".join(out_lines), len(out_lines),
                json.dumps(summary, ensure_ascii=False))


def _plan_settings(width, height, audio_mode, project_name,
                   overlap_frames=39, project_index=1):
    idx = max(1, int(project_index or 1))
    layout = project_store.project_layout(project_name or "project")
    base = layout["base_folder"]
    settings = {
        "width": _align_dim(width, 1280),
        "height": _align_dim(height, 720),
        "audio_mode": "resample" if str(audio_mode) == "resample" else "exact",
        "project_name": base,
        "project_index": idx,
        "base_folder": base,
        "final_filename": "final_%03d" % idx,
        "upscale_final_filename": "refined_final_%03d" % idx,
        "overlap_frames": max(0, min(39, int(overlap_frames if overlap_frames is not None else 39))),
    }
    settings.update(layout)
    settings["base_folder"] = base
    settings["project_index"] = idx
    settings["project_name"] = base
    return settings


def _output_slot(settings, slot):
    """Resolve a named output slot from plan settings -> (folder, prefix/name)."""
    s = settings if isinstance(settings, dict) else {}
    base = project_store.norm_base_folder(s.get("base_folder") or "project") or "project"
    layout = project_store.project_layout(base)
    slot = str(slot or "final").strip().lower()
    if slot == "base":
        return str(s.get("stage_one_latents_folder") or layout["stage_one_latents_folder"]), STAGE1_PREFIX
    if slot == "upscale":
        return str(s.get("stage_two_latents_folder") or layout["stage_two_latents_folder"]), STAGE2_PREFIX
    if slot == "upscale_final":
        return base, str(s.get("upscale_final_filename") or "refined_final")
    return base, str(s.get("final_filename") or "final")


class H3StudioControlNetLoader:
    """Load a MiniMax H3 Fun ControlNet patch together with the 3 sampler settings.

    Returns a MODEL_PATCH wrapper carrying (patch, checkpoint path, strength,
    start_percent, end_percent).  H3StudioPlanSampler and TelaH3Sampler read the
    schedule from this wrapper instead of exposing three widgets on the sampler.
    """

    CATEGORY = "H3 Studio/Model"
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL_PATCH",)
    RETURN_NAMES = ("model_patch",)
    RETURN_TOOLTIPS = (
        "ControlNet model patch with embedded strength / start_percent / end_percent.",)

    @classmethod
    def INPUT_TYPES(cls):
        try:
            import folder_paths
            names = list(folder_paths.get_filename_list("model_patches"))
        except Exception:
            names = []
        return {
            "required": {
                "name": (names, {"tooltip": "MiniMax H3 Fun ControlNet checkpoint from models/model_patches."}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01,
                    "tooltip": "ControlNet strength (0 = off)."}),
                "start_percent": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_percent": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
            },
        }

    def load(self, name, strength=1.0, start_percent=0.0, end_percent=1.0):
        if float(start_percent) > float(end_percent):
            raise ValueError("H3StudioControlNetLoader: start_percent must be <= end_percent.")
        try:
            import folder_paths
            path = folder_paths.get_full_path_or_raise("model_patches", name)
        except Exception:
            path = str(name or "")
        reg = _registry()
        loader_cls = reg.get("ModelPatchLoader")
        if loader_cls is None:
            raise RuntimeError("H3StudioControlNetLoader: core ModelPatchLoader is not available.")
        res = loader_cls().load_model_patch(name)
        res_args = getattr(res, "args", res)
        patch = res_args[0] if isinstance(res_args, (list, tuple)) else res
        return (ControlNetPatch(patch, path=path, name=str(name),
                                strength=float(strength),
                                start_percent=float(start_percent),
                                end_percent=float(end_percent)),)


class ControlNetPatch:
    """MODEL_PATCH wrapper: core patch + H3 Studio ControlNet scheduling."""

    __h3studio_controlnet__ = True

    def __init__(self, patch, path="", name="", strength=1.0,
                 start_percent=0.0, end_percent=1.0):
        self.patch = patch
        self.path = str(path or "")
        self.name = str(name or "")
        self.strength = float(strength)
        self.start_percent = float(start_percent)
        self.end_percent = float(end_percent)
        self.model = getattr(patch, "model", patch)
        self.model_path = self.path

    def __getattr__(self, item):
        # Transparent fallback for helpers/loaders that inspect the core patch.
        return getattr(object.__getattribute__(self, "patch"), item)


def _unwrap_control_patch(model_patch):
    """(inner_patch, strength, start_percent, end_percent) from wrapper or raw patch."""
    if model_patch is not None and getattr(model_patch, "__h3studio_controlnet__", False):
        return (getattr(model_patch, "patch", model_patch),
                float(getattr(model_patch, "strength", 1.0)),
                float(getattr(model_patch, "start_percent", 0.0)),
                float(getattr(model_patch, "end_percent", 1.0)))
    return model_patch, None, None, None


class H3StudioGroupMute:
    """Mute every node in the visual Frame this node sits in while `mute` is true.

    Browser-side, like obvpm's Mute Group If: the controller has no outputs
    and never runs; its JS sets frame nodes to Never (2) before the prompt is
    built and restores only nodes it muted. Wire `mute` from a pre-run value
    (for the Studio editor: H3StudioTimeline's `upscale` boolean output).
    """

    CATEGORY = "H3 Studio/Timeline"
    FUNCTION = "noop"
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mute": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Mute the Frame this node sits in while true."
                }),
                "invert": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Mute while `mute` is false instead."
                }),
            },
        }

    def noop(self, **_):
        return ()


class H3StudioTimeline(H3StudioMonolith):
    """Timeline editor/planner only: timeline state -> conditional task plan.

    No model / clip / VAE / ControlNet / sampling inputs: all execution work
    lives in downstream nodes (H3StudioPlanConditioning and
    H3StudioPlanSampler / TelaEngine sampler).
    """

    CATEGORY = "H3 Studio/Timeline"
    FUNCTION = "plan"
    OUTPUT_NODE = True
    RETURN_TYPES = ("H3_PLAN", "STRING", "BOOLEAN")
    RETURN_NAMES = ("plan", "plan_json", "upscale")
    RETURN_TOOLTIPS = (
        "Conditional task plan (timeline state + exact plan tasks + settings).",
        "Readable JSON preview of the plan.",
        "True while the editor's Upscale button is ON; wire to H3StudioGroupMute inside the Stage 2 frame.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Every queue execution is a new project version (project_NNN.json /
        # final_NNN.mp4 / refined_final_NNN.mp4 share this NNN).
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "timeline_data": ("STRING", {
                    "default": "{}", "multiline": True,
                    "tooltip": "Timeline state JSON owned by the H3 Timeline widget."}),
                "width": ("INT", {"default": 1280, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 720, "min": 32, "max": 4096, "step": 32}),
                "project_name": ("STRING", {
                    "default": "project",
                    "tooltip": "Project name = output/<Project_name> base folder. "
                               "refs/, stage_one/, stage_two/ and numbered project/final files are auto-created."}),
                "overlap_frames": ("INT", {
                    "default": 39, "min": 0, "max": 39, "step": 1,
                    "tooltip": "Global extend/prepend overlap in frames (default 39, masked-pin context window)."}),
            },
            "optional": {},
        }

    def plan(self, timeline_data, width=1280, height=720,
             project_name="project", overlap_frames=39):
        state = um.normalize_state(timeline_data)
        project = project_store.norm_base_folder(project_name) or "project"
        project_index = project_store.next_project_index(project)
        project_store.ensure_project_layout(project)
        settings = _plan_settings(width, height,
                                  state.get("audio_mode", "exact"),
                                  project, overlap_frames=overlap_frames,
                                  project_index=project_index)
        tasks = um.plan_timeline_tasks(
            state, overlap_frames=settings["overlap_frames"])
        plan = {
            "version": 1,
            "kind": "h3studio_plan",
            "state": state,
            "tasks": tasks,
            "settings": settings,
        }
        preview = {
            "version": 1,
            "kind": "h3studio_plan",
            "duration_frames": int(state.get("duration_frames") or 0),
            "tasks": [_task_public(t) for t in tasks],
            "settings": settings,
        }
        upscale_on = bool(str((state.get("upscale") or {}).get("mode") or "").strip())
        return (plan, json.dumps(preview, ensure_ascii=False, default=str), upscale_on)


class H3StudioPlanConditioning(H3StudioMonolith):
    """Condition the timeline plan: refs/IC guides/audio/latents/masks.

    Tela joint planner/conditioning helper.  Produces an
    H3_PREP object consumed by H3StudioPlanSampler (which feeds TelaEngine or
    the core sampler).  It never touches model patches or sampling settings.
    """

    CATEGORY = "H3 Studio/Timeline"
    FUNCTION = "prepare"
    RETURN_TYPES = ("H3_PREP",)
    RETURN_NAMES = ("prepared",)
    RETURN_TOOLTIPS = ("Prepared timeline tasks (latents, conditionings, masks, guides).",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": ("H3_PLAN", {
                    "tooltip": "Conditional plan from H3StudioTimeline."}),
                "clip": ("CLIP", {"tooltip": "H3 text encoder (Qwen3-VL MiniMax H3)."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
            },
            "optional": {},
        }

    def prepare(self, plan, clip, vae, audio_vae):
        if isinstance(plan, str):
            plan = json.loads(plan)
        if not isinstance(plan, dict) or plan.get("kind") != "h3studio_plan":
            raise ValueError("H3StudioPlanConditioning: wire the plan output of H3StudioTimeline.")
        if clip is None or vae is None or audio_vae is None:
            raise ValueError("H3StudioPlanConditioning: clip, vae and audio_vae are required.")
        settings = dict(plan.get("settings") or {})
        width = _align_dim(settings.get("width", 1280), 1280)
        height = _align_dim(settings.get("height", 720), 720)
        settings["width"], settings["height"] = width, height
        chunk_seconds = float(settings.get("chunk_seconds", 12.0))
        base_folder = project_store.norm_base_folder(settings.get("base_folder") or "project") or "project"
        layout = project_store.ensure_project_layout(base_folder)
        prep_folder = str(settings.get("stage_one_preps_folder") or layout["stage_one_preps_folder"])
        refs_generated = str(settings.get("refs_generated_folder") or layout["refs_generated_folder"])
        filename_prefix = STAGE1_PREFIX
        crf = int(settings.get("crf", 18))
        state = um.normalize_state(plan.get("state") or {})
        state = refs_store.ingest_media(state, base_folder)
        tasks = json.loads(json.dumps(plan.get("tasks") or [], ensure_ascii=False))
        control_cfg = _control_settings(state)
        if not tasks:
            return ({"version": 1, "kind": "h3studio_prep", "state": state,
                     "tasks": [], "settings": settings, "prepared": {},
                     "vae": vae, "audio_vae": audio_vae},)
        reg = _registry()
        refs = prepare_reference_crops(state, refs_generated)
        ref_map = _load_ref_map(refs)
        ref_bake = reference_bake.bake_images(
            reg, vae, audio_vae, width, height, ref_map) if ref_map else None
        # Per-clip references are built lazily while walking the tasks (only
        # the current prompt's media stays alive); encoding references for
        # every clip up front could hold the whole project in memory.
        media_pid = None
        clip_media = {}
        audio_cache = {}
        waves = ([] if state.get("audio_muted") else
                 um.speaker_voice_waves(state, _audio_loader,
                                        cache=audio_cache)
                 if any(sp.get("voice") for sp in state["speakers"])
                 else [])
        turns = um.diarize_waves(waves) if waves else []
        media_sig = _media_sig(state)
        clips_by_id = {c["id"]: c for c in state["prompts"]}
        prepared = {}
        for task in tasks:
            idx = int(task["index"])
            clip_obj = clips_by_id.get(task["prompt_id"]) or {}
            task_sig = {k: task.get(k) for k in (
                "index", "prompt_id", "prompt_index", "label",
                "chain_kind", "join", "prepend", "start", "end",
                "length", "target_frames", "raw_frames", "latent_frames",
                "pin_frames", "head_trim", "play_start", "play_frames",
                "raw_source_start", "delivered_start", "delivered_length",
                "prepend_start", "prompt", "denoise")}
            prep_sig = {
                "schema": _cache_schema("h3timeline_prep_plan", media_sig),
                "clip": _clip_sig(clip_obj),
                "media": media_sig,
                "width": int(width), "height": int(height),
                "chunk_seconds": float(chunk_seconds),
                "audio_mode": task["audio_mode"],
                "task": task_sig,
                "control": {"in_ref": bool(control_cfg["in_ref"]),
                            "in_latent": bool(control_cfg["in_latent"]),
                            "in_controlnet": bool(control_cfg["in_controlnet"]),
                            "anchor_audio": bool(control_cfg["anchor_audio"])},
            }
            pkey = project_store.stable_hash(prep_sig)
            task["prep_key"] = pkey
            save_name = latent_store.clip_cache_prefix(
                filename_prefix, clip_obj, task["prompt_id"])
            loaded = prep_store.load_prep(prep_folder, save_name, pkey)
            stored = False
            if loaded is not None and isinstance(loaded.get("prep"), dict):
                prep = loaded["prep"]
                prep["index"] = idx
                prep["spec"] = _task_public(task)
                raw_slice = loaded.get("raw_slice")
                delivered_slice = loaded.get("delivered_slice")
                stored = True
            else:
                if task["prompt_id"] != media_pid:
                    media_pid = task["prompt_id"]
                    cur_clip = clips_by_id.get(media_pid)
                    built = _build_clip_media(
                        reg, {"prompts": [cur_clip] if cur_clip else []},
                        vae, audio_vae, width, height, ref_map, ref_bake)
                    clip_media = built.get(media_pid) or {}
                    del built
                media = clip_media
                prep, raw_slice, delivered_slice = self._prepare_task(
                    reg, task, state, clip, vae, audio_vae, width, height,
                    ref_map, ref_bake, media, waves, turns,
                    _audio_loader, audio_cache,
                    in_ref=bool(control_cfg["in_ref"]),
                    in_latent=bool(control_cfg["in_latent"]),
                    anchor_audio=bool(control_cfg["anchor_audio"]))
                try:
                    prep_store.save_prep(
                        prep_folder, save_name, pkey, prep, raw_slice,
                        delivered_slice,
                        extra_meta={"stage": "timeline_plan", "index": idx})
                    # Confirm the cache file actually landed (guards against a
                    # disk/permission failure or a no-op writer stub): only
                    # then may the sampler drop the in-memory prep.
                    stored = os.path.isfile(
                        prep_store.prep_abs_path(prep_folder, save_name))
                except Exception as exc:
                    print("[H3StudioPlanConditioning] prep save skipped: %s" % exc)
                    stored = False
            task["resolved_prompt"] = prep.get("prompt_text", task.get("prompt"))
            if stored:
                # Keep the prepared task on disk and expose only a light
                # reference.  The sampler materializes one chunk at a time;
                # holding every chunk's latents/conditioning in RAM here made
                # long timelines scale memory with the whole project.
                prepared[idx] = {
                    "prep_key": pkey,
                    "base_folder": prep_folder,
                    "save_name": save_name,
                    "index": idx,
                    "lazy": True,
                }
            else:
                prepared[idx] = {
                    "prep": prep,
                    "raw_slice": raw_slice,
                    "delivered_slice": delivered_slice,
                    "prep_key": pkey,
                }
            # Drop the heavy tensors before preparing the next segment.
            prep = raw_slice = delivered_slice = None
            _release_segment_memory()
        clip_media = None
        out = {
            "version": 1,
            "kind": "h3studio_prep",
            "state": state,
            "tasks": tasks,
            "settings": settings,
            "prepared": prepared,
            "vae": vae,
            "audio_vae": audio_vae,
        }
        return (out,)


class H3StudioPlanSampler(H3StudioMonolith):
    """Execute a prepared H3 plan through core or TelaEngine sampling.

    Sampling parameters, model, model_patch (ControlNet), TelaEngine config,
    preview and sampler settings connect here, never to the timeline node.
    """

    CATEGORY = "H3 Studio/Timeline"
    FUNCTION = "sample"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("sequence", "count", "plan")
    RETURN_TOOLTIPS = (
        "Latent bundle sequence for H3DecodeTakes / TelaH3DecodeTakes.",
        "Number of planned tasks in the sequence.",
        "Sampling plan as JSON.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prepared": ("H3_PREP", {
                    "tooltip": "Prepared plan from H3StudioPlanConditioning."}),
                "sampling": ("H3_SAMPLING", {
                    "tooltip": "H3StudioSampling settings (the only source of seed, steps, "
                               "sampler, scheduler, sigmas, denoises and shifts)."}),
            },
            "optional": {
                "model": ("MODEL", {"tooltip": "Core H3 model with LoRAs/model patches."}),
                "model_patch": ("MODEL_PATCH", {
                    "tooltip": "H3StudioControlNetLoader (or legacy ModelPatchLoader) MODEL_PATCH."}),
                "tela": ("TELA_CONFIG", {
                    "tooltip": "TelaEngine config from Tela H3 Load Diffusion / LoRA Stack."}),
                "preview": ("TELA_PREVIEW", {
                    "tooltip": "Optional Tela H3 Preview (unconnected = off)."}),
            },
        }

    def sample(self, prepared, sampling=None,
               model=None, model_patch=None, tela=None, preview=None,
               controlnet_strength=None,
               controlnet_start_percent=None, controlnet_end_percent=None,
               seed=None, steps=None, cfg=None, sampler_name=None,
               scheduler=None, sigmas=None, denoise=None,
               video_shift=None, audio_shift=None):
        import copy
        if not isinstance(prepared, dict) or prepared.get("kind") != "h3studio_prep":
            raise ValueError("H3StudioPlanSampler: wire the prepared output of H3StudioPlanConditioning.")
        state = um.normalize_state(copy.deepcopy(prepared.get("state") or {}))
        tasks = copy.deepcopy(prepared.get("tasks") or [])
        settings = dict(prepared.get("settings") or {})
        prepared_data = dict(prepared.get("prepared") or {})
        vae = prepared.get("vae")
        audio_vae = prepared.get("audio_vae")
        width = _align_dim(settings.get("width", 1280), 1280)
        height = _align_dim(settings.get("height", 720), 720)
        chunk_seconds = float(settings.get("chunk_seconds", 12.0))
        audio_mode = "resample" if str(settings.get("audio_mode")) == "resample" else "exact"
        base_folder = project_store.norm_base_folder(settings.get("base_folder") or "project") or "project"
        layout = project_store.ensure_project_layout(base_folder)
        project_index = int(settings.get("project_index") or 1)
        prep_folder = str(settings.get("stage_one_preps_folder") or layout["stage_one_preps_folder"])
        latent_folder = str(settings.get("stage_one_latents_folder") or layout["stage_one_latents_folder"])
        conds_folder = str(settings.get("stage_one_conds_folder") or layout["stage_one_conds_folder"])
        segment_folder = str(settings.get("stage_one_segments_folder") or layout["stage_one_segments_folder"])
        filename_prefix = STAGE1_PREFIX
        crf = int(settings.get("crf", 18))

        if isinstance(sampling, dict):
            if sampling.get("seed") is not None:
                seed = sampling["seed"]
            if sampling.get("steps") is not None:
                steps = sampling["steps"]
            if sampling.get("cfg") is not None:
                cfg = sampling["cfg"]
            if sampling.get("sampler_name"):
                sampler_name = sampling["sampler_name"]
            if sampling.get("scheduler"):
                scheduler = sampling["scheduler"]
            if "sigmas" in sampling:
                sigmas = sampling["sigmas"]
            if sampling.get("denoise") is not None:
                denoise = sampling["denoise"]
            if sampling.get("video_shift") is not None:
                video_shift = sampling["video_shift"]
            if sampling.get("audio_shift") is not None:
                audio_shift = sampling["audio_shift"]
        elif any(v is None for v in (seed, steps, sampler_name, scheduler, denoise)):
            raise ValueError(
                "H3StudioPlanSampler: connect the H3StudioSampling node to the required "
                "`sampling` input (seed, steps, sampler_name, scheduler, sigmas, denoising, shifts).")
        seed = int(0 if seed is None else seed)
        steps = int(20 if steps is None else steps)
        cfg = float(1.0 if cfg is None else cfg)
        sampler_name = str(sampler_name or "euler")
        scheduler = str(scheduler or "simple")
        sigmas = "" if sigmas is None else str(sigmas)
        denoise = 0.85 if denoise is None else float(denoise)
        video_shift = 12.0 if video_shift is None else float(video_shift)
        audio_shift = 3.0 if audio_shift is None else float(audio_shift)
        patch_inner, patch_strength, patch_start, patch_end = _unwrap_control_patch(model_patch)
        if patch_strength is not None:
            controlnet_strength = patch_strength
            controlnet_start_percent = patch_start
            controlnet_end_percent = patch_end
        if tela is not None:
            smp = tela_support.normalize(seed, steps, cfg, sampler_name,
                                         scheduler, sigmas)
        else:
            smp = sampler.normalize(seed, steps, cfg, sampler_name,
                                    scheduler, sigmas)
        denoise = max(0.0, min(1.0, float(denoise)))

        if not tasks:
            return ("", 0, json.dumps({"latent_only": True, "tasks": []}))
        if model is None and tela is None:
            raise ValueError(
                "H3StudioPlanSampler: wire MODEL (core) or TELA_CONFIG (TelaEngine) to sample the prepared plan.")
        if vae is None or audio_vae is None:
            raise ValueError(
                "H3StudioPlanSampler: the prepared plan has no vae/audio_vae; re-run H3StudioPlanConditioning.")

        reg = _registry()
        active_by_pid = _project_active_takes(base_folder)
        base_control = _control_settings(state)
        control_cfg = {
            "strength": max(0.0, min(10.0, float(controlnet_strength if controlnet_strength is not None else 1.0))),
            "start_percent": max(0.0, min(1.0, float(controlnet_start_percent if controlnet_start_percent is not None else 0.0))),
            "end_percent": max(0.0, min(1.0, float(controlnet_end_percent if controlnet_end_percent is not None else 1.0))),
            "mode": base_control["mode"],
            "in_ref": base_control["in_ref"],
            "in_latent": base_control["in_latent"],
            "in_controlnet": base_control["in_controlnet"],
            "anchor_audio": bool(base_control["anchor_audio"]),
        }
        control_inputs = model_patch is not None
        if control_inputs and control_cfg["start_percent"] > control_cfg["end_percent"]:
            raise ValueError(
                "H3StudioPlanSampler: controlnet_start_percent (%.3f) must be <= controlnet_end_percent (%.3f)." % (
                    control_cfg["start_percent"], control_cfg["end_percent"]))
        control_active = bool(control_inputs and control_cfg["strength"] > 0.0
                              and control_cfg["in_controlnet"])
        if (control_cfg["in_controlnet"]
                and not control_cfg["in_ref"] and not control_cfg["in_latent"]
                and not control_active):
            raise ValueError(
                "H3StudioPlanSampler: IC Video is routed only to in_controlnet, "
                "but model_patch is not connected (or controlnet strength is 0). "
                "Connect a MiniMax H3 Fun ControlNet MODEL_PATCH with strength > 0, "
                "or also enable in_ref / in_latent.")
        if control_active and (state.get("ic_video_off") or not state.get("ic_video")):
            raise ValueError(
                "H3StudioPlanSampler: Fun ControlNet uses the timeline IC Video track as its control source, "
                "but the IC Video track is empty or disabled.")
        control_sig = None
        tela_control_cfg = None
        if control_inputs:
            if tela is not None:
                if not _is_minimax_h3_fun_control_patch(patch_inner):
                    raise RuntimeError(
                        "H3StudioPlanSampler: Tela ControlNet expects a MiniMax H3 Fun ControlNet "
                        "model_patch loaded with ModelPatchLoader.")
                ctl_path = _model_patch_path(model_patch)
                if not ctl_path:
                    raise RuntimeError(
                        "H3StudioPlanSampler: cannot resolve the ControlNet source file path from model_patch.")
                tela_control_cfg = {
                    "path": str(ctl_path),
                    "strength": float(control_cfg["strength"]),
                    "start_percent": float(control_cfg["start_percent"]),
                    "end_percent": float(control_cfg["end_percent"]),
                }
            else:
                if reg.get("MiniMaxH3FunControlNetApply") is None:
                    raise RuntimeError(
                        "H3StudioPlanSampler: core node MiniMaxH3FunControlNetApply is not available.")
            control_sig = {
                "strength": float(control_cfg["strength"]),
                "start_percent": float(control_cfg["start_percent"]),
                "end_percent": float(control_cfg["end_percent"]),
                "mode": control_cfg["mode"],
                "in_ref": bool(control_cfg["in_ref"]),
                "in_latent": bool(control_cfg["in_latent"]),
                "in_controlnet": bool(control_cfg["in_controlnet"]),
                "anchor_audio": bool(control_cfg["anchor_audio"]),
                "video": {"source": "ic_video"},
                "patch": _model_patch_signature(patch_inner),
            }
            if tela_control_cfg is not None:
                control_sig["path"] = tela_control_cfg["path"]

        lines = []
        count = 0
        cached = {}
        generated_set = set()
        error_map = {}
        media_sig = _media_sig(state)
        clips_by_id = {c["id"]: c for c in state["prompts"]}
        run = state.get("run") or {}
        run_mode = str(run.get("mode") or "all")
        run_ids = set(run.get("ids") or [])
        run_nonce = str(run.get("nonce") or "")
        if run_mode not in ("all", "selected", "regenerate"):
            run_mode = "all"
        if run_mode in ("selected", "regenerate") and not run_ids:
            run_mode = "all"
        regen_force = set()
        if run_mode == "regenerate":
            for task in tasks:
                if task["prompt_id"] in run_ids:
                    regen_force.add(int(task["index"]))
        nonce_offset = _nonce_seed_offset(run_nonce)
        for task in tasks:
            idx = int(task["index"])
            cid = task["chain_id"]
            clip_obj = clips_by_id.get(task["prompt_id"]) or {}
            forced_regen = idx in regen_force
            seed_offset = nonce_offset if forced_regen else 0
            task["seed_offset"] = seed_offset
            task_denoise = max(0.0, min(1.0,
                float(task["denoise"])
                if task.get("denoise") is not None else float(denoise)))
            task["_eff_denoise"] = task_denoise
            task_sig = {k: task.get(k) for k in (
                "index", "prompt_id", "prompt_index", "label",
                "chain_kind", "join", "prepend", "start", "end",
                "length", "target_frames", "raw_frames", "latent_frames",
                "pin_frames", "head_trim", "play_start", "play_frames",
                "raw_source_start", "delivered_start", "delivered_length",
                "prepend_start", "prompt", "denoise")}
            sig = {
                "schema": _cache_schema("h3timeline_latent_cache", media_sig),
                "clip": _clip_sig(clip_obj),
                "media": media_sig,
                "width": int(width), "height": int(height),
                "chunk_seconds": float(chunk_seconds),
                "audio_mode": task["audio_mode"],
                "denoise": task_denoise,
                "smp": smp, "tela": tela is not None,
                "task": task_sig,
            }
            if control_sig is not None:
                sig["control"] = control_sig
            fp = project_store.stable_hash(sig)
            task["fingerprint"] = fp
            rel, meta = _active_take_for_task(
                base_folder, task, filename_prefix, active_by_pid)
            task["latent_rel"] = rel
            task["width"] = int(width)
            task["height"] = int(height)
            task["_meta"] = meta
            bundle_ok = bool(meta) and _bundle_matches_task(meta, task)
            # Sticky generated takes: reuse any existing bundle regardless of
            # changes to prompt/media/sampling/model/ControlNet settings.
            if run_mode == "regenerate":
                want = forced_regen or not bundle_ok
            else:
                want = not bundle_ok
            task["_want_sample"] = bool(want)
        # Only the same prompt clip's own continuation chunks follow a sampled
        # task; downstream extend segments stay cached unless explicitly
        # regenerated (cuts never trigger resampling of any other take).
        prev_task = None
        for task in tasks:
            idx = int(task["index"])
            want = task.pop("_want_sample", False)
            if (not want and task["chain_kind"] == "extend"
                    and prev_task is not None
                    and prev_task.get("cached") is False
                    and prev_task["chain_id"] == task["chain_id"]
                    and prev_task["prompt_id"] == task["prompt_id"]):
                want = True
            task["cached"] = not want
            if task["cached"]:
                cached[idx] = task["latent_rel"]
            prev_task = task

        upscale_req = str((state.get("upscale") or {}).get("mode") or "").strip().lower()
        if upscale_req:
            missing_tasks = [str(t["index"]) for t in tasks if not t.get("cached")]
            if missing_tasks:
                raise ValueError(
                    "H3StudioPlanSampler: upscale needs all base takes already generated; "
                    "missing task(s): %s. Generate the base timeline first."
                    % ", ".join(missing_tasks))
            run_mode = "all"

        clips_manifest = []
        for pclip in state["prompts"]:
            idxs = [t["index"] for t in tasks if t["prompt_id"] == pclip["id"]]
            clips_manifest.append({
                "id": pclip["id"], "label": pclip["label"],
                "kind": "prompt", "start": pclip["start"],
                "end": pclip["end"], "length": pclip["length"],
                "join": pclip.get("join", "cut"),
                "prepend": bool(pclip.get("prepend")), "chunks": idxs,
                "refs": len(pclip.get("refs") or []),
                "refmods": len(pclip.get("refmods") or []),
            })
        settings_snapshot = {
            "width": int(width), "height": int(height),
            "audio_mode": audio_mode, "denoise": float(denoise),
            "base_folder": str(base_folder), "project_name": str(base_folder),
            "project_index": int(project_index),
            "crf": int(crf), "tela": tela is not None,
            **{k: smp.get(k) for k in ("seed", "steps", "cfg",
                                       "sampler_name", "scheduler", "sigmas")},
        }
        if control_active:
            settings_snapshot["controlnet"] = {
                "enabled": True,
                "strength": float(control_cfg["strength"]),
                "start_percent": float(control_cfg["start_percent"]),
                "end_percent": float(control_cfg["end_percent"]),
                "mode": control_cfg["mode"],
                "in_ref": bool(control_cfg["in_ref"]),
                "in_latent": bool(control_cfg["in_latent"]),
                "in_controlnet": bool(control_cfg["in_controlnet"]),
                "anchor_audio": bool(control_cfg["anchor_audio"]),
                "source": "ic_video",
            }
        run_id = project_store.new_run_id()

        def flush_project(status="running", error=None):
            records = []
            for task in tasks:
                idx = int(task["index"])
                extra = {
                    "kind": "timeline",
                    "prompt_id": task["prompt_id"],
                    "prompt_index": task["prompt_index"],
                    "start": task["start"], "end": task["end"],
                    "length": task["length"],
                    "chain_kind": task["chain_kind"],
                    "join": task["join"],
                    "target_frames": task["target_frames"],
                    "raw_frames": task["raw_frames"],
                    "play_start": task["play_start"],
                    "play_frames": task["play_frames"],
                    "pin_frames": task["pin_frames"],
                    "fingerprint": task.get("fingerprint"),
                }
                records.append(project_store.inspect_chunk(
                    idx, task["latent_rel"], meta=task.get("_meta"),
                    cached=(idx in cached),
                    generated=(idx in generated_set),
                    error=error_map.get(idx), extra=extra))
            last_run = {
                "run_id": run_id, "status": status,
                "cached_chunks": len(cached),
                "generated_chunks": len(generated_set),
                "error_chunks": len(error_map),
                "error": str(error) if error else None,
            }
            proj = project_store.make_project(
                "timeline", base_folder, state, settings_snapshot,
                records, clips=clips_manifest, last_run=last_run,
                project_index=project_index)
            try:
                project_store.save_project(base_folder, proj, project_index=project_index)
            except Exception as exc:
                print("[H3StudioPlanSampler] project save skipped: %s" % exc)
            return proj

        flush_project("running")

        def materialize_entry(ent, idx):
            """Load one prepared chunk from disk (or use an inline legacy prep).

            H3StudioPlanConditioning keeps prepared chunks in the stage_one
            _preps folder and returns only light references, so each sampler
            iteration materializes one segment, samples it, saves the latent
            bundle and releases it before touching the next segment.
            """
            if isinstance(ent, dict) and isinstance(ent.get("prep"), dict):
                data = {
                    "prep": ent.get("prep"),
                    "raw_slice": ent.get("raw_slice"),
                    "delivered_slice": ent.get("delivered_slice"),
                    "prep_key": ent.get("prep_key"),
                }
            elif isinstance(ent, dict) and ent.get("save_name"):
                loaded = prep_store.load_prep(
                    ent.get("base_folder", prep_folder),
                    ent.get("save_name"), ent.get("prep_key"))
                if loaded is None or not isinstance(loaded.get("prep"), dict):
                    raise ValueError(
                        "H3StudioPlanSampler: prepared chunk %d is missing from the "
                        "stage_one/_preps cache; re-run H3StudioPlanConditioning." % idx)
                data = {
                    "prep": loaded.get("prep"),
                    "raw_slice": loaded.get("raw_slice"),
                    "delivered_slice": loaded.get("delivered_slice"),
                    "prep_key": ent.get("prep_key"),
                }
            else:
                raise ValueError(
                    "H3StudioPlanSampler: no prepared data for task %d; re-run H3StudioPlanConditioning." % idx)
            if tela is not None:
                # Tela request synthesis expects CPU tensors; convert only the
                # one segment being sampled (never the whole timeline at once).
                data["prep"] = latent_store.to_cpu_tree(data.get("prep"))
                data["raw_slice"] = latent_store.to_cpu_tree(data.get("raw_slice"))
                data["delivered_slice"] = latent_store.to_cpu_tree(data.get("delivered_slice"))
            return data

        ctx = (tela_support.batch_session(reg) if tela is not None
               else nullcontext())
        prev_by_chain = {}
        try:
            with ctx:
                for pos, task in enumerate(tasks):
                    idx = int(task["index"])
                    cid = task["chain_id"]
                    rel = task["latent_rel"]
                    nxt = tasks[pos + 1] if pos + 1 < len(tasks) else None
                    next_needs_prev = bool(
                        nxt is not None and nxt["chain_id"] == cid
                        and nxt["chain_kind"] == "extend"
                        and not nxt.get("cached"))
                    if task["cached"]:
                        prepared_data.pop(idx, None)
                        if next_needs_prev:
                            b = latent_store.load_bundle(rel, reg=reg)
                            bm = b.get("meta") or {}
                            prev_by_chain[cid] = latent_store.make_prev_mctx(
                                reg, b["video"], b["audio"],
                                bm.get("pins") or [], bm.get("token"))
                        else:
                            prev_by_chain.pop(cid, None)
                        lines.append(rel)
                        count += 1
                        continue
                    if task["chain_kind"] == "root":
                        prev_by_chain[cid] = None
                    prev_mctx = prev_by_chain.get(cid)
                    ent = prepared_data.pop(idx, None)
                    if ent is None:
                        raise ValueError(
                            "H3StudioPlanSampler: no prepared data for task %d; re-run H3StudioPlanConditioning." % idx)
                    ent = materialize_entry(ent, idx)
                    prep = ent["prep"]
                    raw_slice = ent.get("raw_slice")
                    delivered_slice = ent.get("delivered_slice")
                    task_model = model
                    tela_control = None
                    ctl_latent = None
                    control_frames = None
                    next_mctx = None
                    try:
                        control_frames_n = 0
                        if control_active:
                            # Preprocess only this segment's control signal;
                            # never keep every segment's control frames/latents
                            # in RAM/VRAM at once.
                            control_frames = _task_control_frames(
                                state, task, None, width, height)
                            control_frames = _preprocess_control_frames(
                                control_frames, control_cfg["mode"])
                            control_frames_n = int(control_frames.shape[0])
                            if tela is not None:
                                ctl_latent = _tela_control_latent(
                                    vae, control_frames, prep, width, height)
                                tela_control = {
                                    "latent": ctl_latent,
                                    "settings": tela_control_cfg,
                                }
                            else:
                                import torch as _torch
                                control_frames = control_frames.to(
                                    dtype=_torch.float32)
                                task_model = reg["MiniMaxH3FunControlNetApply"].execute(
                                    model=model, model_patch=patch_inner, vae=vae,
                                    strength=float(control_cfg["strength"]),
                                    start_percent=float(control_cfg["start_percent"]),
                                    end_percent=float(control_cfg["end_percent"]),
                                    control_video=control_frames)[0]
                        resampled, cond, pins = self._sample_task(
                            reg, prep, task, prev_mctx, task_model,
                            denoise=(task.get("denoise")
                                     if task.get("denoise") is not None
                                     else float(denoise)),
                            seed=smp["seed"] + idx + int(task.get("seed_offset", 0)),
                            steps=smp["steps"],
                            cfg=smp["cfg"],
                            sampler_name=smp["sampler_name"],
                            scheduler=smp["scheduler"], sigmas=smp["sigmas"],
                            tela=tela, vae=vae, audio_vae=audio_vae,
                            preview=preview, tela_control=tela_control,
                            video_shift=video_shift, audio_shift=audio_shift)
                        save_audio_mode = (
                            task["audio_mode"] if raw_slice is not None
                            else "resample")
                        extra = {
                            "stage": "timeline", "task_index": idx,
                            "prompt_index": task["prompt_index"],
                            "prompt_id": task["prompt_id"],
                            "prompt_label": task["label"],
                            "chain_kind": task["chain_kind"],
                            "join": task["join"],
                            "mode": task.get("mode", "normal"),
                            "target_frames": task["target_frames"],
                            "raw_frames": task["raw_frames"],
                            "play_start": task["play_start"],
                            "play_frames": task["play_frames"],
                            "pin_frames": task["pin_frames"],
                            "cache_key": task["fingerprint"],
                            "prompt": prep.get("prompt_text", task.get("prompt")),
                        }
                        if control_active:
                            extra["controlnet"] = {
                                "strength": float(control_cfg["strength"]),
                                "start_percent": float(control_cfg["start_percent"]),
                                "end_percent": float(control_cfg["end_percent"]),
                                "mode": control_cfg["mode"],
                                "in_ref": bool(control_cfg["in_ref"]),
                                "in_latent": bool(control_cfg["in_latent"]),
                                "in_controlnet": bool(control_cfg["in_controlnet"]),
                                "anchor_audio": bool(control_cfg["anchor_audio"]),
                                "control_frames": int(control_frames_n),
                            }
                        save_name = latent_store.new_take_prefix(
                            filename_prefix, clips_by_id.get(task["prompt_id"]) or {},
                            task["prompt_id"])
                        extra["take_name"] = save_name
                        rel, next_mctx, meta = latent_store.save_avatar_take(
                            reg, resampled, cond, pins, raw_slice,
                            delivered_slice, save_audio_mode, latent_folder,
                            save_name, crf, extra=extra,
                            project_base=base_folder,
                            segment_folder=segment_folder,
                            conds_folder=conds_folder,
                            project_index=project_index)
                        task["latent_rel"] = rel
                        task["_meta"] = meta
                        generated_set.add(idx)
                        lines.append(rel)
                        count += 1
                        flush_project("running")
                    except Exception as exc:
                        error_map[idx] = str(exc)
                        flush_project("error", error=exc)
                        raise
                    finally:
                        # release this segment's tensors before the next one
                        if next_needs_prev and next_mctx is not None:
                            prev_by_chain[cid] = next_mctx
                        else:
                            prev_by_chain.pop(cid, None)
                        resampled = cond = pins = None
                        task_model = None
                        tela_control = None
                        ctl_latent = control_frames = None
                        prep = raw_slice = delivered_slice = ent = None
                        prev_mctx = next_mctx = None
                        _release_segment_memory()
                prev_by_chain.clear()
            flush_project("complete")
            _write_take_cuts_sidecar(base_folder, state, tasks)
        except Exception as exc:
            flush_project("error", error=exc)
            raise
        out_plan = {
            "version": 1,
            "kind": "timeline",
            "duration_frames": int(state.get("duration_frames") or 0),
            "tasks": [_task_public(t) for t in tasks],
            "cached_chunks": len(cached),
            "generated_chunks": len(generated_set),
            "latent_only": False,
            "project": project_store.project_rel_path(base_folder, project_index),
        }
        return ("\n".join(lines), int(count),
                json.dumps(out_plan, ensure_ascii=False, default=str))


# ---------------------------------------------------------------------------
# Independent routes for the timeline widget
# ---------------------------------------------------------------------------
_PEAK_CACHE = {}


def _cfr_out_frames(n_src, src_fps, dst_fps=FPS):
    """Output frames at dst_fps from n_src source frames (floor CFR)."""
    n = int(n_src or 0)
    if n <= 0:
        return 0
    try:
        src = float(src_fps or dst_fps)
    except (TypeError, ValueError):
        src = float(dst_fps)
    if src <= 0 or abs(src - float(dst_fps)) < 1e-9:
        return n
    return int(math.floor((n - 1) * float(dst_fps) / src)) + 1


def _probe_media_info(path, kind=""):
    """Header metadata used by the timeline to cap clips at real media length."""
    import av
    p = _source_path(path)
    if not p or not os.path.isfile(p):
        raise FileNotFoundError("media file not found: %s" % (path,))
    want = str(kind or "").strip().lower()
    with av.open(p) as c:
        if not c.streams.video and not c.streams.audio:
            raise ValueError("no video or audio stream in %s" % p)
        if want == "audio" or (want != "video" and not c.streams.video):
            if not c.streams.audio:
                raise ValueError("no audio stream in %s" % p)
            a = c.streams.audio[0]
            dur = None
            try:
                if a.duration is not None and a.time_base is not None:
                    dur = float(a.duration * a.time_base)
                elif c.duration is not None:
                    dur = float(c.duration / float(av.time_base or 1000000))
            except Exception:
                dur = None
            if not dur or dur <= 0:
                wave = _load_audio_wave(p)
                if wave is not None:
                    dur = float(wave.shape[-1]) / float(MIX_SR)
            dur = max(0.0, float(dur or 0.0))
            frames = max(1, int(math.floor(dur * FPS + 0.05))) if dur > 0 else 0
            return {
                "kind": "audio", "path": p, "fps": FPS,
                "duration": round(dur, 6), "frames": frames,
                "src_frames": frames,
            }
        if not c.streams.video:
            raise ValueError("no video stream in %s" % p)
        v = c.streams.video[0]
        rate = v.average_rate or v.base_rate
        try:
            fps = float(rate) if rate else float(FPS)
        except Exception:
            fps = float(FPS)
        if fps <= 0:
            fps = float(FPS)
        dur = None
        try:
            if v.duration is not None and v.time_base is not None:
                dur = float(v.duration * v.time_base)
            elif c.duration is not None:
                dur = float(c.duration / float(av.time_base or 1000000))
        except Exception:
            dur = None
        n = int(v.frames or 0)
        if n <= 0 and dur and dur > 0:
            n = max(1, int(round(dur * fps)))
        if n <= 0:
            n = sum(1 for _ in c.decode(video=0))
        frames = _cfr_out_frames(n, fps, FPS)
        return {
            "kind": "video", "path": p, "fps": fps,
            "width": int(v.codec_context.width),
            "height": int(v.codec_context.height),
            "has_audio": bool(c.streams.audio),
            "duration": round(float(dur) if dur else (n / fps), 6),
            "src_frames": n, "frames": frames,
        }


def _speaker_turns_payload(state, audio_loader=None):
    """Diarized speaker turns for timeline markers (no GPU/models)."""
    st = um.normalize_state(state if isinstance(state, (dict, str)) else {})
    speakers = st.get("speakers") or []
    if not speakers:
        return {"turns": [], "speakers": [], "duration_frames": int(st.get("duration_frames") or 0)}
    loader = audio_loader or _audio_loader
    cache = {}
    waves = um.speaker_voice_waves(st, loader, cache=cache)
    turns = um.diarize_waves(waves) if waves else []
    out_sp = [{
        "id": sp["id"], "name": sp["name"], "color": sp["color"],
        "has_voice": bool(sp.get("voice")),
    } for sp in speakers]
    return {
        "turns": [{
            "start": float(t["start"]), "end": float(t["end"]),
            "speaker": int(t["speaker"]),
        } for t in turns],
        "speakers": out_sp,
        "duration_frames": int(st.get("duration_frames") or 0),
    }


_CUT_SIDECAR_NAME = "_take_cuts.json"


def _cut_sidecar_rel(base_folder):
    base = project_store.norm_base_folder(base_folder) or "project"
    return base + "/stage_one/_preps/" + _CUT_SIDECAR_NAME


def _write_take_cuts_sidecar(base_folder, state, tasks):
    """Persist current take cuts next to the project for H3DecodeTakes."""
    import hashlib
    by_pid = {}
    task_by_pid = {}
    for t in tasks or []:
        pid = str(t.get("prompt_id") or "")
        rel = str(t.get("latent_rel") or "")
        if pid and (pid not in by_pid or rel):
            by_pid[pid] = rel
        if pid and pid not in task_by_pid:
            task_by_pid[pid] = t
    prompts = []
    for clip in (state or {}).get("prompts") or []:
        pid = str(clip.get("id") or "")
        parts = clip.get("take_parts")
        gl = clip.get("gen_length")
        join_val = str(clip.get("join") or "cut")
        prepend_val = bool(clip.get("prepend"))
        task = task_by_pid.get(pid)
        if isinstance(task, dict):
            if "chain_kind" in task:
                join_val = "extend" if str(task.get("chain_kind") or "") == "extend" else "cut"
            if "prepend" in task:
                prepend_val = bool(task.get("prepend"))
        prompts.append({
            "id": pid,
            "label": clip.get("label"),
            "start": int(clip.get("start", 0) or 0),
            "end": int(clip.get("end", 0) or 0),
            "length": int(clip.get("length", 0) or 0),
            "gen_length": int(gl if gl is not None else (clip.get("length") or 0)),
            "join": join_val,
            "prepend": prepend_val,
            "take_parts": None if parts is None else [dict(p) for p in parts],
            "latent_rel": by_pid.get(pid, ""),
        })
    if not prompts:
        return None
    rel = _cut_sidecar_rel(base_folder)
    abs_path = project_store.out_abs(rel)
    try:
        if not any(p["take_parts"] is not None for p in prompts):
            if os.path.isfile(abs_path):
                os.remove(abs_path)
            return None
        stamp = hashlib.sha256(json.dumps(
            prompts, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        data = {"version": 1, "stamp": stamp, "prompts": prompts}
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        tmp = abs_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, abs_path)
        return rel
    except Exception as exc:
        print("[H3StudioTimeline] take cuts sidecar skipped: %s" % exc)
        return None


def _preview_manifest(base_folder):
    """Read-only preview manifest: decoded takes of a saved timeline project."""
    import urllib.parse
    out = {
        "base_folder": project_store.norm_base_folder(base_folder),
        "has_project": False,
        "has_cuts": False,
        "takes": [],
    }
    proj = project_store.load_project(base_folder)
    if not isinstance(proj, dict) or proj.get("kind") != "timeline":
        return out
    out["has_project"] = True
    try:
        tl_prompts = ((proj.get("timeline") or {}).get("prompts") or [])
        out["has_cuts"] = any(
            isinstance(p, dict) and p.get("take_parts") is not None
            for p in tl_prompts)
    except Exception:
        out["has_cuts"] = False
    items = []
    token_kind = {}
    for ch in proj.get("chunks") or []:
        if not isinstance(ch, dict) or not ch.get("decoded"):
            continue
        video = str(ch.get("video") or "").strip()
        if not video:
            continue
        abs_path = project_store.out_abs(video)
        try:
            if not (os.path.isfile(abs_path) and os.path.getsize(abs_path) > 0):
                continue
        except OSError:
            continue
        latent_rel = str(ch.get("latent") or "").strip()
        try:
            meta = latent_store.read_bundle_meta(latent_rel) if latent_rel else None
        except Exception:
            meta = None
        meta = meta if isinstance(meta, dict) else {}
        token = str(meta.get("token") or "")
        chain_kind = str(ch.get("chain_kind") or meta.get("chain_kind") or "root")
        if token:
            token_kind[token] = "extend" if chain_kind == "extend" else "cut"
        items.append((ch, meta, latent_rel, token, chain_kind, abs_path, video))
    takes = []
    for (ch, meta, latent_rel, token, chain_kind, abs_path, video) in items:
        rel = project_store.out_rel(abs_path) or video
        try:
            start = int(ch.get("start"))
            end = int(ch.get("end"))
        except Exception:
            start, end = 0, 0
        if end <= start:
            try:
                start = 0
                end = int(ch.get("length") or 0)
            except Exception:
                end = 0
        pins = meta.get("pins") or []
        parent_token = None
        for p in pins:
            if isinstance(p, dict):
                sp = p.get("spec") if isinstance(p.get("spec"), dict) else p
                sid = sp.get("source_id") or p.get("source_id")
                if sid:
                    parent_token = str(sid)
                    break
        parent_kind = token_kind.get(parent_token, "cut")
        try:
            recorded_anchor = (take_edl.recorded_anchor_from_pins(pins, parent_kind)
                               if pins else None)
        except Exception:
            recorded_anchor = None
        delivered = int(ch.get("play_frames") or 0)
        if delivered <= 0:
            try:
                raw = int(ch.get("raw_frames") or meta.get("raw_frames") or 0)
                head = int(meta.get("pinned_head_frames") or 0)
                tail = int(meta.get("pinned_tail_frames") or 0)
                delivered = max(0, raw - head - tail)
            except Exception:
                delivered = 0
        try:
            width = int(meta.get("width") or 0)
            height = int(meta.get("height") or 0)
        except Exception:
            width = height = 0
        takes.append({
            "index": ch.get("index"),
            "prompt_id": str(ch.get("prompt_id") or ""),
            "prompt_index": ch.get("prompt_index"),
            "start": start, "end": end,
            "length": max(0, end - start),
            "chain_kind": chain_kind,
            "label": str(ch.get("prompt_label") or ch.get("label") or ""),
            "video": rel,
            "url": "/h3studio/timeline/media?path=" + urllib.parse.quote(rel, safe=""),
            "status": str(ch.get("status") or "decoded"),
            "latent": latent_rel,
            "delivered_frames": delivered,
            "content_offset": take_cuts.content_offset(
                "extend" if chain_kind == "extend" else "cut"),
            "recorded_anchor": recorded_anchor,
            "width": width, "height": height,
            "has_cuts": bool(out.get("has_cuts")),
        })
    takes.sort(key=lambda t: (int(t["start"]), int(t["index"] or 0)))
    out["takes"] = takes
    return out


def _delete_take_artifacts(base_folder, *, index=None, prompt_id=None, latent=None):
    """Delete one timeline segment's generated artifacts and mark it pending.

    Removes only files under the ComfyUI output root: the latent bundle and
    its sidecars, decoded take MP4(s) and their .mctx sidecars. The timeline
    state, prompt text, settings and prep cache are left untouched. The
    latest project_NNN.json is updated to pending and the refreshed light
    project + preview manifest are returned.
    """
    base = project_store.norm_base_folder(base_folder)
    proj = project_store.load_project(base)
    if not isinstance(proj, dict) or proj.get("kind") != "timeline":
        raise ValueError("H3 timeline project not found for %r" % (base_folder,))
    if index is None and not prompt_id and not latent:
        raise ValueError("select a segment: index, prompt_id or latent is required")
    chunks = proj.get("chunks") or []
    matched = []
    for ch in chunks:
        if not isinstance(ch, dict):
            continue
        hit = False
        if index is not None:
            try:
                hit = int(ch.get("index")) == int(index)
            except (TypeError, ValueError):
                hit = False
        elif latent:
            hit = str(ch.get("latent") or "").strip() == str(latent).strip()
        elif prompt_id:
            hit = str(ch.get("prompt_id") or "") == str(prompt_id)
        if hit:
            matched.append(ch)
    if not matched:
        raise ValueError("no generated segment matched the request")

    root = os.path.realpath(project_store._output_root())
    deleted = []

    def _del(p):
        if not p:
            return
        s = str(p).strip()
        if not s:
            return
        ap = os.path.abspath(s) if os.path.isabs(s) else project_store.out_abs(s)
        try:
            rp = os.path.realpath(ap)
            if os.path.commonpath([root, rp]) != root:
                return
        except (OSError, ValueError):
            return
        try:
            if os.path.isfile(rp):
                os.remove(rp)
                deleted.append(project_store.out_rel(rp))
        except OSError:
            pass

    for ch in matched:
        latent_rel = str(ch.get("latent") or "").strip()
        vids = set()
        for key in ("video", "raw_video"):
            v = str(ch.get(key) or "").strip()
            if v:
                vids.add(v)
        if latent_rel:
            lat_abs = project_store.out_abs(latent_rel)
            dc = project_store._decode_cache_for(latent_rel)
            if isinstance(dc, dict) and dc.get("video"):
                vids.add(str(dc["video"]))
            meta_l = latent_store.read_bundle_meta(latent_rel) or {}
            cond_rel = str(meta_l.get("conditioning_path") or "")
            if cond_rel:
                _del(cond_rel)
            _del(latent_rel)
            for suf in (".cond", ".options.json", ".decode.json", ".tmp"):
                _del(lat_abs + suf)
        for v in list(vids):
            _del(v)
            v_abs = project_store.out_abs(v)
            _del(project_store._sidecar_for(v_abs))
            _del(v_abs + ".mctx.safetensors")
        ch.update({
            "latent_exists": False,
            "decoded": False,
            "face_refined": False,
            "video": "",
            "raw_video": "",
            "status": project_store.STATUS_PENDING,
            "error": None,
            "cached": False,
            "generated": False,
            "decoded_cached": False,
        })

    final = proj.get("final")
    if isinstance(final, dict):
        fp = str(final.get("path") or final.get("video") or "").strip()
        if fp:
            _del(fp)
            f_abs = project_store.out_abs(fp)
            _del(f_abs + ".json")
            _del(f_abs + ".mctx.safetensors")
        proj["final"] = None
    elif isinstance(final, str) and final.strip():
        _del(final)
        proj["final"] = None

    proj["chunks"] = chunks
    proj["summary"] = project_store.summarize_chunks(chunks, proj.get("clips"))
    saved = project_store.save_project(base, proj)
    return {
        "deleted": deleted,
        "project": project_store.light_project(saved),
        "preview": _preview_manifest(base),
    }


def _rewrite_bundle_meta(src_abs, dst_abs, updates):
    """Copy a latent bundle to dst_abs while updating its JSON metadata."""
    import struct
    with open(src_abs, "rb") as f:
        raw_n = f.read(8)
        if len(raw_n) != 8:
            raise ValueError("invalid latent bundle header: %s" % src_abs)
        n = int.from_bytes(raw_n, "little")
        header = json.loads(f.read(n).decode("utf-8"))
        md = header.get("__metadata__")
        if not isinstance(md, dict):
            md = {}
        meta = json.loads(md.get("meta") or "{}")
        if not isinstance(meta, dict):
            meta = {}
        meta.update(updates or {})
        md["meta"] = json.dumps(meta, ensure_ascii=False)
        header["__metadata__"] = md
        hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hb) % 8)) % 8
        if pad:
            hb += b" " * pad
        data_start = 8 + n
        os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
        tmp = dst_abs + ".restore.tmp"
        with open(tmp, "wb") as out:
            out.write(len(hb).to_bytes(8, "little"))
            out.write(hb)
            f.seek(data_start)
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dst_abs)


def _scan_folder_bundles(base_folder):
    root = project_store._output_root()
    base = project_store.norm_base_folder(base_folder) or "project"
    folder = os.path.join(root, project_store.project_layout(base)["stage_one_latents_folder"].replace("/", os.sep))
    out = []
    if not os.path.isdir(folder):
        return out
    for dp, _dn, fn in os.walk(folder):
        for name in fn:
            if not name.endswith(".h3latent.safetensors"):
                continue
            ap = os.path.join(dp, name)
            meta = latent_store.read_bundle_meta(ap)
            if not isinstance(meta, dict):
                continue
            try:
                mtime = os.path.getmtime(ap)
            except OSError:
                mtime = 0.0
            out.append({"abs": ap, "rel": project_store.out_rel(ap), "meta": meta, "mtime": mtime})
    return out


def _project_active_takes(base_folder):
    """Current active latent bundle per prompt_id from the latest project_NNN.json."""
    by_pid = {}
    proj = project_store.load_project(base_folder)
    if isinstance(proj, dict) and proj.get("kind") == "timeline":
        for ch in proj.get("chunks") or []:
            if not isinstance(ch, dict):
                continue
            lat = str(ch.get("latent") or "").strip()
            pid = str(ch.get("prompt_id") or "")
            if pid and lat:
                by_pid[pid] = lat
    return by_pid


def _bundle_matches_task(meta, task):
    """True when a cached take matches this task's geometry.

    Sticky takes are reused across prompt/settings edits, but a stale take
    with a different target/raw/play window cannot be cut into the repaired
    chain without seams (extend grid changes). Resolution is geometry too:
    an extend's anchor latent must match the target spatial size, so a take
    generated at another width/height is never reusable. Old test/legacy
    bundles lack these fields and are treated as compatible.
    """
    if not isinstance(meta, dict):
        return False
    pid = meta.get("prompt_id")
    if pid and task.get("prompt_id") and str(pid) != str(task.get("prompt_id")):
        return False
    for key in ("width", "height", "target_frames", "raw_frames",
                "play_start", "play_frames", "pin_frames"):
        mv = meta.get(key)
        tv = task.get(key)
        if mv is not None and tv is not None:
            try:
                if int(mv) != int(tv):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def _active_take_for_task(base_folder, task, filename_prefix, active_by_pid):
    """Resolve the active generated clip for a task (project manifest)."""
    pid = str(task.get("prompt_id") or "")
    if pid and pid in active_by_pid:
        rel = active_by_pid[pid]
        meta = latent_store.read_bundle_meta(rel)
        return (rel, meta) if isinstance(meta, dict) else ("", None)
    return "", None


def _restore_candidates(base_folder):
    """All previously generated latent clips in this project folder."""
    base = project_store.norm_base_folder(base_folder)
    items = []
    for c in _scan_folder_bundles(base):
        meta = c.get("meta") or {}
        try:
            start = int(meta.get("start"))
        except (TypeError, ValueError):
            start = None
        try:
            end = int(meta.get("end"))
        except (TypeError, ValueError):
            end = None
        frames = meta.get("play_frames")
        if frames is None:
            frames = meta.get("target_frames")
        if frames is None and start is not None and end is not None:
            frames = end - start
        try:
            frames = int(frames) if frames is not None else None
        except (TypeError, ValueError):
            frames = None
        prompt = str(meta.get("prompt") or "")
        first_line = next((ln.strip() for ln in prompt.splitlines() if ln.strip()), "")
        label = str(meta.get("prompt_label") or meta.get("label") or "clip")
        name = os.path.basename(c["rel"])
        stem = name[:-len(latent_store.SUFFIX)] if name.endswith(latent_store.SUFFIX) else name
        items.append({
            "source": c["rel"],
            "latent": c["rel"],
            "name": stem,
            "filename": name,
            "prompt_id": str(meta.get("prompt_id") or ""),
            "prompt_label": label,
            "prompt_preview": first_line[:160],
            "start": start,
            "end": end,
            "frames": frames,
            "seconds": round(frames / um.FPS, 2) if frames is not None else None,
            "join": str(meta.get("join") or ""),
            "chain_kind": str(meta.get("chain_kind") or ""),
            "mtime": float(c.get("mtime") or 0),
            "video": _find_candidate_video(meta),
            "restored_from": str(meta.get("restored_from") or ""),
        })
    items.sort(key=lambda x: (-float(x.get("mtime") or 0), x.get("name") or ""))
    return items


def _restore_candidate_score(c, task, idx):
    meta = c.get("meta") or {}
    score = 0
    cpid = str(meta.get("prompt_id") or "")
    if cpid and cpid == str(task.get("prompt_id") or ""):
        score += 100
    try:
        if meta.get("start") is not None and int(meta.get("start")) == int(task["start"]):
            score += 40
        if meta.get("end") is not None and int(meta.get("end")) == int(task["end"]):
            score += 40
        if meta.get("target_frames") is not None and int(meta.get("target_frames")) == int(task["target_frames"]):
            score += 20
        if meta.get("task_index") is not None and int(meta.get("task_index")) == int(idx):
            score += 15
        if meta.get("raw_frames") is not None and int(meta.get("raw_frames")) == int(task["raw_frames"]):
            score += 10
    except (TypeError, ValueError, KeyError):
        pass
    if meta.get("prompt") and task.get("prompt") and str(meta.get("prompt")) == str(task.get("prompt")):
        score += 10
    # If both carry a prompt_id and they differ, only allow strong span/index match.
    if cpid and task.get("prompt_id") and cpid != str(task.get("prompt_id")) and score < 70:
        return -1
    return score


def _find_candidate_video(meta):
    try:
        folder = project_store.norm_base_folder(
            meta.get("segment_folder") or meta.get("base_folder"))
        pref = str(meta.get("filename_prefix") or "").strip("/")
        if not pref:
            return ""
        return project_store._find_video_rel(folder, pref, "", True)
    except Exception:
        return ""


def _restore_take_from_folder(base_folder, timeline, prompt_id, *,
                              chunk_seconds=12.0, width=1280, height=720,
                              filename_prefix=None, source=None):
    """Copy a previously generated clip into one timeline prompt slot.

    source=None keeps the old automatic best-match behavior; source=<latent
    rel in _latents> restores the clip the user explicitly picked.
    The selected clip is copied to a fresh unique filename; old clips stay
    untouched in the project folder.
    """
    import shutil
    base = project_store.norm_base_folder(base_folder)
    state = um.normalize_state(timeline if isinstance(timeline, (dict, str)) else {})
    try:
        chunk_seconds = float(chunk_seconds or 12.0)
    except (TypeError, ValueError):
        chunk_seconds = 12.0
    tasks = um.plan_timeline_tasks(state, chunk_seconds)
    target_tasks = [t for t in tasks if str(t.get("prompt_id")) == str(prompt_id)]
    if not target_tasks:
        raise ValueError("restore_take: prompt segment not found in timeline")
    proj = project_store.load_project(base)
    settings_prev = (proj or {}).get("settings") if isinstance(proj, dict) else {}
    existing_by_pid = {}
    if isinstance(proj, dict) and proj.get("kind") == "timeline":
        for ch in proj.get("chunks") or []:
            if isinstance(ch, dict) and ch.get("prompt_id"):
                existing_by_pid[str(ch["prompt_id"])] = ch
    layout = project_store.ensure_project_layout(base)
    project_index = int((proj or {}).get("project_index")
                        or max(1, project_store.latest_project_index(base)))
    if filename_prefix is None:
        filename_prefix = STAGE1_PREFIX
    prefix = str(filename_prefix or STAGE1_PREFIX).strip("/")
    candidates = _scan_folder_bundles(base)
    if not candidates:
        raise ValueError("restore_take: no .h3latent.safetensors files found in %s" % base)
    forced = None
    if source:
        src_text = str(source).strip().replace("\\", "/")
        try:
            src_key = os.path.normcase(os.path.abspath(
                latent_store.abs_bundle_path(src_text)))
        except Exception:
            src_key = ""
        for c in candidates:
            if c["rel"] == src_text or (
                    src_key and os.path.normcase(os.path.abspath(c["abs"])) == src_key):
                forced = c
                break
        if forced is None:
            raise ValueError("restore_take: selected generated clip not found: %s"
                             % (source,))
    clips_by_id = {p["id"]: p for p in state["prompts"]}

    def task_extra(task):
        return {
            "kind": "timeline",
            "prompt_id": task["prompt_id"],
            "prompt_index": task["prompt_index"],
            "prompt_label": task.get("label"),
            "start": task["start"], "end": task["end"],
            "length": task["length"],
            "chain_kind": task["chain_kind"], "join": task["join"],
            "target_frames": task["target_frames"],
            "raw_frames": task["raw_frames"],
            "play_start": task["play_start"],
            "play_frames": task["play_frames"],
            "pin_frames": task["pin_frames"],
            "fingerprint": task.get("fingerprint"),
        }

    restored = []
    missing = []
    restored_map = {}
    for task in target_tasks:
        idx = int(task["index"])
        clip_obj = clips_by_id.get(task["prompt_id"]) or {}
        if forced is not None:
            best = forced
        else:
            best = None
            best_key = None
            for c in candidates:
                score = _restore_candidate_score(c, task, idx)
                key = (score, float(c.get("mtime") or 0.0))
                if score >= 0 and (best_key is None or key > best_key):
                    best, best_key = c, key
            if best is None or (best_key and best_key[0] < 40):
                missing.append(idx)
                continue
        src_meta = dict(best.get("meta") or {})
        src_abs = best["abs"]
        save_pref = latent_store.new_take_prefix(prefix, clip_obj, task["prompt_id"])
        target_rel = latent_store.bundle_rel_path(
            layout["stage_one_latents_folder"], save_pref)
        target_abs = latent_store.abs_bundle_path(target_rel)
        updates = {
            "base_folder": base,
            "latent_folder": layout["stage_one_latents_folder"],
            "segment_folder": layout["stage_one_segments_folder"],
            "project_index": project_index,
            "filename_prefix": save_pref,
            "task_index": idx,
            "prompt_id": task["prompt_id"],
            "prompt_index": task.get("prompt_index"),
            "prompt_label": task.get("label"),
            "start": task.get("start"),
            "end": task.get("end"),
            "length": task.get("length"),
            "chain_kind": task.get("chain_kind"),
            "join": task.get("join"),
            "target_frames": task.get("target_frames"),
            "raw_frames": task.get("raw_frames"),
            "play_start": task.get("play_start"),
            "play_frames": task.get("play_frames"),
            "pin_frames": task.get("pin_frames"),
            "prompt": task.get("prompt"),
            "restored_from": best["rel"],
        }
        _rewrite_bundle_meta(src_abs, target_abs, updates)
        src_cond_rel = str(src_meta.get("conditioning_path") or "")
        src_cond_abs = ""
        if src_cond_rel:
            src_cond_abs = (src_cond_rel if os.path.isabs(src_cond_rel)
                            else project_store.out_abs(src_cond_rel))
        elif os.path.isfile(src_abs + ".cond"):
            src_cond_abs = src_abs + ".cond"
        if src_cond_abs and os.path.isfile(src_cond_abs):
            try:
                dst_cond_abs = project_store.out_abs(
                    layout["stage_one_conds_folder"] + "/" + save_pref + ".cond")
                os.makedirs(os.path.dirname(dst_cond_abs), exist_ok=True)
                shutil.copy2(src_cond_abs, dst_cond_abs)
                updates["conditioning_path"] = project_store.out_rel(dst_cond_abs)
                _rewrite_bundle_meta(target_abs, target_abs, {
                    "conditioning_path": updates["conditioning_path"]})
            except OSError:
                pass
        if os.path.isfile(src_abs + ".options.json"):
            try:
                shutil.copy2(src_abs + ".options.json", target_abs + ".options.json")
            except OSError:
                pass
        src_video_rel = _find_candidate_video(src_meta)
        dst_video_rel = ""
        if src_video_rel:
            try:
                src_video_abs = project_store.out_abs(src_video_rel)
                if os.path.isfile(src_video_abs):
                    old_pref = str(src_meta.get("filename_prefix") or "")
                    src_name = os.path.basename(src_video_abs)
                    if old_pref and src_name.startswith(old_pref):
                        dst_name = save_pref + src_name[len(old_pref):]
                    else:
                        dst_name = save_pref + "_00001.mp4"
                    dst_dir = project_store.out_abs(layout["stage_one_segments_folder"])
                    os.makedirs(dst_dir, exist_ok=True)
                    dst_video_abs = os.path.join(dst_dir, dst_name)
                    shutil.copy2(src_video_abs, dst_video_abs)
                    side_src = project_store._sidecar_for(src_video_abs)
                    if not os.path.isfile(side_src):
                        side_src = src_video_abs + ".mctx.safetensors"
                    side_dst = project_store._sidecar_for(dst_video_abs)
                    if os.path.isfile(side_src) and os.path.abspath(side_src) != os.path.abspath(dst_video_abs):
                        shutil.copy2(side_src, side_dst)
                        dst_video_rel = project_store.out_rel(dst_video_abs)
                        try:
                            st = os.stat(target_abs)
                            with open(target_abs + ".decode.json", "w", encoding="utf-8") as f:
                                json.dump({
                                    "bundle_size": int(st.st_size),
                                    "bundle_mtime_ns": int(st.st_mtime_ns),
                                    "video": dst_video_rel,
                                    "anchor": None,
                                }, f, ensure_ascii=False)
                        except Exception:
                            pass
            except Exception:
                dst_video_rel = ""
        meta = latent_store.read_bundle_meta(target_abs) or dict(src_meta, **updates)
        restored_map[idx] = (target_rel, meta)
        restored.append({
            "index": idx, "prompt_id": task["prompt_id"],
            "latent": target_rel, "source": best["rel"],
            "video": dst_video_rel, "existing": False,
        })
    if not restored:
        raise ValueError("restore_take: no matching generated segments found in folder %s" % base)

    clips_manifest = []
    for pclip in state["prompts"]:
        idxs = [t["index"] for t in tasks if t["prompt_id"] == pclip["id"]]
        clips_manifest.append({
            "id": pclip["id"], "label": pclip["label"], "kind": "prompt",
            "start": pclip["start"], "end": pclip["end"],
            "length": pclip["length"], "join": pclip.get("join", "cut"),
            "prepend": bool(pclip.get("prepend")), "chunks": idxs,
            "refs": len(pclip.get("refs") or []),
            "refmods": len(pclip.get("refmods") or []),
        })
    records = []
    for task in tasks:
        idx = int(task["index"])
        extra = task_extra(task)
        if idx in restored_map:
            rel, meta = restored_map[idx]
            rec = project_store.inspect_chunk(
                idx, rel, meta=meta, cached=True, generated=True, extra=extra)
            rec["restored_from"] = meta.get("restored_from")
            records.append(rec)
            continue
        old = existing_by_pid.get(str(task.get("prompt_id")))
        if isinstance(old, dict):
            lat = str(old.get("latent") or "").strip()
            meta = latent_store.read_bundle_meta(lat) if lat else None
            rec = project_store.inspect_chunk(
                idx, lat, meta=meta, cached=bool(old.get("cached")),
                generated=bool(old.get("generated")),
                error=old.get("error") if not meta else None,
                extra=extra)
            records.append(rec)
            continue
        legacy_rel = latent_store.bundle_rel_path(
            layout["stage_one_latents_folder"],
            latent_store.save_prefix(prefix, idx))
        meta = latent_store.read_bundle_meta(legacy_rel)
        records.append(project_store.inspect_chunk(
            idx, legacy_rel if meta else "", meta=meta,
            cached=bool(meta), generated=False, extra=extra))

    settings = dict(settings_prev or {})
    settings.update(project_store.project_layout(base))
    settings.update({
        "width": _align_dim(width, 1280),
        "height": _align_dim(height, 720),
        "chunk_seconds": chunk_seconds,
        "audio_mode": "resample" if state.get("audio_mode") == "resample" else "exact",
        "base_folder": base,
        "project_name": base,
        "project_index": project_index,
        "final_filename": "final_%03d" % project_index,
        "upscale_final_filename": "refined_final_%03d" % project_index,
    })
    new_proj = project_store.make_project(
        "timeline", base, state, settings, records, clips=clips_manifest,
        project_index=project_index)
    try:
        project_store.save_project(base, new_proj, project_index=project_index)
    except Exception:
        pass
    return {
        "ok": True,
        "base_folder": base,
        "prompt_id": str(prompt_id),
        "restored": restored,
        "missing": missing,
        "project": project_store.light_project(new_proj),
        "preview": _preview_manifest(base),
    }


def _parse_byte_range(header, size):
    """Parse one HTTP Range header -> inclusive (start, end) or None when absent."""
    size = int(size)
    if not header:
        return None
    s = str(header).strip()
    if not s.lower().startswith("bytes="):
        raise ValueError("unsupported range unit")
    spec = s[6:].split(",", 1)[0].strip()
    if "-" not in spec or size <= 0:
        raise ValueError("malformed range")
    a, b = spec.split("-", 1)
    a, b = a.strip(), b.strip()
    try:
        if a == "":
            if not b:
                raise ValueError("empty range")
            n = int(b)
            if n <= 0:
                raise ValueError("empty suffix")
            start = max(0, size - n)
            end = size - 1
        else:
            start = int(a)
            if start < 0:
                raise ValueError("negative start")
            end = size - 1 if b == "" else int(b)
            if end >= size:
                end = size - 1
            if start >= size or start > end:
                raise ValueError("unsatisfiable range")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("bad range: %s" % exc)
    return start, end


def _compute_peaks(path, n=256):
    import numpy as np
    try:
        w = _load_audio_wave(path)
        if w is None:
            return {"peaks": [], "duration": 0.0}
        arr = w[0].mean(dim=0).numpy()
        dur = len(arr) / float(MIX_SR)
        if len(arr) == 0:
            return {"peaks": [], "duration": 0.0}
        n = max(8, min(2048, int(n)))
        idx = np.linspace(0, len(arr), n + 1).astype(np.int64)
        peaks = []
        for i in range(n):
            a, b = int(idx[i]), max(int(idx[i]) + 1, int(idx[i + 1]))
            seg = arr[a:b]
            peaks.append(float(np.max(np.abs(seg))) if seg.size else 0.0)
        m = max(peaks) or 1.0
        return {"peaks": [round(p / m, 4) for p in peaks], "duration": dur}
    except Exception as exc:
        return {"peaks": [], "duration": 0.0, "error": str(exc)}


def register_routes():
    """GET/POST /h3studio/timeline/* (independent from old node routes)."""
    from server import PromptServer
    from aiohttp import web

    routes = PromptServer.instance.routes

    @routes.get("/h3studio/timeline/project")
    async def timeline_project_get(request):
        base = request.query.get("base_folder", "")
        light = request.query.get("light", "") not in ("", "0", "false", "no")
        try:
            proj = project_store.load_project(base)
        except Exception as exc:
            return web.json_response({"missing": True, "error": str(exc)},
                                     status=400, headers={"Cache-Control": "no-store"})
        if not isinstance(proj, dict) or proj.get("kind") != "timeline":
            return web.json_response({
                "missing": True, "kind": "timeline",
                "base_folder": project_store.norm_base_folder(base),
                "project_file": project_store.project_rel_path(base),
            }, headers={"Cache-Control": "no-store"})
        out = project_store.light_project(proj) if light else proj
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    @routes.post("/h3studio/timeline/project")
    async def timeline_project_save(request):
        try:
            body = await request.json()
        except Exception as exc:
            return web.json_response({"error": "invalid JSON: %s" % exc}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"}, status=400)
        base = body.get("base_folder", "")
        timeline = body.get("timeline")
        if isinstance(timeline, str):
            timeline = project_store.canonical_timeline(timeline)
        if not isinstance(timeline, dict):
            return web.json_response({"error": "timeline object expected"}, status=400)
        settings = body.get("settings") if isinstance(body.get("settings"), dict) else None
        try:
            saved = project_store.update_timeline(
                base, "timeline", timeline, settings=settings)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response({"ok": True, "project": project_store.light_project(saved)},
                                 headers={"Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/audio_peaks")
    async def timeline_audio_peaks(request):
        path = _resolve_local(request.query.get("path", "")) or request.query.get("path", "")
        try:
            n = int(request.query.get("n", "512"))
        except Exception:
            n = 512
        return web.json_response(_compute_peaks(path, n),
                                 headers={"Cache-Control": "no-store"})

    @routes.post("/h3studio/timeline/speaker_turns")
    async def timeline_speaker_turns(request):
        import asyncio
        try:
            body = await request.json()
        except Exception as exc:
            return web.json_response({"error": "invalid JSON: %s" % exc}, status=400,
                                     headers={"Cache-Control": "no-store"})
        timeline = body.get("timeline") if isinstance(body, dict) else None
        if isinstance(timeline, str):
            try:
                timeline = json.loads(timeline)
            except Exception as exc:
                return web.json_response({"error": "invalid timeline: %s" % exc}, status=400,
                                         headers={"Cache-Control": "no-store"})
        if not isinstance(timeline, dict):
            return web.json_response({"error": "timeline object expected"}, status=400,
                                     headers={"Cache-Control": "no-store"})
        try:
            data = await asyncio.to_thread(_speaker_turns_payload, timeline)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400,
                                     headers={"Cache-Control": "no-store"})
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    async def _serve_media(request):
        import mimetypes
        path = _resolve_local(request.query.get("path", ""))
        if not path:
            return web.Response(status=404, text="not found")
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        headers = {
            "Content-Type": ctype, "Accept-Ranges": "bytes",
            "Cache-Control": "no-store", "Content-Disposition": "inline",
        }
        try:
            size = int(os.path.getsize(path))
        except OSError:
            return web.Response(status=404, text="not found")
        rng = request.headers.get("Range")
        if rng:
            try:
                start, end = _parse_byte_range(rng, size)
            except ValueError:
                return web.Response(
                    status=416,
                    headers={"Content-Range": "bytes */%d" % size})
            headers["Content-Range"] = "bytes %d-%d/%d" % (start, end, size)
            resp = web.StreamResponse(status=206, reason="Partial Content",
                                      headers=headers)
            resp.content_length = end - start + 1
            try:
                await resp.prepare(request)
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = end - start + 1
                    while remaining > 0:
                        chunk = f.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        await resp.write(chunk)
                        remaining -= len(chunk)
                await resp.write_eof()
            except ConnectionError:
                # Browser cancelled the Range request (seek / tab switch / close).
                pass
            return resp
        resp = web.StreamResponse(status=200, headers=headers)
        resp.content_length = size
        try:
            await resp.prepare(request)
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    await resp.write(chunk)
            await resp.write_eof()
        except ConnectionError:
            # Browser closed or superseded this media stream.
            pass
        return resp

    @routes.get("/h3studio/timeline/file")
    async def timeline_file(request):
        return await _serve_media(request)

    @routes.get("/h3studio/timeline/media")
    async def timeline_media(request):
        return await _serve_media(request)

    @routes.get("/h3studio/timeline/media_info")
    async def timeline_media_info(request):
        import asyncio
        path = _source_path(request.query.get("path", ""))
        kind = request.query.get("kind", "")
        if not path or not os.path.isfile(path):
            return web.json_response({"error": "media not found"},
                                     status=404,
                                     headers={"Cache-Control": "no-store"})
        try:
            info = await asyncio.to_thread(_probe_media_info, path, kind)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400,
                                     headers={"Cache-Control": "no-store"})
        return web.json_response(info, headers={"Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/preview")
    async def timeline_preview(request):
        base = request.query.get("base_folder", "")
        try:
            data = _preview_manifest(base)
        except Exception as exc:
            data = {"base_folder": project_store.norm_base_folder(base),
                    "has_project": False, "takes": [], "error": str(exc)}
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    @routes.post("/h3studio/timeline/delete_take")
    async def timeline_delete_take(request):
        try:
            body = await request.json()
        except Exception as exc:
            return web.json_response({"error": "invalid JSON: %s" % exc},
                                     status=400,
                                     headers={"Cache-Control": "no-store"})
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"},
                                     status=400,
                                     headers={"Cache-Control": "no-store"})
        try:
            result = _delete_take_artifacts(
                body.get("base_folder", ""),
                index=body.get("index"),
                prompt_id=body.get("prompt_id"),
                latent=body.get("latent"),
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=404,
                                     headers={"Cache-Control": "no-store"})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500,
                                     headers={"Cache-Control": "no-store"})
        return web.json_response(result,
                                 headers={"Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/restore_candidates")
    async def timeline_restore_candidates(request):
        import asyncio
        base = request.query.get("base_folder", "")
        try:
            items = await asyncio.to_thread(_restore_candidates, base)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500,
                                     headers={"Cache-Control": "no-store"})
        return web.json_response({
            "ok": True,
            "base_folder": project_store.norm_base_folder(base),
            "candidates": items,
        }, headers={"Cache-Control": "no-store"})

    @routes.post("/h3studio/timeline/restore_take")
    async def timeline_restore_take(request):
        import asyncio
        try:
            body = await request.json()
        except Exception as exc:
            return web.json_response({"error": "invalid JSON: %s" % exc},
                                     status=400, headers={"Cache-Control": "no-store"})
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"}, status=400,
                                     headers={"Cache-Control": "no-store"})
        prompt_id = body.get("prompt_id")
        if not prompt_id:
            return web.json_response({"error": "prompt_id is required"}, status=400,
                                     headers={"Cache-Control": "no-store"})
        try:
            result = await asyncio.to_thread(
                _restore_take_from_folder,
                body.get("base_folder", ""),
                body.get("timeline"),
                prompt_id,
                chunk_seconds=body.get("chunk_seconds", 12.0),
                width=body.get("width", 1280),
                height=body.get("height", 720),
                filename_prefix=body.get("filename_prefix"),
                source=body.get("source") or body.get("source_latent"),
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=404,
                                     headers={"Cache-Control": "no-store"})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500,
                                     headers={"Cache-Control": "no-store"})
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/image")
    async def timeline_image(request):
        path = _resolve_local(request.query.get("path", ""))
        if not path:
            return web.Response(status=404, text="not found")
        ext = os.path.splitext(path)[1].lower()
        ctype = {".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".webp": "image/webp",
                 ".bmp": "image/bmp"}.get(ext, "application/octet-stream")
        return web.FileResponse(path, headers={
            "Content-Type": ctype, "Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/refmods")
    async def timeline_refmods(request):
        import asyncio
        try:
            data = await asyncio.to_thread(refmod_support.scan_cards)
        except Exception as exc:
            data = {"installed": False, "roots": [], "items": [],
                    "error": str(exc)}
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    @routes.get("/h3studio/timeline/refmod_preview")
    async def timeline_refmod_preview(request):
        path = refmod_support.preview_file(request.query.get("name", ""))
        if not path:
            return web.Response(status=404, text="not found")
        ext = os.path.splitext(path)[1].lower()
        ctype = {".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
                     ext, "application/octet-stream")
        return web.FileResponse(path, headers={
            "Content-Type": ctype, "Cache-Control": "no-store"})

    @routes.post("/h3studio/timeline/upload")
    async def timeline_upload(request):
        import re
        try:
            import folder_paths
            root = os.path.join(folder_paths.get_input_directory(),
                                "h3_timeline_uploads")
        except Exception:
            import tempfile
            root = os.path.join(tempfile.gettempdir(), "h3_timeline_uploads")
        os.makedirs(root, exist_ok=True)
        raw_name = request.query.get("name", "file.bin")
        raw_name = os.path.basename(str(raw_name).replace("\\", "/")).strip()
        raw_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw_name) or "file.bin"
        stem, ext = os.path.splitext(raw_name)
        path = os.path.join(root, raw_name)
        n = 1
        while os.path.exists(path):
            path = os.path.join(root, "%s_%d%s" % (stem, n, ext))
            n += 1
        try:
            with open(path, "wb") as f:
                async for chunk in request.content.iter_chunked(1 << 20):
                    f.write(chunk)
        except Exception as exc:
            try:
                os.remove(path)
            except Exception:
                pass
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response({
            "path": os.path.abspath(path).replace("\\", "/"),
            "name": os.path.basename(path),
            "size": os.path.getsize(path),
        })
