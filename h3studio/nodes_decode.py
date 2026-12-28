"""H3DecodeTakes: decode the latent sequence into MP4 takes + mctx sidecars.

The H3 Studio Timeline node only samples latents now.  This node
is the second stage: it loads every ``.h3latent.safetensors`` bundle in the
sequence, decodes it with the video/audio VAEs while they stay resident,
writes the normal MP4 + .mctx.safetensors sidecar (+ .cond when baked), and
returns the output-relative MP4 sequence ready for H3AutoCut / H3Timeline.

Resume / caching:
  * a decoded take is cached beside its latent bundle (``.decode.json``) and
    skipped on a later run if the bundle is unchanged and the MP4 + sidecar
    still exist;
  * existing raw MP4s from before this cache existed are recognised by their
    sidecar metadata and adopted;
  * lightweight generation options (face_refine on/off/denoise) live in
    ``.options.json`` so toggling face_refine does not require resampling or
    re-decoding raw takes.

Color lock:
  * ``color_lock="chain"`` measures per-channel mean/std of each take's
    delivered frames; the first take of an extend chain is the anchor and
    every later take in that same chain is color-matched to it before saving
    (both delivered and untrimmed overlap frames), preventing shot-to-shot
    color drift.  Every chain root (Director shot clip, repaint/generate clip
    root) starts its own anchor; pinned extends share their root's anchor.
"""

import json
import os
import sys
import importlib


def _registry():
    from nodes import NODE_CLASS_MAPPINGS
    return NODE_CLASS_MAPPINGS


def _split_sequence(sequence):
    if isinstance(sequence, (list, tuple)):
        return [str(x).strip() for x in sequence if str(x).strip()]
    out = []
    for line in str(sequence or "").replace("\r", "\n").split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def _output_rel(path):
    if not path:
        return ""
    try:
        import folder_paths
        out = os.path.abspath(folder_paths.get_output_directory())
        ap = os.path.abspath(path)
        if os.path.commonpath([out, ap]) == out:
            return os.path.relpath(ap, out).replace("\\", "/")
    except Exception:
        pass
    return str(path).replace("\\", "/")


def _resolve_out(path):
    p = str(path or "").strip()
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    try:
        import folder_paths
        return os.path.abspath(os.path.join(
            folder_paths.get_output_directory(), p.replace("/", os.sep)))
    except Exception:
        return os.path.abspath(p)


def _sidecar_path(reg, video_path):
    try:
        save_mod = importlib.import_module(reg["H3SaveVideoWithMCtx"].__module__)
        return save_mod.mctx.sidecar_path(video_path)
    except Exception:
        return os.path.splitext(video_path)[0] + ".mctx.safetensors"


def _sidecar_self_id(reg, video_path, fallback_token=None):
    try:
        save_mod = importlib.import_module(reg["H3SaveVideoWithMCtx"].__module__)
        mctx_mod = save_mod.mctx
        side = mctx_mod.sidecar_path(video_path)
        if os.path.isfile(side):
            header = mctx_mod.read_header(side)
            if header.get("self_id"):
                return header["self_id"]
    except Exception:
        pass
    try:
        import hashlib
        h = hashlib.sha256()
        with open(video_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return fallback_token or ""


# ---------------------------------------------------------------------------
# color lock helpers
# ---------------------------------------------------------------------------
def _image_stats(images):
    """Per-channel mean/std of [N,H,W,C] frames as JSON-safe floats."""
    try:
        x = images.detach().float()
        mean = x.mean(dim=(0, 1, 2))
        std = x.std(dim=(0, 1, 2), unbiased=False)
        return {"mean": [float(v) for v in mean.cpu()],
                "std": [float(v) for v in std.cpu()],
                "channels": int(x.shape[-1])}
    except Exception:
        return None


def _color_transform(cur, tgt):
    """(gain per channel, offset per channel) moving cur stats to tgt stats."""
    if not cur or not tgt:
        return None
    if int(cur.get("channels", 0)) != int(tgt.get("channels", 0)):
        return None
    cm, cs = cur.get("mean") or [], cur.get("std") or []
    tm, ts = tgt.get("mean") or [], tgt.get("std") or []
    if not (len(cm) == len(cs) == len(tm) == len(ts)) or not cm:
        return None
    gains, offsets = [], []
    for cmean, cstd, tmean, tstd in zip(cm, cs, tm, ts):
        if cstd <= 1e-5 or tstd <= 1e-5:
            gain, off = 1.0, 0.0
        else:
            gain = max(0.25, min(4.0, float(tstd) / float(cstd)))
            off = float(tmean) - float(cmean) * gain
            # don't chase an extreme correction; keep it gentle but effective
            gain = max(0.5, min(2.0, gain))
            off = float(tmean) - float(cmean) * gain
        gains.append(gain)
        offsets.append(off)
    if all(abs(g - 1.0) < 1e-4 and abs(o) < 1e-4
           for g, o in zip(gains, offsets)):
        return None
    return gains, offsets


def _apply_color_transform(images, tf):
    if tf is None or images is None:
        return images
    try:
        import torch
        gains, offsets = tf
        if len(gains) != int(images.shape[-1]):
            return images
        g = torch.tensor(gains, dtype=torch.float32, device=images.device)
        o = torch.tensor(offsets, dtype=torch.float32, device=images.device)
        out = images.float() * g.view(1, 1, 1, -1) + o.view(1, 1, 1, -1)
        return out.clamp(0.0, 1.0).to(images.dtype)
    except Exception:
        return images


# ---------------------------------------------------------------------------
# decode cache + legacy raw-take adoption
# ---------------------------------------------------------------------------
def _decode_cache_path(bundle_abs):
    return bundle_abs + ".decode.json"


def _load_decode_cache(reg, bundle, abs_bundle, color_lock=False):
    p = _decode_cache_path(abs_bundle)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # Entries written before color_lock was tracked may hold a
        # color-locked decode; treat them as stale so they re-decode cleanly.
        if data.get("color_lock") is None or bool(data.get("color_lock")) != bool(color_lock):
            return None
        st = os.stat(abs_bundle)
        if int(data.get("bundle_size", -1)) != int(st.st_size):
            return None
        if int(data.get("bundle_mtime_ns", -1)) != int(st.st_mtime_ns):
            return None
        rel = str(data.get("video") or "")
        abs_video = _resolve_out(rel)
        if not rel or not os.path.isfile(abs_video):
            return None
        side = _sidecar_path(reg, abs_video)
        if not os.path.isfile(side):
            return None
        return {"abs_path": abs_video, "rel": _output_rel(abs_video),
                "anchor": data.get("anchor")}
    except Exception:
        return None


def _save_decode_cache(abs_bundle, abs_video, anchor=None, color_lock=False):
    try:
        st = os.stat(abs_bundle)
        data = {
            "bundle_size": int(st.st_size),
            "bundle_mtime_ns": int(st.st_mtime_ns),
            "video": _output_rel(abs_video),
            "anchor": anchor,
            "color_lock": bool(color_lock),
        }
        p = _decode_cache_path(abs_bundle)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception:
        pass


def _find_existing_raw(reg, meta, abs_bundle):
    """Adopt a raw take decoded before .decode.json caches existed.

    Matches a sibling MP4 whose mctx sidecar agrees on resolution, raw frame
    count and delivered frame count with this bundle, and whose mtime is not
    older than the bundle.
    """
    try:
        from . import latent_store
        meta = meta or {}
        base = str(meta.get("segment_folder") or meta.get("base_folder") or "").replace("\\", "/").strip("/")
        pref = str(meta.get("filename_prefix") or "").replace("\\", "/").strip("/")
        if not pref:
            return None
        root = latent_store.output_root()
        folder = os.path.join(root, base) if base else root
        if "/" in pref:
            sub, name = pref.rsplit("/", 1)
            folder = os.path.join(folder, sub)
            pref = name
        if not os.path.isdir(folder):
            return None
        save_mod = latent_store._legacy_save_module(reg)
        pins_mod = latent_store._legacy_pins_module(reg)
        raw_steps = int(meta.get("raw_steps") or 0)
        if raw_steps <= 0:
            return None
        raw_frames = int(save_mod.fr.pixel_frames(raw_steps))
        width = int(meta.get("width") or 0)
        height = int(meta.get("height") or 0)
        if width <= 0 or height <= 0:
            return None
        head, tail = pins_mod.pins_trim_totals(meta.get("pins") or [])
        if meta.get("play_frames") is not None:
            delivered = int(meta.get("play_frames"))
        else:
            delivered = raw_frames - head - tail
        bst = os.stat(abs_bundle)
        cands = []
        for fn in os.listdir(folder):
            if not (fn.startswith(pref + "_") and fn.lower().endswith(".mp4")):
                continue
            p = os.path.join(folder, fn)
            try:
                mst = os.stat(p)
            except OSError:
                continue
            if mst.st_mtime_ns + 1_000_000 < bst.st_mtime_ns:
                continue
            side = save_mod.mctx.sidecar_path(p)
            if not os.path.isfile(side):
                continue
            try:
                h = save_mod.mctx.read_header(side)
            except Exception:
                continue
            try:
                if int(h.get("width", 0)) != width or int(h.get("height", 0)) != height:
                    continue
                if int(h.get("raw_frames", 0)) != raw_frames:
                    continue
                if int(h.get("delivered_frames", 0)) != delivered:
                    continue
            except Exception:
                continue
            cands.append((mst.st_mtime_ns, p))
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][1]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
def _read_sidecar_header(reg, video_path):
    try:
        import importlib
        save_mod = importlib.import_module(reg["H3SaveVideoWithMCtx"].__module__)
        side = save_mod.mctx.sidecar_path(video_path)
        if os.path.isfile(side):
            return save_mod.mctx.read_header(side)
    except Exception:
        pass
    return {}


def _save_trimmed_take(reg, meta, images, samples, audio, pins,
                       conditioning, saved_headers):
    """Save a physically trimmed take with an honest trimmed sidecar.

    the compatibility save node insists delivered == raw - pinned head/tail,
    because it never trims past the pinned scaffolding.  Director clips have
    exact per-shot targets that are not on the latent grid, so the decode
    stage trims the *extra* hidden tail/frames and records the actual
    delivered length.  Raw latents stay whole in the sidecar (they are what
    the next extend pinned from during sampling), while the lineage join is
    expressed against the delivered extract so H3AutoCut concatenates the
    exact clip lengths without cuts.
    """
    import importlib
    import folder_paths
    from . import extend as extend_plan
    save_mod = importlib.import_module(reg["H3SaveVideoWithMCtx"].__module__)
    mctx = save_mod.mctx
    fr = save_mod.fr
    pins_mod = importlib.import_module(
        reg.get("H3TrimPinned", reg["H3SaveVideoWithMCtx"]).__module__
        if reg.get("H3TrimPinned") is not None
        else reg["H3SaveVideoWithMCtx"].__module__)
    video_lat, audio_lat = save_mod.unpack_av(samples, name="samples")
    raw_steps = int(video_lat.shape[2])
    raw_frames = int(fr.pixel_frames(raw_steps))
    width = int(video_lat.shape[4]) * 16
    height = int(video_lat.shape[3]) * 16
    base = str(meta.get("segment_folder") or meta.get("base_folder") or "")
    prefix = str(meta.get("filename_prefix") or "take")
    try:
        rel_prefix = save_mod._save_prefix(base, prefix)
    except Exception:
        rel_prefix = ((base.strip("/") + "/" if base else "") +
                      prefix.replace("\\", "/").lstrip("/"))
    (full_folder, filename, counter, _subfolder, _) = \
        folder_paths.get_save_image_path(
            rel_prefix, folder_paths.get_output_directory(),
            width, height)
    os.makedirs(full_folder, exist_ok=True)
    video_path = os.path.join(full_folder, "%s_%05d.mp4" % (filename, counter))
    crf = int(meta.get("crf", 18))
    save_mod.H3SaveVideoWithMCtx._encode_mp4(
        video_path, images, audio, crf, metadata=None)
    self_id = mctx.hash_file(video_path)
    pins = pins or []
    specs_public = [dict(p.get("spec") or {}) for p in pins]
    relation, parent_id, join = mctx.summarize_pins(specs_public)
    grade = mctx.lineage_grade(specs_public) if hasattr(
        mctx, "lineage_grade") else ""
    try:
        head, tail = pins_mod.pins_trim_totals(pins)
    except Exception:
        head, tail = (35 if pins else 0), 0
    if relation == "extends" and parent_id in (saved_headers or {}):
        ph = saved_headers[parent_id]
        cut_anchor = any(str(sp.get("take_from", "")) == "at_frame"
                         for sp in specs_public)
        if not (cut_anchor and int(join or 0) > 0):
            # Legacy tail pin: the child take starts at raw frame
            # (head + play_start); that maps to parent delivered frame
            # D - (window - head - play_start). Cut anchors use the resolved
            # source_start + handover that summarize_pins already returned.
            pin_window = 0
            for sp in specs_public:
                pin_window = max(pin_window, int(sp.get("source_frames", 0) or 0))
            play_start = int(meta.get("play_start", 0) or 0)
            drop = max(0, pin_window - int(head) - play_start)
            join = (int(ph.get("delivered_frames", 0) or 0) +
                    int(ph.get("pinned_head_frames", 0) or 0) - drop)
    phase = 0.0
    try:
        phase = float(save_mod._pins_phase(pins, raw_frames))
    except Exception:
        try:
            phase = float(pins_mod.pins_audio_phase(pins, raw_frames))
        except Exception:
            phase = 0.0
    header = {
        "format": str(mctx.FORMAT),
        "self_id": str(self_id),
        "parent_id": str(parent_id or ""),
        "relation": str(relation or ""),
        "parent_join_frame": str(int(join or 0)),
        "width": str(width),
        "height": str(height),
        "fps": str(int(getattr(fr, "FPS", 24))),
        "raw_frames": str(raw_frames),
        "pinned_head_frames": str(int(head)),
        "pinned_tail_frames": str(int(tail)),
        "delivered_frames": str(int(images.shape[0])),
        "parent_grade": str(grade or ""),
        "pins": mctx.serialize_pins(specs_public),
        "user_meta": "",
        "overlap_frames": "0",
        "overlap_tail_frames": "0",
        "audio_phase": "%.6f" % phase,
        "audio_synced": "1",
    }
    mctx.write_sidecar(mctx.sidecar_path(video_path),
                       video_lat, audio_lat, header, blobs=None)
    if conditioning is not None:
        try:
            save_mod._save_conditioning(video_path, conditioning, self_id, True)
        except Exception as exc:
            print("[H3DecodeTakes] conditioning not saved for trimmed take: %s"
                  % exc)
    return video_path, header


def _decode_one(reg, bundle, vae, audio_vae, token_to_hash,
                color_anchor=None, apply_color=False, saved_headers=None):
    """Decode one latent bundle -> (path, chain anchor, color info, header)."""
    from . import extend as extend_plan
    from . import latent_store
    import comfy.nested_tensor
    meta = bundle["meta"]
    samples = {"samples": comfy.nested_tensor.NestedTensor(
        (bundle["video"], bundle["audio"]))}
    cond = bundle.get("conditioning")
    kind = str(meta.get("kind") or "save")
    if kind == "render":
        path = reg["H3JointRender"]().render(
            samples, vae, audio_vae,
            meta.get("segment_folder") or meta.get("base_folder", ""),
            meta.get("filename_prefix", "take"),
            int(meta.get("crf", 18)), 2.0, conditioning=cond)[0]
        return _resolve_out(path), None, {"action": "render"}

    pins = latent_store.remap_pins(meta.get("pins") or [], token_to_hash)
    audio_mode = str(meta.get("audio_mode") or "exact")
    raw_images = reg["VAEDecode"]().decode(vae, samples)[0]
    untrimmed_audio = None
    delivered_audio = None
    if audio_mode == "resample":
        dec_audio = reg["VAEDecodeAudio"].execute(vae=audio_vae, samples=samples)[0]
        if pins:
            delivered_images, delivered_audio = reg["H3TrimPinned"]().trim(
                raw_images, pins, audio=dec_audio)
            untrimmed_audio = dec_audio
        else:
            delivered_images = raw_images
            delivered_audio = dec_audio
    else:
        if pins:
            delivered_images, _ = reg["H3TrimPinned"]().trim(
                raw_images, pins, audio=None)
            untrimmed_audio = bundle.get("audio_untrimmed")
        else:
            delivered_images = raw_images
        delivered_audio = bundle.get("audio_delivered")
        if delivered_audio is None:
            raise ValueError(
                "H3DecodeTakes: latent bundle %s has audio_mode=exact but no "
                "stored exact audio waveform" % bundle.get("rel"))
    trim_start = int(meta.get("play_start", 0) or 0)
    trim_frames = meta.get("play_frames")
    trimmed = False
    if trim_frames is not None:
        pf = int(trim_frames)
        total_delivered = int(delivered_images.shape[0])
        if pf <= 0 or trim_start < 0 or trim_start + pf > total_delivered:
            raise ValueError(
                "H3DecodeTakes: bundle %s asks for play window %d..%d but "
                "the decoded delivery has %d frames"
                % (meta.get("filename_prefix"), trim_start,
                   trim_start + pf, total_delivered))
        if trim_start != 0 or pf != total_delivered:
            trimmed = True
            delivered_images = delivered_images[trim_start:trim_start + pf]
            if delivered_audio is not None:
                delivered_audio = extend_plan.slice_audio_frames(
                    delivered_audio, trim_start, pf)
    delivered_audio = extend_plan.prepare_audio(
        delivered_audio, int(delivered_images.shape[0]))

    anchor_out = None
    color_info = {"action": "off"}
    if apply_color:
        stats = _image_stats(delivered_images)
        if color_anchor is None:
            anchor_out = stats
            color_info = {"action": "anchor"}
        else:
            tf = _color_transform(stats, color_anchor)
            if tf is not None:
                if (not trimmed) and pins and raw_images is not None:
                    raw_images = _apply_color_transform(raw_images, tf)
                delivered_images = _apply_color_transform(delivered_images, tf)
                color_info = {"action": "matched", "gain": tf[0], "offset": tf[1]}
            else:
                color_info = {"action": "skipped"}

    soft_seam = (bool(pins) and meta.get("play_frames") is not None
                 and int(meta.get("play_start") or 0) == 0 and not trimmed)
    if trimmed or soft_seam:
        # Pinned soft-hold takes (and exact per-shot trims) go through the
        # Studio sidecar writer: it records the derived seam for soft-hold
        # extends (parent gives up the transition frames the take delivers)
        # as well as exact per-shot trims.
        path, header = _save_trimmed_take(
            reg, meta, delivered_images, samples, delivered_audio,
            pins, cond, saved_headers)
        abs_path = _resolve_out(path)
        return abs_path, anchor_out, color_info, header
    path = reg["H3SaveVideoWithMCtx"]().save(
        images=delivered_images, samples=samples,
        base_folder=meta.get("segment_folder") or meta.get("base_folder", ""),
        filename_prefix=meta.get("filename_prefix", "take"),
        crf=int(meta.get("crf", 18)), save_conditioning=True,
        audio=delivered_audio, pins=(pins or None), conditioning=cond,
        untrimmed_images=(raw_images if pins else None),
        untrimmed_audio=(untrimmed_audio if pins else None))[0]
    abs_path = _resolve_out(path)
    return abs_path, anchor_out, color_info, _read_sidecar_header(reg, abs_path)


def _apply_options_to_meta(reg, bundle):
    """Overlay decode-time options (face_refine on/denoise) on bundle meta."""
    from . import latent_store
    meta = dict(bundle.get("meta") or {})
    try:
        opts = latent_store.load_bundle_options(bundle.get("path") or "")
        ov = opts.get("face_refine")
        if isinstance(ov, dict):
            fm = dict(meta.get("face_refine") or {})
            for k in ("enabled", "denoise"):
                if k in ov:
                    fm[k] = ov[k]
            meta["face_refine"] = fm
    except Exception:
        pass
    return meta


def _refine_faces(reg, decoded, result_paths, token_to_hash, tela, model, clip,
                  vae, audio_vae, preview=None):
    """Legacy Podcast face-refine hook: kept as a no-op for old bundles.

    The old Podcast/Repaint/Avatar driver nodes are gone; timeline bundles do
    not request face refine, so decoded takes are returned untouched.
    """
    enabled = any(((b.get("meta") or {}).get("face_refine") or {}).get("enabled")
                  for _, b, _ in decoded)
    return result_paths, {"enabled": bool(enabled), "available": False, "takes": []}


_CUT_SIDECAR_NAME = "_take_cuts.json"


def _load_cut_sidecar(base_folder):
    from . import project_store
    base = project_store.norm_base_folder(base_folder)
    if not base:
        return None
    rel = base + "/stage_one/_preps/" + _CUT_SIDECAR_NAME
    abs_path = project_store.out_abs(rel)
    try:
        if not os.path.isfile(abs_path):
            return None
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _joint_core_module(reg):
    """Locate TelaEngine's joint_core module via the registered render node."""
    render_cls = reg.get("TelaH3JointRender") if reg else None
    mod_name = getattr(render_cls, "__module__", "") if render_cls else ""
    if not mod_name:
        return None
    pkg = mod_name.rsplit(".", 1)[0] if "." in mod_name else mod_name
    try:
        return importlib.import_module(pkg + ".joint_core")
    except Exception:
        return None


def _render_derope_bundle(reg, bundle, meta, derope, vae, audio_vae, crf, window_seconds):
    """Decode a de-roped dilated latent -> exact 24 fps recovered MP4."""
    import folder_paths
    from . import derope as derope_mod
    from . import extend as extend_plan
    jc = _joint_core_module(reg)
    if jc is None:
        raise RuntimeError(
            "H3DecodeTakes: de-rope bundle needs TelaEngine joint_core decode helpers "
            "(TelaH3JointRender is not registered).")
    video = bundle["video"]
    audio = bundle["audio"]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    holds = [int(h) for h in (derope.get("holds") or [])]
    if not holds:
        raise ValueError("H3DecodeTakes: de-rope bundle has an empty hold map")
    dil_frames = int(derope.get("dilated_frames")
                     or derope_mod.frame_at_latent(video.shape[2]))
    if int(sum(holds)) != int(dil_frames):
        raise ValueError(
            "H3DecodeTakes: de-rope hold map sums to %d frame(s) but the dilated "
            "video carries %d" % (int(sum(holds)), int(dil_frames)))
    world_frames = len(holds)
    keep = derope.get("keep_frames")
    if isinstance(keep, (list, tuple)) and len(keep) == 2:
        klo, khi = int(keep[0]), int(keep[1])
    else:
        klo = int(meta.get("play_start", 0) or 0)
        pf = int(meta.get("play_frames") or world_frames)
        khi = klo + pf
    klo = max(0, min(world_frames, klo))
    khi = max(klo, min(world_frames, khi))
    if khi <= klo:
        klo, khi = 0, world_frames
    starts = derope_mod.recover_indices(holds, lo=klo, hi=khi)
    out_frames = len(starts)
    if out_frames <= 0:
        raise ValueError("H3DecodeTakes: de-rope recovered window is empty")
    audio_src = bundle.get("audio_delivered")
    if not isinstance(audio_src, dict) or audio_src.get("waveform") is None:
        raise ValueError(
            "H3DecodeTakes: de-rope bundle %s has no stored original audio waveform"
            % bundle.get("rel"))
    audio_use = extend_plan.slice_audio_frames(audio_src, klo, out_frames)
    base = str(meta.get("segment_folder") or meta.get("base_folder") or "").strip("/\\")
    pref = str(meta.get("filename_prefix") or "upscaled").strip("/\\")
    rel_prefix = (base + "/" + pref) if base else pref
    width = int(video.shape[4]) * 16
    height = int(video.shape[3]) * 16
    full_folder, filename, counter, _subfolder, _ = folder_paths.get_save_image_path(
        rel_prefix, folder_paths.get_output_directory(), width, height)
    os.makedirs(full_folder, exist_ok=True)
    out_path = os.path.join(full_folder, "%s_%05d.mp4" % (filename, counter))
    win = float(window_seconds or 0.0) or float(meta.get("decode_window_seconds", 5.0) or 5.0)
    win_steps = max(5, int(round(win * 24.0 / 17.0)) * 5) or 36

    def _blocks():
        base_blocks = jc.decode_video_windows(vae, video, win_steps)
        for block in derope_mod.select_frame_blocks(base_blocks, starts):
            yield block

    jc.encode_mp4_stream(out_path, _blocks(), out_frames, width, height,
                         audio_use, crf=int(crf), fps=24.0)
    return _output_rel(out_path)


def _decode_upscale_bundle(reg, rel_in, meta_raw, vae, audio_vae, crf, window_seconds):
    """Decode one Stage-2 upscale latent bundle in chunked VAE windows."""
    from . import latent_store
    import json
    bundle = latent_store.load_bundle(rel_in, reg=reg)
    video = bundle["video"]
    audio = bundle["audio"]
    meta = dict(meta_raw or {})
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    import comfy.nested_tensor
    samples = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}
    lo = int(meta.get("play_start", 0) or 0)
    pf = int(meta.get("play_frames") or 0) or None
    keep_hi = (lo + pf) if pf is not None else None
    layout = {"keep_frames": [lo, keep_hi]} if pf is not None else {}
    base = str(meta.get("segment_folder") or meta.get("base_folder") or "")
    pref = str(meta.get("filename_prefix") or "upscaled")
    crf_use = int(crf) if int(crf or 0) > 0 else int(meta.get("crf", 18) or 18)
    win_use = float(window_seconds or 0.0) or float(meta.get("decode_window_seconds", 5.0) or 5.0)
    render_cls = reg.get("TelaH3JointRender") if reg else None
    derope = meta.get("derope") if isinstance(meta, dict) else None
    if derope and derope.get("holds"):
        path = _render_derope_bundle(
            reg, bundle, meta, derope, vae, audio_vae, crf_use, win_use)
        abs_path = _resolve_out(path)
        rel_out = _output_rel(abs_path)
    elif render_cls is not None:
        path = render_cls().render(
            samples=[samples], vae=vae, audio_vae=audio_vae,
            base_folder=base, filename_prefix=pref, crf=crf_use,
            window_seconds=win_use, layout=[layout])[0]
        abs_path = _resolve_out(path)
        rel_out = _output_rel(abs_path)
    else:
        # Legacy fallback when TelaH3JointRender is unavailable: full decode.
        raw_images = reg["VAEDecode"]().decode(vae, samples)[0]
        audio_out = reg["VAEDecodeAudio"].execute(vae=audio_vae, samples=samples)[0]
        path = reg["H3SaveVideoWithMCtx"]().save(
            images=raw_images, samples=samples, base_folder=base,
            filename_prefix=pref, crf=crf_use, save_conditioning=False,
            audio=audio_out, pins=None)[0]
        abs_path = _resolve_out(path)
        rel_out = _output_rel(abs_path)
    # Write the mctx sidecar expected by H3AutoCut next to the chunked MP4.
    try:
        save_cls = reg.get("H3SaveVideoWithMCtx") if reg else None
        if save_cls is not None:
            import importlib
            mod_name = getattr(save_cls, "__module__", "")
            mod = sys.modules.get(mod_name)
            if mod is None and mod_name:
                mod = importlib.import_module(mod_name)
            if mod is not None and hasattr(mod, "mctx"):
                mctx = mod.mctx
                fr = getattr(mod, "fr", None)
                width = int(video.shape[4]) * 16
                height = int(video.shape[3]) * 16
                raw_frames = int(meta.get("raw_frames") or
                                 (fr.pixel_frames(int(video.shape[2])) if fr else 0))
                delivered = int(meta.get("play_frames") or raw_frames)
                user_meta = json.dumps({
                    "upscale_mode": meta.get("mode"),
                    "upscale_bundle": True,
                    "de_rope": bool(derope),
                })
                side = {
                    "format": mctx.FORMAT,
                    "self_id": mctx.hash_file(abs_path),
                    "parent_id": "", "relation": "", "parent_join_frame": "0",
                    "width": str(width), "height": str(height),
                    "fps": str(fr.FPS if fr else 24.0),
                    "raw_frames": str(raw_frames),
                    "pinned_head_frames": "0", "pinned_tail_frames": "0",
                    "delivered_frames": str(delivered),
                    "parent_grade": mctx.lineage_grade([]),
                    "pins": mctx.serialize_pins([]),
                    "user_meta": user_meta,
                    "overlap_frames": "0", "overlap_tail_frames": "0",
                    "audio_phase": "0.0", "audio_synced": "1",
                }
                mctx.write_sidecar(mctx.sidecar_path(abs_path), video, audio,
                                   side, blobs=None)
    except Exception as exc:
        print("[H3DecodeTakes] upscale sidecar skipped: %s" % exc)
    return rel_out, meta


class H3DecodeTakes:
    """Decode a latent sequence into MP4 takes + mctx sidecars in one pass."""

    CATEGORY = "H3 Studio"
    FUNCTION = "decode"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("sequence", "count", "plan")
    OUTPUT_TOOLTIPS = (
        "Decoded MP4 take sequence (output-relative, one per line), ready "
        "for H3AutoCut / H3Timeline.",
        "Number of decoded takes.",
        "Decode + face-refine plan as JSON.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sequence": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Latent bundle paths from the driver node "
                               "(one .h3latent.safetensors path per line)."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
                "model": ("MODEL", {"tooltip": "Optional: H3 model for "
                                   "automatic podcast face refine."}),
                "clip": ("CLIP", {"tooltip": "Optional: text encoder for "
                                 "automatic podcast face refine."}),
                "color_lock": (["off", "chain"], {
                    "default": "off",
                    "tooltip": "off (default): keep each take's native colors, like the obvpm timeline. "
                               "chain: opt-in global per-channel mean/std matching of every extend take "
                               "to the first take of its chain (can introduce color jumps at joins)."}),
                "tela": ("TELA_CONFIG", {
                    "tooltip": "Optional TelaEngine config (needed only when automatic "
                               "podcast face refine runs on the Tela path)."}),
                "preview": ("TELA_PREVIEW", {
                    "tooltip": "Optional Tela H3 Preview for Tela face refine "
                               "(unconnected/bypassed = off)."}),
                "crf": ("INT", {
                    "default": 0, "min": 0, "max": 51,
                    "tooltip": "Optional decode CRF override; 0 = use each bundle's stored CRF."}),
                "window_seconds": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 600.0, "step": 0.5,
                    "tooltip": "Optional chunked VAE decode window for upscale bundles; 0 = bundle metadata."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Cuts live in a sidecar keyed by base_folder and can change without
        # changing the latent path list; always re-run (decode cache is fast).
        return float("nan")

    def decode(self, sequence, vae=None, audio_vae=None, model=None, clip=None,
               color_lock="off", tela=None, preview=None, crf=0,
               window_seconds=0.0):
        paths = _split_sequence(sequence)
        if not paths:
            return ("", 0, json.dumps({"latent_only": True, "count": 0,
                                       "takes": []}))
        if vae is None or audio_vae is None:
            raise ValueError(
                "H3DecodeTakes: wire the H3 video vae and audio_vae to decode "
                "the latent sequence.")
        reg = _registry()
        from . import latent_store
        token_to_hash = {}
        token_root = {}
        chain_anchors = {}
        use_color = str(color_lock or "off") == "chain"
        results = []
        decoded = []
        bundle_infos = []
        take_plan = []
        cached_count = 0
        saved_headers = {}
        for idx, rel_in in enumerate(paths):
            abs_bundle = latent_store.abs_bundle_path(rel_in)
            meta_raw = latent_store.read_bundle_meta(rel_in)
            if meta_raw is None:
                raise FileNotFoundError(
                    "H3DecodeTakes: latent bundle not found or invalid: %s" % rel_in)
            if meta_raw.get("h3studio_upscale_bundle"):
                rel_out, _umeta = _decode_upscale_bundle(
                    reg, rel_in, meta_raw, vae, audio_vae,
                    crf=crf, window_seconds=window_seconds)
                meta = _apply_options_to_meta(reg, {"path": latent_store.abs_bundle_path(rel_in),
                                                     "meta": meta_raw})
                results.append(rel_out)
                bundle_infos.append({"meta_raw": meta_raw, "meta": meta,
                                     "rel_out": rel_out, "rel_in": rel_in})
                abs_out = _resolve_out(rel_out)
                decoded.append((idx, {"path": abs_out, "meta": meta}, abs_out))
                take_plan.append({
                    "index": idx, "latent": rel_in, "path": rel_out,
                    "kind": meta.get("kind"), "token": meta.get("token"),
                    "cached": False, "color_lock": {"action": "off"},
                    "upscale": True,
                })
                continue
            token = meta_raw.get("token")
            parent_token = None
            for p in meta_raw.get("pins") or []:
                sid = p.get("source_id")
                if not sid and isinstance(p.get("spec"), dict):
                    sid = p["spec"].get("source_id")
                if sid:
                    parent_token = sid
                    break
            root_key = token_root.get(parent_token, parent_token) if parent_token else (token or rel_in)
            if token:
                token_root[token] = root_key
            anchor = chain_anchors.get(root_key) if use_color else None

            cached = _load_decode_cache(reg, {"meta": meta_raw}, abs_bundle, use_color)
            cache_exists = os.path.isfile(_decode_cache_path(abs_bundle))
            if cached is None and not cache_exists:
                adopted = _find_existing_raw(reg, meta_raw, abs_bundle)
                if adopted:
                    cached = {"abs_path": adopted, "rel": _output_rel(adopted),
                              "anchor": None}
                    _save_decode_cache(abs_bundle, adopted, None, use_color)
            color_info = {"action": "cached"}
            header = {}
            if cached is not None:
                abs_path = cached["abs_path"]
                anchor_cached = cached.get("anchor")
                if use_color and root_key not in chain_anchors and anchor_cached:
                    chain_anchors[root_key] = anchor_cached
                cached_count += 1
                anchor_out = None
                header = _read_sidecar_header(reg, abs_path)
            else:
                # Only load tensors + conditioning when decoding is actually
                # needed (cache hits must stay instant with face_refine off).
                bundle = latent_store.load_bundle(rel_in, reg=reg)
                abs_path, anchor_out, color_info, header = _decode_one(
                    reg, bundle, vae, audio_vae, token_to_hash,
                    color_anchor=anchor, apply_color=use_color,
                    saved_headers=saved_headers)
                if use_color and root_key not in chain_anchors and anchor_out is not None:
                    chain_anchors[root_key] = anchor_out
                _save_decode_cache(abs_bundle, abs_path,
                                   anchor_out if (use_color and not parent_token) else None,
                                   use_color)

            meta = _apply_options_to_meta(
                reg, {"path": abs_bundle, "meta": meta_raw})
            if token:
                token_to_hash[token] = _sidecar_self_id(reg, abs_path, token)
            if header:
                hid = header.get("self_id") or (token_to_hash.get(token) if token else "")
                if hid:
                    saved_headers[hid] = header
            rel_out = _output_rel(abs_path)
            results.append(rel_out)
            bundle_infos.append({"meta_raw": meta_raw, "meta": meta,
                                 "rel_out": rel_out, "rel_in": rel_in})
            decoded.append((idx, {"path": abs_bundle, "meta": meta}, abs_path))
            take_plan.append({
                "index": idx,
                "latent": rel_in,
                "path": rel_out,
                "kind": meta.get("kind"),
                "token": token,
                "cached": bool(cached is not None),
                "color_lock": color_info,
            })
        results, face_info = _refine_faces(
            reg, decoded, results, token_to_hash, tela, model, clip, vae,
            audio_vae, preview=preview)
        out_lines = list(results)
        try:
            from . import take_cuts, take_edl
            by_pid = {}
            tok_kind = {}
            for i, info in enumerate(bundle_infos):
                meta_raw = info.get("meta_raw") or {}
                token = str(meta_raw.get("token") or "")
                ck = str(meta_raw.get("chain_kind") or "")
                if token and ck:
                    tok_kind[token] = "extend" if ck == "extend" else "cut"
            base_data = {}
            for info in bundle_infos:
                meta = info.get("meta") or {}
                base = str(meta.get("base_folder") or "").strip("/")
                if base and base not in base_data:
                    base_data[base] = _load_cut_sidecar(base)
            for base, side in base_data.items():
                if not isinstance(side, dict):
                    continue
                prompts = side.get("prompts") or []
                if not any(isinstance(p, dict) and p.get("take_parts") is not None
                           for p in prompts):
                    continue
                takes = {}
                for i, info in enumerate(bundle_infos):
                    meta = info.get("meta") or {}
                    mb = str(meta.get("base_folder") or "").strip("/")
                    if mb != base:
                        continue
                    meta_raw = info.get("meta_raw") or {}
                    pid = str(meta_raw.get("prompt_id") or "")
                    if not pid:
                        continue
                    pins = meta_raw.get("pins") or []
                    parent_token = None
                    for p in pins:
                        if not isinstance(p, dict):
                            continue
                        sp = p.get("spec") if isinstance(p.get("spec"), dict) else p
                        sid = sp.get("source_id") or p.get("source_id")
                        if sid:
                            parent_token = str(sid)
                            break
                    parent_kind = tok_kind.get(parent_token, "cut")
                    recorded = (take_edl.recorded_anchor_from_pins(pins, parent_kind)
                                if pins else None)
                    ck = str(meta_raw.get("chain_kind") or "")
                    if not ck:
                        pr = next((p for p in prompts
                                   if isinstance(p, dict) and str(p.get("id")) == pid), {})
                        ck = "extend" if str(pr.get("join") or "") == "extend" else "cut"
                    delivered = int(meta_raw.get("play_frames")
                                    or meta_raw.get("target_frames") or 0)
                    takes[pid] = {
                        "video": results[i] if i < len(results) else info.get("rel_out"),
                        "delivered_frames": delivered,
                        "content_offset": take_cuts.content_offset(
                            "extend" if ck == "extend" else "cut"),
                        "recorded_anchor": recorded,
                    }
                if any(str(p.get("id")) not in takes for p in prompts
                       if isinstance(p, dict)):
                    continue
                edl = take_edl.build_edl({"prompts": prompts}, takes)
                out_lines = take_edl.format_sequence_lines(edl)
                break
        except Exception as exc:
            print("[H3DecodeTakes] take cuts sequence skipped: %s" % exc)
        # Reflect decoded/refined results in the project JSON manifest if the
        # drivers wrote one (widgets poll it for timeline status).
        try:
            from . import project_store
            by_base = {}
            for i, tp in enumerate(take_plan):
                if tp.get("upscale"):
                    continue
                meta_i = (decoded[i][1].get("meta") or {}) if i < len(decoded) else {}
                base = str(meta_i.get("base_folder") or "").strip("/")
                if not base:
                    continue
                raw_rel = tp.get("path") or ""
                final_rel = results[i] if i < len(results) else raw_rel
                by_base.setdefault(base, []).append({
                    "index": i,
                    "latent": tp.get("latent"),
                    "video": final_rel,
                    "raw_video": raw_rel,
                    "face_refined": bool(final_rel and raw_rel and final_rel != raw_rel),
                    "cached": bool(tp.get("cached")),
                })
            for base, recs in by_base.items():
                project_store.update_decode(base, recs)
        except Exception as exc:
            print("[H3DecodeTakes] project JSON update skipped: %s" % exc)
        plan = {"latent_only": True, "count": len(out_lines),
                "cached": cached_count, "color_lock": color_lock,
                "takes": take_plan, "face_refine": face_info}
        return ("\n".join(out_lines), len(out_lines), json.dumps(plan))


