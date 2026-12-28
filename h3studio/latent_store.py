"""Latent-only stage: save sampled H3 AV latents as portable take bundles.

The H3 Studio Timeline node samples every take without decoding it.
Each take is written as one ``.h3latent.safetensors`` bundle next to a secret
``_latents`` folder in its project folder.  H3DecodeTakes later reads the
manifest, decodes every take and writes the usual MP4 + mctx sidecar (and
optional .cond) using one VAE residency.

Extend chains do not need a decoded MP4 between chunks: a small MCTX bundle
is built directly from the previous raw latent + its pin metadata, so the
next chunk can be prepared exactly as before.  On the core sampler path
``H3MCtxPinSpec`` / ``H3MCtxApplyPins`` consume that bundle; on the Tela path
``tela_support.sample_extend`` uses Tela's native ``continue_latent`` hard
anchor (with the same resolved pin metadata, trimming and mctx sidecars).
The placeholder ``self_id`` tokens used in pins are remapped to the final MP4
hashes by the decoder when it writes each sidecar in order.
"""

import importlib
import json
import os
import re
import sys
import time
import uuid

FORMAT = "h3studio_latent_v1"
SUFFIX = ".h3latent.safetensors"


def output_root():
    try:
        import folder_paths
        return os.path.abspath(folder_paths.get_output_directory())
    except Exception:
        return os.path.abspath("output")


def new_token():
    return "latent:" + uuid.uuid4().hex


def save_prefix(prefix, index):
    """Legacy slot prefix used by prep caches and old take_00001 bundles."""
    return "%s_%05d" % (str(prefix or "take"), int(index) + 1)


def _safe_name_part(value, fallback="clip", max_len=36):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "").strip()).strip("_")
    return (s[:max_len].strip("_") or fallback)


def clip_cache_prefix(prefix, clip=None, prompt_id=None):
    """Stable clip-identity prefix for prep cache files (no take numbering)."""
    pref = _safe_name_part(prefix, "clip", 24)
    ident = ""
    if isinstance(clip, dict):
        ident = str(clip.get("id") or clip.get("label") or "")
    if not ident:
        ident = str(prompt_id or "clip")
    ident = _safe_name_part(ident, "clip", 40)
    return "%s_%s" % (pref, ident)


def new_take_prefix(prefix, clip=None, prompt_id=None):
    """Unique clip-based filename prefix (no take sequence numbering).

    Example: take_Prompt_1_20261227-031500_a1b2c3.h3latent.safetensors
    Every generation/restore creates its own immutable file; old clips stay
    available in the project folder for later restore.
    """
    pref = _safe_name_part(prefix, "clip", 24)
    label = ""
    if isinstance(clip, dict):
        label = str(clip.get("label") or clip.get("id") or "")
    if not label:
        label = str(prompt_id or "")
    label = _safe_name_part(label, "clip", 36)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    uniq = uuid.uuid4().hex[:6]
    return "%s_%s_%s_%s" % (pref, label, stamp, uniq)


def bundle_rel_path(latent_folder, save_prefix_text):
    folder = str(latent_folder or "").replace("\\", "/").strip("/")
    name = str(save_prefix_text or "take").replace("\\", "/").strip("/")
    rel = "%s/%s%s" % (folder, name, SUFFIX) if folder else "%s%s" % (name, SUFFIX)
    return rel.replace("\\", "/")


def abs_bundle_path(rel_or_abs):
    p = str(rel_or_abs or "").strip().strip('"')
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(output_root(), p.replace("/", os.sep)))


def _legacy_save_module(reg):
    cls = (reg or {}).get("H3SaveVideoWithMCtx")
    mod_name = getattr(cls, "__module__", None) if cls else None
    if not mod_name:
        raise RuntimeError("H3 Studio latent stage needs the legacy H3 save node "
                           "(H3SaveVideoWithMCtx is not loaded)")
    mod = sys.modules.get(mod_name)
    if mod is None:
        mod = importlib.import_module(mod_name)
    return mod


def _legacy_pins_module(reg):
    cls = (reg or {}).get("H3TrimPinned") or (reg or {}).get("H3MCtxApplyPins")
    mod_name = getattr(cls, "__module__", None) if cls else None
    if not mod_name:
        raise RuntimeError("H3 Studio latent stage needs the legacy H3 pin/trim node "
                           "(H3TrimPinned / H3MCtxApplyPins is not loaded)")
    mod = sys.modules.get(mod_name)
    if mod is None:
        mod = importlib.import_module(mod_name)
    return mod


def _jsonable(v):
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(val) for k, val in v.items()
                if k not in ("source", "mctx")}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    try:
        return float(v)
    except Exception:
        return str(v)


def clean_pins(pins):
    """Resolved pins -> JSON-safe light records (drop source tensors/bundles)."""
    out = []
    for p in pins or []:
        if not isinstance(p, dict):
            continue
        rec = {
            "kind": p.get("kind"),
            "place": p.get("place"),
            "steps": p.get("steps"),
            "covered": p.get("covered"),
            "audio_steps": p.get("audio_steps"),
            "overhang": p.get("overhang"),
            "audio_phase": p.get("audio_phase"),
            "width": p.get("width"),
            "height": p.get("height"),
            "origin": p.get("origin"),
            "source_id": p.get("source_id"),
            "spec": _jsonable(p.get("spec") or {}),
        }
        out.append(rec)
    return out


def remap_pins(pins, token_to_hash):
    """Replace placeholder latent tokens in pins with final MP4 sidecar ids."""
    if not pins:
        return pins
    out = json.loads(json.dumps(pins))
    for p in out:
        if not isinstance(p, dict):
            continue
        sid = p.get("source_id")
        if sid in token_to_hash:
            p["source_id"] = token_to_hash[sid]
        spec = p.get("spec")
        if isinstance(spec, dict):
            sid = spec.get("source_id")
            if sid in token_to_hash:
                spec["source_id"] = token_to_hash[sid]
    return out


def make_prev_mctx(reg, video, audio, pins, token):
    """Build the in-memory MCTX bundle the next extend chunk pins from."""
    save_mod = _legacy_save_module(reg)
    pins_mod = _legacy_pins_module(reg)
    mctx_mod = save_mod.mctx
    fr = save_mod.fr
    specs_public = []
    for p in (pins or []):
        sp = dict(p.get("spec") or {})
        sp.pop("source", None)
        specs_public.append(sp)
    relation, parent_id, join = mctx_mod.summarize_pins(specs_public)
    grade = mctx_mod.lineage_grade(specs_public)
    raw_steps = int(video.shape[2])
    raw_frames = int(fr.pixel_frames(raw_steps))
    head, tail = pins_mod.pins_trim_totals(pins)
    delivered = raw_frames - head - tail
    phase = pins_mod.pins_audio_phase(pins, raw_frames)
    meta = {
        "format": mctx_mod.FORMAT,
        "self_id": token,
        "parent_id": parent_id or "",
        "relation": relation or "",
        "parent_join_frame": str(join),
        "width": str(int(video.shape[4]) * 16),
        "height": str(int(video.shape[3]) * 16),
        "fps": str(fr.FPS),
        "raw_frames": str(raw_frames),
        "pinned_head_frames": str(head),
        "pinned_tail_frames": str(tail),
        "delivered_frames": str(delivered),
        "parent_grade": grade or "",
        "pins": mctx_mod.serialize_pins(specs_public),
        "user_meta": "",
        "overlap_frames": str(head),
        "overlap_tail_frames": str(tail),
        "audio_phase": "%.6f" % float(phase),
        "audio_synced": "1",
    }
    return mctx_mod.make_mctx(token, video.detach().cpu(), audio.detach().cpu(),
                              meta, origin="sampled", clip=None)


def save_bundle(reg, latent_folder, save_prefix_text, *, video, audio,
                pins=None, kind="save", crf=18, audio_mode="exact",
                delivered_audio=None, untrimmed_audio=None, self_token=None,
                conditioning=None, extra=None, project_base="",
                segment_folder="", conds_folder="", project_index=None):
    """Write one latent bundle -> (output_relative_path, meta dict).

    The .h3latent file lands directly in ``latent_folder``; the project root
    (``project_base``), decoded segment folder and cond sidecar folder are
    recorded in meta so decode/auto-cut keep the project layout.
    """
    save_mod = None
    try:
        save_mod = _legacy_save_module(reg)
    except Exception:
        save_mod = None
    token = self_token or new_token()
    pin_list = clean_pins(pins)
    meta = {
        "format": FORMAT,
        "token": token,
        "kind": kind,
        "base_folder": str(project_base or latent_folder or ""),
        "latent_folder": str(latent_folder or ""),
        "segment_folder": str(segment_folder or ""),
        "filename_prefix": str(save_prefix_text or ""),
        "crf": int(crf),
        "audio_mode": str(audio_mode or "exact"),
        "pins": pin_list,
        "width": int(video.shape[4]) * 16,
        "height": int(video.shape[3]) * 16,
        "raw_steps": int(video.shape[2]),
    }
    if project_index is not None:
        meta["project_index"] = int(project_index)
    if extra:
        meta.update(_jsonable(extra))
    rel = bundle_rel_path(latent_folder, save_prefix_text)
    abs_path = abs_bundle_path(rel)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    # conditioning -> sidecar in the stage's _conds folder (optional)
    if conditioning is not None and save_mod is not None:
        try:
            cf = str(conds_folder or "").replace("\\", "/").strip("/")
            if cf:
                cpath = os.path.join(output_root(), cf.replace("/", os.sep),
                                     str(save_prefix_text or "take") + ".cond")
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
            else:
                cpath = abs_path + ".cond"
            save_mod.condstore.save_conditioning(cpath, conditioning, {"self_id": token})
            meta["conditioning_path"] = _out_rel(cpath)
        except Exception as exc:
            print("[H3Latent] conditioning not stored: %s" % exc)
    # tensors
    import torch
    tensors = {
        "video": video.detach().cpu().contiguous(),
        "audio": audio.detach().cpu().contiguous(),
    }
    if delivered_audio is not None:
        w = delivered_audio["waveform"]
        tensors["audio_delivered"] = w.detach().cpu().contiguous()
        meta["delivered_audio_sr"] = int(delivered_audio["sample_rate"])
    if untrimmed_audio is not None:
        w = untrimmed_audio["waveform"]
        tensors["audio_untrimmed"] = w.detach().cpu().contiguous()
        meta["untrimmed_audio_sr"] = int(untrimmed_audio["sample_rate"])
    from safetensors.torch import save_file
    tmp = abs_path + ".tmp"
    save_file(tensors, tmp, metadata={
        "format": FORMAT,
        "meta": json.dumps(meta, ensure_ascii=False),
    })
    os.replace(tmp, abs_path)
    return rel, meta


def load_bundle(path, reg=None):
    """Read one latent bundle -> dict(video, audio, meta, path, ...)."""
    abs_path = abs_bundle_path(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError("H3 latent bundle not found: %s" % path)
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(abs_path, framework="pt", device="cpu") as f:
        md = dict(f.metadata() or {})
    if md.get("format") != FORMAT:
        raise ValueError("%s is not an H3 Studio latent bundle (format=%r)"
                         % (abs_path, md.get("format")))
    meta = json.loads(md.get("meta") or "{}")
    tensors = load_file(abs_path, device="cpu")
    out = {
        "path": abs_path,
        "rel": _out_rel(abs_path),
        "video": tensors["video"],
        "audio": tensors["audio"],
        "meta": meta,
    }
    if "audio_delivered" in tensors:
        out["audio_delivered"] = {
            "waveform": tensors["audio_delivered"],
            "sample_rate": int(meta.get("delivered_audio_sr", 48000)),
        }
    if "audio_untrimmed" in tensors:
        out["audio_untrimmed"] = {
            "waveform": tensors["audio_untrimmed"],
            "sample_rate": int(meta.get("untrimmed_audio_sr", 48000)),
        }
    out["conditioning"] = load_bundle_conditioning(out, reg)
    return out


def load_bundle_conditioning(bundle, reg=None):
    if reg is None:
        return None
    cpath = (bundle.get("meta") or {}).get("conditioning_path")
    if not cpath:
        return None
    try:
        save_mod = _legacy_save_module(reg)
        p = abs_bundle_path(cpath)
        if not os.path.isfile(p):
            return None
        cond, _meta = save_mod.condstore.load_conditioning(p)
        return cond
    except Exception as exc:
        print("[H3Latent] conditioning load skipped: %s" % exc)
        return None


def _out_rel(path):
    if not path:
        return ""
    root = output_root()
    ap = os.path.abspath(path)
    try:
        if os.path.commonpath([root, ap]) == root:
            return os.path.relpath(ap, root).replace("\\", "/")
    except Exception:
        pass
    return ap.replace("\\", "/")


def unpack_samples(resampled):
    """AV LATENT dict -> (video tensor, audio tensor), detached on CPU."""
    samples = resampled["samples"] if isinstance(resampled, dict) else resampled
    tensors = getattr(samples, "tensors", None)
    if tensors is not None and len(tensors) >= 2:
        video, audio = tensors[0], tensors[1]
    else:
        parts = samples.unbind()
        video, audio = parts[0], parts[1]
    return video.detach().cpu(), audio.detach().cpu()


def save_avatar_take(reg, resampled, cond, pins, raw_slice, delivered_slice,
                     audio_mode, latent_folder, save_prefix_text, crf,
                     extra=None, project_base="", segment_folder="",
                     conds_folder="", project_index=None):
    """Store one timeline take -> (rel_path, next_mctx, meta)."""
    from . import extend as extend_plan
    save_mod = _legacy_save_module(reg)
    pins_mod = _legacy_pins_module(reg)
    video, audio = unpack_samples(resampled)
    raw_frames = int(save_mod.fr.pixel_frames(int(video.shape[2])))
    head, tail = pins_mod.pins_trim_totals(pins)
    delivered_frames = raw_frames - head - tail
    delivered_audio = None
    untrimmed_audio = None
    if str(audio_mode) == "exact":
        if delivered_slice is not None:
            delivered_audio = extend_plan.prepare_audio(
                delivered_slice, delivered_frames)
        if pins and raw_slice is not None:
            untrimmed_audio = extend_plan.prepare_audio(raw_slice, raw_frames)
    meta_extra = dict(extra or {})
    meta_extra.setdefault("pins_minimal", extend_plan.minimal_pins(pins))
    rel, meta = save_bundle(
        reg, latent_folder, save_prefix_text, video=video, audio=audio,
        pins=pins, kind="save", crf=crf, audio_mode=audio_mode,
        delivered_audio=delivered_audio, untrimmed_audio=untrimmed_audio,
        conditioning=cond, extra=meta_extra, project_base=project_base,
        segment_folder=segment_folder, conds_folder=conds_folder,
        project_index=project_index)
    token = meta["token"]
    next_mctx = make_prev_mctx(reg, video, audio, pins, token)
    return rel, next_mctx, meta


def to_cpu_tree(obj):
    """Recursively copy torch tensors / NestedTensor payloads to CPU.

    Used for prepared Tela chunks: they are built before the Tela engine
    takes VRAM, so keeping them on the GPU would waste the memory the engine
    is about to need.  Tela's request synthesis reads CPU tensors anyway.
    """
    try:
        import torch
    except Exception:
        return obj
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    tensors = getattr(obj, "tensors", None)
    if tensors is not None and not isinstance(obj, (dict, list, tuple)):
        try:
            return type(obj)(tuple(to_cpu_tree(t) for t in tensors))
        except Exception:
            return obj
    if isinstance(obj, dict):
        return {k: to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_tree(v) for v in obj)
    return obj


def read_bundle_meta(path):
    """Read just a bundle's JSON metadata (header only, no tensors)."""
    abs_path = abs_bundle_path(path)
    if not os.path.isfile(abs_path):
        return None
    try:
        from safetensors import safe_open
        with safe_open(abs_path, framework="pt", device="cpu") as f:
            md = dict(f.metadata() or {})
        if md.get("format") != FORMAT:
            return None
        return json.loads(md.get("meta") or "{}")
    except Exception:
        return None


def _options_path(path):
    return abs_bundle_path(path) + ".options.json"


def save_bundle_options(path, opts):
    """Atomic lightweight decode-time options beside a latent bundle."""
    ap = _options_path(path)
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    tmp = ap + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(opts or {}, f, ensure_ascii=False)
    os.replace(tmp, ap)


def load_bundle_options(path):
    try:
        ap = _options_path(path)
        if not os.path.isfile(ap):
            return {}
        with open(ap, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}
