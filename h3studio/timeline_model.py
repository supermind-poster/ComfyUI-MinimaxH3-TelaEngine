# -*- coding: utf-8 -*-
"""H3 Timeline pure-Python model, planner, audio mixer and refs.

Independent of the old H3 Studio driver nodes.  The only project imports are
shared infrastructure modules (``extend`` for exact-duration geometry and
``grid``).

State shape (stored in ``timeline_data`` JSON by web/h3_timeline.js)::

    {
      "version": 1, "fps": 24, "duration_frames": 5744,
      "global_prompt": "...", "audio_mode": "exact",
      "scene": "scene.png",
      "speakers": [{"id", "name", "color", "voice", "image",
                    "description", "mask": [[x0,y0,x1,y1,r], ...]}],
      "refs": [{"id", "label", "path"}],
      "ic_video": [{"id", "label", "kind": "video"|"image",
                    "source", "start", "end"|None, "source_in",
                    "max_short"}],
      "ic_audio_tracks": [{"id", "name", "clips": [
          {"id","label","audio","start","end","source_in","volume"}]}],
      "prompts": [{"id","label","start","end","prompt",
                   "join":"cut"|"extend"|"prepend","prepend":bool,
                   "length_locked":bool,"mode": "normal"|"talking_heads"}]
    }

Prompt clips tile the timeline contiguously; IC video/audio clips may have
gaps.  IC Video is an aligned control guide (not a semantic <Video 1>
reference); IC Audio tracks plus speaker voices are mixed per window into
one aligned soundtrack.
"""

import json
import math
import os

try:
    from . import extend as extend_plan
    from . import take_cuts as tc
except ImportError:  # standalone import
    import extend as extend_plan
    import take_cuts as tc

FPS = 24.0
MIX_SR = 48000
JOINS = ("cut", "extend", "prepend")
CONTROL_MODES = ("hed", "canny", "raw")
CONTROL_MODE_DEFAULT = "hed"
MAX_REFS = 9
PIN_WINDOW = int(getattr(extend_plan, "PIN_WINDOW", 39))
PIN_HEAD_TRIM = int(getattr(extend_plan, "PIN_HEAD_TRIM", 26))
OVERLAP = int(getattr(extend_plan, "OVERLAP", 13))
# Standard extend/prepend overlap (frames) exposed in the editor/state,
# matching the default masked-pin overlap (39).  Geometry uses the
# internal soft-hold split above: 26 held frames + 13 delivered transition
# frames (OVERLAP).
DEFAULT_OVERLAP = 39
# Prompt reference video defaults / limits (first N seconds at 24 fps, short-edge cap).
REF_VIDEO_DEFAULT_SECONDS = 8.0
REF_VIDEO_MIN_SECONDS = 0.2
REF_VIDEO_MAX_SECONDS = 15.0
REF_VIDEO_DEFAULT_SHORT = 384
MAX_VIDEO_SHORT = 4096


# ---------------------------------------------------------------------------
# normalization / validation
# ---------------------------------------------------------------------------
def _as_int(v, default=0):
    try:
        return int(round(float(v)))
    except Exception:
        return int(default)


def _as_float(v, default=0.0):
    try:
        f = float(v)
        return f if math.isfinite(f) else float(default)
    except Exception:
        return float(default)


def _as_control_mode(v):
    mode = str(v or "").strip().lower()
    if mode in ("raw", "control", "preprocessed", "preprocessed_control", "control_video"):
        return "raw"
    if mode in ("canny", "edges", "edge"):
        return "canny"
    if mode in ("hed", "softedge", "soft_edge", "soft-edge", "lineart"):
        return "hed"
    return CONTROL_MODE_DEFAULT


def parse_strokes(v):
    out = []
    if not isinstance(v, (list, tuple)):
        return out
    for st in v:
        if not isinstance(st, (list, tuple)) or len(st) < 5:
            continue
        try:
            x0, y0, x1, y1, r = [float(x) for x in st[:5]]
        except Exception:
            continue
        if not all(math.isfinite(x) for x in (x0, y0, x1, y1, r)):
            continue
        out.append([min(1.0, max(0.0, x0)), min(1.0, max(0.0, y0)),
                    min(1.0, max(0.0, x1)), min(1.0, max(0.0, y1)),
                    min(0.5, max(0.002, r))])
    return out


def normalize_crop(v):
    """Normalized rectangular crop [x0,y0,x1,y1] in 0..1, or None."""
    if not isinstance(v, (list, tuple)) or len(v) < 4:
        return None
    try:
        x0, y0, x1, y1 = [float(x) for x in v[:4]]
    except Exception:
        return None
    if not all(math.isfinite(x) for x in (x0, y0, x1, y1)):
        return None
    x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
    y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
    if x1 - x0 < 0.005 or y1 - y0 < 0.005:
        return None
    return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]


def crop_from_strokes(strokes):
    """Legacy speaker mask strokes -> bounding crop rectangle."""
    st = parse_strokes(strokes)
    if not st:
        return None
    x0 = min(min(s[0], s[2]) - s[4] for s in st)
    y0 = min(min(s[1], s[3]) - s[4] for s in st)
    x1 = max(max(s[0], s[2]) + s[4] for s in st)
    y1 = max(max(s[1], s[3]) + s[4] for s in st)
    return normalize_crop([x0, y0, x1, y1])


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v or "").strip().lower()
    return s in ("1", "true", "yes", "on")


def control_flags(raw_ctrl):
    """Normalize IC Video placement flags: in_ref / in_latent / in_controlnet.

    New state stores the three independent booleans (all 8 combinations).
    Legacy states carried a single `ic_role`: repaint -> latent+controlnet,
    controlnet -> controlnet only, reference -> ref only.
    """
    raw = raw_ctrl if isinstance(raw_ctrl, dict) else {}
    if any(k in raw for k in ("in_ref", "in_latent", "in_controlnet")):
        return (_as_bool(raw.get("in_ref", False)),
                _as_bool(raw.get("in_latent", False)),
                _as_bool(raw.get("in_controlnet", False)))
    role = str(raw.get("ic_role") or "").strip().lower()
    if role in ("controlnet", "control_only", "control"):
        return (False, False, True)
    if role in ("reference", "reference_only", "ref"):
        return (True, False, False)
    return (False, True, True)


def _clean_path(v):
    """Trim whitespace and Windows 'Copy as path' surrounding quotes.

    Pasted paths like '"C:\\dir\\clip.mp4"' are valid-looking strings but make
    PyAV/PIL open fail. Clean them once at normalization so preview, decode
    and cache keys all see the real filesystem path.
    """
    s = str(v or "").strip()
    while len(s) >= 2 and s[0] in ("'", '"') and s[-1] == s[0]:
        s = s[1:-1].strip()
    return s


def normalize_state(raw):
    """Raw JSON string/dict/None -> validated timeline state dict."""
    if isinstance(raw, dict):
        data = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except Exception as exc:
            raise ValueError("H3 Timeline: timeline JSON is not valid: %s" % exc)
    else:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("H3 Timeline: timeline_data must be a JSON object")

    fps = _as_float(data.get("fps", FPS), FPS)
    if abs(fps - FPS) > 1e-6:
        raise ValueError("H3 Timeline: the timeline runs at 24 fps (got %r)" % (fps,))
    audio_mode = str(data.get("audio_mode") or "exact").strip().lower()
    if audio_mode not in ("exact", "resample"):
        raise ValueError("H3 Timeline: audio_mode must be exact or resample")

    scene = _clean_path(data.get("scene"))
    speakers = []
    for i, s in enumerate(data.get("speakers") or []):
        if not isinstance(s, dict):
            continue
        crop = normalize_crop(s.get("crop"))
        if crop is None and s.get("mask"):
            crop = crop_from_strokes(s.get("mask"))
        speakers.append({
            "id": str(s.get("id") or ("sp%d" % (i + 1))),
            "name": str(s.get("name") or ("Speaker %d" % (i + 1))),
            "color": str(s.get("color") or "#e05c5c"),
            "voice": _clean_path(s.get("voice")),
            "image": _clean_path(s.get("image")),
            "description": str(s.get("description") or ""),
            "crop": crop,
        })
    refs = []
    raw_refs = data.get("refs") or data.get("pictures") or []
    if isinstance(raw_refs, str):
        raw_refs = [_clean_path(p) for p in raw_refs.replace(";", "\n").replace(",", "\n").splitlines()
                    if _clean_path(p)]
    for i, r in enumerate(raw_refs if isinstance(raw_refs, list) else []):
        if isinstance(r, str):
            path, label = _clean_path(r), ("Ref %d" % (i + 1))
        elif isinstance(r, dict):
            path = _clean_path(r.get("path") or r.get("image"))
            label = str(r.get("label") or r.get("name") or ("Ref %d" % (i + 1)))
        else:
            continue
        if path:
            refs.append({"id": str((r.get("id") if isinstance(r, dict) else None)
                                   or ("ref%d" % (i + 1))),
                         "label": label, "path": path})

    ic_video = []
    for i, c in enumerate(data.get("ic_video") or []):
        if not isinstance(c, dict):
            continue
        source = _clean_path(c.get("source"))
        if not source:
            continue
        kind = str(c.get("kind") or "video").strip().lower()
        if kind not in ("video", "image"):
            kind = "video"
        start = max(0, _as_int(c.get("start", 0)))
        if kind == "image":
            end = None
        else:
            end = _as_int(c.get("end", 0))
            if end <= start:
                continue
        ic_video.append({
            "id": str(c.get("id") or ("icv%d" % (i + 1))),
            "label": str(c.get("label") or os.path.basename(source) or ("IC Video %d" % (i + 1))),
            "kind": kind, "source": source,
            "start": start, "end": end,
            "source_in": max(0, _as_int(c.get("source_in", 0))),
            "max_short": max(0, min(MAX_VIDEO_SHORT,
                                     _as_int(c.get("max_short", 0)))),
        })
    ic_video.sort(key=lambda c: c["start"])
    # single IC Video track: finite clips may not overlap; an infinite image
    # clip (end None) swallows following clips on the same track.
    prev_end = 0
    kept_video = []
    for c in ic_video:
        if c["end"] is not None and c["start"] < prev_end:
            raise ValueError("H3 Timeline: IC Video clips overlap at frame %d" % c["start"])
        if c["end"] is None:
            # infinite still: only valid as the last clip (ignore following)
            kept_video.append(c)
            break
        kept_video.append(c)
        prev_end = max(prev_end, c["end"])
    ic_video = kept_video

    audio_tracks = []
    for ti, tr in enumerate(data.get("ic_audio_tracks") or data.get("ic_audio") or []):
        if not isinstance(tr, dict):
            continue
        clips = []
        for ci, c in enumerate(tr.get("clips") or []):
            if not isinstance(c, dict):
                continue
            audio = _clean_path(c.get("audio") or c.get("path"))
            if not audio:
                continue
            start = max(0, _as_int(c.get("start", 0)))
            end = _as_int(c.get("end", 0))
            if end <= start:
                continue
            clips.append({
                "id": str(c.get("id") or ("ac%d_%d" % (ti + 1, ci + 1))),
                "label": str(c.get("label") or os.path.basename(audio) or ("Audio %d" % (ci + 1))),
                "audio": audio, "start": start, "end": end,
                "source_in": max(0, _as_int(c.get("source_in", 0))),
                "volume": max(0.0, min(4.0, _as_float(c.get("volume", 1.0), 1.0))),
            })
        clips.sort(key=lambda c: c["start"])
        # A single IC Audio track is one mixed layer: clips on the SAME track
        # may not overlap. Overlaps are only possible across separate tracks.
        prev_end = 0
        for c in clips:
            if c["start"] < prev_end:
                raise ValueError(
                    "H3 Timeline: IC Audio clips overlap on track %r at frame %d"
                    % (tr.get("name") or tr.get("id") or (ti + 1), c["start"]))
            prev_end = max(prev_end, c["end"])
        audio_tracks.append({
            "id": str(tr.get("id") or ("at%d" % (ti + 1))),
            "name": str(tr.get("name") or ("Audio Track %d" % (ti + 1))),
            "clips": clips,
        })

    prompts = []
    raw_prompt_list = [p for p in (data.get("prompts") or []) if isinstance(p, dict)]
    any_cut_fields = any(("take_parts" in p or "gen_length" in p)
                         for p in raw_prompt_list)
    for i, p in enumerate(raw_prompt_list):
        start = max(0, _as_int(p.get("start", 0)))
        end = _as_int(p.get("end", start))
        has_cut_fields = ("take_parts" in p or "gen_length" in p)
        raw_len = max(0, end - start)
        gl_raw = p.get("gen_length")
        if gl_raw is not None:
            try:
                gen_len = max(0, int(gl_raw))
            except (TypeError, ValueError):
                gen_len = raw_len
        else:
            gen_len = raw_len
        if "take_parts" in p:
            take_parts = tc.canonical_parts(p.get("take_parts"), gen_len)
        else:
            take_parts = None
        if not has_cut_fields:
            if end <= start:
                continue
            gen_len = raw_len
        else:
            if gen_len <= 0:
                continue
            end = start + tc.played_length({"gen_length": gen_len,
                                            "take_parts": take_parts})
        raw_join = str(p.get("join") or "cut").strip().lower()
        if raw_join not in JOINS:
            raise ValueError("H3 Timeline: prompt %d has unknown join %r" % (i, raw_join))
        prepend = _as_bool(p.get("prepend")) or raw_join == "prepend"
        join = "extend" if raw_join == "extend" else "cut"
        clip_refs = []
        for ri, r in enumerate(p.get("refs") or []):
            if isinstance(r, str):
                path, label = _clean_path(r), ""
            elif isinstance(r, dict):
                path = _clean_path(r.get("path") or r.get("image"))
                label = str(r.get("label") or r.get("name") or "")
            else:
                continue
            if not path:
                continue
            if not label:
                label = os.path.splitext(os.path.basename(path))[0] or "Picture"
            rid = str((r.get("id") if isinstance(r, dict) else None)
                      or ("pcr%d_%d" % (i + 1, ri + 1)))
            clip_refs.append({"id": rid, "label": label, "path": path})
        clip_videos = []
        for ri, r in enumerate((p.get("videos") or [])[:3]):
            if isinstance(r, str):
                r = {"path": r}
            if not isinstance(r, dict):
                continue
            path = _clean_path(r.get("path") or r.get("video"))
            if not path:
                continue
            sec = _as_float(r.get("seconds", r.get("duration",
                                                  REF_VIDEO_DEFAULT_SECONDS)),
                            REF_VIDEO_DEFAULT_SECONDS)
            sec = max(REF_VIDEO_MIN_SECONDS, min(REF_VIDEO_MAX_SECONDS, sec))
            max_short = _as_int(r.get("max_short",
                                      r.get("resolution", REF_VIDEO_DEFAULT_SHORT)),
                                REF_VIDEO_DEFAULT_SHORT)
            max_short = max(0, min(MAX_VIDEO_SHORT, max_short))
            vid = {
                "id": str(r.get("id") or ("pcv%d_%d" % (i + 1, ri + 1))),
                "label": str(r.get("label") or r.get("name")
                             or os.path.splitext(os.path.basename(path))[0]
                             or "Video"),
                "path": path,
                "audio": _clean_path(r.get("audio") or r.get("soundtrack")),
                "seconds": sec,
                "max_short": max_short,
            }
            clip_videos.append(vid)
        clip_audios = []
        for ri, r in enumerate((p.get("audios") or [])[:3]):
            if isinstance(r, str):
                r = {"path": r}
            if not isinstance(r, dict):
                continue
            path = _clean_path(r.get("path") or r.get("audio"))
            if not path:
                continue
            clip_audios.append({
                "id": str(r.get("id") or ("pca%d_%d" % (i + 1, ri + 1))),
                "label": str(r.get("label") or r.get("name")
                             or os.path.splitext(os.path.basename(path))[0]
                             or "Audio"),
                "path": path,
            })
        clip_refmods = []
        for ri, r in enumerate(p.get("refmods") or []):
            if isinstance(r, str):
                r = {"file": r}
            if not isinstance(r, dict):
                continue
            file = str(r.get("file") or r.get("name") or "").replace("\\", "/").strip()
            if not file:
                continue
            if file.endswith(".safetensors"):
                file = file[:-len(".safetensors")]
            label = str(r.get("label") or r.get("meta_name") or "").strip()
            if not label:
                label = os.path.basename(file.split("#")[0]) or "RefMod"
            kind = str(r.get("kind") or "").strip().lower()
            if kind not in ("image", "video", "audio"):
                kind = "video"
            try:
                weight = float(r.get("weight", r.get("strength", 1.0)))
            except (TypeError, ValueError):
                weight = 1.0
            weight = max(0.0, min(10.0, weight))
            rid = str((r.get("id") or ("rm%d_%d" % (i + 1, ri + 1))))
            clip_refmods.append({
                "id": rid,
                "file": file,
                "label": label,
                "kind": kind,
                "concept": str(r.get("concept") or r.get("concept_type") or ""),
                "subject": str(r.get("subject") or r.get("subject_name") or ""),
                "weight": weight,
            })
        mode_raw = str(p.get("mode") or p.get("prompt_mode") or "normal").strip().lower()
        if mode_raw in ("talking_heads", "talking heads", "talking-heads",
                        "avatar", "avatar/podcast", "podcast"):
            seg_mode = "talking_heads"
        else:
            seg_mode = "normal"
        prompts.append({
            "id": str(p.get("id") or ("pr%d" % (i + 1))),
            "label": str(p.get("label") or ("Prompt %d" % (i + 1))),
            "start": start, "end": end, "length": end - start,
            "gen_length": int(gen_len),
            "take_parts": take_parts,
            "prompt": str(p.get("prompt") or ""),
            "join": join,
            "prepend": bool(prepend),
            "length_locked": _as_bool(p.get("length_locked", False)),
            "edit_locked": _as_bool(p.get("edit_locked", p.get("locked", False))),
            "prompt_view": str(p.get("prompt_view") or "") if str(p.get("prompt_view") or "") in ("raw", "sections") else "",
            "mode": seg_mode,
            "refs": clip_refs,
            "videos": clip_videos,
            "audios": clip_audios,
            "refmods": clip_refmods,
        })
    if any_cut_fields:
        # Take cuts change displayed playback lengths; tile the prompt track
        # by the sum of active parts (following clips shift automatically).
        prompts.sort(key=lambda p: (p["start"], p["end"]))
        pos = 0
        for i, p in enumerate(prompts):
            if i == 0:
                p["join"] = "cut"
            played = tc.played_length(p)
            p["start"] = pos
            p["end"] = pos + played
            p["length"] = played
            pos = p["end"]
        prev_end = pos
    else:
        prompts.sort(key=lambda p: (p["start"], p["end"]))
        prev_end = 0
        for i, p in enumerate(prompts):
            if i == 0:
                p["join"] = "cut"
            if p["start"] < prev_end:
                raise ValueError("H3 Timeline: prompt clips overlap at frame %d" % p["start"])
            if i > 0 and p["start"] != prev_end:
                raise ValueError(
                    "H3 Timeline: prompt track has a gap at frame %d-%d; prompt clips must tile the timeline"
                    % (prev_end, p["start"]))
            if i == 0 and p["start"] != 0:
                raise ValueError("H3 Timeline: first prompt clip must start at frame 0")
            prev_end = p["end"]

    raw_run = data.get("run")
    if not isinstance(raw_run, dict):
        raw_run = {}
    rmode = str(raw_run.get("mode") or "all").strip().lower()
    if rmode not in ("all", "selected", "regenerate"):
        rmode = "all"
    raw_ids = raw_run.get("ids")
    run_ids = ([str(x) for x in raw_ids if str(x).strip()]
               if isinstance(raw_ids, (list, tuple)) else [])
    run = {"mode": rmode, "ids": run_ids,
           "nonce": str(raw_run.get("nonce") or "")}
    raw_ups = data.get("upscale")
    if not isinstance(raw_ups, dict):
        raw_ups = {}
    umode = str(raw_ups.get("mode") or "").strip().lower()
    upscale = {
        "mode": umode if umode in ("2k", "2k_ic", "2k_addguide") else "",
        "nonce": str(raw_ups.get("nonce") or ""),
    }

    raw_ctrl = data.get("controlnet")
    if not isinstance(raw_ctrl, dict):
        raw_ctrl = {}
    _in_ref, _in_latent, _in_controlnet = control_flags(raw_ctrl)
    controlnet = {
        "strength": max(0.0, min(10.0,
            _as_float(raw_ctrl.get("strength", 1.0), 1.0))),
        "start_percent": max(0.0, min(1.0,
            _as_float(raw_ctrl.get("start_percent", 0.0), 0.0))),
        "end_percent": max(0.0, min(1.0,
            _as_float(raw_ctrl.get("end_percent", 1.0), 1.0))),
        "mode": _as_control_mode(raw_ctrl.get("mode")),
        "in_ref": _in_ref,
        "in_latent": _in_latent,
        "in_controlnet": _in_controlnet,
        "anchor_audio": _as_bool(raw_ctrl.get("anchor_audio", False)),
    }

    return {
        "version": 1,
        "fps": FPS,
        "duration_frames": prev_end,
        "ic_video_off": _as_bool(data.get("ic_video_off", False)),
        "audio_muted": _as_bool(data.get("audio_muted", False)),
        "controlnet": controlnet,
        "global_prompt": str(data.get("global_prompt") or ""),
        "audio_mode": audio_mode,
        "scene": scene,
        "speakers": speakers,
        "refs": refs,
        "ic_video": ic_video,
        "ic_audio_tracks": audio_tracks,
        "prompts": prompts,
        "run": run,
        "upscale": upscale,
    }


def _state_or_normalized(state):
    if isinstance(state, dict) and state.get("version") == 1 and "prompts" in state:
        return state
    return normalize_state(state)


# ---------------------------------------------------------------------------
# prompt task planner
# ---------------------------------------------------------------------------
def _clip_prepend_flag(clip, index):
    """The clip's own prepend flag (legacy join='prepend' included)."""
    return (bool(clip.get("prepend")) or
            (str(clip.get("join") or "").strip().lower() == "prepend" and index > 0))


def regeneration_seam_modes(state):
    """Effective (extend_from_prev, prepend) for explicitly regenerated clips.

    Regenerating one clip must keep the seams that existed before:
    * the clip's own join='extend' and prepend flag stay unchanged;
    * if the previous clip generated with prepend, the regenerated clip is
      generated as an extend of that previous take;
    * if the next clip was generated with join='extend', the regenerated clip
      is generated with prepend so its tail meets that next clip.

    Returns {prompt_index: (extend_prev, prepend)} for run.mode='regenerate'
    only.  Non-selected clips are left untouched (their cached takes must not
    be invalidated by a neighbour's regeneration).
    """
    st = state if isinstance(state, dict) else {}
    run = st.get("run") if isinstance(st.get("run"), dict) else {}
    if str(run.get("mode") or "").strip().lower() != "regenerate":
        return {}
    wanted = {str(x) for x in (run.get("ids") or []) if str(x).strip()}
    if not wanted:
        return {}
    prompts = st.get("prompts") or []
    out = {}
    for i, clip in enumerate(prompts):
        if not isinstance(clip, dict):
            continue
        if str(clip.get("id") or "") not in wanted:
            continue
        own_extend = str(clip.get("join") or "cut").strip().lower() == "extend"
        own_prepend = _clip_prepend_flag(clip, i)
        prev_prepend = (i > 0 and isinstance(prompts[i - 1], dict)
                        and _clip_prepend_flag(prompts[i - 1], i - 1))
        next_extend = (i + 1 < len(prompts) and isinstance(prompts[i + 1], dict)
                       and str(prompts[i + 1].get("join") or "cut").strip().lower() == "extend")
        out[i] = (bool(own_extend or prev_prepend),
                  bool(own_prepend or next_extend))
    return out


def plan_timeline_tasks(state, chunk_seconds=None, fps=FPS, overlap_frames=39,
                        validate_extend=True):
    """Flatten timeline state -> exact-duration generation tasks.

    One prompt clip = one task/segment.  Automatic planner chunk splitting
    is intentionally not done; long-latent windowing is the job of the
    sampler's context-windows node.  overlap_frames is the global timeline
    setting (node parameter), default 39 like the masked-pin context window.
    """
    st = _state_or_normalized(state)
    overlap_frames = max(0, min(39, int(overlap_frames if overlap_frames is not None else 39)))
    tasks = []
    chain_id = -1
    regen_modes = regeneration_seam_modes(st)
    for pi, clip in enumerate(st["prompts"]):
        if pi in regen_modes:
            extend_prev, prepend = regen_modes[pi]
            extend_prev = pi > 0 and bool(extend_prev)
        else:
            extend_prev = (pi > 0 and
                           str(clip.get("join") or "cut").strip().lower() == "extend")
            prepend = _clip_prepend_flag(clip, pi)
        first_root = (pi == 0 or not extend_prev)
        if first_root:
            chain_id += 1
        gen_len = int(clip.get("gen_length")
                      if clip.get("gen_length") is not None else clip["length"])
        display_len = tc.played_length(clip)
        pieces = extend_plan.plan_clip_segment(
            gen_len, first=first_root, fps=fps)
        next_clip = st["prompts"][pi + 1] if pi + 1 < len(st["prompts"]) else None
        prepend_start = (int(next_clip["start"])
                         if (prepend and next_clip is not None) else None)
        join_label = ("extend+prepend" if (extend_prev and prepend)
                      else "extend" if extend_prev
                      else "prepend" if prepend else "cut")
        for piece in pieces:
            size = int(piece["length"])
            off = int(piece.get("source_offset", piece["start"]))
            start_abs = int(clip["start"]) + off
            chain_kind = piece["kind"] if piece["kind"] == "root" else "extend"
            is_extend = chain_kind == "extend"
            raw_frames = int(piece["raw_frames"])
            task = {
                "index": len(tasks),
                "kind": "timeline",
                "prompt_index": pi,
                "prompt_id": clip["id"],
                "label": clip["label"],
                "join": join_label,
                "prepend": bool(prepend),
                "extend_from_prev": bool(extend_prev),
                "start": start_abs,
                "end": start_abs + size,
                "length": size,
                "target_frames": size,
                "gen_length": int(gen_len),
                "display_length": int(display_len),
                "display_start": int(clip["start"]),
                "display_end": int(clip["end"]),
                "anchor_end": None,
                "anchor_cut": None,
                "parent_kind": None,
                "local_start": int(piece["start"]),
                "local_end": int(piece["end"]),
                "chain_id": chain_id,
                "chain_kind": chain_kind,
                "pin_frames": int(piece.get("pin_frames", 0)),
                "head_trim": int(piece.get("head_trim", 0)),
                "raw_frames": raw_frames,
                "latent_frames": int(piece["latent_frames"]),
                "net": int(piece.get("net", raw_frames)),
                "play_start": int(piece.get("play_start", 0)),
                "play_frames": int(piece.get("play_frames", size)),
                "raw_source_start": start_abs - (PIN_WINDOW if is_extend else 0),
                "delivered_start": start_abs - (OVERLAP if is_extend
                                                 else int(piece.get("play_start", 0))),
                "delivered_length": int(piece.get("delivered_length",
                                                  raw_frames if not is_extend
                                                  else raw_frames - PIN_HEAD_TRIM)),
                "content_start": start_abs,
                "content_end": start_abs + size,
                "prompt": clip["prompt"],
                "mode": clip.get("mode", "normal"),
                "audio_mode": st["audio_mode"],
                "prepend_start": prepend_start,
                "overlap": int(overlap_frames),
            }
            tasks.append(task)
    # Resolve extend anchors from the normalized parent prompt clip. New or
    # explicitly regenerated extend tasks get the current cut anchor; cached
    # children are never invalidated here (their recorded pins stay).
    by_prompt = {p["id"]: p for p in st["prompts"]}
    for i, t in enumerate(tasks):
        nxt = tasks[i + 1] if i + 1 < len(tasks) else None
        t["has_next"] = bool(nxt is not None and nxt["chain_id"] == t["chain_id"])
        if t["chain_kind"] != "extend" or t["prompt_index"] <= 0:
            continue
        parent_clip = None
        for cand in st["prompts"]:
            if cand.get("id") == tasks[i - 1].get("prompt_id"):
                parent_clip = cand
                break
        if parent_clip is None:
            continue
        parent_kind = ("extend" if tasks[i - 1].get("chain_kind") == "extend"
                       else "cut")
        t["parent_kind"] = parent_kind
        if parent_clip.get("take_parts") is None:
            # Legacy full-range take: keep the old tail-pin path (anchor_cut
            # None signals tail); synthetic/legacy lengths need no grid check.
            t["anchor_end"] = tc.anchor_end(parent_clip)
        elif validate_extend:
            ae, ac = tc.validate_extend_parent(parent_clip, parent_kind)
            t["anchor_end"] = ae
            t["anchor_cut"] = ac
        else:
            t["anchor_end"] = tc.anchor_end(parent_clip)
    return tasks


# ---------------------------------------------------------------------------
# audio loading / mixing / diarization
# ---------------------------------------------------------------------------
def _to_torch_wave(audio, sr_out=MIX_SR):
    """AUDIO dict -> torch [2, N] float32 stereo at sr_out."""
    import torch
    w = audio["waveform"]
    if not torch.is_tensor(w):
        w = torch.as_tensor(w)
    w = w.detach().float().cpu()
    while w.ndim > 2:
        w = w[0]
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if int(w.shape[0]) == 1:
        w = w.repeat(2, 1)
    elif int(w.shape[0]) > 2:
        w = w[:2]
    sr = int(audio.get("sample_rate") or sr_out)
    if sr != sr_out and int(w.shape[-1]) > 1:
        n = max(1, int(round(int(w.shape[-1]) * sr_out / float(sr))))
        idx = torch.arange(n, dtype=torch.float32) * (sr / float(sr_out))
        idx = idx.clamp(0, int(w.shape[-1]) - 1)
        i0 = idx.floor().long()
        i1 = (i0 + 1).clamp(max=int(w.shape[-1]) - 1)
        frac = (idx - i0.float())
        w = w[:, i0] * (1.0 - frac) + w[:, i1] * frac
    return w.contiguous()


def _audio_wave(path, load_audio, cache=None):
    if not path:
        return None
    if cache is not None and path in cache:
        return cache[path]
    try:
        audio = load_audio(path)
    except Exception:
        audio = None
    if audio is None:
        if cache is not None:
            cache[path] = None
        return None
    try:
        wave = _to_torch_wave(audio)
    except Exception:
        wave = None
    if cache is not None:
        cache[path] = wave
    return wave


def _audio_sources(st):
    """Yield (start, end, source_in, volume, path) for IC audio + speaker voices."""
    for tr in st.get("ic_audio_tracks") or []:
        for c in tr.get("clips") or []:
            yield (int(c["start"]), int(c["end"]), int(c.get("source_in", 0)),
                   float(c.get("volume", 1.0)), c.get("audio"))
    for sp in st.get("speakers") or []:
        voice = sp.get("voice")
        if voice:
            yield (0, 1 << 40, 0, 1.0, voice)


def mix_audio_window(state, start_frame, n_frames, load_audio,
                     fps=FPS, sr=MIX_SR, cache=None):
    """Mix all IC audio clips + speaker voices over timeline window.

    Negative ``start_frame`` pads silence BEFORE the source; source clip
    timeline frame 0 always lands at the same absolute sample as video
    frame 0.  Returns AUDIO dict or None when nothing covers the window.
    """
    import torch
    st = _state_or_normalized(state)
    start_frame = int(start_frame)
    n_frames = int(n_frames)
    if n_frames <= 0:
        return None
    lo = int(round(start_frame / float(fps) * sr))
    hi = int(round((start_frame + n_frames) / float(fps) * sr))
    want = max(0, hi - lo)
    if want <= 0:
        return None
    buf = torch.zeros(2, want, dtype=torch.float32)
    win_end = start_frame + n_frames
    touched = False
    for c_start, c_end, src_in, vol, path in _audio_sources(st):
        if not path:
            continue
        ov0 = max(start_frame, c_start)
        ov1 = min(win_end, c_end)
        if ov1 <= ov0:
            continue
        wave = _audio_wave(path, load_audio, cache)
        if wave is None:
            continue
        s0 = int(round((src_in + (ov0 - c_start)) / float(fps) * sr))
        s1 = int(round((src_in + (ov1 - c_start)) / float(fps) * sr))
        d0 = int(round((ov0 - start_frame) / float(fps) * sr))
        count = min(max(0, s1 - s0), max(0, want - d0))
        if count <= 0:
            continue
        if s0 < 0:
            d0 -= s0
            count += s0
            s0 = 0
        if count <= 0:
            continue
        have = int(wave.shape[-1]) - s0
        count = min(count, max(0, have))
        if count <= 0:
            continue
        buf[:, d0:d0 + count] += wave[:, s0:s0 + count] * float(vol)
        touched = True
    if not touched:
        return None
    peak = float(buf.abs().max()) if buf.numel() else 0.0
    if peak > 0.98:
        buf = buf * (0.98 / peak)
    return {"waveform": buf.unsqueeze(0).clone(), "sample_rate": int(sr)}


def speaker_voice_waves(state, load_audio, sr=MIX_SR, cache=None):
    """Speaker voices -> list of mono float32 numpy arrays at MIX_SR."""
    import numpy as np
    st = _state_or_normalized(state)
    waves = []
    for sp in st.get("speakers") or []:
        wave = _audio_wave(sp.get("voice"), load_audio, cache) if sp.get("voice") else None
        if wave is None:
            waves.append(np.zeros(1, dtype=np.float32))
        else:
            waves.append(wave.mean(dim=0).numpy().astype(np.float32))
    return waves


def diarize_waves(waves, sr=MIX_SR, win_s=0.04, hop_s=0.02, active_ratio=0.10,
                  blip_s=0.15, gap_fill_s=0.9, min_turn_s=0.5):
    """Who speaks when from mono stems -> contiguous turns."""
    import numpy as np
    waves = [np.asarray(w, dtype=np.float32).reshape(-1) for w in (waves or [])]
    if not waves:
        return []
    n = max(len(w) for w in waves)
    if n <= 0:
        return []
    padded = []
    for w in waves:
        x = np.zeros(n, dtype=np.float32)
        x[:len(w)] = w[:n]
        padded.append(x)
    waves = padded
    win = max(1, int(win_s * sr))
    hop = max(1, int(hop_s * sr))
    nf = max(1, (n - win) // hop + 1)
    envs = []
    for w in waves:
        c = np.concatenate([[0.0], np.cumsum(w.astype(np.float64) ** 2)])
        st = np.arange(nf) * hop
        e = (c[np.minimum(st + win, n)] - c[st]) / float(win)
        envs.append(np.sqrt(np.maximum(e, 1e-12)))
    envs = np.stack(envs)
    floor = np.percentile(envs, 20, axis=1)
    peak = np.percentile(envs, 98, axis=1)
    thr = floor + active_ratio * np.maximum(peak - floor, 1e-9)
    act = (envs > thr[:, None]) & (peak[:, None] > 1e-4)
    sp = np.argmax(np.where(act, envs, -1.0), axis=0)
    sp[~act.any(axis=0)] = -1
    if not (sp >= 0).any():
        return []

    def runs_of(arr):
        out = []
        s = 0
        ln = len(arr)
        for i in range(1, ln + 1):
            if i == ln or arr[i] != arr[s]:
                out.append((int(arr[s]), s, i))
                s = i
        return out

    blip = max(1, int(round(blip_s / hop_s)))
    for v, a, b in runs_of(sp):
        if v >= 0 and (b - a) < blip:
            sp[a:b] = -1
    gap = max(1, int(round(gap_fill_s / hop_s)))
    rs = runs_of(sp)
    for k, (v, a, b) in enumerate(rs):
        if v != -1 or (b - a) >= gap:
            continue
        prev_sp = rs[k - 1][0] if k > 0 and rs[k - 1][0] >= 0 else -1
        next_sp = rs[k + 1][0] if k + 1 < len(rs) and rs[k + 1][0] >= 0 else -1
        fill = prev_sp if prev_sp >= 0 else next_sp
        if fill >= 0:
            sp[a:b] = fill
    mt = max(1, int(round(min_turn_s / hop_s)))
    for _ in range(4000):
        rs = runs_of(sp)
        if len(rs) <= 1:
            break
        done = True
        for k, (v, a, b) in enumerate(rs):
            if v >= 0 and (b - a) < mt:
                if k > 0 and rs[k - 1][0] >= 0:
                    sp[a:b] = rs[k - 1][0]
                elif k + 1 < len(rs) and rs[k + 1][0] >= 0:
                    sp[a:b] = rs[k + 1][0]
                else:
                    continue
                done = False
                break
            if v == -1:
                prev_sp = rs[k - 1][0] if k > 0 and rs[k - 1][0] >= 0 else -1
                next_sp = rs[k + 1][0] if k + 1 < len(rs) and rs[k + 1][0] >= 0 else -1
                fill = prev_sp if prev_sp >= 0 else next_sp
                if fill >= 0:
                    sp[a:b] = fill
                    done = False
                    break
        if done:
            break
    dur = n / float(sr)
    turns = []
    for v, a, b in runs_of(sp):
        t0 = a * hop / float(sr)
        t1 = dur if b >= nf else min(dur, b * hop / float(sr))
        if t1 <= t0:
            continue
        if turns and turns[-1]["speaker"] == v:
            turns[-1]["end"] = round(t1, 3)
        else:
            turns.append({"start": round(t0, 3), "end": round(t1, 3), "speaker": int(v)})
    return turns


def active_speakers_from_turns(turns, start_frame, n_frames, fps=FPS):
    if not turns:
        return []
    t0 = float(start_frame) / fps
    t1 = float(start_frame + n_frames) / fps
    seen = []
    hits = []
    for tr in turns:
        if tr["end"] <= t0 or tr["start"] >= t1:
            continue
        hits.append((tr["start"], tr["speaker"]))
    for _, spk in sorted(hits):
        if spk not in seen:
            seen.append(spk)
    return seen


def active_speakers(state, waves, start_frame, n_frames, fps=FPS, sr=MIX_SR):
    """Speaker indices active in timeline window [start_frame, +n_frames)."""
    return active_speakers_from_turns(
        diarize_waves(waves, sr), start_frame, n_frames, fps=fps)


def auto_chunk_prompt(state, active_indices):
    """Build a podcast-style prompt for a window with active speakers."""
    st = _state_or_normalized(state)
    parts = []
    base = (st.get("global_prompt") or "").strip()
    if base:
        parts.append(base)
    speakers = st.get("speakers") or []
    who = []
    for i in active_indices or []:
        if 0 <= i < len(speakers):
            sp = speakers[i]
            d = (sp.get("description") or sp.get("name") or "the speaker").strip()
            low = d.lower()
            if not low.endswith("speaks"):
                d = d + (" " if d else "") + "speaks"
            who.append(d)
    if len(who) == 1:
        parts.append("In this part: %s." % who[0])
    elif who:
        parts.append("In this part: " + ", then ".join(who) + ".")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# reference pictures / speaker mask crops
# ---------------------------------------------------------------------------
def rasterize_mask(strokes, width, height):
    import numpy as np
    W, H = int(width), int(height)
    m = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1, r in parse_strokes(strokes):
        ax, ay, bx, by = x0 * W, y0 * H, x1 * W, y1 * H
        rad = max(1.0, r * min(W, H))
        dist = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        steps = max(1, int(dist / max(1.0, rad * 0.4)))
        for k in range(steps + 1):
            u = k / float(steps)
            cx = ax + (bx - ax) * u
            cy = ay + (by - ay) * u
            xa = max(0, int(cx - rad))
            xb = min(W, int(cx + rad) + 1)
            ya = max(0, int(cy - rad))
            yb = min(H, int(cy + rad) + 1)
            if xb <= xa or yb <= ya:
                continue
            yy, xx = np.ogrid[ya:yb, xa:xb]
            m[ya:yb, xa:xb] |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad * rad
    return m


def mask_bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def build_reference_pictures(state, out_dir):
    """Scene image, per-speaker mask crops/images, extra refs -> ordered refs.

    Returns list of {"tag": "ref_image_N", "role", "path", "speaker_id"?,
    "label"?}.  Missing files are skipped.  Capped at 9 total (H3 limit).
    """
    st = _state_or_normalized(state)
    refs = []
    scene = st.get("scene") or ""
    scene_img = None
    if scene and os.path.isfile(scene):
        try:
            from PIL import Image
            with Image.open(scene) as im:
                scene_img = im.convert("RGB")
            refs.append({"tag": "ref_image_1", "role": "scene",
                         "path": os.path.abspath(scene), "label": "scene"})
        except Exception:
            scene_img = None
    if scene_img is not None:
        W, H = scene_img.size
        os.makedirs(out_dir, exist_ok=True)
        for sp in st.get("speakers") or []:
            if len(refs) >= MAX_REFS:
                break
            crop_path = None
            img = sp.get("image") or ""
            crop = normalize_crop(sp.get("crop"))
            if img and os.path.isfile(img):
                crop_path = os.path.abspath(img)
            elif crop is not None:
                try:
                    x0 = max(0, min(W - 1, int(round(crop[0] * W))))
                    y0 = max(0, min(H - 1, int(round(crop[1] * H))))
                    x1 = max(x0 + 1, min(W, int(round(crop[2] * W))))
                    y1 = max(y0 + 1, min(H, int(round(crop[3] * H))))
                    crop_im = scene_img.crop((x0, y0, x1, y1))
                    if max(crop_im.size) < 384:
                        k = 384.0 / max(1, max(crop_im.size))
                        crop_im = crop_im.resize(
                            (max(1, int(round(crop_im.size[0] * k))),
                             max(1, int(round(crop_im.size[1] * k)))),
                            Image.LANCZOS)
                    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in sp["id"])
                    crop_path = os.path.abspath(os.path.join(out_dir, "speaker_%s.png" % safe))
                    crop_im.save(crop_path)
                except Exception:
                    crop_path = None
            if crop_path is not None:
                refs.append({"tag": "", "role": "speaker",
                             "speaker_id": sp["id"], "path": crop_path,
                             "label": sp.get("name") or sp["id"]})
    else:
        # no scene image: direct speaker image refs still work
        for sp in st.get("speakers") or []:
            if len(refs) >= MAX_REFS:
                break
            img = sp.get("image") or ""
            if img and os.path.isfile(img):
                refs.append({"tag": "", "role": "speaker",
                             "speaker_id": sp["id"], "path": os.path.abspath(img),
                             "label": sp.get("name") or sp["id"]})
    for r in st.get("refs") or []:
        if len(refs) >= MAX_REFS:
            break
        p = r.get("path") or ""
        if p and os.path.isfile(p):
            refs.append({"tag": "", "role": "ref", "path": os.path.abspath(p),
                         "label": r.get("label") or os.path.basename(p)})
    for i, r in enumerate(refs):
        r["tag"] = "ref_image_%d" % (i + 1)
    return refs[:MAX_REFS]


def ic_video_plan_window(state, start_frame, n_frames):
    """Resolve IC Video track over a timeline window -> list of slices.

    Each slice: (timeline_offset_frames, frame_count,
    {"kind": "video"|"image", "source", "source_frame"}).  Gaps have no
    slice; the backend fills them with black/zero frames.
    """
    st = _state_or_normalized(state)
    start_frame = int(start_frame)
    end_frame = start_frame + int(n_frames)
    out = []
    for clip in st.get("ic_video") or []:
        c_start = int(clip["start"])
        c_end = clip.get("end")
        if c_end is None:
            c_end = 1 << 40
        ov0 = max(start_frame, c_start)
        ov1 = min(end_frame, c_end)
        if ov1 <= ov0:
            continue
        off = ov0 - start_frame
        src_frame = int(clip.get("source_in", 0)) + (ov0 - c_start)
        out.append((off, ov1 - ov0, {
            "kind": clip["kind"], "source": clip["source"],
            "source_frame": src_frame, "clip_id": clip["id"],
            "max_short": int(clip.get("max_short") or 0)}))
    return out


def active_audio_clips(state, start_frame, n_frames):
    """List of audio clip descriptors overlapping window (for metadata/tests)."""
    st = _state_or_normalized(state)
    end = start_frame + int(n_frames)
    out = []
    for tr in st.get("ic_audio_tracks") or []:
        for c in tr.get("clips") or []:
            if c["end"] <= start_frame or c["start"] >= end:
                continue
            out.append({"path": c["audio"], "start": c["start"], "end": c["end"],
                        "source_in": c["source_in"], "volume": c["volume"]})
    for sp in st.get("speakers") or []:
        if sp.get("voice"):
            out.append({"path": sp["voice"], "start": 0, "end": 1 << 40,
                        "source_in": 0, "volume": 1.0})
    return out


def _self_test():
    st = normalize_state({"prompts": [
        {"start": 0, "end": 100, "prompt": "a"},
        {"start": 100, "end": 200, "prompt": "b", "join": "extend"}]})
    ts = plan_timeline_tasks(st, 12.0)
    assert ts[0]["chain_kind"] == "root" and ts[1]["chain_kind"] == "extend"
    assert sum(t["target_frames"] for t in ts) == 200
    return True


if __name__ == "__main__":
    _self_test()
    print("timeline_model.py: all tests passed")
