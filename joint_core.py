# -*- coding: utf-8 -*-
"""Independent H3 joint-latent / refine core for TelaEngine.

This module is intentionally self-contained: it does NOT import
``comfyui-obvpm-timeline`` or ``comfyui-h3-studio``.  It reads the saved
H3 Studio latent bundles (``.h3latent.safetensors``) and/or standard H3
take sidecars (``.mctx.safetensors``) / plain video files, lays them onto
one joint AV latent per continuous segment, and decodes refined joint
latents back to MP4.

The wire-format compatibility strings (``OBVPM_H3_JOINT`` and the
``obvpm_h3_joint`` conditioning table key) are plain literals mirrored by
the TelaEngine nodes; no OBVPM code is loaded.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time

import torch

OBVPM_JOINT_TYPE = "OBVPM_H3_JOINT"
JOINT_COND_KEY = "obvpm_h3_joint"
COND_FORMAT = "obvpm_cond_v1"
BUNDLE_FORMAT = "h3studio_latent_v1"

FPS = 24
AUDIO_LATENT_FPS = 40
FRAME_RESCALE = 5.0 / 3.0
FRAMES_PER_GROUP = 17
FRAME_BASE = 5
LATENTS_PER_GROUP = 5
LATENT_BASE = 2
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

_CROP_FRAMES = 3 * FRAMES_PER_GROUP
_CROP_STEPS = 3 * LATENTS_PER_GROUP


# --------------------------------------------------------------------------- #
# H3 grid math (mirrors frames.py / grid.py)
# --------------------------------------------------------------------------- #
def frame_at_latent(k):
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, len(FRAME_PER_TOKEN))
    return full * sum(FRAME_PER_TOKEN) + sum(FRAME_PER_TOKEN[:rem])


def pixel_frames(latent_t):
    return frame_at_latent(latent_t)


def step_offsets(latent_t):
    return [frame_at_latent(k) for k in range(int(latent_t))]


def frames_to_latents(frame_count):
    frame_count = int(frame_count)
    if frame_count <= FRAME_BASE:
        return LATENT_BASE
    return ((frame_count - FRAME_BASE) // FRAMES_PER_GROUP) * LATENTS_PER_GROUP + LATENT_BASE


def steps_for_frames(n):
    n = int(n or 0)
    if n <= 0:
        return 0
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def snap_frames_up(n):
    n = max(FRAME_BASE, int(n))
    while n % FRAMES_PER_GROUP != FRAME_BASE:
        n += 1
    return n


def snap_run_nearest(n):
    n = max(FRAME_BASE, int(round(n)))
    lo = n - (n - FRAME_BASE) % FRAMES_PER_GROUP
    hi = lo + FRAMES_PER_GROUP
    return lo if (n - lo) * 2 < FRAMES_PER_GROUP else hi


def audio_total(frame_count):
    return int(round(int(frame_count) / float(FPS) * AUDIO_LATENT_FPS))


def audio_span(frame_a, frame_b):
    if frame_b < frame_a:
        raise ValueError("audio_span: frame_b %d < frame_a %d" % (frame_b, frame_a))
    return audio_total(frame_b) - audio_total(frame_a)


# --------------------------------------------------------------------------- #
# paths / IO helpers
# --------------------------------------------------------------------------- #
def output_root():
    try:
        import folder_paths
        return os.path.abspath(folder_paths.get_output_directory())
    except Exception:
        return os.path.abspath("output")


def input_roots():
    roots = []
    try:
        import folder_paths
        for fn in ("get_input_directory", "get_output_directory"):
            try:
                roots.append(os.path.abspath(getattr(folder_paths, fn)()))
            except Exception:
                pass
    except Exception:
        pass
    if not roots:
        roots = [output_root()]
    return roots


def resolve_source_path(path):
    """Resolve an absolute, output-relative, input-relative or cwd path."""
    p = str(path or "").strip().strip('"')
    if not p:
        return ""
    if os.path.isabs(p):
        return p if os.path.exists(p) else p
    for root in input_roots():
        cand = os.path.join(root, p.replace("/", os.sep))
        if os.path.exists(cand):
            return os.path.abspath(cand)
    if os.path.exists(p):
        return os.path.abspath(p)
    return os.path.abspath(os.path.join(output_root(), p.replace("/", os.sep)))


def split_sequence(sequence):
    if isinstance(sequence, (list, tuple)):
        raw = [str(x) for x in sequence]
    else:
        raw = str(sequence or "").replace("\r", "\n").split("\n")
    out = []
    for line in raw:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def sequence_items(text):
    """[('clip', line) | ('gap', frames)] from a sequence string."""
    out = []
    for line in split_sequence(text):
        gap = re.match(r"^~\s*(\d+)$", line)
        if gap:
            out.append(("gap", int(gap.group(1))))
        else:
            out.append(("clip", line))
    return out


def clip_name(line):
    # keep the path exactly as given (strip inline @ marker if present)
    return str(line or "").strip().split("@")[0].strip()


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


def mctx_sidecar_path(video_path):
    base, _ext = os.path.splitext(str(video_path))
    return base + ".mctx.safetensors"


def mp4_cond_path(video_path):
    base, _ext = os.path.splitext(str(video_path))
    return base + ".cond.safetensors"


def bundle_cond_path(bundle_path):
    return str(bundle_path) + ".cond"


def load_condition_file(path):
    """Read an OBVPM-compatible .cond.safetensors payload without importing OBVPM."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if not path or not os.path.isfile(path):
        return None, {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    if meta.get("format") != COND_FORMAT:
        raise ValueError("%s is not a %s conditioning file (format=%r)"
                         % (path, COND_FORMAT, meta.get("format")))
    tensors = load_file(path, device="cpu")
    blob = tensors.pop("structure", None)
    if blob is None:
        raise ValueError("%s carries no structure blob" % path)
    structure = json.loads(bytes(blob.numpy().tobytes()).decode("utf-8"))

    def decode(node):
        if node is None or isinstance(node, (str, int, float, bool)):
            return node
        if not isinstance(node, dict):
            raise ValueError("conditioning: malformed structure")
        if "__tensor__" in node:
            key = node["__tensor__"]
            if key not in tensors:
                raise ValueError("conditioning: missing tensor %r" % key)
            return tensors[key]
        if "__dict__" in node:
            return {k: decode(v) for k, v in node["__dict__"].items()}
        if "__list__" in node:
            return [decode(v) for v in node["__list__"]]
        if "__tuple__" in node:
            return tuple(decode(v) for v in node["__tuple__"])
        raise ValueError("conditioning: unknown structure node")

    return decode(structure), meta


def cond_path_for_clip(path, meta=None):
    """Resolve the saved .cond beside a Studio bundle or MP4 take."""
    p = resolve_source_path(path)
    if p.lower().endswith(".safetensors") and not p.lower().endswith(".mctx.safetensors"):
        cpath = (meta or {}).get("conditioning_path")
        if cpath:
            cand = resolve_source_path(cpath)
            if os.path.isfile(cand):
                return cand
        return bundle_cond_path(p)
    base, ext = os.path.splitext(p)
    if p.lower().endswith(".mctx.safetensors"):
        # calling with the sidecar path itself
        p = base[:-5] if base.lower().endswith(".mctx") else p
        return mp4_cond_path(p)
    return mp4_cond_path(p)


def load_condition_for_clip(path, meta=None):
    cpath = cond_path_for_clip(path, meta)
    if not cpath or not os.path.isfile(cpath):
        return None, cpath
    cond, _m = load_condition_file(cpath)
    return cond, cpath


# --------------------------------------------------------------------------- #
# pins / trim / timeline layout (independent port of the H3 joint math)
# --------------------------------------------------------------------------- #
def _pin_spec(pin):
    if not isinstance(pin, dict):
        return {}
    spec = pin.get("spec")
    return spec if isinstance(spec, dict) else {}


def normalize_pins(raw):
    """Flatten Studio bundle pins (spec + light fields) or OBVPM sidecar pins."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "[]")
        except Exception:
            raw = []
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for p in raw:
        if not isinstance(p, dict):
            continue
        spec = _pin_spec(p)
        rec = dict(spec)
        for k, v in p.items():
            if k == "spec":
                continue
            rec.setdefault(k, v)
            if k in ("source_id", "place", "covered", "audio_steps", "steps",
                     "overhang", "audio_phase", "kind"):
                rec[k] = v
        if rec.get("source_frames") is None:
            rec["source_frames"] = p.get("covered") or spec.get("source_frames") or 0
        out.append(rec)
    return out


def parse_pins(header):
    return normalize_pins(header.get("pins"))


def _mask_profile(covered, steps, place, ramp_frames=0, edge=0.0, deep=0.0):
    steps = int(steps)
    covered = int(covered)
    edge = min(1.0, max(0.0, float(edge)))
    deep = min(1.0, max(0.0, float(deep)))
    ramp_frames = max(0, int(ramp_frames))
    if steps <= 0:
        return []
    if ramp_frames <= 0 or edge == deep:
        return [deep] * steps
    starts = step_offsets(steps)
    ends = list(starts[1:]) + [covered]
    if place == "before":
        dist = [covered - e for e in ends]
    else:
        dist = [s for s in starts]
    span = float(ramp_frames)
    return [edge + (deep - edge) * min(1.0, max(0.0, d / span)) for d in dist]


def handover_frames(covered, place, ramp_frames=0, edge=0.0, deep=0.0,
                    decode_edge=False):
    covered = int(covered)
    if ramp_frames <= 0 and float(deep) >= 1.0:
        return 0 if place == "before" else covered
    steps = steps_for_frames(covered)
    if steps is None:
        return 0 if place == "after" else covered
    prof = _mask_profile(covered, steps, place, ramp_frames, edge, deep)
    held = [k for k, v in enumerate(prof) if v == 0.0]
    if not held:
        return 0 if place == "after" else covered
    starts = step_offsets(steps)
    if place == "after":
        if decode_edge and held[:2] == [0, 1] and steps > 2:
            return int(starts[2])
        return int(starts[held[0]])
    ends = list(starts[1:]) + [covered]
    if decode_edge and held[-1] == steps - 1 and steps > 1:
        return int(starts[steps - 1])
    return int(ends[held[-1]])


def pin_handover(pin, place):
    spec = _pin_spec(pin)
    return handover_frames(
        int(pin.get("source_frames", pin.get("covered", 0)) or 0),
        place,
        int(spec.get("mask_ramp_frames", pin.get("mask_ramp_frames", 0)) or 0),
        float(spec.get("mask_ramp_edge", pin.get("mask_ramp_edge", 0.0)) or 0.0),
        float(spec.get("mask_hold", pin.get("mask_hold", 0.0)) or 0.0),
        decode_edge=bool(spec.get("handover_edge", pin.get("handover_edge", False))),
    )


def pins_trim_totals(pins):
    head = tail = 0
    for p in (pins or []):
        covered = int(p.get("covered", p.get("source_frames", 0)) or 0)
        spec = _pin_spec(p)
        place = p.get("place")
        edge = bool(spec.get("handover_edge", p.get("handover_edge", False)))
        shape = (
            int(spec.get("mask_ramp_frames", p.get("mask_ramp_frames", 0)) or 0),
            float(spec.get("mask_ramp_edge", p.get("mask_ramp_edge", 0.0)) or 0.0),
            float(spec.get("mask_hold", p.get("mask_hold", 0.0)) or 0.0),
        )
        if place == "before":
            head += handover_frames(covered, "before", *shape, decode_edge=edge)
        elif place == "after":
            tail += covered - handover_frames(covered, "after", *shape, decode_edge=edge)
    return int(head), int(tail)


def _with_pins_from_header(header):
    return parse_pins(header)


def _extend_parent(header):
    if header.get("relation") == "extends":
        return (header.get("parent_id"), int(header.get("parent_join_frame", 0) or 0))
    if header.get("relation"):
        return None
    for s in parse_pins(header):
        if s.get("place") == "before" and s.get("source_id"):
            return (s["source_id"],
                    int(s.get("source_start", 0) or 0) + pin_handover(s, "before"))
    return None


def _prepend_child(header):
    if header.get("relation") == "prepends":
        return (header.get("parent_id"), int(header.get("parent_join_frame", 0) or 0))
    if header.get("relation"):
        return None
    for s in parse_pins(header):
        if s.get("place") == "after" and s.get("source_id"):
            return (s["source_id"],
                    int(s.get("source_start", 0) or 0) + pin_handover(s, "after"))
    return None


def _linked(lh, rh):
    ex = _extend_parent(rh)
    if ex and ex[0] and ex[0] == lh.get("self_id"):
        return True
    pr = _prepend_child(lh)
    return bool(pr and pr[0] and pr[0] == rh.get("self_id"))


def _derive_seam(left, right):
    lh, rh = left.get("header"), right.get("header")
    if not lh or not rh:
        return None, 0
    l_id, r_id = lh.get("self_id"), rh.get("self_id")
    ex = _extend_parent(rh)
    if ex and ex[0] == l_id:
        join = ex[1]
        exit_f = join - int(lh.get("pinned_head_frames", 0) or 0)
        delivered = int(lh.get("delivered_frames", 0) or 0)
        if 0 < exit_f <= delivered:
            return (None if exit_f == delivered else exit_f), 0
    pr = _prepend_child(lh)
    if pr and pr[0] == r_id:
        join = pr[1]
        enter = join - int(rh.get("pinned_head_frames", 0) or 0)
        delivered = int(rh.get("delivered_frames", 0) or 0)
        if 0 <= enter < delivered:
            return None, enter
    return None, 0


def shown_cuts(lines, headers, derive=None):
    cuts = [[None, None] for _ in headers]
    for i in range(1, len(headers)):
        if derive is not None and not derive[i]:
            continue
        if not _linked(headers[i - 1], headers[i]):
            continue
        exit_f, enter_f = _derive_seam(
            {"clip": lines[i - 1], "header": headers[i - 1]},
            {"clip": lines[i], "header": headers[i]})
        if cuts[i - 1][1] is None and exit_f is not None:
            cuts[i - 1][1] = int(exit_f)
        if cuts[i][0] is None and enter_f:
            cuts[i][0] = int(enter_f)
    return cuts


def timeline_pin(header, ids):
    pins = parse_pins(header)
    if len(pins) != 1:
        return None
    p = pins[0]
    j = ids.get(p.get("source_id"))
    if j is None or p.get("source_kind", "clip") not in ("clip", "clip_pixels"):
        return None
    start = int(p.get("source_start", 0) or 0)
    covered = int(p.get("source_frames", p.get("covered", 0)) or 0)
    raw = int(header.get("raw_frames", 0) or 0)
    join = int(header.get("parent_join_frame", 0) or 0)
    if p.get("place") == "before":
        return (j, start, join, "extends")
    if p.get("place") == "after":
        return (j, start - (raw - covered), join, "prepends")
    return None


def _marker_starts(lines, headers, cuts):
    starts, t = [], 0
    for (enter, exit_), header in zip(cuts, headers):
        enter = enter or 0
        delivered = int(header.get("delivered_frames", 0) or 0)
        head = int(header.get("pinned_head_frames", 0) or 0)
        starts.append(t - enter - head)
        end = exit_ if exit_ is not None else delivered
        t += max(0, end - enter)
    return starts


def raw_starts(lines, headers, cuts=None):
    if cuts is None:
        cuts = shown_cuts(lines, headers)
    starts = _marker_starts(lines, headers, cuts)
    ids = {h.get("self_id"): i for i, h in enumerate(headers) if h.get("self_id")}
    rel = [timeline_pin(h, ids) for h in headers]
    for _ in range(len(headers)):
        moved = False
        for i, r in enumerate(rel):
            if r is None or r[0] == i:
                continue
            want = starts[r[0]] + r[1]
            if starts[i] != want:
                starts[i] = want
                moved = True
        if not moved:
            break
    return starts


def _owners(spans, junctions, total):
    owner = [-1] * int(total)
    for i, (s, n) in enumerate(spans):
        for t in range(max(0, int(s)), min(int(total), int(s) + int(n))):
            if owner[t] < 0:
                owner[t] = i
    for i, kind, at in junctions:
        s, n = spans[i]
        lo, hi = (max(s, at), s + n) if kind == "extends" else (s, min(at, s + n))
        for t in range(max(0, lo), min(int(total), hi)):
            owner[t] = i
    return owner


def timeline_layout(lines, headers, audio_ticks, cuts=None):
    if cuts is None:
        cuts = shown_cuts(lines, headers)
    starts_frames = raw_starts(lines, headers, cuts)
    first = min(starts_frames) if starts_frames else 0
    steps, ticks = [], []
    for i, (header, start, a_len) in enumerate(zip(headers, starts_frames, audio_ticks)):
        rel = start - first
        s = steps_for_frames(rel)
        if s is None:
            lo_ok = next((f for f in range(rel, -1, -1) if steps_for_frames(f) is not None), rel)
            hi_ok = next((f for f in range(rel, rel + 20) if steps_for_frames(f) is not None), rel)
            raise ValueError(
                "Tela H3 Joint Latent: %s would start %d frames into its stretch "
                "of the timeline, which is not on the latent grid (nearest: %d and %d)."
                % (clip_name(lines[i]) if i < len(lines) else "a clip", rel, lo_ok, hi_ok))
        n = frames_to_latents(int(header.get("raw_frames", 0) or 0))
        steps.append((int(s), int(n)))
        ticks.append((int(audio_total(rel)), int(a_len)))
    total_steps = max(s + n for s, n in steps)
    total_frames = pixel_frames(total_steps)
    total_ticks = max(audio_total(total_frames), max(t + n for t, n in ticks) if ticks else 0)

    ids = {h.get("self_id"): i for i, h in enumerate(headers) if h.get("self_id")}
    j_steps, j_ticks = [], []
    for i, header in enumerate(headers):
        r = timeline_pin(header, ids)
        if r is None or r[0] == i:
            continue
        j, _start, join, kind = r
        at = starts_frames[j] - first + join
        js = steps_for_frames(at)
        if js is None:
            continue
        j_steps.append((i, kind, js))
        j_ticks.append((i, kind, audio_total(at)))
    owner_steps = _owners(steps, j_steps, int(total_steps))
    owner_ticks = _owners(ticks, j_ticks, int(total_ticks))

    for i, ((enter, exit_), header) in enumerate(zip(cuts, headers)):
        base = starts_frames[i] - first + int(header.get("pinned_head_frames", 0) or 0)
        lo_f = base + int(enter or 0)
        hi_f = base + int(exit_ if exit_ is not None
                          else int(header.get("delivered_frames", 0) or 0))
        lo_s = steps_for_frames(lo_f) if lo_f > 0 else 0
        hi_s = steps_for_frames(hi_f)
        if lo_s is None or hi_s is None or hi_f <= lo_f:
            continue
        for t in range(max(0, lo_s), min(int(total_steps), hi_s)):
            owner_steps[t] = i
        for t in range(max(0, audio_total(lo_f)), min(int(total_ticks), audio_total(hi_f))):
            owner_ticks[t] = i

    heads, hard = [], []
    for header in headers:
        pins = parse_pins(header)
        heads.append(int(header.get("pinned_head_frames", 0) or 0))
        hard.append(bool(
            len(pins) == 1 and pins[0].get("place") == "before"
            and pins[0].get("source_id") in ids
            and pins[0].get("mode", "masked") == "masked"
            and not pins[0].get("mask_ramp_frames")
            and not pins[0].get("mask_hold")))
    return {
        "steps": steps, "ticks": ticks,
        "starts": [int(s - first) for s in starts_frames],
        "total_steps": int(total_steps), "total_frames": int(total_frames),
        "total_ticks": int(total_ticks),
        "owner_steps": owner_steps, "owner_ticks": owner_ticks,
        "heads": heads, "hard_hold": hard,
    }


def shown_range(layout, headers, cuts):
    starts, heads = layout["starts"], layout["heads"]
    lo = starts[0] + heads[0] + int(cuts[0][0] or 0)
    exit_ = cuts[-1][1]
    if exit_ is None:
        exit_ = int(headers[-1].get("delivered_frames", 0) or 0)
    hi = starts[-1] + heads[-1] + int(exit_)
    return int(lo), int(hi)


def crop_range(total_steps, lo, hi):
    total = int(total_steps)
    cs_f = max(0, ((int(lo) - FRAMES_PER_GROUP) // _CROP_FRAMES) * _CROP_FRAMES)
    cs = (cs_f // _CROP_FRAMES) * _CROP_STEPS
    want = int(hi) + FRAMES_PER_GROUP
    ce = cs
    while ce < total and frame_at_latent(ce) < want:
        ce += 1
    while ce < total and (ce - cs) % LATENTS_PER_GROUP != LATENT_BASE:
        ce += 1
    return int(cs), int(min(ce, total))


def crop_layout(layout, cs, ce):
    cs, ce = int(cs), int(ce)
    cs_f = frame_at_latent(cs)
    ta = audio_total(cs_f)
    tb = (int(layout["total_ticks"]) if ce >= int(layout["total_steps"])
          else audio_total(frame_at_latent(ce)))
    out = dict(layout)
    out["steps"] = [(int(s) - cs, int(n)) for s, n in layout["steps"]]
    out["ticks"] = [(int(t) - ta, int(m)) for t, m in layout["ticks"]]
    out["starts"] = [int(s) - cs_f for s in layout["starts"]]
    out["owner_steps"] = list(layout["owner_steps"][cs:ce])
    out["owner_ticks"] = list(layout["owner_ticks"][ta:tb])
    out["total_steps"] = ce - cs
    out["total_frames"] = pixel_frames(ce - cs)
    out["total_ticks"] = tb - ta
    out["crop"] = {"steps": [cs, ce], "frames": [cs_f, frame_at_latent(ce)],
                   "ticks": [ta, tb]}
    return out


def assemble(videos, audios, layout):
    v0, a0 = videos[0], audios[0]
    T, A = layout["total_steps"], layout["total_ticks"]
    video = torch.zeros(tuple(v0.shape[:2]) + (T,) + tuple(v0.shape[3:]), dtype=v0.dtype)
    audio = torch.zeros(tuple(a0.shape[:-1]) + (A,), dtype=a0.dtype)
    v_owner = torch.tensor(layout["owner_steps"], dtype=torch.long)
    a_owner = torch.tensor(layout["owner_ticks"], dtype=torch.long)
    v_written = v_owner >= 0
    a_written = a_owner >= 0

    def inside(start, n, total):
        lo = max(0, int(start))
        hi = min(int(total), int(start) + int(n))
        return lo, max(lo, hi)

    for i, (v, a) in enumerate(zip(videos, audios)):
        s, n = layout["steps"][i]
        if int(v.shape[2]) != int(n):
            raise ValueError("Tela H3 Joint Latent: clip %d's latent has %d steps "
                             "but its header says %d" % (i, int(v.shape[2]), int(n)))
        if tuple(v.shape[3:]) != tuple(v0.shape[3:]):
            raise ValueError("Tela H3 Joint Latent: clip %d is %s, clip 0 is %s; "
                             "one timeline needs one size"
                             % (i, tuple(v.shape[3:]), tuple(v0.shape[3:])))
        lo, hi = inside(s, n, T)
        idx = torch.nonzero(v_owner[lo:hi] == i).flatten() + lo
        if len(idx):
            video[:, :, idx] = v[:, :, (idx - s).long()].to(video.dtype)
        t, m = layout["ticks"][i]
        lo, hi = inside(t, min(int(m), int(a.shape[-1])), A)
        aidx = torch.nonzero(a_owner[lo:hi] == i).flatten() + lo
        if len(aidx):
            audio[..., aidx] = a[..., (aidx - t).long()].to(audio.dtype)
    if not v_written.all():
        holes = torch.nonzero(~v_written).flatten().tolist()
        raise ValueError("Tela H3 Joint Latent: seamless stretch has holes at "
                         "latent step(s) %s" % holes[:12])
    if not a_written.all():
        for j in torch.nonzero(~a_written).flatten().tolist():
            if j > 0:
                audio[..., j] = audio[..., j - 1]
    return video, audio


def _segment_breaks(headers):
    out = [False] * len(headers)
    for i in range(1, len(headers)):
        out[i] = not _linked(headers[i - 1], headers[i])
    return out


def split_segments(items, headers):
    breaks = _segment_breaks(headers)
    segs, gap, c = [], 0, 0
    for kind, value in items:
        if kind == "gap":
            gap += int(value)
            continue
        if not segs or gap or breaks[c]:
            segs.append({"clips": [], "gap_before": gap, "gap_after": 0})
            gap = 0
        segs[-1]["clips"].append(c)
        c += 1
    if segs:
        segs[-1]["gap_after"] = gap
    return segs


# --------------------------------------------------------------------------- #
# source loading (Studio bundles, decoded take sidecars, raw video encoding)
# --------------------------------------------------------------------------- #
def _normalize_header_from_bundle(meta, video, audio):
    raw_steps = int(video.shape[2])
    raw_frames = int(pixel_frames(raw_steps))
    pins = normalize_pins(meta.get("pins") or [])
    head, tail = pins_trim_totals(pins)
    play_frames = meta.get("play_frames")
    if play_frames is None:
        delivered = int(meta.get("delivered_frames") or (raw_frames - head - tail))
    else:
        delivered = int(play_frames)
    header = {
        "self_id": str(meta.get("token") or meta.get("self_id") or ""),
        "raw_frames": raw_frames,
        "raw_steps": raw_steps,
        "pinned_head_frames": int(head),
        "pinned_tail_frames": int(tail),
        "delivered_frames": int(delivered),
        "pins": pins,
        "relation": str(meta.get("relation") or ""),
        "parent_id": str(meta.get("parent_id") or ""),
        "parent_join_frame": int(meta.get("parent_join_frame") or 0),
        "play_start": int(meta.get("play_start") or 0),
        "play_frames": delivered,
    }
    return header


def _normalize_header_from_mctx(meta, video, audio):
    raw_steps = int(video.shape[2])
    raw_frames = int(meta.get("raw_frames") or pixel_frames(raw_steps))
    pins = normalize_pins(meta.get("pins") or [])
    header = {
        "self_id": str(meta.get("self_id") or ""),
        "raw_frames": raw_frames,
        "raw_steps": raw_steps,
        "pinned_head_frames": int(meta.get("pinned_head_frames") or 0),
        "pinned_tail_frames": int(meta.get("pinned_tail_frames") or 0),
        "delivered_frames": int(meta.get("delivered_frames") or raw_frames),
        "pins": pins,
        "relation": str(meta.get("relation") or ""),
        "parent_id": str(meta.get("parent_id") or ""),
        "parent_join_frame": int(meta.get("parent_join_frame") or 0),
        "play_start": 0,
        "play_frames": int(meta.get("delivered_frames") or raw_frames),
    }
    return header


def _finalize_links(headers):
    """Fill relation/parent_id/parent_join_frame for Studio bundle headers."""
    ids = {h.get("self_id"): i for i, h in enumerate(headers) if h.get("self_id")}
    done = set()
    for i, h in enumerate(headers):
        if h.get("relation") and h.get("parent_join_frame"):
            continue
        pins = parse_pins(h)
        if len(pins) != 1 or not pins[0].get("source_id"):
            continue
        p = pins[0]
        place = p.get("place")
        if place not in ("before", "after"):
            continue
        parent_id = p["source_id"]
        h["parent_id"] = parent_id
        h["relation"] = "extends" if place == "before" else "prepends"
        j = ids.get(parent_id)
        if place == "before" and j is not None and j != i:
            # Match the decoded take's saved join: the parent's delivered
            # span (after its own pinned head) ends at the junction.
            h["parent_join_frame"] = (int(headers[j].get("pinned_head_frames", 0) or 0)
                                      + int(headers[j].get("delivered_frames", 0) or 0))
        else:
            h["parent_join_frame"] = (int(p.get("source_start", 0) or 0)
                                      + pin_handover(p, place))
        done.add(i)
    return headers


def load_source(path, vae=None, audio_vae=None, width=0, height=0):
    """Load one sequence item -> source record with video/audio tensors."""
    line = str(path or "").strip()
    abs_path = resolve_source_path(line)
    low = abs_path.lower()
    if low.endswith(".h3latent.safetensors") and os.path.isfile(abs_path):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(abs_path, framework="pt", device="cpu") as f:
            md = dict(f.metadata() or {})
        if md.get("format") != BUNDLE_FORMAT:
            raise ValueError("%s is not an H3 Studio latent bundle (format=%r)"
                             % (abs_path, md.get("format")))
        meta = json.loads(md.get("meta") or "{}")
        tensors = load_file(abs_path, device="cpu")
        video, audio = tensors["video"], tensors["audio"]
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if audio.ndim == 3:
            audio = audio.unsqueeze(0)
        header = _normalize_header_from_bundle(meta, video, audio)
        return {"path": line, "abs": abs_path, "kind": "bundle",
                "video": video, "audio": audio, "meta": meta,
                "header": header, "cond_rel": line}
    if os.path.isfile(abs_path):
        side = abs_path if low.endswith(".mctx.safetensors") else mctx_sidecar_path(abs_path)
        if os.path.isfile(side):
            from safetensors import safe_open
            from safetensors.torch import load_file
            with safe_open(side, framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {})
            tensors = load_file(side, device="cpu")
            video, audio = tensors["video"], tensors["audio"]
            if video.ndim == 4:
                video = video.unsqueeze(0)
            if audio.ndim == 3:
                audio = audio.unsqueeze(0)
            header = _normalize_header_from_mctx(meta, video, audio)
            video_path = abs_path[:-len(".mctx.safetensors")] if low.endswith(".mctx.safetensors") else abs_path
            return {"path": line, "abs": video_path, "kind": "take",
                    "video": video, "audio": audio, "meta": meta,
                    "header": header, "cond_rel": line}
        # arbitrary saved video: encode through the H3 VAEs
        if not low.endswith(".mctx.safetensors"):
            enc = encode_video_to_av(abs_path, vae, audio_vae, width=width, height=height)
            video, audio = enc["video"], enc["audio"]
            header = {
                "self_id": enc["self_id"],
                "raw_frames": int(pixel_frames(video.shape[2])),
                "raw_steps": int(video.shape[2]),
                "pinned_head_frames": 0, "pinned_tail_frames": 0,
                "delivered_frames": int(pixel_frames(video.shape[2])),
                "pins": [], "relation": "", "parent_id": "",
                "parent_join_frame": 0,
                "play_start": 0,
                "play_frames": int(pixel_frames(video.shape[2])),
            }
            return {"path": line, "abs": abs_path, "kind": "video",
                    "video": video, "audio": audio, "meta": enc["meta"],
                    "header": header, "cond_rel": line}
    raise FileNotFoundError("Tela H3 Joint Latent: source not found: %s" % line)


def build_joint(sources, lines=None):
    """Lay loaded sources onto joint AV latents -> list of (latent, layout)."""
    if not sources:
        raise ValueError("Tela H3 Joint Latent: the sequence is empty.")
    headers = _finalize_links([dict(s["header"]) for s in sources])
    for s, h in zip(sources, headers):
        s["header"] = h
    if lines is None:
        lines = [clip_name(s["path"]) for s in sources]
    # Build items with gaps interspersed if lines had gap markers.  The
    # common case (one bundle path per line) has no gaps.
    items = [("clip", lines[i]) for i in range(len(lines))]
    segs = split_segments(items, headers)
    results = []
    for k, seg in enumerate(segs):
        idxs = seg["clips"]
        seg_headers = [headers[i] for i in idxs]
        seg_lines = [lines[i] for i in idxs]
        seg_sources = [sources[i] for i in idxs]
        cuts = shown_cuts(seg_lines, seg_headers)
        audios = [s["audio"] for s in seg_sources]
        layout = timeline_layout(seg_lines, seg_headers, [int(a.shape[-1]) for a in audios],
                                 cuts=cuts)
        lo, hi = shown_range(layout, seg_headers, cuts)
        if hi <= lo:
            raise ValueError("Tela H3 Joint Latent: the cut shows nothing of %s"
                             % ", ".join(seg_lines))
        cs, ce = crop_range(layout["total_steps"], lo, hi)
        full_frames = layout["total_frames"]
        layout = crop_layout(layout, cs, ce)
        cs_f = layout["crop"]["frames"][0]
        video, audio = assemble([s["video"] for s in seg_sources], audios, layout)
        record = dict(layout)
        record.update({
            "clips": list(seg_lines),
            "lines": list(seg_lines),
            "keep_frames": [int(lo - cs_f), int(hi - cs_f)],
            "segment": int(k), "segments": int(len(segs)),
            "gap_before": int(seg["gap_before"]),
            "gap_after": int(seg["gap_after"]),
            "total_frames_full": int(full_frames),
            "wrap_tie": None,
            "loop": False,
            "source_kinds": [s.get("kind") for s in seg_sources],
            "source_meta": [s.get("meta") or {} for s in seg_sources],
        })
        latent = {"samples": _nested_tensor((video, audio))}
        results.append((latent, record))
    return results


def _nested_tensor(tensors):
    try:
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor(tuple(tensors))
    except Exception:
        return tuple(tensors)


def unpack_av(latent):
    """LATENT dict -> (video, audio) tensors (audio may be None)."""
    if isinstance(latent, dict):
        samples = latent.get("samples")
    else:
        samples = latent
    tensors = getattr(samples, "tensors", None)
    if tensors is not None and len(tensors) >= 2:
        return tensors[0], tensors[1]
    if isinstance(samples, (tuple, list)) and len(samples) >= 2:
        return samples[0], samples[1]
    if getattr(samples, "ndim", 0) == 5:
        parts = samples.unbind()
        if len(parts) >= 2 and int(parts[1].shape[1]) == 32:
            return parts[0], parts[1]
    return samples, None


# --------------------------------------------------------------------------- #
# generic video / audio encode (arbitrary MP4 -> H3 AV latent)
# --------------------------------------------------------------------------- #
def _decode_audio_wave(path, target_sr):
    """Decode the first audio stream -> (torch [1,2,N] float32 | None, sr)."""
    import av
    import numpy as np
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=int(target_sr))
            chunks = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray())
            tail = resampler.resample(None)
            for out in (tail or []):
                chunks.append(out.to_ndarray())
    except Exception:
        return None
    if not chunks:
        return None
    arr = np.concatenate(chunks, axis=1)
    return torch.from_numpy(arr).float().unsqueeze(0), int(target_sr)


def _decode_video_frames(path, width, height, fps=FPS):
    """Decode video frames resized/cover-cropped to width x height at 24 fps."""
    import av
    from PIL import Image, ImageOps
    frames = []
    chosen = []
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("Tela H3 Video Encoder: %s has no video stream" % path)
        stream = container.streams.video[0]
        rate = stream.average_rate
        src_fps = float(rate) if rate else float(fps)
        direct = abs(src_fps - float(fps)) < 0.05
        time_base = float(stream.time_base) if stream.time_base else None
        last_idx = -1
        prev_img = None
        first_img = None
        for frame in container.decode(stream):
            img = frame.to_image()
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = ImageOps.fit(img, (int(width), int(height)),
                               method=Image.BILINEAR, centering=(0.5, 0.5))
            if direct:
                frames.append(img)
                continue
            t = frame.time
            if t is None and frame.pts is not None and time_base:
                t = frame.pts * time_base
            if t is None:
                t = len(frames) / max(src_fps, 1e-6)
            idx = int(round(float(t) * float(fps)))
            if idx < 0:
                idx = 0
            if first_img is None:
                first_img = img
            if idx == 0 and not chosen:
                chosen.append(img)
                last_idx = 0
                prev_img = img
                continue
            while last_idx + 1 < idx:
                frames.append(prev_img if prev_img is not None else img)
                last_idx += 1
            if idx == last_idx and frames:
                frames[-1] = img
            elif idx > last_idx:
                frames.append(img)
                last_idx = idx
            prev_img = img
    if not frames and first_img is not None:
        frames.append(first_img)
    return frames


def encode_video_to_av(path, vae, audio_vae, width=0, height=0):
    """Encode a plain video file -> H3 AV latent pair + metadata."""
    if vae is None or audio_vae is None:
        raise ValueError("Tela H3 Video Encoder: vae and audio_vae are required to "
                         "encode a video that has no saved latent sidecar.")
    import numpy as np
    import av
    with av.open(path) as c:
        if not c.streams.video:
            raise ValueError("Tela H3 Video Encoder: %s has no video stream" % path)
        s = c.streams.video[0]
        src_w, src_h = int(s.codec_context.width), int(s.codec_context.height)
    tw = int(width or max(32, math.ceil(src_w / 32.0) * 32))
    th = int(height or max(32, math.ceil(src_h / 32.0) * 32))
    tw = max(32, int(round(tw / 32.0)) * 32)
    th = max(32, int(round(th / 32.0)) * 32)
    images = _decode_video_frames(path, tw, th)
    if not images:
        raise ValueError("Tela H3 Video Encoder: %s has no decodable frames" % path)
    n = len(images)
    target = snap_run_nearest(n)
    target = max(FRAME_BASE, target)
    if n > target:
        images = images[:target]
    while len(images) < target:
        images.append(images[-1])
    arr = np.stack([np.asarray(im, dtype=np.uint8) for im in images], axis=0)
    frames = torch.from_numpy(arr).float() / 255.0  # [F,H,W,3]
    z = vae.encode(frames)
    if z.ndim == 4:
        z = z.unsqueeze(0)
    z = z.detach().cpu().float()
    want_t = frames_to_latents(target)
    if int(z.shape[2]) != int(want_t):
        # clean up the odd edge if a VAE returns a slightly different count
        if int(z.shape[2]) > int(want_t):
            z = z[:, :, :want_t]
        else:
            z = torch.cat([z, z[:, :, -1:].expand(-1, -1, want_t - int(z.shape[2]), -1, -1)], dim=2)
    sr_out = int(getattr(audio_vae, "audio_sample_rate", 32000) or 32000)
    wave_pair = _decode_audio_wave(path, sr_out)
    wave = wave_pair[0] if wave_pair is not None else None
    audio_t = int(round(target / float(FPS) * AUDIO_LATENT_FPS))
    if wave is not None:
        w = wave[0] if wave.ndim == 3 else wave  # [2,N]
        want_n = int(round(target / float(FPS) * sr_out))
        if int(w.shape[-1]) < want_n:
            w = torch.cat([w, torch.zeros((w.shape[0], want_n - int(w.shape[-1])),
                                          dtype=w.dtype)], dim=-1)
        else:
            w = w[..., :want_n]
        al = audio_vae.encode(w.transpose(0, 1).unsqueeze(0))  # [1,32,2,T]
        if al.ndim == 3:
            al = al.unsqueeze(0)
        al = al.detach().cpu().float()
        if int(al.shape[-1]) > audio_t:
            al = al[..., :audio_t]
        elif int(al.shape[-1]) < audio_t:
            al = torch.cat([al, al[..., -1:].expand(
                list(al.shape[:-1]) + [audio_t - int(al.shape[-1])])], dim=-1)
    else:
        al = torch.zeros((z.shape[0], 32, 2, audio_t), dtype=torch.float32)
    st = os.stat(path)
    token = "video:" + hashlib.sha1(
        (os.path.abspath(path) + ":" + str(st.st_size) + ":" + str(st.st_mtime_ns)).encode("utf-8")
    ).hexdigest()
    return {
        "video": z, "audio": al,
        "self_id": token,
        "meta": {"source_video": os.path.abspath(path), "width": tw, "height": th,
                 "frames": int(target)},
    }


# --------------------------------------------------------------------------- #
# conditioning table loading / splicing
# --------------------------------------------------------------------------- #
def without_table(cond):
    out = []
    for entry in cond or []:
        if isinstance(entry, (list, tuple)) and len(entry) == 2 \
                and isinstance(entry[1], dict) and JOINT_COND_KEY in entry[1]:
            extras = dict(entry[1])
            extras.pop(JOINT_COND_KEY, None)
            out.append([entry[0], extras])
        else:
            out.append(entry)
    return out


def build_conditioning_table(layout, clip=None, prompt=""):
    """Load per-clip conditioning for a joint layout (independent of OBVPM)."""
    tables = []
    spans, conds = [], []
    clips = list(layout.get("clips") or [])
    outer = [int(o) for o in (layout.get("owner_steps") or [])]
    owners = list(outer)
    meta_list = layout.get("source_meta") or []
    for i, name in enumerate(clips):
        cond = None
        cpath = ""
        try:
            meta = meta_list[i] if i < len(meta_list) else None
            cond, cpath = load_condition_for_clip(name, meta=meta)
        except Exception:
            cond = None
        if not cond and clip is not None:
            tokens = clip.tokenize(prompt or "")
            cond = clip.encode_from_tokens_scheduled(tokens)
        if not cond:
            raise ValueError(
                "Tela H3 Joint Conditioning: %s has no saved .cond beside it%s "
                "so there is nothing to condition a refine on. Use the 2K IC "
                "refiner (Tela H3 2K IC Refiner Encode builds its own IC "
                "conditioning from the latent) or wire a fallback prompt."
                % (name, (" (" + cpath + ")") if cpath else ""))
        s, n = int(layout["steps"][i][0]), int(layout["steps"][i][1])
        inner = None
        try:
            inner = cond[0][1].get(JOINT_COND_KEY)
        except Exception:
            inner = None
        if not (inner and inner.get("conds") and inner.get("spans")):
            index = len(tables)
            tables.append(name)
            spans.append([s, n])
            conds.append(without_table(cond))
            for t, o in enumerate(outer):
                if o == i:
                    owners[t] = index
            continue
        base = len(tables)
        inner_names = list(inner.get("clips") or [])
        inner_spans = list(inner.get("spans") or [])
        inner_conds = list(inner.get("conds") or [])
        for j, (c2, (s2, n2)) in enumerate(zip(inner_conds, inner_spans)):
            tables.append("%s: %s" % (name, inner_names[j] if j < len(inner_names) else j))
            spans.append([s + int(s2), int(n2)])
            conds.append(without_table(c2))
        inner_owners = [int(o) for o in (inner.get("owners") or [])]
        for t, o in enumerate(outer):
            if o != i:
                continue
            rel = t - s
            o2 = inner_owners[rel] if 0 <= rel < len(inner_owners) else -1
            if o2 < 0:
                o2 = next((j for j, (s2, n2) in enumerate(inner_spans)
                           if int(s2) <= rel < int(s2) + int(n2)), 0)
            owners[t] = base + o2
    return {"clips": tables, "spans": spans, "conds": conds,
            "owners": owners, "wrap_tie": layout.get("wrap_tie")}


def conditioning_from_table(table):
    if not table.get("conds"):
        raise ValueError("Tela H3 Joint Conditioning: no clip conditioning built")
    out = []
    for entry in table["conds"][0]:
        extras = dict(entry[1])
        extras[JOINT_COND_KEY] = table
        out.append([entry[0], extras])
    return out


# --------------------------------------------------------------------------- #
# audio hold / render
# --------------------------------------------------------------------------- #
def hold_audio(latent, audio_denoise=0.0):
    if not isinstance(latent, dict):
        raise ValueError("Tela H3 Joint Audio Mask: expected a LATENT dict")
    if latent.get("noise_mask") is not None:
        raise ValueError("Tela H3 Joint Audio Mask: the latent already carries a noise mask")
    video, audio = unpack_av(latent)
    if audio is None:
        raise ValueError("Tela H3 Joint Audio Mask: latent has no audio stream")
    fill = min(1.0, max(0.0, float(audio_denoise)))
    video_mask = torch.ones((1, 1) + tuple(video.shape[2:]),
                            device=video.device, dtype=torch.float32)
    audio_mask = torch.full((1, 1) + tuple(audio.shape[2:]), fill,
                            device=audio.device, dtype=torch.float32)
    out = dict(latent)
    out["noise_mask"] = _nested_tensor((video_mask, audio_mask))
    return out


def decode_audio_latent(audio_vae, audio_tensor):
    """Audio latent -> {'waveform': [1,C,N] float, 'sample_rate': int}."""
    from comfy_extras.nodes_audio import vae_decode_audio
    return vae_decode_audio(audio_vae, {"samples": audio_tensor})


def window_plan(total_steps, window_steps):
    total = int(total_steps)
    step = max(5, (int(window_steps) // 5) * 5)
    out, s = [], 0
    while s < total:
        e = min(s + step, total)
        if total - e < 5:
            e = total
        out.append((s, e, max(s - 5, 0), min(e + 2, total)))
        s = e
    return out


def decode_video_windows(vae, video, window_steps, keep_lo=None, keep_hi=None):
    """Yield [n,H,W,3] float blocks covering the kept frame range."""
    total_steps = int(video.shape[2])
    total_frames = pixel_frames(total_steps)
    lo = 0 if keep_lo is None else max(0, int(keep_lo))
    hi = total_frames if keep_hi is None else min(total_frames, int(keep_hi))
    plan = window_plan(total_steps, window_steps)
    produced = 0
    for (s, e, s0, e1) in plan:
        part = vae.decode(video[:, :, s0:e1])
        part = part.reshape(-1, *part.shape[-3:])
        skip = frame_at_latent(s) - frame_at_latent(s0)
        want = ((frame_at_latent(e) - frame_at_latent(s))
                if e < total_steps else total_frames - frame_at_latent(s))
        block = part[skip:skip + want]
        if int(block.shape[0]) != want:
            raise RuntimeError(
                "Tela H3 Joint Render: decoding steps %d..%d gave %d frames, expected %d"
                % (s0, e1, int(part.shape[0]), skip + want))
        block_start = produced
        block_end = produced + want
        a = max(lo, block_start)
        b = min(hi, block_end)
        if b > a:
            yield block[a - block_start:b - block_start].detach().cpu().float()
        produced = block_end


def _waveform_to_2ch(audio):
    wave = audio["waveform"]
    if not torch.is_tensor(wave):
        wave = torch.as_tensor(wave)
    w = wave.detach().float().cpu()
    while w.ndim > 2:
        w = w[0]
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    elif w.shape[0] > 2:
        w = w[:2]
    return w, int(audio["sample_rate"])


def _trim_wave(w, sr, frames, fps=FPS):
    n = int(round(int(frames) / float(fps) * sr))
    if int(w.shape[-1]) < n:
        w = torch.cat([w, torch.zeros((w.shape[0], n - int(w.shape[-1])), dtype=w.dtype)], dim=-1)
    else:
        w = w[..., :n]
    return w


def encode_mp4_stream(path, blocks, total_frames, width, height, audio, crf=19,
                      fps=FPS, metadata=None):
    """Encode RGB float blocks [n,H,W,3] + optional audio dict to MP4."""
    import subprocess
    exe = None
    for var in ("TELA_FFMPEG_PATH", "OBVPM_FFMPEG_PATH", "VHS_FORCE_FFMPEG_PATH"):
        cand = os.environ.get(var)
        if cand and os.path.isfile(cand):
            exe = cand
            break
    if exe is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            cand = get_ffmpeg_exe()
            if cand and os.path.isfile(cand):
                exe = cand
        except Exception:
            exe = None
    if exe is None:
        import shutil
        exe = shutil.which("ffmpeg")
    if exe is not None:
        _encode_ffmpeg(exe, path, blocks, total_frames, width, height, audio, crf, fps)
        return
    # fallback: core's in-process writer (gathers frames in RAM)
    blocks_list = list(blocks)
    all_frames = torch.cat(blocks_list, 0) if blocks_list else torch.zeros(0, height, width, 3)
    _encode_core(path, all_frames, audio, crf, fps)


def _encode_ffmpeg(exe, path, blocks, total_frames, width, height, audio, crf, fps):
    import subprocess
    audio_path = None
    args = [exe, "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "%dx%d" % (int(width), int(height)), "-r", str(fps), "-i", "-"]
    try:
        if audio is not None:
            w, sr = _waveform_to_2ch(audio)
            w = _trim_wave(w, sr, total_frames, fps)
            inter = w.transpose(0, 1).contiguous().numpy().astype("float32")
            fd, audio_path = tempfile.mkstemp(prefix="tela_h3_audio_", suffix=".f32")
            with os.fdopen(fd, "wb") as f:
                f.write(inter.tobytes())
            args += ["-f", "f32le", "-ar", str(sr), "-ac", str(int(w.shape[0])),
                     "-i", audio_path, "-c:a", "aac"]
        args += ["-c:v", "libx264", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", path]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        written = 0
        try:
            for block in blocks:
                b = block.detach().cpu().float()
                if b.shape[-1] > 3:
                    b = b[..., :3]
                arr = (b * 255.0).round().clamp(0, 255).to(torch.uint8).numpy()
                proc.stdin.write(arr.tobytes())
                written += int(arr.shape[0])
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", "ignore")
            rc = proc.wait()
        except BaseException:
            try:
                proc.kill()
            except Exception:
                pass
            raise
        if rc != 0:
            raise RuntimeError("Tela H3 Joint Render: ffmpeg encode failed: %s" % err.strip())
        if written != int(total_frames):
            raise RuntimeError("Tela H3 Joint Render: wrote %d frames of %d"
                               % (written, int(total_frames)))
    finally:
        if audio_path:
            try:
                os.remove(audio_path)
            except OSError:
                pass


def _encode_core(path, images, audio, crf, fps):
    from comfy_api.input_impl import VideoFromComponents
    from comfy_api.util import VideoComponents
    from fractions import Fraction
    components = VideoComponents(images=images, audio=audio, frame_rate=Fraction(int(fps)))
    video = VideoFromComponents(components)
    kwargs = {"crf": float(crf), "color_space": "sRGB"}
    video.save_to(path, **kwargs)


def render_joint(samples, layouts, vae, audio_vae, base_folder, filename_prefix,
                 crf=19, window_seconds=5.0, source_audio=None, prompt=None,
                 extra_pnginfo=None):
    """Decode one or more refined joint latents -> a single joined MP4 path."""
    import folder_paths
    if not isinstance(samples, (list, tuple)):
        samples = [samples]
    if not samples:
        raise ValueError("Tela H3 Joint Render: no samples connected")
    n = len(samples)
    if layouts is None:
        layouts = [None] * n
    if not isinstance(layouts, (list, tuple)):
        layouts = [layouts] * n
    if len(layouts) < n:
        layouts = list(layouts) + [None] * (n - len(layouts))
    sources = source_audio if isinstance(source_audio, (list, tuple)) else [source_audio] * n

    first_video, _ = unpack_av(samples[0])
    width = int(first_video.shape[4]) * 16
    height = int(first_video.shape[3]) * 16
    base = str(base_folder or "").strip("/\\")
    pref = str(filename_prefix or "upscale").strip("/\\")
    rel_prefix = (base + "/" + pref) if base else pref
    full_folder, filename, counter, _subfolder, _ = folder_paths.get_save_image_path(
        rel_prefix, folder_paths.get_output_directory(), width, height)
    os.makedirs(full_folder, exist_ok=True)
    out_path = os.path.join(full_folder, "%s_%05d.mp4" % (filename, counter))

    window_steps = max(5, int(round(float(window_seconds) * FPS / 17.0)) * 5) or 36

    # prepare per-segment sound and frame keep ranges first
    prepared = []
    for k in range(n):
        lat = samples[k]
        lay = layouts[k] if k < len(layouts) else None
        lay = lay if isinstance(lay, dict) else {}
        video, audio = unpack_av(lat)
        if audio is None:
            audio = torch.zeros((video.shape[0], 32, 2, audio_total(pixel_frames(video.shape[2]))),
                                dtype=torch.float32)
        src = sources[k] if k < len(sources) else None
        if src is not None:
            _sv, sa = unpack_av(src)
            if sa is not None:
                audio = sa
        frames = int(pixel_frames(video.shape[2]))
        keep = lay.get("keep_frames")
        lo, hi = (int(keep[0]), int(keep[1])) if keep else (0, frames)
        lo = max(0, min(frames, lo))
        hi = max(lo, min(frames, hi))
        sound = decode_audio_latent(audio_vae, audio) if audio is not None else None
        if sound is not None and (lo != 0 or hi != frames):
            sr = int(sound["sample_rate"])
            wf = sound["waveform"]
            sound = {"waveform": wf[..., int(round(lo / float(FPS) * sr)):
                                    int(round(hi / float(FPS) * sr))],
                     "sample_rate": sr}
        prepared.append({
            "video": video, "sound": sound, "lo": lo, "hi": hi,
            "gap_before": int(lay.get("gap_before") or 0),
            "gap_after": int(lay.get("gap_after") or 0),
        })

    # combined soundtrack: segments in order with gaps as silence
    any_sound = any(p["sound"] is not None for p in prepared)
    audio_out = None
    if any_sound:
        sr = next(int(p["sound"]["sample_rate"]) for p in prepared if p["sound"] is not None)
        pieces = []
        total_frames = 0
        for p in prepared:
            if p["gap_before"]:
                n_s = int(round(p["gap_before"] / float(FPS) * sr))
                pieces.append(torch.zeros((2, n_s), dtype=torch.float32))
                total_frames += p["gap_before"]
            nfr = p["hi"] - p["lo"]
            if p["sound"] is not None:
                w, _sr = _waveform_to_2ch(p["sound"])
                w = _trim_wave(w, sr, nfr)
            else:
                w = torch.zeros((2, int(round(nfr / float(FPS) * sr))), dtype=torch.float32)
            pieces.append(w)
            total_frames += nfr
            if p["gap_after"]:
                n_s = int(round(p["gap_after"] / float(FPS) * sr))
                pieces.append(torch.zeros((2, n_s), dtype=torch.float32))
                total_frames += p["gap_after"]
        wave = torch.cat(pieces, -1) if pieces else torch.zeros((2, 0))
        if wave.shape[-1] > 0 and len(pieces) > 1:
            # tiny 5 ms taper at piece boundaries to avoid clicks
            taper = max(1, int(round(sr * 0.005)))
            pos = 0
            for i, piece in enumerate(pieces):
                m = int(piece.shape[-1])
                if i > 0 and m > taper:
                    ramp = torch.linspace(0, 1, taper)
                    wave[:, pos:pos + taper] *= ramp
                if i < len(pieces) - 1 and m > taper:
                    ramp = torch.linspace(1, 0, taper)
                    wave[:, pos + m - taper:pos + m] *= ramp
                pos += m
        audio_out = {"waveform": wave.unsqueeze(0), "sample_rate": sr}

    total_frames = 0
    for p in prepared:
        total_frames += p["gap_before"] + (p["hi"] - p["lo"]) + p["gap_after"]

    def blocks():
        for p in prepared:
            if p["gap_before"]:
                left = int(p["gap_before"])
                while left > 0:
                    m = min(left, 16)
                    yield torch.zeros((m, height, width, 3), dtype=torch.float32)
                    left -= m
            yield from decode_video_windows(vae, p["video"], window_steps,
                                            keep_lo=p["lo"], keep_hi=p["hi"])
            if p["gap_after"]:
                left = int(p["gap_after"])
                while left > 0:
                    m = min(left, 16)
                    yield torch.zeros((m, height, width, 3), dtype=torch.float32)
                    left -= m

    encode_mp4_stream(out_path, blocks(), total_frames, width, height, audio_out,
                      crf=int(crf), fps=FPS)
    return _out_rel(out_path)
