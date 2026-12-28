"""Edit decision list for non-destructive take cuts.

Turns normalized timeline state plus decoded take metadata into ordered
played segments with source-take frame ranges and output-timeline positions.
Pure Python (no torch/comfy) so preview/assembly/JS parity can be tested.
"""

try:
    from . import extend as extend_mod
    from . import grid as g
    from . import take_cuts as tc
except ImportError:  # standalone tests
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import extend as extend_mod
    import grid as g
    import take_cuts as tc


def _clip_gen_length(clip):
    gl = clip.get("gen_length")
    if gl is None:
        gl = clip.get("length")
    if gl is None:
        gl = int(clip.get("end", 0) or 0) - int(clip.get("start", 0) or 0)
    return max(0, int(gl))


def _take_offset(take, clip):
    off = take.get("content_offset") if isinstance(take, dict) else None
    if off is not None:
        return max(0, int(off))
    kind = "extend" if str(clip.get("join") or "cut") == "extend" else "cut"
    return tc.content_offset(kind)


def recorded_anchor_from_pins(pins, parent_kind):
    """Parent content-local anchor end recorded in a take's before-pin."""
    for p in pins or []:
        if not isinstance(p, dict):
            continue
        spec = p.get("spec") if isinstance(p.get("spec"), dict) else p
        if str(spec.get("place") or p.get("place") or "before") != "before":
            continue
        if spec.get("source_start") is None:
            continue
        try:
            raw_start = int(spec.get("source_start"))
            frames = int(spec.get("source_frames")
                         or spec.get("covered")
                         or p.get("covered") or extend_mod.PIN_WINDOW)
        except (TypeError, ValueError):
            continue
        raw_end = raw_start + frames
        if str(parent_kind) == "extend":
            raw_end -= int(extend_mod.PIN_WINDOW)
        return max(0, raw_end)
    return None


def build_edl(state, takes):
    """Build ordered played segments from normalized state + take metadata.

    takes[prompt_id] = {video, delivered_frames, content_offset,
                        recorded_anchor}
    No-cut legacy states return one plain content segment per clip.
    """
    prompts = list((state or {}).get("prompts") or [])
    takes = takes or {}
    any_cuts = any(("take_parts" in c and c.get("take_parts") is not None)
                   for c in prompts)
    out = []
    if not any_cuts:
        pos = 0
        for clip in prompts:
            gl = _clip_gen_length(clip)
            played = tc.played_length(clip)
            if played <= 0:
                continue
            take = takes.get(clip.get("id")) or {}
            off = _take_offset(take, clip)
            video = take.get("video")
            out.append({
                "video": video, "prompt_id": clip.get("id"),
                "part_id": "full", "kind": "content",
                "source_enter": off, "source_exit": off + played,
                "out_start": pos, "out_length": played, "out_end": pos + played,
                "plain": True, "transition": False,
                "local_start": 0, "local_end": played,
            })
            pos += played
        return out

    clip_data = []
    for clip in prompts:
        gl = _clip_gen_length(clip)
        parts = tc.normalize_parts(clip.get("take_parts"), gl)
        if parts is None:
            parts = [{"id": "full", "start": 0, "end": gl}]
        take = takes.get(clip.get("id")) or {}
        off = _take_offset(take, clip)
        video = take.get("video")
        segs = []
        for part in parts:
            s, e = int(part["start"]), int(part["end"])
            length = e - s
            if length <= 0:
                continue
            segs.append({
                "video": video, "prompt_id": clip.get("id"),
                "part_id": part.get("id"), "kind": "content",
                "source_enter": off + s, "source_exit": off + e,
                "out_start": 0, "out_length": length, "out_end": 0,
                "plain": False, "transition": False,
                "local_start": s, "local_end": e,
            })
        clip_data.append({"clip": clip, "take": take, "parts": parts,
                          "segs": segs, "offset": off})

    # Soft-hold transition: child's first 13 delivered frames replace the
    # parent's last 13 played frames only when the child recorded an anchor
    # matching the parent's current active cut and the parent's last active
    # part is a contiguous >=13-frame suffix there.
    for i in range(1, len(clip_data)):
        child = clip_data[i]
        parent = clip_data[i - 1]
        clip = child["clip"]
        if str(clip.get("join") or "cut") != "extend":
            continue
        if not child["parts"] or not child["segs"] or not parent["segs"]:
            continue
        first_part = child["parts"][0]
        if int(first_part["start"]) != 0:
            continue
        anchor = child["take"].get("recorded_anchor")
        if not tc.transition_ok(parent["clip"], anchor):
            continue
        overlap = child["take"].get("content_offset")
        try:
            overlap = int(overlap) if overlap is not None else int(extend_mod.OVERLAP)
        except (TypeError, ValueError):
            overlap = int(extend_mod.OVERLAP)
        if overlap <= 0:
            overlap = int(extend_mod.OVERLAP)
        last = parent["segs"][-1]
        if int(last["out_length"]) < overlap:
            continue
        last["source_exit"] = int(last["source_exit"]) - overlap
        last["out_length"] = int(last["out_length"]) - overlap
        if last["out_length"] <= 0:
            parent["segs"].pop()
        first = child["segs"][0]
        first["source_enter"] = 0
        first["out_length"] = int(first["out_length"]) + overlap
        first["transition"] = True
        first["kind"] = "content_transition"

    pos = 0
    for cd in clip_data:
        for seg in cd["segs"]:
            if int(seg["out_length"]) <= 0:
                continue
            seg["out_start"] = pos
            seg["out_end"] = pos + int(seg["out_length"])
            pos = seg["out_end"]
            out.append(seg)
    return out


def format_sequence_lines(edl):
    if not edl:
        return []
    if all(bool(s.get("plain")) for s in edl):
        return [str(s["video"]) for s in edl if s.get("video")]
    lines = []
    for seg in edl:
        video = seg.get("video")
        if not video:
            continue
        enter = int(seg.get("source_enter", 0) or 0)
        exit_ = int(seg.get("source_exit", 0) or 0)
        lines.append("%s @ %d..%d" % (str(video), enter, exit_))
    return lines
