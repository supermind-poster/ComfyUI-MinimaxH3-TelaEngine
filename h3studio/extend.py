"""Long-video chain planning + audio helpers for proper masked H3 extends.

Why this module exists
----------------------
Extending a MiniMax H3 clip through latent pins is NOT a bare
"pin 39 frames into a clip of the same length": a masked ``before`` pin
writes its 39 frames into the HEAD of the target latent (preserved with a
denoise mask), and those frames are scaffolding that must be trimmed from
the decoded take.  The target raw length therefore has to contain both the
pinned window and the new frames, and for exact audio joins it must sit on
the shared AV grid ``39 + 51*k`` (a subset of H3's ``17k+5`` grid).

Geometry used here (24 fps, short FPS constants mirror grid.py):

    root clip      raw = R (on H3's 17k+5 grid), delivered = R,
                   net timeline advance = R.
    extend clip    net frames of NEW content, raw = net + PIN_WINDOW (39),
                   delivered = raw - PIN_HEAD_TRIM (26): the first 13
                   delivered frames are a soft-hold transition replacing
                   the parent's last 13 frames, then net new frames.
                   raw latent audio covers timeline [t-39, t+net); the
                   delivered take covers [t-13, t+net).
    H3Assemble/H3AutoCut derive the seam from the mctx sidecars and drop
    the parent's last 13 frames automatically; never concatenate raw
    takes naively.

The chain always totals exactly the snapped H3 grid length of the source
timeline: choose the root length on H3's grid with the same residue mod 51
as the total, then the remaining frames are block(s) of 51 distributed
across the extend chunks.
"""

import math

try:
    from . import grid as g
except ImportError:  # standalone self-test
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import grid as g

FPS = g.FPS

# Masked pin window (on the shared AV grid) and the soft-hold transition
# profile.  The measured obvpm soft hold (ramp 10, edge 0.40, hold 0.0)
# keeps the first 26 frames fully held and lets the last 13 frames of the
# 39-frame window re-render partially.  Those 13 frames are DELIVERED by
# the extend take and replace the parent's last 13 frames, giving a visual
# transition instead of a hard cut at the first new frame.
PIN_WINDOW = 39
MASK_RAMP_FRAMES = 10
MASK_RAMP_EDGE = 0.4
MASK_HOLD = 0.0


def mask_profile(window=PIN_WINDOW, place="before",
                 ramp_frames=MASK_RAMP_FRAMES,
                 edge=MASK_RAMP_EDGE, hold=MASK_HOLD):
    """Per-latent-step denoise mask for a pinned window (obvpm semantics).

    place="before" is an extend pin (join at the window's end); "after" is
    a prepend pin (join at its start).  0.0 holds a row verbatim, values
    above 0 let the model partially re-render it (0.4 at the join by
    default, falling to `hold` behind the ramp).
    """
    steps = g.steps_for_frames(int(window))
    if not steps:
        return []
    if ramp_frames <= 0 or edge == hold:
        return [float(hold)] * steps
    starts = [g.frame_at_latent(k) for k in range(steps)]
    ends = starts[1:] + [int(window)]
    if place == "before":
        dist = [int(window) - e for e in ends]
    else:
        dist = starts
    span = float(ramp_frames)
    edge, hold = float(edge), float(hold)
    return [edge + (hold - edge) * min(1.0, max(0.0, d / span))
            for d in dist]


def _head_trim_for(window=PIN_WINDOW, place="before",
                   ramp_frames=MASK_RAMP_FRAMES,
                   edge=MASK_RAMP_EDGE, hold=MASK_HOLD):
    """Frames H3TrimPinned removes from a before-pin (decode_edge=True)."""
    if place != "before":
        return 0
    steps = g.steps_for_frames(int(window))
    prof = mask_profile(window, place, ramp_frames, edge, hold)
    if not steps or not prof:
        return int(window)
    starts = [g.frame_at_latent(k) for k in range(steps)]
    ends = starts[1:] + [int(window)]
    held = [i for i, v in enumerate(prof) if v == 0.0]
    if not held:
        return int(window)
    if held[-1] == steps - 1 and steps > 1:
        return int(starts[steps - 1])
    return int(ends[held[-1]])


PIN_HEAD_TRIM = _head_trim_for()          # 26 frames held verbatim
OVERLAP = PIN_WINDOW - PIN_HEAD_TRIM      # 13 delivered transition frames
SHARED_STEP = 51  # 39 + 51*k: frames that are both 17k+5 and audio-exact


def _shared_step(n):
    """Is n on the H3 17k+5 grid AND audio-grid exact (39 + 51*k)?"""
    return n >= PIN_WINDOW and (n - PIN_WINDOW) % SHARED_STEP == 0


def _root_for(total_grid, target, fps=FPS):
    """Root length on H3's grid, same residue mod 51 as total, near target.

    total_grid - root must be divisible by 51 so all extend blocks add up
    exactly.  H3 grid values are 17k+5; their residues mod 51 cycle through
    5, 22, 39, so a matching value exists every 51 frames.
    """
    total_r = total_grid % SHARED_STEP
    # all k with (17*k+5) % 51 == total_r, near target
    best = None
    target_i = int(round(target))
    # a root must be long enough to supply the 39-frame pin tail for the
    # first extend, and leave room for at least one 51-frame extend block
    lo = PIN_WINDOW
    hi = total_grid - SHARED_STEP
    # k roughly (target-5)/17; scan nearby (the matching residue repeats
    # every 51 frames, i.e. every 3 k-steps)
    k0 = max(0, (target_i - 5) // g.FRAMES_PER_GROUP)
    for k in range(max(0, k0 - 8), k0 + 10):
        r = g.FRAMES_PER_GROUP * k + g.FRAME_BASE
        if r < lo or r > hi:
            continue
        if r % SHARED_STEP != total_r:
            continue
        key = abs(r - target_i)
        if best is None or key < best[0]:
            best = (key, r)
    if best is None:
        return None
    return best[1]


def plan_chain(total_frames, chunk_seconds, fps=FPS, cover=False):
    """Plan a root + masked-extend chain covering `total_frames`.

    By default `total_frames` is snapped to the nearest H3 grid length.
    With ``cover=True`` it is snapped UP (17k+5), so footage/video chains
    never drop source tail frames (used by repaint/generate chains).
    Returns a list of chunk specs (dicts) in timeline order.
    Backward-compatible fields `start`, `end`, `length`, `latent_frames`
    are present; `start/end/length` describe the DELIVERED clip (after
    pinned-head trim for extends).
    """
    if cover:
        total = g.snap_frames_up(max(g.FRAME_BASE, int(round(total_frames))))
    else:
        total = g.snap_run_nearest(max(g.FRAME_BASE, int(round(total_frames))))
    target = g.snap_run_nearest(
        max(g.FRAME_BASE, int(round(float(chunk_seconds) * fps))))
    chunks = []

    def root_spec(raw):
        return {
            "index": 0, "kind": "root",
            "start": 0, "end": raw, "length": raw,
            "net": raw, "raw_frames": raw, "latent_frames": raw,
            "pin_frames": 0, "head_trim": 0,
            "raw_audio_start": 0, "raw_audio_frames": raw,
            "content_start": 0, "content_end": raw,
        }

    if total <= target:
        chunks.append(root_spec(total))
        return chunks

    root = _root_for(total, target, fps)
    if root is None:
        chunks.append(root_spec(total))
        return chunks
    chunks.append(root_spec(root))

    remaining = total - root
    if remaining <= 0:
        return chunks
    K = remaining // SHARED_STEP
    if K <= 0:
        # cannot happen for valid residue, but stay safe: absorb into root
        chunks[0] = root_spec(total)
        return chunks
    want_blocks = max(1.0, float(target) / SHARED_STEP)
    n = max(1, min(K, int(round(K / want_blocks))))
    base, rem = divmod(K, n)
    blocks = [base + (1 if i < rem else 0) for i in range(n)]
    cur = root
    for i, k in enumerate(blocks, 1):
        net = k * SHARED_STEP
        raw = net + PIN_WINDOW
        delivered = raw - PIN_HEAD_TRIM           # net + 13 (soft transition)
        start_del = cur - OVERLAP                 # 13 frames before the join
        end_del = cur + net
        raw_audio_start = cur - PIN_WINDOW        # parent tail + new content
        chunks.append({
            "index": i, "kind": "extend",
            "start": start_del, "end": end_del, "length": delivered,
            "net": net, "raw_frames": raw, "latent_frames": raw,
            "pin_frames": PIN_WINDOW, "head_trim": PIN_HEAD_TRIM,
            "raw_audio_start": raw_audio_start,
            "raw_audio_frames": raw,
            "content_start": cur, "content_end": cur + net,
            "overlap_start": start_del,
        })
        cur += net
    if cur != total:                               # internal invariant
        raise RuntimeError("extend.plan_chain: coverage %d != total %d" % (cur, total))
    return chunks


def plan_clip_pieces(total_frames, chunk_seconds, first=False, fps=FPS):
    """Exact-duration chain pieces for one timeline clip.

    Unlike :func:`plan_chain` -- which snaps the whole clip to an H3 grid
    length for a single continuous stream -- a Director clip owns an exact
    timeline interval.  Every piece therefore records its exact output
    window (``play_start`` / ``play_frames`` / ``target_frames``) inside the
    raw latent geometry; H3DecodeTakes trims the decoded take to that window
    so summing the clips reproduces the timeline length exactly.

    Geometry:
      * the first piece of the whole timeline is a ROOT on the 17k+5 grid;
        its output is raw frames [0, target).
      * every other piece is an EXTEND with a 39-frame soft-hold pin head
        (26 held frames + 13 re-rendered transition frames), ``net`` new
        frames on the 17-frame grid (``raw = 39 + net``), and a delivered
        take starting at the transition (13 frames before the nominal join,
        then the net new frames).  ``raw_audio_start = clip_offset - 39``
        maps the raw window to the timeline before the join (negative
        starts pad silence before the source).
    ``first`` says whether this clip owns the first non-empty piece of the
    timeline; only that piece is a root.
    """
    total = int(total_frames)
    if total <= 0:
        return []
    target_frames = g.snap_run_nearest(
        max(g.FRAME_BASE, int(round(float(chunk_seconds) * fps))))
    if total <= target_frames:
        sizes = [total]
    else:
        n = int(math.ceil(total / float(target_frames)))
        base, rem = divmod(total, n)
        sizes = [base + (1 if i < rem else 0) for i in range(n)]
    out = []
    off = 0
    for j, sz in enumerate(sizes):
        if first and j == 0:
            raw = g.snap_frames_up(max(g.FRAME_BASE, sz))
            spec = {
                "kind": "root",
                "start": off, "end": off + sz, "length": sz,
                "target_frames": sz,
                "latent_frames": raw, "raw_frames": raw,
                "pin_frames": 0, "head_trim": 0, "net": raw,
                "source_offset": off,
                "raw_audio_start": off,
                "raw_audio_frames": raw,
                "delivered_start": off,
                "delivered_length": raw,
                "play_start": 0, "play_frames": sz,
                "content_start": off, "content_end": off + sz,
                "overlap_start": None,
            }
        else:
            net = 17 * max(1, int(math.ceil(sz / 17.0)))
            raw = PIN_WINDOW + net
            delivered = net + OVERLAP
            spec = {
                "kind": "extend",
                "start": off, "end": off + sz, "length": sz,
                "target_frames": sz,
                "latent_frames": raw, "raw_frames": raw,
                "pin_frames": PIN_WINDOW, "head_trim": PIN_HEAD_TRIM,
                "net": net,
                "source_offset": off,
                "raw_audio_start": off - PIN_WINDOW,
                "raw_audio_frames": raw,
                "delivered_start": off - OVERLAP,
                "delivered_length": delivered,
                "play_start": 0, "play_frames": delivered,
                "content_start": off, "content_end": off + sz,
                "overlap_start": off - OVERLAP,
            }
        out.append(spec)
        off += sz
    return out


def plan_clip_segment(total_frames, first=False, fps=FPS):
    """One prompt clip -> one task piece (no automatic chunk splitting).

    Long generation is handled by the sampler's context-windows node, not
    by splitting the segment into planner chunks.
    """
    sz = int(total_frames)
    if sz <= 0:
        return []
    if first:
        raw = g.snap_frames_up(max(g.FRAME_BASE, sz))
        return [{
            "kind": "root",
            "start": 0, "end": sz, "length": sz,
            "target_frames": sz,
            "latent_frames": raw, "raw_frames": raw,
            "pin_frames": 0, "head_trim": 0, "net": raw,
            "source_offset": 0,
            "raw_audio_start": 0,
            "raw_audio_frames": raw,
            "delivered_start": 0,
            "delivered_length": raw,
            "play_start": 0, "play_frames": sz,
            "content_start": 0, "content_end": sz,
            "overlap_start": None,
        }]
    net = 17 * max(1, int(math.ceil(sz / 17.0)))
    raw = PIN_WINDOW + net
    delivered = net + OVERLAP
    return [{
        "kind": "extend",
        "start": 0, "end": sz, "length": sz,
        "target_frames": sz,
        "latent_frames": raw, "raw_frames": raw,
        "pin_frames": PIN_WINDOW, "head_trim": PIN_HEAD_TRIM,
        "net": net,
        "source_offset": 0,
        "raw_audio_start": -PIN_WINDOW,
        "raw_audio_frames": raw,
        "delivered_start": -OVERLAP,
        "delivered_length": delivered,
        "play_start": 0, "play_frames": delivered,
        "content_start": 0, "content_end": sz,
        "overlap_start": -OVERLAP,
    }]


def plan_speaker(audio_seconds, chunk_seconds, fps=FPS):
    """plan_chain for an audio track length in seconds."""
    total = int(round(float(audio_seconds) * fps))
    return plan_chain(total, chunk_seconds, fps)


def scale_audio_mask(masked, gain):
    """Scale a masked-pin latent's audio noise mask by `gain` (0..1).

    H3MCtxApplyPins(freeze_audio=False) builds the right boundary for an
    extend: pinned audio rows at 0, then the half-cosine release ramp over
    the last 8 ticks of the pin window, then fully generated rows at 1.
    freeze_audio=True overwrites that release ramp with a flat 0..audio_
    denoise step, which lands exactly on the delivered seam and produces an
    audible click.  Keep the ramp and scale it to the requested audio denoise
    instead (0 = hold exact source sound, 0.5 = resample guide, 1 = free
    generation).  Non-tensor test doubles are returned unchanged.
    """
    try:
        g = max(0.0, min(1.0, float(gain)))
    except (TypeError, ValueError):
        return masked
    if not isinstance(masked, dict) or g >= 1.0 - 1e-9:
        return masked
    nm = masked.get("noise_mask")
    if nm is None:
        return masked
    tensors = getattr(nm, "tensors", None)
    if tensors is None or len(tensors) < 2:
        return masked
    import comfy.nested_tensor
    out = dict(masked)
    out["noise_mask"] = comfy.nested_tensor.NestedTensor(
        (tensors[0], tensors[1] * g))
    return out


def slice_audio_frames(audio, start_frame, n_frames, fps=FPS):
    """AUDIO dict sliced to [start_frame, start_frame+n_frames) at `fps`.

    Negative starts pad silence BEFORE the track; windows past the end pad
    silence after it.  Negative starts are what let a cross-clip extend map
    its new content (raw frame 39) to source frame 0 while the 39-frame pin
    window looks back before the clip's own source/audio.
    """
    if audio is None:
        return None
    import torch
    wave = audio["waveform"]
    sr = int(audio["sample_rate"])
    lo = int(round(float(start_frame) / fps * sr))
    hi = int(round(float(start_frame + n_frames) / fps * sr))
    want = max(0, hi - lo)
    if want == 0:
        return {"waveform": wave[..., :0], "sample_rate": sr}
    out = torch.zeros(wave.shape[:-1] + (want,), dtype=wave.dtype,
                      device=wave.device)
    src_lo = max(0, lo)
    src_hi = min(int(wave.shape[-1]), hi)
    if src_hi > src_lo:
        dst = src_lo - lo
        chunk = wave[..., src_lo:src_hi]
        out[..., dst:dst + int(chunk.shape[-1])] = chunk
    return {"waveform": out, "sample_rate": sr}


def prepare_audio(audio, frames, fps=FPS):
    """Stereo AUDIO dict padded/trimmed to exactly `frames` frames."""
    if audio is None:
        return None
    import torch
    wave = audio["waveform"]
    sr = int(audio["sample_rate"])
    while wave.ndim > 3:
        wave = wave[0]
    if wave.ndim == 3:
        wave = wave[0] if wave.shape[0] == 1 else wave
    if wave.ndim == 1:
        wave = wave.unsqueeze(0)
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)
    elif wave.shape[0] > 2:
        wave = wave[:2]
    want = int(round(float(frames) / fps * sr))
    have = int(wave.shape[-1])
    if have < want:
        pad = torch.zeros((wave.shape[0], want - have),
                          dtype=wave.dtype, device=wave.device)
        wave = torch.cat([wave, pad], dim=-1)
    elif have > want:
        wave = wave[..., :want]
    return {"waveform": wave.unsqueeze(0), "sample_rate": sr}


def minimal_pins(pins):
    """Resolved pins stripped to the light fields H3SaveMCtxForVideo needs.

    The full resolved pins carry their source mctx latent bundles (heavy);
    saving refined/derived takes later only needs the trim / lineage data.
    """
    keep = ("covered", "place", "audio_steps", "audio_phase", "spec")
    out = []
    for p in pins or []:
        if not isinstance(p, dict):
            continue
        out.append({k: p.get(k) for k in keep if k in p})
    return out


def _self_test():
    # 20s @ 24 = 480 -> snap 481; 6s chunks -> 144 target
    ch = plan_chain(480, 6.0)
    assert len(ch) >= 3, ch
    assert ch[0]["kind"] == "root"
    assert all(c["kind"] == "extend" for c in ch[1:])
    # total timeline advance = root + sum(net)
    assert ch[0]["net"] + sum(c["net"] for c in ch[1:]) == 481
    # geometry invariants
    for c in ch[1:]:
        assert c["latent_frames"] == c["head_trim"] + c["length"]
        assert c["length"] == c["net"] + OVERLAP
        assert _shared_step(c["raw_frames"]), c
        assert c["start"] == c["content_start"] - OVERLAP
        assert c["raw_audio_start"] == c["content_start"] - PIN_WINDOW
        assert c["raw_audio_frames"] == c["raw_frames"]
    # big timeline like the 266 s podcast
    ch2 = plan_chain(int(266.096 * 24), 12.0)
    assert ch2[0]["raw_frames"] + sum(c["net"] for c in ch2[1:]) == g.snap_run_nearest(int(266.096 * 24))
    assert len(ch2) > 5
    for c in ch2[1:]:
        assert _shared_step(c["raw_frames"])
    # short clip -> single root
    short = plan_chain(240, 12.0)
    assert len(short) == 1 and short[0]["kind"] == "root"
    return True


if __name__ == "__main__":
    _self_test()
    print("extend.py: all tests passed")
