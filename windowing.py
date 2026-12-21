"""Context windowing for request-mode sampling (video+audio latent, sliding windows).

Mirrors OBVPM's frame arithmetic (comfyui-obvpm-timeline/frames.py): 24 fps video on
the 17k+5 frame grid, latent steps covering (1,4,4,4,4) pixel frames, audio at 40
latent steps/sec (FRAME_RESCALE = 5/3 audio steps per video frame).

The engine runs one request = all steps at once, so windowing here is *latent-level*:
each window is denoised independently (shared seed => overlapping regions see the same
noise realization), then overlapping windows are blended with pyramid weights. This is
softer than a hard cut but not OBVPM's per-step blending (the engine cannot resume
mid-sampling across requests).
"""
from __future__ import annotations

FPS = 24
AUDIO_LATENT_FPS = 40
FRAME_RESCALE = 5.0 / 3.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def frame_at_latent(k: int) -> int:
    """First pixel frame of latent step k (off-grid-safe), k >= 0."""
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, len(FRAME_PER_TOKEN))
    return full * sum(FRAME_PER_TOKEN) + sum(FRAME_PER_TOKEN[:rem])


def pixel_frames(latent_t: int) -> int:
    return frame_at_latent(latent_t)


def steps_for_seconds(seconds: float) -> int:
    """Latent steps whose covered frames (from phase 0) are nearest `seconds`*FPS."""
    frames = max(0.0, float(seconds)) * FPS
    k = 1
    while pixel_frames(k) < frames:
        k += 1
    if k > 1 and frames - pixel_frames(k - 1) < pixel_frames(k) - frames:
        k -= 1
    return k


def plan_windows(total_t: int, window_t: int, overlap_t: int) -> list[tuple[int, int]]:
    """Sliding (start, length) windows over `total_t` latent steps.

    Stride = window - overlap (overlap < window enforced by the caller). Single window
    when everything fits. Starts are clipped so the last window ends exactly at total_t.
    """
    if total_t <= 0:
        return []
    if window_t <= 0 or window_t >= total_t:
        return [(0, total_t)]
    stride = max(1, window_t - overlap_t)
    windows: list[tuple[int, int]] = []
    start = 0
    while start < total_t:
        length = min(window_t, total_t - start)
        windows.append((start, length))
        if start + length >= total_t:
            break
        start += stride
    # ensure full coverage: if the last stride left a gap, extend the final window
    if windows and windows[-1][0] + windows[-1][1] < total_t:
        s, l = windows[-1]
        windows[-1] = (s, total_t - s)
    return windows


def audio_slice_bounds(start: int, length: int, total_t: int, total_audio_t: int) -> tuple[int, int]:
    """Audio step range [a0, a1) covering the video window's pixel frames.

    Cumulative round-up (OBVPM: audio lengths are differences of cumulative totals,
    H3 rounds the clip's audio grid up). Clamped to the total audio length.
    """
    f0 = frame_at_latent(start)
    f1 = frame_at_latent(start + length)
    a0 = int(round(f0 * FRAME_RESCALE))
    a1 = int(round(f1 * FRAME_RESCALE))
    a0 = max(0, min(a0, total_audio_t))
    a1 = max(a0, min(a1, total_audio_t))
    return a0, a1


def pyramid_weights(length: int, overlap: int, is_first: bool, is_last: bool) -> list[float]:
    """Per-step blend weights: 1 in the middle, linear ramps over the overlaps.

    The first window does not ramp in at the very start, the last does not ramp out at
    the very end. Ramps use (i+1)/(overlap+1) so no weight is exactly 0. Callers divide
    by the summed weights, so ramps need not sum to exactly 1.
    """
    w = [1.0] * length
    o = min(overlap, length)
    if not is_first and o > 0:
        for i in range(o):
            w[i] = (i + 1) / (o + 1)
    if not is_last and o > 0:
        for i in range(o):
            w[length - 1 - i] = min(w[length - 1 - i], (i + 1) / (o + 1))
    return w