"""Grid math for MiniMax H3 shared with H3 Studio's standalone utilities.

Mirrors the subset of frames.py the segmenter needs (17k+5 frame grid,
5k+2 latent grid, cumulative audio totals). Kept standalone (no torch,
no comfy) so the pure logic is testable without a GPU. ``python grid.py``
runs the trap tests for the functions vendored here.

Why vendored and not imported: the sibling pack lives in a hyphen-named
folder name that is not a Python identifier, so
``import frames`` cannot resolve across packs reliably. The constants and
functions are copied verbatim; if frames.py changes, re-mirror here.
"""

FPS = 24
AUDIO_LATENT_FPS = 40
FRAME_RESCALE = 5.0 / 3.0  # audio steps per video frame

FRAMES_PER_GROUP = 17
FRAME_BASE = 5
LATENTS_PER_GROUP = 5
LATENT_BASE = 2

# Frames covered by each latent step, indexed by step % 5.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def frames_to_latents(frame_count):
    """Latent steps the VAE produces for a clip of frame_count frames."""
    if frame_count <= FRAME_BASE:
        return LATENT_BASE
    return ((frame_count - FRAME_BASE) // FRAMES_PER_GROUP) * LATENTS_PER_GROUP + LATENT_BASE


def latents_to_frames(latent_t):
    """Pixel frames of an on-grid clip with latent_t latent steps (5k+2 only)."""
    return FRAMES_PER_GROUP * ((latent_t - LATENT_BASE) // LATENTS_PER_GROUP) + FRAME_BASE


def frame_at_latent(k):
    """First pixel frame of latent step k, valid for ANY k >= 0."""
    k = int(k)
    if k <= 0:
        return 0
    full, rem = divmod(k, len(FRAME_PER_TOKEN))
    return full * sum(FRAME_PER_TOKEN) + sum(FRAME_PER_TOKEN[:rem])


def pixel_frames(latent_t):
    """Pixel frames covered by latent_t steps from cycle phase 0."""
    return frame_at_latent(latent_t)


def steps_for_frames(n):
    """Latent steps covering EXACTLY n pixel frames from phase 0, else None."""
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def steps_for_seconds(seconds):
    """Latent steps nearest to covering `seconds` of picture (never below 1)."""
    frames = max(0.0, float(seconds)) * FPS
    k = 1
    while pixel_frames(k) < frames:
        k += 1
    if k > 1 and frames - pixel_frames(k - 1) < pixel_frames(k) - frames:
        k -= 1
    return k


def snap_frames_up(n):
    """Snap UP onto the 17k+5 clip-length grid (matches core's alignment)."""
    n = max(FRAME_BASE, int(n))
    while n % FRAMES_PER_GROUP != FRAME_BASE:
        n += 1
    return n


def snap_run_nearest(n):
    """Closest 17k+5 clip length to n (never below the 5-frame base). Ties up."""
    n = max(FRAME_BASE, int(round(n)))
    lo = n - (n - FRAME_BASE) % FRAMES_PER_GROUP
    hi = lo + FRAMES_PER_GROUP
    return lo if (n - lo) * 2 < FRAMES_PER_GROUP else hi


def on_grid(n):
    """True when n is a 17k+5 clip length."""
    return n >= FRAME_BASE and n % FRAMES_PER_GROUP == FRAME_BASE


def audio_total(frame_count):
    """Cumulative audio latent steps at a frame count. THE conversion.

    Every audio length is a difference of two of these, never a converted
    delta (round(frames/24*40) does not distribute over addition).
    """
    return int(round(frame_count / float(FPS) * AUDIO_LATENT_FPS))


def audio_span(frame_a, frame_b):
    """Audio latent steps between two cumulative frame positions."""
    if frame_b < frame_a:
        raise ValueError("audio_span: frame_b %d < frame_a %d" % (frame_b, frame_a))
    return audio_total(frame_b) - audio_total(frame_a)


def _self_test():
    # grid round trips
    for k in range(0, 40):
        n = FRAMES_PER_GROUP * k + FRAME_BASE
        t = frames_to_latents(n)
        assert t == LATENTS_PER_GROUP * k + LATENT_BASE, (n, t)
        assert latents_to_frames(t) == n, (n, t)
        assert on_grid(n)

    assert frame_at_latent(1) == 1
    assert frame_at_latent(2) == 5
    assert frame_at_latent(5) == 17
    assert frame_at_latent(7) == 22
    assert frame_at_latent(37) == 124 == latents_to_frames(37)

    assert pixel_frames(7) == 22
    assert pixel_frames(12) == 39
    assert pixel_frames(17) == 56

    assert steps_for_frames(1) == 1
    assert steps_for_frames(5) == 2
    assert steps_for_frames(22) == 7
    assert steps_for_frames(39) == 12
    assert steps_for_frames(56) == 17
    assert steps_for_frames(2) is None

    assert steps_for_seconds(5.0) == 36
    assert steps_for_seconds(1.25) == 9
    assert steps_for_seconds(13.0) == 92

    assert snap_frames_up(288) == 294  # (288-5)//17=16 -> 277, +17 = 294
    assert snap_run_nearest(288) == 294
    assert snap_run_nearest(283) == 277  # (283-22)/... nearest: 277 vs 294 -> 283-277=6 <8 -> 277
    assert on_grid(294) and not on_grid(288)

    # audio: delta does not distribute
    assert audio_total(22) + audio_total(22) != audio_total(44)
    assert audio_total(44) == 73

    # cumulative spans are exact
    acc, prev = 0, 0
    for boundary in (124, 226, 328, 430):
        acc += audio_span(prev, boundary)
        prev = boundary
    assert acc == audio_total(430)

    return True


if __name__ == "__main__":
    _self_test()
    print("grid.py: all trap tests passed")