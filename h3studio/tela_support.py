"""TelaEngine backend support for the ``Tela``-prefixed H3 Studio nodes.

``TelaH3StudioTimeline`` is the TelaEngine variant of the timeline node
nodes, but they can run MiniMax H3 through ``ComfyUI-TelaEngine``'s
``TelaH3Sampler`` instead of the core ``KSampler`` / ``SamplerCustomAdvanced``
path.

Wiring::

    Tela H3 Load Diffusion  ->  [Tela H3 Load LoRA Stack ...]
            |  TELA_CONFIG                  TELA_CONFIG
            v                                    v
        TelaH3StudioTimeline ...  (``tela`` input)

Every driver keeps its original ``model`` input as a fallback: when a
``TELA_CONFIG`` is wired the sampling calls go to ``TelaH3Sampler``; otherwise
the original core sampling path runs unchanged.

Tela's sampler has no CFG knob (MiniMax H3 has none) - the ``cfg`` widget is
kept for interface parity and ignored on the Tela path.  ``sigmas`` (when
non-empty) is passed straight through as a manual schedule; otherwise the
sigma tensor is built from ``scheduler`` / ``steps`` / ``denoise`` exactly like
``TelaH3Sampler``'s scheduler helper (ComfyUI's ``ModelSamplingAV`` grid).

Extend chunks on the Tela path use Tela's native hard ``continue_latent``
anchor (tail 39 frames + audio) instead of ``H3MCtxApplyPins``.  The resolved
pin metadata is still produced by the shared canonical pin slicer so mctx
sidecars, trimming, audio phase and downstream decode stay unchanged.
"""

import importlib
import inspect
import sys

from . import extend as extend_mod
from . import sampler
from . import take_cuts as tc

# Sampler names accepted by ComfyUI-TelaEngine's TelaH3Sampler / tela_request.py.
TELA_SAMPLER_NAMES = [
    "lcm", "euler", "piflow", "res_multistep", "res_2s", "er_sde",
    "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde",
]


def sampler_inputs():
    """Optional INPUT_TYPES fragment shared by the Tela-prefixed drivers."""
    d = sampler.sampler_inputs()
    d["cfg"] = ("FLOAT", {
        "default": sampler.DEFAULT_CFG, "min": 0.0, "max": 30.0, "step": 0.1,
        "tooltip": "Classifier-free guidance (core fallback path only; "
                   "TelaH3Sampler has no CFG - MiniMax H3 has none)."})
    d["sampler_name"] = (list(TELA_SAMPLER_NAMES), {
        "default": "euler",
        "tooltip": "Tela denoising sampler (TelaH3Sampler list)."})
    return d


def normalize(seed=0, steps=20, cfg=1.0, sampler_name="euler",
              scheduler="simple", sigmas=""):
    """Validate Tela driver sampler arguments (same shape as sampler.normalize)."""
    if sampler_name not in TELA_SAMPLER_NAMES:
        raise ValueError("unknown Tela sampler_name %r (choose from %s)"
                         % (sampler_name, TELA_SAMPLER_NAMES))
    n = sampler.normalize(seed, steps, cfg, "euler", scheduler, sigmas)
    n["sampler_name"] = str(sampler_name)
    return n


def _node_module(cls):
    name = getattr(cls, "__module__", "") or ""
    mod = sys.modules.get(name)
    if mod is None and name:
        try:
            mod = importlib.import_module(name)
        except Exception:
            mod = None
    return mod


def _fallback_simple_sigmas(steps, shift, denoise):
    """Last-resort H3 shifted schedule when neither TelaEngine nor ComfyUI is importable."""
    import torch
    steps = int(steps)
    denoise = float(denoise)
    if denoise <= 0.0:
        return torch.zeros(0, dtype=torch.float32)
    eff = steps if denoise >= 0.9999 else max(1, int(steps / denoise))
    vals = []
    for i in range(eff):
        t = 1.0 - i / float(eff)
        vals.append(float(shift) * t / (1.0 + (float(shift) - 1.0) * t))
    vals.append(0.0)
    if denoise < 0.9999:
        vals = vals[-(steps + 1):]
    return torch.tensor(vals, dtype=torch.float32)


def _build_sigmas(cls, scheduler, steps, video_shift, denoise, sigmas):
    """Build the SIGMAS tensor for TelaH3Sampler (manual list/string or schedule)."""
    import torch
    if hasattr(sigmas, "tolist") and not isinstance(sigmas, str):
        sigmas = sigmas.tolist()
    parsed = sampler.parse_sigmas(sigmas)
    if parsed is not None:
        return torch.tensor(parsed, dtype=torch.float32)

    mod = _node_module(cls)
    helper = getattr(mod, "_scheduler_sigmas", None) if mod is not None else None
    if callable(helper):
        return helper(str(scheduler), int(steps), float(video_shift), float(denoise))

    # Same ModelSamplingAV grid as TelaEngine / ComfyUI BasicScheduler.
    try:
        import comfy.model_sampling
        import comfy.samplers
        ms = comfy.model_sampling.ModelSamplingAV()
        ms.set_parameters(shift=float(video_shift),
                          audio_shift=float(video_shift) / 4.0,
                          timesteps=1000, multiplier=1000)
        d = float(denoise)
        if d >= 0.9999:
            sig = comfy.samplers.calculate_sigmas(ms, str(scheduler), int(steps))
        elif d <= 0.0:
            sig = torch.zeros(0, dtype=torch.float32)
        else:
            new_steps = max(1, int(int(steps) / d))
            sig = comfy.samplers.calculate_sigmas(ms, str(scheduler), new_steps)
            sig = sig[-(int(steps) + 1):]
        return sig.to(torch.float32)
    except Exception:
        if str(scheduler) != "simple":
            raise
        return _fallback_simple_sigmas(int(steps), float(video_shift), float(denoise))


def sample(reg, tela, positive, latent, denoise=1.0, seed=0, steps=20,
           sampler_name="euler", scheduler="simple", sigmas=None,
           video_shift=12.0, audio_shift=3.0, window_seconds=0.0,
           overlap_seconds=1.25, preview=None,
           continue_latent=None, continue_settings=None,
           control_latent=None, controlnet=None):
    """Run one TelaH3Sampler pass and return the denoised AV LATENT.

    ``latent`` may carry a ComfyUI ``noise_mask`` (pins / held audio / face
    refine mask): TelaH3Sampler canonicalizes and honours it. ``positive`` is
    the single conditioning (ref2va / AddGuide / pins applied).

    ``continue_latent`` + ``continue_settings`` drive Tela's native hard
    ``--extend`` anchor (already stamped into ``latent`` by
    :func:`prepare_extend_inputs`).
    """
    cls = reg.get("TelaH3Sampler") if reg else None
    if cls is None:
        raise RuntimeError(
            "TelaEngine backend requested but TelaH3Sampler is not loaded "
            "(install/enable ComfyUI-TelaEngine and restart ComfyUI)")
    if sampler_name not in TELA_SAMPLER_NAMES:
        raise ValueError("sampler_name %r is not supported by TelaH3Sampler; "
                         "choose from %s" % (sampler_name, TELA_SAMPLER_NAMES))

    sig_tensor = _build_sigmas(cls, scheduler, steps, video_shift, denoise, sigmas)

    call_tela = tela
    if continue_latent is not None and isinstance(tela, dict):
        cfg = dict(continue_settings or {})
        cfg.setdefault("side", "tail")
        cfg.setdefault("frames", 39)
        cfg.setdefault("at", 0)
        cfg.setdefault("audio", True)
        cfg.setdefault("soft", False)
        call_tela = dict(tela)
        call_tela["continue"] = cfg
    if controlnet is not None and isinstance(call_tela, dict):
        call_tela = dict(call_tela)
        call_tela["controlnet"] = controlnet

    kwargs = dict(
        tela=call_tela, positive=positive, latent_image=latent,
        seed=int(seed), tela_sampler=str(sampler_name), sigmas=sig_tensor,
        video_shift=float(video_shift), audio_shift=float(audio_shift),
        preview=preview,
    )
    if continue_latent is not None:
        kwargs["continue_latent"] = continue_latent
    if control_latent is not None:
        if not _supports_execute_kwarg(cls, "control_latent"):
            raise RuntimeError(
                "TelaH3Sampler in this ComfyUI-TelaEngine predates ControlNet "
                "support (no control_latent input); update ComfyUI-TelaEngine "
                "or use the core H3 path for MiniMax H3 Fun ControlNet.")
        kwargs["control_latent"] = control_latent
    out = cls.execute(**kwargs)
    if isinstance(out, dict):          # old-style {"ui", "result"} return
        return out["result"][0] if "result" in out else out
    return out[0]


def _unpack_samples(samples):
    tensors = getattr(samples, "tensors", None)
    if tensors is not None and len(tensors) >= 2:
        return tensors[0], tensors[1]
    parts = samples.unbind()
    return parts[0], parts[1]


def prepare_extend_inputs(reg, prep, prev_mctx, vae=None, audio_vae=None,
                          anchor_end=None, parent_kind=None, anchor_cut=None):
    """Build the Tela extend-sampling inputs for one H3 Studio extend chunk.

    The previous raw take's tail ``pin_frames`` is anchored with Tela's hard
    ``continue_latent`` (audio included).  Video follows the same soft-hold
    mask profile as H3MCtxApplyPins (ramp 10, edge 0.4, hold 0): the first
    26 frames stay held and the last 13 frames re-render partially as the
    delivered transition.  The remaining audio is held at the chunk's
    ``audio_denoise`` via the audio side of ``noise_mask``; the anchored
    audio ends with the same 8-tick half-cosine release ramp as
    ``H3MCtxApplyPins(masked_audio_feather=8)``.  Pin metadata for trimming /
    mctx sidecars comes from the shared canonical pin slicer (no ApplyPins
    node call).
    """
    import torch
    import comfy.nested_tensor

    if not isinstance(prev_mctx, dict) or prev_mctx.get("video_latent") is None \
            or prev_mctx.get("audio_latent") is None:
        raise RuntimeError(
            "Tela extend chunk needs the previous take's raw latent bundle "
            "(prev mctx with video_latent/audio_latent)")

    pin_frames = int(prep.get("pin_frames", 39) or 39)
    latent = prep.get("latent")
    if not isinstance(latent, dict) or "samples" not in latent:
        raise RuntimeError("Tela extend chunk has no target latent")
    samples = latent["samples"]
    video, audio = _unpack_samples(samples)

    # Resolve pin metadata exactly like H3MCtxPinSpec -> H3MCtxApplyPins.
    pins = []
    pin_cls = reg.get("H3MCtxPinSpec") if reg else None
    apply_cls = reg.get("H3MCtxApplyPins") if reg else None
    cut_anchor = (anchor_cut is not None and anchor_end is not None
                  and parent_kind is not None)
    if pin_cls is not None and apply_cls is not None:
        pin_specs = pin_cls().build(
            prev_mctx, str(pin_frames),
            "at_frame" if cut_anchor else "tail",
            int(anchor_cut) if cut_anchor else 0,
            "before", 0, 0, "masked",
            mask_ramp_frames=extend_mod.MASK_RAMP_FRAMES,
            mask_ramp_edge=extend_mod.MASK_RAMP_EDGE,
            mask_hold=extend_mod.MASK_HOLD)[0]
        pins_mod = _node_module(apply_cls)
        prepare = getattr(pins_mod, "_prepare_pins", None) if pins_mod is not None else None
        if callable(prepare):
            pins = prepare(pin_specs, False)
        else:
            _c, _m, pins = apply_cls().apply(
                conditioning=prep.get("cond"), latent=latent,
                snap_window_down_to_available=False, freeze_audio=False,
                pin_specs=pin_specs, video_vae=vae, audio_vae=audio_vae,
                masked_audio_feather=8,
                audio_denoise=float(prep.get("audio_denoise", 0.0) or 0.0),
                dynprompt=None, unique_id=None)

    audio_denoise = max(0.0, min(1.0, float(prep.get("audio_denoise", 0.0) or 0.0)))
    audio_ticks = int(audio.shape[-1])
    anchor_ticks = int(round(float(pin_frames) / 24.0 * 40.0))
    # The anchored span is stamped by continue_latent; raise its temporary
    # mask to 1 so the old clean value there cannot conflict with the anchor.
    audio_mask = torch.full((1, 1) + tuple(audio.shape[2:]),
                            audio_denoise, device=audio.device,
                            dtype=torch.float32)
    if anchor_ticks > 0:
        audio_mask[..., :min(anchor_ticks, audio_ticks)] = 1.0
    video_mask = torch.ones((1, 1) + tuple(video.shape[2:]),
                            device=video.device, dtype=torch.float32)

    masked = dict(latent)
    masked["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    masked["noise_mask"] = comfy.nested_tensor.NestedTensor(
        (video_mask, audio_mask))

    prev_source = (tc.slice_mctx_at_cut(prev_mctx, anchor_end, parent_kind)
                   if cut_anchor else prev_mctx)
    prev_latent = {"samples": comfy.nested_tensor.NestedTensor(
        (prev_source["video_latent"], prev_source["audio_latent"]))}
    # Match the core H3MCtxApplyPins(masked_audio_feather=8) release:
    # TelaH3Sampler overwrites the anchor's audio mask to 0; these two
    # fields make it ramp the last 8 ticks back to the audio denoise level
    # instead of leaving a hard 0 -> audio_denoise edge at the seam.
    settings = {"side": "tail", "frames": pin_frames, "at": 0,
                "audio": True, "soft": False,
                "audio_feather": 8,
                "audio_mask_target": audio_denoise,
                "mask_ramp_frames": int(extend_mod.MASK_RAMP_FRAMES),
                "mask_ramp_edge": float(extend_mod.MASK_RAMP_EDGE),
                "mask_hold": float(extend_mod.MASK_HOLD)}
    return {"latent": masked, "continue_latent": prev_latent,
            "continue_settings": settings, "pins": pins}


def _supports_execute_kwarg(cls, name):
    """True when this TelaH3Sampler build accepts a given execute() kwarg."""
    fn = getattr(cls, "execute", None)
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _supports_continue_latent(cls):
    """True when this TelaH3Sampler build accepts continue_latent."""
    return _supports_execute_kwarg(cls, "continue_latent")


def sample_extend(reg, tela, prep, prev_mctx, *, denoise=1.0, seed=0,
                  steps=20, sampler_name="euler", scheduler="simple",
                  sigmas=None, video_shift=12.0, audio_shift=3.0,
                  preview=None, vae=None, audio_vae=None,
                  anchor_end=None, parent_kind=None, anchor_cut=None,
                  control_latent=None, controlnet=None):
    """Sample one H3 Studio extend chunk on Tela via continue_latent.

    Falls back to the legacy masked-pin path when the loaded TelaH3Sampler
    predates ``continue_latent`` (e.g. an older TelaEngine checkout), so H3
    Studio keeps working during a staged upgrade.
    """
    cls = reg.get("TelaH3Sampler") if reg else None
    if cls is None:
        raise RuntimeError(
            "TelaEngine backend requested but TelaH3Sampler is not loaded "
            "(install/enable ComfyUI-TelaEngine and restart ComfyUI)")
    if not _supports_continue_latent(cls):
        pin_cls = reg.get("H3MCtxPinSpec")
        apply_cls = reg.get("H3MCtxApplyPins")
        if pin_cls is None or apply_cls is None:
            raise RuntimeError(
                "TelaH3Sampler has no continue_latent support and the pin nodes "
                "(H3MCtxPinSpec/H3MCtxApplyPins) are not loaded")
        pin_frames = int(prep.get("pin_frames", 39) or 39)
        cut_anchor = (anchor_cut is not None and anchor_end is not None
                      and parent_kind is not None)
        pin_specs = pin_cls().build(
            prev_mctx, str(pin_frames),
            "at_frame" if cut_anchor else "tail",
            int(anchor_cut) if cut_anchor else 0,
            "before", 0, 0, "masked",
            mask_ramp_frames=extend_mod.MASK_RAMP_FRAMES,
            mask_ramp_edge=extend_mod.MASK_RAMP_EDGE,
            mask_hold=extend_mod.MASK_HOLD)[0]
        audio_denoise = float(prep.get("audio_denoise", 0.0) or 0.0)
        cond, masked, pins = apply_cls().apply(
            conditioning=prep.get("cond"), latent=prep.get("latent"),
            snap_window_down_to_available=False, freeze_audio=False,
            pin_specs=pin_specs, video_vae=vae, audio_vae=audio_vae,
            masked_audio_feather=8,
            audio_denoise=audio_denoise,
            dynprompt=None, unique_id=None)
        masked = extend_mod.scale_audio_mask(masked, audio_denoise)
        resampled = sample(
            reg, tela, cond, masked, denoise=denoise, seed=seed,
            steps=steps, sampler_name=sampler_name, scheduler=scheduler,
            sigmas=sigmas, video_shift=video_shift, audio_shift=audio_shift,
            preview=preview, control_latent=control_latent,
            controlnet=controlnet)
        return resampled, cond, pins

    ext = prepare_extend_inputs(reg, prep, prev_mctx,
                                vae=vae, audio_vae=audio_vae,
                                anchor_end=anchor_end, parent_kind=parent_kind,
                                anchor_cut=anchor_cut)
    cond = prep.get("cond")
    resampled = sample(
        reg, tela, cond, ext["latent"], denoise=denoise, seed=seed,
        steps=steps, sampler_name=sampler_name, scheduler=scheduler,
        sigmas=sigmas, video_shift=video_shift, audio_shift=audio_shift,
        preview=preview, continue_latent=ext["continue_latent"],
        continue_settings=ext["continue_settings"],
        control_latent=control_latent, controlnet=controlnet)
    return resampled, cond, ext["pins"]


# ---------------------------------------------------------------------------
# batch session: keep the Tela engine (and ComfyUI models) resident across a
# node's chunk loop instead of unloading/freeing VRAM after every take.
# ---------------------------------------------------------------------------
from contextlib import contextmanager


@contextmanager
def batch_session(reg):
    """Keep the Tela engine loaded across many TelaH3Sampler calls.

    TelaH3Sampler.execute() deliberately frees VRAM and unloads ComfyUI
    models after every call so a single sampler node leaves the card clean
    for the native VAE decode.  In a multi-chunk driver that is exactly
    backwards: the engine is destroyed/recreated between every take.  This
    context makes the FIRST unload/free happen as usual and suppresses the
    rest for the duration of the loop, then frees the engine once at the end.
    """
    cls = (reg or {}).get("TelaH3Sampler") if reg else None
    if cls is None:
        yield
        return

    mm = None
    orig_unload = None
    tb = None
    te_cls = None
    orig_free = None
    state = {"did_unload": False}

    try:
        import comfy.model_management as mm
        orig_unload = getattr(mm, "unload_all_models", None)
        if orig_unload is not None:
            def _unload_once(*a, **kw):
                if state["did_unload"]:
                    return None
                state["did_unload"] = True
                return orig_unload(*a, **kw)
            mm.unload_all_models = _unload_once
    except Exception:
        mm = None
        orig_unload = None

    try:
        mod = sys.modules.get(getattr(cls, "__module__", ""))
        if mod is None:
            mod = __import__(cls.__module__, fromlist=["*"])
        tb = getattr(mod, "tela_binding", None)
        if tb is None:
            # The TelaH3Sampler class's own globals contain the tela_binding
            # module it imported (works for new-style extension packages too).
            fn = getattr(cls, "execute", None)
            fn = getattr(fn, "__func__", fn)
            gl = getattr(fn, "__globals__", {}) or {}
            tb = gl.get("tela_binding")
        if tb is None:
            try:
                tb = __import__(cls.__module__.rsplit(".", 1)[0] + ".tela_binding",
                                fromlist=["*"])
            except Exception:
                tb = None
        te_cls = getattr(tb, "TelaEngine", None) if tb is not None else None
        if te_cls is not None:
            orig_free = te_cls.free_vram
            te_cls.free_vram = lambda self: 0
    except Exception:
        te_cls = None
        orig_free = None

    try:
        yield
    finally:
        # restore hooks first
        try:
            if mm is not None and orig_unload is not None:
                mm.unload_all_models = orig_unload
        except Exception:
            pass
        try:
            if te_cls is not None and orig_free is not None:
                te_cls.free_vram = orig_free
                eng = getattr(tb, "_ENGINE", None)
                if eng is not None:
                    orig_free(eng)
        except Exception:
            pass
