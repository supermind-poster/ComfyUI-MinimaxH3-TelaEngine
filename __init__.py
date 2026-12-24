"""ComfyUI-TelaEngine — run MiniMax H3 through the Tela C++/CUDA engine in-process.

Nodes:

* ``TelaH3LoadDiffusion`` — checkpoint + optimisation config (quant, Spark,
  Spectral, qkv-chunk, swiglu-quant, cuda-graph, step-cache, VRAM budget).
* ``TelaH3LoadLoraStack`` — appends (file, strength) LoRAs to the config.
  (Standard ComfyUI LoRA nodes only patch ComfyUI's own weights and have no
  effect on Tela.)
* ``TelaH3Preview`` — TAE preview source for the sampler's progress bar
  (engine TAEH3; ComfyUI-format taeh3 files are rejected).
* ``TelaH3RefinerEncode`` — OBVPM 2K IC refine encode: upscales the joint
  draft latent to a megapixel budget and packs per-clip in-context reference
  conditioning + the joint table for the IC LoRA refine through
  ``TelaH3Sampler``. The layout input is optional.
* ``TelaH3Sampler`` — the sampler face (KSampler replacement): takes the Tela
  config, conditioning, AV latent, ``tela_sampler`` (sampler name) and a
  standard ``sigmas`` tensor; repacks them into a Tela DiT
  ``request.safetensors``, runs the full Tela DiT with ``decode=off``, and
  returns the denoised AV latent for the native ``VAEDecode``. Supports T2VA,
  Ref2VA and FL2VA guides; noise_mask pins are preserved.
* ``TelaBasicScheduler`` — ComfyUI-style BasicScheduler producing a standard
  SIGMAS tensor on the H3 flow grid (scheduler, steps, denoise, video_shift).
* ``TelaH3ContextWindows`` — window settings carried on the TELA_CONFIG
  (comfy/request-mode outer windows on Tela's H3 plan with split_cond,
  obvpm per-clip outer windows, or auto; type=off passes through).
* ``TelaH3Continue`` — settings for ``TelaH3Sampler``'s optional
  ``continue_latent`` (hard tail/head mask anchor or soft keyframe, like
  ``tela --extend``).
* ``TelaH3SaveAVLatent`` / ``TelaH3LoadAVLatent`` — write/read Tela's
  ``tela_av_latent_v1`` safetensors (video + audio).
* ``TelaSamplerSelector`` / ``TelaSchedulerSelector`` — plain name pickers;
  connect their outputs to ``tela_sampler`` / the scheduler's ``scheduler``.
* ``TelaH3LatentInfo`` — H3 latent geometry readout (frames/width/height and
  megapixel-converted sizes) for upscale/resize setup.

Full node reference: ``docs/NODES.md``.

The engine DLL is expected in this node's ``bin/`` folder — run ``install.py``
(run with ComfyUI's Python) to copy/download it there. ``TELA_DLL`` /
``TELA_BIN`` env vars or a machine-wide Tela install are also honoured.
The engine loads lazily on the first render, so the pack imports cleanly
even before ``tela.dll`` is installed.
"""
import logging

from comfy_api.latest import ComfyExtension

from .nodes import (
    TelaBasicScheduler,
    TelaH3ContextWindows,
    TelaH3Continue,
    TelaH3LatentInfo,
    TelaH3LoadAVLatent,
    TelaH3LoadDiffusion,
    TelaH3LoadLoraStack,
    TelaH3Preview,
    TelaH3RefinerEncode,
    TelaH3Sampler,
    TelaH3SaveAVLatent,
    TelaSamplerSelector,
    TelaSchedulerSelector,
)

logger = logging.getLogger(__name__)


def _hook_model_unload():
    """Close the Tela engine handle when ComfyUI unloads all models, so the
    engine's cached weights are released from VRAM without restarting Comfy.

    ComfyUI calls ``unload_all_models`` from the "Unload model and cache" button
    (main.py), the OOM recovery path, and DISABLE_SMART_MEMORY after prompts.
    Engine weights live outside ComfyUI's model registry, so they survive those
    calls unless the handle is closed here. The next render reopens the engine
    (checkpoint reload from disk)."""
    try:
        import comfy.model_management as mm
        orig = mm.unload_all_models

        def wrapped():
            result = orig()
            try:
                from .tela_binding import close_engine
                close_engine()
            except Exception:
                pass
            return result

        mm.unload_all_models = wrapped
    except Exception:
        pass


_hook_model_unload()


class TelaEngineExtension(ComfyExtension):
    async def on_load(self) -> None:
        # Soft probe: log whether the engine is reachable, but never fail the pack
        # load on it (the DLL is loaded lazily at first render).
        try:
            from . import tela_binding
            bin_dir = tela_binding._find_bin_dir()
            if bin_dir is None:
                logger.warning(
                    "[TelaEngine] tela.dll not found yet. Run install.py in this node's "
                    "folder to install the engine into <node>/bin (or set TELA_DLL/TELA_BIN); "
                    "the nodes will error until then."
                )
            else:
                logger.info("[TelaEngine] engine folder detected: %s", bin_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[TelaEngine] could not probe the engine at load: %s", exc)

    async def get_node_list(self):
        return [TelaH3LatentInfo, TelaH3LoadDiffusion, TelaH3LoadLoraStack, TelaH3Preview,
                TelaH3RefinerEncode, TelaH3Sampler, TelaBasicScheduler, TelaH3ContextWindows,
                TelaH3Continue, TelaH3SaveAVLatent, TelaH3LoadAVLatent,
                TelaSamplerSelector, TelaSchedulerSelector]


async def comfy_entrypoint() -> TelaEngineExtension:
    return TelaEngineExtension()
