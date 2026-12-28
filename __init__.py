"""ComfyUI-TelaEngine — MiniMax H3 on the Tela C++/CUDA engine + H3 Studio.

Base TelaEngine nodes (usable without the Studio timeline):

* ``TelaH3LoadDiffusion`` / ``TelaH3LoadLoraStack`` / ``TelaH3Preview``
* ``TelaH3Preview`` / ``TelaH3EngineInstaller``
* ``TelaH3Sampler``, ``TelaH3RefinerEncode``, ``TelaH3ContextWindows``,
  ``TelaH3Continue``, ``TelaBasicScheduler``, selectors
* ``TelaH3LatentInfo``, ``TelaH3SaveAVLatent`` / ``TelaH3LoadAVLatent``
* Independent refine base nodes (no OBVPM dependency):
  ``TelaH3JointLatent``, ``TelaH3JointConditioning``,
  ``TelaH3JointAudioMask``, ``TelaH3JointRender``, ``TelaH3EncodeVideo``

H3 Studio is the ``h3studio`` subpackage inside this pack: timeline editor,
planner/conditioning/sampler split nodes, decode/autocut and project routes.
It is loaded together with the base pack (``WEB_DIRECTORY`` points at
``h3studio/web``).

The engine DLL is expected in this node's ``bin/`` folder — run ``install.py``
(run with ComfyUI's Python) to copy/download it there. ``TELA_DLL`` /
``TELA_BIN`` env vars or a machine-wide Tela install are also honoured.
The engine loads lazily on the first render, so the pack imports cleanly
even before ``tela.dll`` is installed.
"""
import logging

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
from .joint_nodes import (
    H3_JOINT_NODE_CLASSES,
    H3_JOINT_NODE_DISPLAY_NAMES,
)
from .tela_installer import (
    TelaH3EngineInstaller,
    register_routes as register_installer_routes,
)
from . import h3studio as _h3studio

logger = logging.getLogger(__name__)


def _hook_model_unload():
    """Close the Tela engine handle when ComfyUI unloads all models, so the
    engine's cached weights are released from VRAM without restarting Comfy."""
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


def _probe_engine():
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


_hook_model_unload()
_probe_engine()
try:
    register_installer_routes()  # /tela/installer/*
except Exception:
    pass

_BASE_NODES = {
    "TelaH3LatentInfo": TelaH3LatentInfo,
    "TelaH3LoadDiffusion": TelaH3LoadDiffusion,
    "TelaH3LoadLoraStack": TelaH3LoadLoraStack,
    "TelaH3Preview": TelaH3Preview,
    "TelaH3EngineInstaller": TelaH3EngineInstaller,
    "TelaH3RefinerEncode": TelaH3RefinerEncode,
    "TelaH3Sampler": TelaH3Sampler,
    "TelaBasicScheduler": TelaBasicScheduler,
    "TelaH3ContextWindows": TelaH3ContextWindows,
    "TelaH3Continue": TelaH3Continue,
    "TelaH3SaveAVLatent": TelaH3SaveAVLatent,
    "TelaH3LoadAVLatent": TelaH3LoadAVLatent,
    "TelaSamplerSelector": TelaSamplerSelector,
    "TelaSchedulerSelector": TelaSchedulerSelector,
}

_BASE_DISPLAY_NAMES = {
    "TelaH3Preview": "Tela H3 Preview",
    "TelaH3EngineInstaller": "Tela H3 Engine Installer",
    "TelaH3RefinerEncode": "Tela H3 2K IC Refiner Encode",
    "TelaH3LoadDiffusion": "Tela H3 Load Diffusion",
    "TelaH3LoadLoraStack": "Tela H3 Load LoRA Stack",
    "TelaSamplerSelector": "Tela Sampler Selector",
    "TelaSchedulerSelector": "Tela Scheduler Selector",
    "TelaBasicScheduler": "Tela Basic Scheduler",
    "TelaH3ContextWindows": "Tela H3 Context Windows",
    "TelaH3Sampler": "Tela H3 Sampler",
    "TelaH3LatentInfo": "Tela H3 Latent Info",
    "TelaH3SaveAVLatent": "Tela H3 Save AV Latent",
    "TelaH3LoadAVLatent": "Tela H3 Load AV Latent",
    "TelaH3Continue": "Tela H3 Continue",
}

NODE_CLASS_MAPPINGS = {}
NODE_CLASS_MAPPINGS.update(_BASE_NODES)
NODE_CLASS_MAPPINGS.update(H3_JOINT_NODE_CLASSES)
NODE_CLASS_MAPPINGS.update(_h3studio.NODE_CLASS_MAPPINGS)

NODE_DISPLAY_NAME_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS.update(_BASE_DISPLAY_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(H3_JOINT_NODE_DISPLAY_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(_h3studio.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./h3studio/web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
