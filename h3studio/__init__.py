"""H3 Studio: one H3 Timeline node for MiniMax H3 video generation.

The pack ships a single driver node with two aliases:

* ``H3StudioTimeline`` (core MiniMax H3 model path)
* ``TelaH3StudioTimeline`` (TelaEngine path)

Every workflow scenario (base generation, avatar, podcast, repaint) is built
from that same timeline node plus the decode/assembly tail:

    H3StudioTimeline / TelaH3StudioTimeline -> H3DecodeTakes -> H3AutoCut

The timeline owns IC Video / IC Audio anchors, optional scene/speaker
references, per-clip reference pictures and RefMods, and a prompt track with
hard-cut / extend / prepend connections plus selective regeneration.
"""

from .nodes_autocut import H3AutoCut
from .nodes_decode import H3DecodeTakes
from .nodes_timeline import (
    H3StudioControlNetLoader,
    H3StudioGroupMute,
    H3StudioPlanConditioning,
    H3StudioPlanSampler,
    H3StudioPlanUpsampler,
    H3StudioSampling,
    H3StudioTimeline,
    register_routes as register_timeline_routes,
)

try:
    register_timeline_routes()  # /h3studio/timeline/*
except Exception:               # headless/tests: no PromptServer
    pass

NODE_CLASS_MAPPINGS = {
    "H3AutoCut": H3AutoCut,
    "H3DecodeTakes": H3DecodeTakes,
    "H3StudioTimeline": H3StudioTimeline,
    "H3StudioGroupMute": H3StudioGroupMute,
    "H3StudioPlanConditioning": H3StudioPlanConditioning,
    "H3StudioPlanSampler": H3StudioPlanSampler,
    "H3StudioSampling": H3StudioSampling,
    "H3StudioControlNetLoader": H3StudioControlNetLoader,
    "H3StudioPlanUpsampler": H3StudioPlanUpsampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AutoCut": "H3 AutoCut (final seamless assembly)",
    "H3DecodeTakes": "H3 Decode Takes (latents -> MP4)",
    "H3StudioTimeline": "H3 Studio Timeline (plan only)",
    "H3StudioGroupMute": "H3 Studio Group Mute (mute the Frame it sits in)",
    "H3StudioPlanConditioning": "H3 Studio Plan Conditioning (guides/refs/latent)",
    "H3StudioPlanSampler": "H3 Studio Plan Sampler (core/Tela, model patch here)",
    "H3StudioSampling": "H3 Studio Sampling (shared sampler settings)",
    "H3StudioControlNetLoader": "H3 Studio ControlNet Loader (patch + strength/schedule)",
    "H3StudioPlanUpsampler": "H3 Studio Plan Upsampler (core/Tela, 2K / 2K IC / AddGuide)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
