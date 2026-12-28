# -*- coding: utf-8 -*-
"""Independent TelaEngine base nodes for H3 joint refine (no OBVPM imports).

They operate on the standard TelaEngine/H3 AV latents and saved Studio
latent bundles / take sidecars, so they can be used without the H3 Studio
timeline UI and without ``comfyui-obvpm-timeline``.

Wiring for the standard 2K / 2K IC refine:

    H3StudioPlanSampler.sequence (or TelaH3EncodeVideo / saved bundles)
        -> TelaH3JointLatent -> latent(s), layout(s)
    layout(s) -> TelaH3JointConditioning -> conditioning (plain 2K refine)
    latent(s) -> TelaH3RefinerEncode (+ layout, clip, video_vae) -> IC cond
                 or MiniMaxH3LatentUpscaleWithModel (plain 2K)
    latent(s) -> TelaH3JointAudioMask -> TelaH3Sampler
    samples -> TelaH3JointRender -> MP4
"""
from __future__ import annotations

import os

from .joint_core import (
    OBVPM_JOINT_TYPE,
    build_conditioning_table,
    build_joint,
    conditioning_from_table,
    encode_video_to_av,
    frames_to_latents,
    hold_audio,
    load_source,
    pixel_frames,
    render_joint,
    resolve_source_path,
    sequence_items,
    split_sequence,
)

CATEGORY = "TelaEngine/H3 Refine"


class TelaH3JointLatent:
    """Lay saved H3 latent bundles/takes onto one joint AV latent per segment.

    Independent replacement for OBVPM's H3 Join Latents: reads H3 Studio
    ``.h3latent.safetensors`` bundles, decoded take sidecars
    (``.mctx.safetensors``) or plain video files (with VAE encoding), splits
    the sequence at hard cuts and joints extend/prepend chains into one
    continuous joint latent per segment.
    """

    CATEGORY = CATEGORY
    FUNCTION = "build"
    RETURN_TYPES = ("LATENT", OBVPM_JOINT_TYPE)
    RETURN_NAMES = ("latent", "layout")
    OUTPUT_IS_LIST = (True, True)
    OUTPUT_TOOLTIPS = (
        "One joint raw AV latent per continuous segment of the sequence.",
        "Clip layout/ownership table for TelaH3RefinerEncode, TelaH3JointConditioning and TelaH3JointRender.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sequence": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "One output-relative latent bundle, decoded take (.mp4 with .mctx), "
                               "or video file per line. Connect H3StudioPlanSampler.sequence or "
                               "paste e.g. base/_latents/take_00001.h3latent.safetensors."}),
            },
            "optional": {
                "vae": ("VAE", {
                    "tooltip": "Optional video VAE: needed only for raw video lines without a saved "
                               "latent sidecar (re-encodes them into H3 AV latents)."}),
                "audio_vae": ("VAE", {
                    "tooltip": "Optional audio VAE: paired with vae for raw video encoding."}),
                "width": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "Target width for raw video encoding (0 = auto from source, 32-aligned)."}),
                "height": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "Target height for raw video encoding (0 = auto from source, 32-aligned)."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Sources are read from disk; never serve a stale prompt cache.
        return float("nan")

    def build(self, sequence, vae=None, audio_vae=None, width=0, height=0):
        lines = split_sequence(sequence)
        clip_lines = []
        for kind, val in sequence_items(sequence):
            if kind == "clip":
                clip_lines.append(val)
        if not clip_lines:
            raise ValueError("Tela H3 Joint Latent: the sequence is empty.")
        sources = []
        for line in clip_lines:
            sources.append(load_source(line, vae=vae, audio_vae=audio_vae,
                                       width=width, height=height))
        results = build_joint(sources, lines=clip_lines)
        latents = [lat for lat, _lay in results]
        layouts = [lay for _lat, lay in results]
        return (latents, layouts)


class TelaH3JointConditioning:
    """Load each clip's saved .cond for a joint layout -> CONDITIONING.

    Independent replacement for OBVPM's H3 Joint Conditioning.  The joint
    table rides on the conditioning for TelaH3Sampler's per-window owner
    lookup.  Falls back to CLIP tokenization of ``prompt`` only when a clip
    has no saved .cond beside it.
    """

    CATEGORY = CATEGORY
    FUNCTION = "build"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    OUTPUT_TOOLTIPS = ("Conditioning with the per-clip joint table attached.",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layout": (OBVPM_JOINT_TYPE, {
                    "tooltip": "Layout from Tela H3 Joint Latent."}),
            },
            "optional": {
                "clip": ("CLIP", {
                    "tooltip": "Optional text encoder for fallback prompt conditioning when a "
                               "clip has no saved .cond file."}),
                "prompt": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Fallback prompt for clips without a saved .cond (ignored when "
                               "the clip's .cond exists)."}),
            },
        }

    def build(self, layout, clip=None, prompt=""):
        if not isinstance(layout, dict):
            raise ValueError("Tela H3 Joint Conditioning: wire a layout from Tela H3 Joint Latent.")
        table = build_conditioning_table(layout, clip=clip, prompt=prompt)
        return (conditioning_from_table(table),)


class TelaH3JointAudioMask:
    """Hold the soundtrack of a joint AV latent while refining the picture."""

    CATEGORY = CATEGORY
    FUNCTION = "mask"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Same latent with the audio denoise mask attached.",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {
                    "tooltip": "Upscaled joint AV latent (video + audio)."}),
                "audio_denoise": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "0 = keep the audio exactly; ~0.5 lets it re-sample with the "
                               "picture (lip sync) -- then render the source audio."}),
            },
        }

    def mask(self, latent, audio_denoise=0.0):
        return (hold_audio(latent, audio_denoise),)


class TelaH3JointRender:
    """Decode refined joint AV latent(s) into one finished MP4 (segments joined)."""

    CATEGORY = CATEGORY
    FUNCTION = "render"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    OUTPUT_TOOLTIPS = ("Output-relative path of the finished MP4.",)
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {
                    "tooltip": "Refined joint AV latent(s) from TelaH3Sampler."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
                "base_folder": ("STRING", {
                    "default": "upscale",
                    "tooltip": "Output-relative folder to save into."}),
                "filename_prefix": ("STRING", {
                    "default": "upscale",
                    "tooltip": "Filename prefix within base_folder; numbering is appended."}),
                "crf": ("INT", {
                    "default": 19, "min": 0, "max": 51,
                    "tooltip": "H.264 quality (lower = better, bigger)."}),
                "window_seconds": ("FLOAT", {
                    "default": 5.0, "min": 0.5, "max": 600.0, "step": 0.5,
                    "tooltip": "Seconds of picture decoded at a time (memory only)."}),
            },
            "optional": {
                "layout": (OBVPM_JOINT_TYPE, {
                    "tooltip": "Layout(s) from Tela H3 Joint Latent / Tela H3 2K IC Refiner Encode."}),
                "source_audio": ("LATENT", {
                    "tooltip": "Optional source AV latent whose audio is rendered instead of "
                               "the sampled soundtrack (e.g. for lip-sync re-sampling)."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, samples, vae, audio_vae, base_folder, filename_prefix,
               crf=19, window_seconds=5.0, layout=None, source_audio=None):
        def _one(v, default=None):
            if isinstance(v, list):
                return v[0] if v else default
            return default if v is None else v

        samples_list = samples if isinstance(samples, list) else [samples]
        vae = _one(vae)
        audio_vae = _one(audio_vae)
        base_folder = _one(base_folder, "upscale")
        filename_prefix = _one(filename_prefix, "upscale")
        crf = int(_one(crf, 19))
        window_seconds = float(_one(window_seconds, 5.0))
        layouts = layout
        source_audio = source_audio if isinstance(source_audio, list) else [source_audio]
        path = render_joint(samples_list, layouts, vae, audio_vae,
                            base_folder, filename_prefix, crf=crf,
                            window_seconds=window_seconds,
                            source_audio=source_audio)
        return (path,)


class TelaH3EncodeVideo:
    """Encode a plain video file into an H3 AV latent + single-clip layout."""

    CATEGORY = CATEGORY
    FUNCTION = "encode"
    RETURN_TYPES = ("LATENT", OBVPM_JOINT_TYPE, "INT")
    RETURN_NAMES = ("latent", "layout", "frames")
    RETURN_TOOLTIPS = (
        "Encoded H3 joint AV latent (video + audio).",
        "Single-clip layout covering the encoded latent.",
        "Pixel frames encoded at 24 fps on the H3 grid.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "Video file path (absolute, input-relative or output-relative). "
                               "Encoded at 24 fps with its soundtrack into H3's 17k+5 frame grid."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
            },
            "optional": {
                "width": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "Target width (0 = auto from source, 32-aligned)."}),
                "height": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "Target height (0 = auto from source, 32-aligned)."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def encode(self, video_path, vae, audio_vae, width=0, height=0):
        path = str(video_path or "").strip().strip('"')
        if not path:
            raise ValueError("Tela H3 Video Encoder: video_path is empty.")
        abs_path = resolve_source_path(path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError("Tela H3 Video Encoder: video not found: %s" % path)
        source = load_source(abs_path, vae=vae, audio_vae=audio_vae,
                             width=width, height=height)
        # load_source may treat a path with a sidecar as a take (also fine);
        # force raw encode when the user explicitly wired the encoder.
        if source.get("kind") != "video":
            enc = encode_video_to_av(abs_path, vae, audio_vae, width=width, height=height)
            from .joint_core import _finalize_links
            header = {
                "self_id": enc["self_id"],
                "raw_frames": int(pixel_frames(enc["video"].shape[2])),
                "raw_steps": int(enc["video"].shape[2]),
                "pinned_head_frames": 0, "pinned_tail_frames": 0,
                "delivered_frames": int(pixel_frames(enc["video"].shape[2])),
                "pins": [], "relation": "", "parent_id": "",
                "parent_join_frame": 0, "play_start": 0,
                "play_frames": int(pixel_frames(enc["video"].shape[2])),
            }
            source = {"path": abs_path, "abs": abs_path, "kind": "video",
                      "video": enc["video"], "audio": enc["audio"],
                      "meta": enc["meta"], "header": header}
        results = build_joint([source], lines=[abs_path])
        latent, layout = results[0]
        frames = int(pixel_frames(source["video"].shape[2]))
        return (latent, layout, frames)


H3_JOINT_NODE_CLASSES = {
    "TelaH3JointLatent": TelaH3JointLatent,
    "TelaH3JointConditioning": TelaH3JointConditioning,
    "TelaH3JointAudioMask": TelaH3JointAudioMask,
    "TelaH3JointRender": TelaH3JointRender,
    "TelaH3EncodeVideo": TelaH3EncodeVideo,
}

H3_JOINT_NODE_DISPLAY_NAMES = {
    "TelaH3JointLatent": "Tela H3 Joint Latent (independent)",
    "TelaH3JointConditioning": "Tela H3 Joint Conditioning (independent)",
    "TelaH3JointAudioMask": "Tela H3 Joint Audio Mask (independent)",
    "TelaH3JointRender": "Tela H3 Joint Render (independent)",
    "TelaH3EncodeVideo": "Tela H3 Video Encoder (AV latent)",
}
