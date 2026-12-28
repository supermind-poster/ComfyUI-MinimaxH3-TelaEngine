"""H3AutoCut: automatic final assembly of a generated take sequence.

This is the OUTPUT-node counterpart of the timeline Preview/Export:
it calls the shared streaming smart-cut builder (``preview_route.build_preview``)
directly on the ``sequence`` wire, so one Run can go all the way to a single
finished MP4:

    H3StudioTimeline / TelaH3StudioTimeline .sequence (latents)
        -> H3DecodeTakes.sequence (MP4 + sidecars) -> H3AutoCut.sequence

What it applies (all from the shared compatibility preview_route):
  * sidecar-derived seam cuts (delivered/enter/exit, pinned-head trim),
  * level_lock + level_lock_flicker + level_lock_local on each join,
  * crossfade over the stored overlap re-render when present,
  * audio_declick on boundaries not covered by a crossfade,
  * smart-cut: stream-copy most packets, re-encode only seam bridges,
  * falls back to full re-encode when stream spliced codecs are incompatible.

Unlike ``H3Assemble`` (which loads every frame into RAM), this path streams
and is safe for long timelines (minutes at 960x544 / 1280x720).

Output file: ``output/<base_folder>/<filename>.mp4`` (overwritten/rebuild
when the sequence or its source files change; cached otherwise).
"""

import importlib
import os
import sys


def _preview_route():
    """Locate the timeline compatibility preview_route module."""
    for m in list(sys.modules.values()):
        try:
            name = str(getattr(m, "__name__", ""))
        except Exception:
            continue
        if name.endswith("preview_route") and hasattr(m, "build_preview"):
            return m
    try:
        from nodes import NODE_CLASS_MAPPINGS
        reg = NODE_CLASS_MAPPINGS
        for key in ("H3Timeline", "H3Assemble"):
            cls = reg.get(key)
            mod = sys.modules.get(getattr(cls, "__module__", "")) if cls else None
            pkg = getattr(mod, "__package__", None)
            if pkg:
                return importlib.import_module(pkg + ".preview_route")
    except Exception:
        pass
    raise RuntimeError(
        "H3AutoCut needs the timeline compatibility pack loaded (preview_route is "
        "missing). Install/enable it and restart ComfyUI.")


class H3AutoCut:
    """Assemble a generated take sequence into one finished MP4."""

    CATEGORY = "H3 Studio"
    FUNCTION = "cut"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    OUTPUT_TOOLTIPS = (
        "Output-relative path of the assembled MP4 "
        "(<base_folder>/<filename>.mp4).",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sequence": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Decoded MP4 take paths, one per line (output-relative), "
                               "e.g. wire H3DecodeTakes.sequence here (drivers now "
                               "output latent until decoded)."}),
                "plan": ("H3_PLAN", {
                    "tooltip": "Timeline plan from H3StudioTimeline; final output folder/name come from its settings."}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51,
                                "tooltip": "H.264 quality for re-encoded "
                                           "seam bridges / fallback encode."}),
            },
            "optional": {
                "output": (["final", "upscale_final"], {
                    "default": "final",
                    "tooltip": "Which Timeline output slot to use: final (Stage 1 base final) or upscale_final (Stage 2)."}),
                "level_lock": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Match each clip's opening level to the clip "
                               "it continues (removes seam brightness steps)."}),
                "level_lock_frames": ("INT", {
                    "default": 12, "min": 2, "max": 120,
                    "tooltip": "Frames the level-lock correction spans; "
                               "decays to identity by this frame."}),
                "level_lock_flicker": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Also straighten opening-frame flicker."}),
                "level_lock_local": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Correct different picture regions by "
                               "different amounts (carried spatial field)."}),
                "crossfade": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Crossfade across the stored overlap "
                               "re-render at seamless joins when available."}),
                "crossfade_frames": ("INT", {
                    "default": 0, "min": 0, "max": 240,
                    "tooltip": "0 = fade across the whole stored overlap."}),
                "audio_declick": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "5 ms taper to silence on BOTH sides of audio boundaries not covered "
                               "by a crossfade. Off by default: H3 Studio masked-continuation joins "
                               "are already continuous, so the taper only creates audible dips."}),
            },
        }

    def cut(self, sequence, base_folder=None, filename=None, crf=18,
            level_lock=True, level_lock_frames=12, level_lock_flicker=True,
            level_lock_local=True, crossfade=True, crossfade_frames=0,
            audio_declick=False, plan=None, output="final"):
        seq = str(sequence or "").strip()
        # Resolve names from the Timeline plan when connected (graph path);
        # keep legacy base_folder/filename kwargs for direct API callers.
        if isinstance(plan, str):
            try:
                import json
                plan = json.loads(plan)
            except Exception:
                plan = None
        project_index = None
        if isinstance(plan, dict) and isinstance(plan.get("settings"), dict):
            settings = plan["settings"]
            base = str(settings.get("base_folder") or "project").strip().strip("/\\")
            slot = str(output or "final").strip().lower()
            project_index = settings.get("project_index")
            if slot == "upscale_final":
                name = str(settings.get("upscale_final_filename") or "refined_final")
            else:
                name = str(settings.get("final_filename") or "final")
            base_folder = base
            filename = name
        elif base_folder is None and filename is None:
            base_folder, filename = "project", "final"
        if not seq:
            self.last_path = ""
            return ("",)
        if ".h3latent.safetensors" in seq:
            raise RuntimeError(
                "H3AutoCut received latent bundles, not MP4 takes. Wire the "
                "driver's sequence through H3DecodeTakes (or TelaH3DecodeTakes) "
                "first: driver -> decode -> H3AutoCut.")
        base = str(base_folder or "").strip().replace("\\", "/").strip("/")
        name = str(filename or "final").strip().strip("/")
        if name.lower().endswith(".mp4"):
            name = name[:-4]
        if not name:
            name = "final"
        mod = _preview_route()
        filename_out, sub, starts, total, cached, key = mod.build_preview(
            seq, int(crf), base_folder=base, preview_filename=name,
            level_lock=bool(level_lock),
            level_lock_frames=max(2, min(120, int(level_lock_frames))),
            level_lock_flicker=bool(level_lock_flicker),
            level_lock_local=bool(level_lock_local),
            crossfade=bool(crossfade),
            crossfade_frames=max(0, min(240, int(crossfade_frames))),
            audio_declick=bool(audio_declick))
        rel = ("%s/%s" % (sub, filename_out)) if sub else filename_out
        rel = rel.replace("\\", "/")
        self.last_path = rel
        try:
            from . import project_store
            project_store.mark_final(base, rel, frames=int(total),
                                     cached=bool(cached),
                                     project_index=project_index)
        except Exception as exc:
            print("[H3AutoCut] project JSON update skipped: %s" % exc)
        print("[H3AutoCut] %s -> %s (%d frames%s)"
              % ("cached" if cached else "built", rel, int(total),
                 ", %.1fs" % (int(total) / 24.0)))
        return (rel,)


