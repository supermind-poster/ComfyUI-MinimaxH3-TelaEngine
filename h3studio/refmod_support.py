# -*- coding: utf-8 -*-
"""Bridge to the optional Fantastic H3 RefMod library.

The timeline can attach real RefMod files (``models/refmods/*.safetensors``)
to a prompt clip.  This module keeps that integration isolated and optional:

* ``scan_cards`` / ``cards_from_library`` : library listing for the prompt editor.
* ``preview_file`` : safe preview-image lookup for the editor's cards.
* ``build_bundle`` : clip refmod entries -> ``[(H3RefMod, strength), ...]``
  accepted by ``MiniMaxH3FantasticRefModTextEncode``.
* ``refmod_tags`` : the ``<Video N>`` / ``<Picture N>`` / ``<Audio N>`` labels
  H3 will assign to a clip's media pictures followed by its RefMods.

Nothing here imports the old H3 Studio driver nodes.  The Fantastic pack is
loaded lazily under a private package name so this pack still runs (without
RefMods) when that pack is absent.
"""
import importlib
import os
import sys
import types
from urllib.parse import quote

PACK_DIR_NAME = "ComfyUI-Fantastic-MiniMaxH3-PromptBuilder"
_EXT_PKG = "h3studio_fantastic_refmods"
_EXT = None
_EXT_TRIED = False
KIND_TAG = {"image": "Picture", "video": "Video", "audio": "Audio"}
PREVIEW_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _find_pack_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    # This package lives at custom_nodes/ComfyUI-TelaEngine/h3studio (or as
    # its own pack folder in older layouts): check the sibling packs of BOTH
    # the package root and its parent, so the Fantastic pack is found in
    # either arrangement without a hardcoded nesting depth.
    for base in (os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        cand = os.path.join(base, PACK_DIR_NAME)
        if os.path.isdir(cand):
            return cand
    env = os.environ.get("H3STUDIO_REFMOD_PACK", "").strip()
    if env and os.path.isdir(env):
        return env
    return None


def _load_modules():
    """Return (refmods, refmod_core) from the sibling Fantastic pack, or None."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    pack = _find_pack_dir()
    if not pack:
        return None
    # Prefer the modules ComfyUI already loaded for the Fantastic pack: their
    # H3RefMod class, cache and lazy decoder are shared with its Text Encode.
    try:
        real_pack = os.path.realpath(pack)
        found = {}
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if not f:
                continue
            try:
                rf = os.path.realpath(f)
            except OSError:
                continue
            if os.path.dirname(rf) != real_pack:
                continue
            base = os.path.basename(rf)
            if base == "refmod_core.py":
                found["core"] = m
            elif base == "refmods.py":
                found["refmods"] = m
        if "core" in found and "refmods" in found:
            _EXT = (found["refmods"], found["core"])
            return _EXT
    except Exception:
        pass
    try:
        pkg = sys.modules.get(_EXT_PKG)
        if pkg is None:
            pkg = types.ModuleType(_EXT_PKG)
            pkg.__path__ = [pack]
            pkg.__package__ = _EXT_PKG
            sys.modules[_EXT_PKG] = pkg
        core = importlib.import_module(_EXT_PKG + ".refmod_core")
        refmods = importlib.import_module(_EXT_PKG + ".refmods")
        _EXT = (refmods, core)
    except Exception:
        sys.modules.pop(_EXT_PKG, None)
        _EXT = None
    return _EXT


def _fallback_roots():
    try:
        import folder_paths
        root = os.path.join(folder_paths.models_dir, "refmods")
        return [os.path.abspath(root)]
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        # custom_nodes/ComfyUI-TelaEngine/h3studio -> ComfyUI root, and the
        # old standalone pack layout custom_nodes/comfyui-h3-studio.
        roots = []
        cur = here
        for _ in range(3):
            cur = os.path.dirname(cur)
            roots.append(os.path.abspath(os.path.join(cur, "models", "refmods")))
        return roots


def _search_dirs():
    mods = _load_modules()
    if mods is not None:
        try:
            dirs = [d for d in mods[0].search_dirs() if d]
            if dirs:
                return dirs
        except Exception:
            pass
    return _fallback_roots()


def cards_from_library(lib):
    """Transform Fantastic's scan_library() result into plain UI cards."""
    if not isinstance(lib, dict):
        return {
            "installed": _find_pack_dir() is not None and _load_modules() is not None,
            "roots": [], "items": [],
            "error": "RefMod library unavailable (ComfyUI-Fantastic-MiniMaxH3-PromptBuilder is not installed).",
        }
    items = []
    for it in lib.get("items") or []:
        if not isinstance(it, dict):
            continue
        channels = []
        for key in ("visual", "audio"):
            ch = it.get(key)
            if not isinstance(ch, dict) or not ch.get("file"):
                continue
            kind = str(ch.get("kind") or "").strip().lower()
            if kind not in KIND_TAG:
                kind = "audio" if key == "audio" else "video"
            c = {"file": str(ch.get("file") or "")}
            for field in ("tokens", "seconds", "t", "h", "w", "mode",
                          "source", "pool", "frames", "steps", "source_shape"):
                if ch.get(field) is not None:
                    c[field] = ch[field]
            c["kind"] = kind
            channels.append(c)
        if not channels:
            continue
        name = str(it.get("name") or channels[0]["file"])
        label = str(it.get("label") or name.rsplit("/", 1)[-1])
        preview = it.get("preview")
        preview_url = None
        if preview:
            preview_url = ("/h3studio/timeline/refmod_preview?name=" +
                           quote(str(preview).replace("\\", "/"), safe=""))
        items.append({
            "name": name,
            "label": label,
            "folder": str(it.get("folder") or ""),
            "desc": str(it.get("desc") or ""),
            "concept": str(it.get("concept") or "generic"),
            "subject_name": str(it.get("subject_name") or ""),
            "appearance": str(it.get("appearance") or ""),
            "voice_description": str(it.get("voice_description") or ""),
            "retained_attributes": str(it.get("retained_attributes") or ""),
            "paired": bool(it.get("paired")),
            "preview": preview,
            "preview_url": preview_url,
            "channels": channels,
        })
    items.sort(key=lambda c: ((c.get("folder") or "").lower(),
                              (c.get("label") or "").lower()))
    return {
        "installed": True,
        "roots": list(lib.get("roots") or []),
        "items": items,
    }


def scan_cards():
    """Scan models/refmods and return UI cards, degrading gracefully."""
    mods = _load_modules()
    if mods is None:
        return cards_from_library(None)
    try:
        lib = mods[0].scan_library()
        return cards_from_library(lib)
    except Exception as exc:
        return {"installed": True, "roots": [], "items": [],
                "error": str(exc)}


def preview_file(name):
    """Resolve a RefMod preview image strictly inside a RefMod root."""
    raw = str(name or "").replace("\\", "/").lstrip("/")
    if not raw or any(p in ("", "..") for p in raw.split("/")):
        return None
    base, ext = os.path.splitext(raw)
    exts = (ext.lower(),) if ext.lower() in PREVIEW_EXTS else PREVIEW_EXTS
    for root in _search_dirs():
        try:
            real_root = os.path.realpath(root)
        except OSError:
            continue
        for cand_ext in exts:
            target = os.path.realpath(os.path.join(root, base + cand_ext))
            try:
                if os.path.commonpath((real_root, target)) != real_root:
                    continue
            except ValueError:
                continue
            if os.path.isfile(target):
                return target
    return None


def _weight_copies(weight):
    try:
        w = float(weight)
    except (TypeError, ValueError):
        return 1
    if w <= 0:
        return 0
    w = min(10.0, w)
    whole = int(w + 1e-9)
    rem = round(w - whole, 4)
    return max(1, min(10, whole + (1 if rem > 1e-6 else 0)))


def refmod_tags(picture_count, refmods, video_count=0, audio_count=0):
    """Expected H3 tags for a clip: media references first, then active RefMods.

    Returns a list parallel to ``refmods``; disabled entries (weight <= 0) get
    an empty string.  Copies from a weight > 1 advance the per-kind counter
    the same way the Fantastic bundle does.  ``picture_count``, ``video_count``
    and ``audio_count`` are the prompt clip's own media reference counts
    (pictures, videos, standalone audios + video soundtracks), which H3
    labels before RefMods.
    """
    counters = {"image": int(picture_count or 0),
                "video": int(video_count or 0),
                "audio": int(audio_count or 0)}
    out = []
    for entry in refmods or []:
        if not isinstance(entry, dict):
            out.append("")
            continue
        kind = str(entry.get("kind") or "video").strip().lower()
        if kind not in counters:
            kind = "video"
        copies = _weight_copies(entry.get("weight", 1.0))
        if copies <= 0:
            out.append("")
            continue
        counters[kind] += 1
        out.append("<%s %d>" % (KIND_TAG[kind], counters[kind]))
        counters[kind] += copies - 1
    return out


def build_bundle(entries):
    """Clip refmod entries -> [(H3RefMod, strength), ...] for Text Encode."""
    mods = _load_modules()
    if mods is None:
        raise RuntimeError(
            "RefMods require the ComfyUI-Fantastic-MiniMaxH3-PromptBuilder "
            "pack to be installed (RefMod Text Encode / models/refmods).")
    refmods, core = mods
    out = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        file = str(entry.get("file") or "").replace("\\", "/").strip()
        if not file:
            continue
        strengths = refmods.expand_weight(entry.get("weight", 1.0))
        if not strengths:
            continue
        path = refmods.resolve_file(file, (".safetensors",))
        if not path:
            raise ValueError(
                "RefMod %r was not found under models/refmods. Re-pick it "
                "from the RefMod library." % file)
        rel, member = refmods.split_member(file)
        mod = core.load_cached(path[:-len(".safetensors")], member)
        out.extend((mod, float(s)) for s in strengths)
    return out
