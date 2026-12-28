# -*- coding: utf-8 -*-
"""Copy timeline input media into ``<project>/refs`` and rewrite state paths.

The timeline state normally points at files anywhere on the machine.  Before
preparing a project we snapshot every referenced image/audio/video into the
project folder so the project is self-contained.  Paths already inside the
project refs folder are left alone; identical copies are reused on re-runs.
"""
from __future__ import annotations

import os
import shutil


def _roots():
    out = []
    try:
        import folder_paths
        out.append(os.path.abspath(folder_paths.get_output_directory()))
        out.append(os.path.abspath(folder_paths.get_input_directory()))
    except Exception:
        out.append(os.path.abspath("output"))
    return out


def _resolve_abs(path):
    raw = str(path or "").strip()
    while len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
        raw = raw[1:-1].strip()
    if not raw:
        return ""
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    for root in _roots():
        cand = os.path.join(root, raw.replace("/", os.sep).lstrip("\\/"))
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return ""


def _is_under(path, folder):
    try:
        ap = os.path.abspath(path)
        af = os.path.abspath(folder)
        return os.path.commonpath([ap, af]) == af
    except Exception:
        return False


def _safe_name(name):
    base = os.path.basename(str(name or "").replace("\\", "/"))
    return base or "media"


def _copy_one(src_abs, refs_abs, cache):
    if src_abs in cache:
        return cache[src_abs]
    if _is_under(src_abs, refs_abs):
        cache[src_abs] = os.path.abspath(src_abs)
        return cache[src_abs]
    os.makedirs(refs_abs, exist_ok=True)
    try:
        st = os.stat(src_abs)
        src_size, src_mtime = int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        cache[src_abs] = src_abs
        return src_abs
    name = _safe_name(src_abs)
    stem, ext = os.path.splitext(name)
    if not stem:
        stem, ext = "media", ""
    target = os.path.join(refs_abs, name)
    n = 1
    while True:
        if os.path.isfile(target):
            try:
                tst = os.stat(target)
                if int(tst.st_size) == src_size and int(tst.st_mtime_ns) == src_mtime:
                    cache[src_abs] = target
                    return target
                # Same name but different content: keep the existing copy and
                # find a stable sibling slot for this source.
            except OSError:
                pass
        else:
            break
        n += 1
        target = os.path.join(refs_abs, "%s__%d%s" % (stem, n, ext))
        if n > 9999:
            target = os.path.join(refs_abs, "%s__%s%s" % (stem, abs(hash(src_abs)), ext))
            break
    shutil.copy2(src_abs, target)
    cache[src_abs] = target
    return target


def _swap(path, refs_abs, cache):
    abs_src = _resolve_abs(path)
    if not abs_src:
        return path
    return _copy_one(abs_src, refs_abs, cache)


def ingest_media(state, base_folder):
    """Return a state copy with all image/audio/video paths under refs/."""
    import copy
    from . import project_store
    base = project_store.norm_base_folder(base_folder) or "project"
    layout = project_store.ensure_project_layout(base)
    refs_abs = project_store.out_abs(layout["refs_folder"])
    st = copy.deepcopy(state)
    cache = {}

    def media(path):
        if not path:
            return path
        return _swap(path, refs_abs, cache)

    st["scene"] = media(st.get("scene") or "")
    for sp in st.get("speakers") or []:
        sp["voice"] = media(sp.get("voice") or "")
        sp["image"] = media(sp.get("image") or "")
    for r in st.get("refs") or []:
        if isinstance(r, dict):
            r["path"] = media(r.get("path") or "")
    for c in st.get("ic_video") or []:
        if isinstance(c, dict):
            c["source"] = media(c.get("source") or "")
    for tr in st.get("ic_audio_tracks") or []:
        if not isinstance(tr, dict):
            continue
        for c in tr.get("clips") or []:
            if isinstance(c, dict):
                c["audio"] = media(c.get("audio") or "")
    for p in st.get("prompts") or []:
        if not isinstance(p, dict):
            continue
        for r in p.get("refs") or []:
            if isinstance(r, dict):
                r["path"] = media(r.get("path") or "")
        for v in p.get("videos") or []:
            if isinstance(v, dict):
                v["path"] = media(v.get("path") or "")
                if v.get("audio"):
                    v["audio"] = media(v.get("audio") or "")
        for a in p.get("audios") or []:
            if isinstance(a, dict):
                a["path"] = media(a.get("path") or "")
    return st
