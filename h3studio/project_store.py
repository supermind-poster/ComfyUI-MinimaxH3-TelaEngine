"""Per-project JSON cache manifests for H3 Studio timelines.

Every run writes a numbered snapshot in the project folder:

    output/<project_name>/project_NNN.json
    output/<project_name>/refs/
    output/<project_name>/stage_one/{_preps,_latents,_conds,segment_videos}/
    output/<project_name>/stage_two/{_preps,_latents,_conds,segment_videos}/
    output/<project_name>/final_NNN.mp4
    output/<project_name>/refined_final_NNN.mp4

The snapshot is both a lightweight project file and a cache/status manifest:

  * ``timeline`` holds the current timeline state (Director tracks or the
    Podcast scene/speaker data) so a widget can save/restore the project;
  * ``chunks`` lists every planned generation chunk with its timeline span,
    latent bundle path, decoded MP4 path, cache fingerprint and status;
  * ``clips`` maps Director timeline clips to their chunk indices;
  * ``summary`` counts what is generated / decoded / cached / pending and
    how many timeline frames they cover;
  * ``final`` records the assembled H3AutoCut MP4 when one was built.

Statuses (per chunk):
    pending  -- no valid latent bundle on disk yet
    latent   -- latent bundle exists, raw/refined MP4 not decoded yet
    decoded  -- MP4 + .mctx sidecar exist (or a face-refined take exists)
    error    -- the last run failed on this chunk

``cached`` marks a chunk reused (not re-sampled/re-decoded) during the last
run; ``generated`` marks one freshly sampled in that run; ``decoded_cached``
marks a decode served from the decode cache.  All writers are atomic and
tolerant: a missing/corrupt manifest silently becomes ``None``.
"""

import datetime
import hashlib
import json
import os
import re
import time

PROJECT_VERSION = 1
PROJECT_PREFIX = "project_"
PROJECT_SUFFIX = ".json"
PROJECT_RE = re.compile(r"^project_(\d+)\.json$")
FPS = 24.0

STATUS_PENDING = "pending"
STATUS_LATENT = "latent"
STATUS_DECODED = "decoded"
STATUS_ERROR = "error"


# ---------------------------------------------------------------------------
# paths / file helpers
# ---------------------------------------------------------------------------
def _output_root():
    try:
        import folder_paths
        return os.path.abspath(folder_paths.get_output_directory())
    except Exception:
        return os.path.abspath("output")


def norm_base_folder(base_folder):
    """Output-relative project folder with forward slashes, '' for the root."""
    s = str(base_folder or "").strip().replace("\\", "/").strip("/")
    if not s:
        return ""
    while "//" in s:
        s = s.replace("//", "/")
    # keep it inside the output root even if someone pastes an absolute path
    root = _output_root()
    if os.path.isabs(str(base_folder)):
        try:
            ap = os.path.abspath(str(base_folder))
            if os.path.commonpath([root, ap]) == root:
                s = os.path.relpath(ap, root).replace("\\", "/")
                if s == ".":
                    s = ""
        except Exception:
            s = ""
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return ""
    return "/".join(parts)


def project_filename(project_index):
    return "%s%03d%s" % (PROJECT_PREFIX, int(project_index), PROJECT_SUFFIX)


def project_indexes(base_folder):
    base = norm_base_folder(base_folder)
    root = _output_root()
    folder = os.path.join(root, base.replace("/", os.sep)) if base else root
    if not os.path.isdir(folder):
        return []
    out = []
    try:
        for fn in os.listdir(folder):
            m = PROJECT_RE.match(fn)
            if m:
                out.append(int(m.group(1)))
    except OSError:
        return []
    return sorted(set(out))


def latest_project_index(base_folder):
    idxs = project_indexes(base_folder)
    return idxs[-1] if idxs else 0


def next_project_index(base_folder):
    return latest_project_index(base_folder) + 1


def project_abs_path(base_folder, project_index=None):
    base = norm_base_folder(base_folder)
    idx = int(project_index) if project_index else max(1, latest_project_index(base))
    root = _output_root()
    path = os.path.abspath(os.path.join(root, base.replace("/", os.sep),
                                        project_filename(idx)))
    if os.path.commonpath([root, path]) != root:
        raise ValueError("H3 Studio project path escapes output: %r"
                         % (base_folder,))
    return path


def project_rel_path(base_folder, project_index=None):
    base = norm_base_folder(base_folder)
    idx = int(project_index) if project_index else max(1, latest_project_index(base))
    fn = project_filename(idx)
    return (base + "/" + fn) if base else fn


def project_layout(base_folder):
    """All project-relative subfolders for the single-project-name layout."""
    base = norm_base_folder(base_folder) or "project"
    out = {
        "base_folder": base,
        "project_name": base,
        "refs_folder": base + "/refs",
        "refs_generated_folder": base + "/refs/_generated",
    }
    for stage, key in (("stage_one", "stage_one"),
                       ("stage_two", "stage_two")):
        root = base + "/" + stage
        out[key + "_folder"] = root
        out[key + "_preps_folder"] = root + "/_preps"
        out[key + "_latents_folder"] = root + "/_latents"
        out[key + "_conds_folder"] = root + "/_conds"
        out[key + "_segments_folder"] = root + "/segment_videos"
    return out


def ensure_project_layout(base_folder):
    layout = project_layout(base_folder)
    root = _output_root()
    for key, rel in layout.items():
        if key in ("base_folder", "project_name") or not rel:
            continue
        os.makedirs(os.path.join(root, rel.replace("/", os.sep)), exist_ok=True)
    return layout


def out_rel(path):
    """Absolute path -> output-relative path (forward slashes) when inside."""
    if not path:
        return ""
    p = str(path)
    root = _output_root()
    ap = p if os.path.isabs(p) else os.path.abspath(
        os.path.join(root, p.replace("/", os.sep)))
    try:
        if os.path.commonpath([root, ap]) == root:
            return os.path.relpath(ap, root).replace("\\", "/")
    except Exception:
        pass
    return ap.replace("\\", "/")


def out_abs(rel_or_abs):
    if not rel_or_abs:
        return ""
    p = str(rel_or_abs).strip()
    if os.path.isabs(p):
        return os.path.abspath(p)
    return os.path.abspath(os.path.join(_output_root(),
                                        p.replace("/", os.sep)))


def file_stamp(path):
    """JSON-safe identity stamp for cache keys (path + size + mtime_ns)."""
    s = str(path or "").strip()
    if not s:
        return {"path": "", "exists": False, "size": None, "mtime_ns": None}
    ap = out_abs(s) if not os.path.isabs(s) else os.path.abspath(s)
    try:
        st = os.stat(ap)
        return {
            "path": ap.replace("\\", "/"),
            "exists": True,
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    except Exception:
        return {
            "path": ap.replace("\\", "/"),
            "exists": False,
            "size": None,
            "mtime_ns": None,
        }


def file_stamps(paths):
    seen = set()
    out = []
    for p in paths or []:
        if not p:
            continue
        s = str(p).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(file_stamp(s))
    return out


def stable_hash(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")


def new_run_id():
    """Unique id for one generation run (widgets clear stale state on change)."""
    return "%d-%d" % (time.time_ns(), os.getpid())


# ---------------------------------------------------------------------------
# project file read/write
# ---------------------------------------------------------------------------
def _read_project_file(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        if int(data.get("version", 0)) > PROJECT_VERSION:
            return None
        return data
    except Exception:
        return None


def load_project(base_folder, project_index=None):
    if project_index is not None:
        return _read_project_file(project_abs_path(base_folder, project_index))
    for idx in reversed(project_indexes(base_folder)):
        data = _read_project_file(project_abs_path(base_folder, idx))
        if isinstance(data, dict):
            return data
    return None


def save_project(base_folder, project, project_index=None):
    """Atomically write a numbered project_NNN.json; stamps ``updated_at``."""
    base = norm_base_folder(base_folder)
    idx = project_index
    if idx is None and isinstance(project, dict):
        idx = project.get("project_index")
    if idx is None:
        idx = max(1, latest_project_index(base))
    idx = int(idx)
    path = project_abs_path(base, idx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ensure_project_layout(base)
    data = dict(project or {})
    data["version"] = PROJECT_VERSION
    data["base_folder"] = base
    data["project_index"] = idx
    data["project_file"] = project_rel_path(base, idx)
    data["updated_at"] = _now_iso()
    tmp = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
    return data


def light_project(project):
    """Project view for widget status polling (no timeline / long prompts)."""
    if not isinstance(project, dict):
        return None
    out = dict(project)
    out.pop("timeline", None)
    chunks = []
    for ch in project.get("chunks") or []:
        if isinstance(ch, dict):
            c = dict(ch)
            c.pop("prompt", None)
            chunks.append(c)
    out["chunks"] = chunks
    return out


# ---------------------------------------------------------------------------
# chunk inspection
# ---------------------------------------------------------------------------
def _sidecar_for(video_abs):
    stem, _ext = os.path.splitext(video_abs)
    return stem + ".mctx.safetensors"


def _video_ready(rel, need_sidecar=True):
    if not rel:
        return False
    ap = out_abs(rel)
    try:
        if not (os.path.isfile(ap) and os.path.getsize(ap) > 0):
            return False
    except OSError:
        return False
    if not need_sidecar:
        return True
    # real compatibility saves write <stem>.mctx.safetensors; test/fake saves may
    # append .mctx.safetensors to the full filename - accept both.
    return (os.path.isfile(_sidecar_for(ap)) or
            os.path.isfile(ap + ".mctx.safetensors"))


def _video_candidates(folder_abs, pref):
    """Find saved take files for a latent ``filename_prefix``.

    the compatibility save node appends a counter: a latent prefix
    ``podcast_00001`` is written as ``podcast_00001_00001.mp4`` (the counter
    can advance on re-save). Older/fake saves may use ``<prefix>.mp4``.
    """
    if not folder_abs or not os.path.isdir(folder_abs) or not pref:
        return []
    out = []
    exact = pref + ".mp4"
    try:
        names = os.listdir(folder_abs)
    except OSError:
        return []
    for fn in names:
        low = fn.lower()
        if not low.endswith(".mp4"):
            continue
        if fn == exact or fn.startswith(pref + "_"):
            full = os.path.join(folder_abs, fn)
            try:
                st = os.stat(full)
            except OSError:
                continue
            out.append((int(st.st_mtime_ns), int(st.st_size), fn))
    out.sort(reverse=True)
    return [x[2] for x in out]


def _find_video_rel(base, pref, subfolder="", need_sidecar=True):
    base = norm_base_folder(base)
    folder = out_abs(base)
    if subfolder:
        folder = os.path.join(folder, subfolder)
    for fn in _video_candidates(folder, pref):
        rel = "/".join(x for x in (base, subfolder, fn) if x)
        if _video_ready(rel, need_sidecar=need_sidecar):
            return rel
    return ""


def _decode_cache_for(bundle_rel):
    try:
        from . import latent_store
        abs_b = latent_store.abs_bundle_path(bundle_rel)
        p = abs_b + ".decode.json"
        if not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None



def inspect_chunk(index, latent_rel, meta=None, *, cached=False,
                  generated=False, error=None, extra=None):
    """Build one normalized manifest chunk record from disk state."""
    from . import latent_store
    rec = {
        "index": int(index),
        "latent": str(latent_rel or ""),
        "latent_exists": False,
        "video": "",
        "raw_video": "",
        "decoded": False,
        "face_refined": False,
        "cached": bool(cached),
        "generated": bool(generated),
        "decoded_cached": False,
        "status": STATUS_PENDING,
        "error": str(error) if error else None,
    }
    if extra:
        rec.update(extra)
    if latent_rel:
        if meta is None:
            meta = latent_store.read_bundle_meta(latent_rel)
        if isinstance(meta, dict):
            rec["latent_exists"] = True
            base = norm_base_folder(meta.get("segment_folder")
                                    or meta.get("base_folder"))
            pref = str(meta.get("filename_prefix") or "").strip("/")
            if pref:
                raw_rel = _find_video_rel(base, pref, "", True)
                if not raw_rel:
                    guess = ((base + "/" + pref + ".mp4") if base
                             else (pref + ".mp4"))
                    if _video_ready(guess):
                        raw_rel = guess
                if raw_rel:
                    rec["raw_video"] = raw_rel
                    rec["video"] = raw_rel
                    rec["decoded"] = True
                # Podcast face-refined take beside the raw take.
                refined_rel = _find_video_rel(base, pref, "face_refined", True)
                if refined_rel:
                    rec["face_refined"] = True
                    rec["video"] = refined_rel
                    rec["decoded"] = True
            # A valid decode cache entry may point at an adopted/renamed MP4.
            dc = _decode_cache_for(latent_rel)
            if isinstance(dc, dict) and dc.get("video"):
                dv = out_rel(str(dc["video"]))
                if _video_ready(dv):
                    rec["raw_video"] = rec["raw_video"] or dv
                    if not rec["decoded"]:
                        rec["video"] = dv
                    rec["decoded"] = True
                    rec["decoded_cached"] = bool(cached)
    if error:
        rec["status"] = STATUS_ERROR
    elif rec["decoded"]:
        rec["status"] = STATUS_DECODED
    elif rec["latent_exists"]:
        rec["status"] = STATUS_LATENT
    else:
        rec["status"] = STATUS_PENDING
    return rec


def _refresh_record_status(rec):
    if rec.get("error"):
        rec["status"] = STATUS_ERROR
    elif rec.get("decoded"):
        rec["status"] = STATUS_DECODED
    elif rec.get("latent_exists"):
        rec["status"] = STATUS_LATENT
    else:
        rec["status"] = STATUS_PENDING
    return rec


def summarize_chunks(chunks, clips=None):
    chunks = [c for c in (chunks or []) if isinstance(c, dict)]
    total = len(chunks)
    decoded = sum(1 for c in chunks if c.get("status") == STATUS_DECODED)
    latent = sum(1 for c in chunks if c.get("status") == STATUS_LATENT)
    pending = sum(1 for c in chunks if c.get("status") == STATUS_PENDING)
    errors = sum(1 for c in chunks if c.get("status") == STATUS_ERROR)
    cached = sum(1 for c in chunks if c.get("cached"))
    generated = sum(1 for c in chunks if c.get("generated"))
    decoded_cached = sum(1 for c in chunks if c.get("decoded_cached"))
    ready = total - pending - errors              # latent or decoded
    def _union(pred):
        spans = []
        for c in chunks:
            if not pred(c):
                continue
            try:
                start = int(c.get("start"))
                end = int(c.get("end"))
            except Exception:
                start, end = 0, 0
            if end <= start:
                start, end = 0, int(c.get("length") or 0)
            if end > start:
                spans.append((start, end))
        spans.sort()
        covered = 0
        cur_s = cur_e = None
        for a, b in spans:
            if cur_s is None:
                cur_s, cur_e = a, b
            elif a <= cur_e:
                cur_e = max(cur_e, b)
            else:
                covered += cur_e - cur_s
                cur_s, cur_e = a, b
        if cur_s is not None:
            covered += cur_e - cur_s
        return covered

    total_frames = _union(lambda c: True)
    frames_ready = _union(lambda c: c.get("status") in (STATUS_LATENT, STATUS_DECODED))
    frames_decoded = _union(lambda c: c.get("status") == STATUS_DECODED)
    if total == 0:
        overall = "empty"
    elif decoded == total:
        overall = "complete"
    elif ready == total:
        overall = "latents_ready"
    elif ready > 0:
        overall = "partial"
    else:
        overall = "pending"
    return {
        "total_chunks": total,
        "decoded_chunks": decoded,
        "latent_chunks": latent,
        "ready_chunks": ready,
        "pending_chunks": pending,
        "error_chunks": errors,
        "cached_chunks": cached,
        "generated_chunks": generated,
        "decoded_cached_chunks": decoded_cached,
        "total_frames": total_frames,
        "ready_frames": frames_ready,
        "decoded_frames": frames_decoded,
        "progress": round(float(ready) / total, 4) if total else 0.0,
        "status": overall,
    }


def make_project(kind, base_folder, timeline, settings, chunks, clips=None,
                 final=None, last_run=None, previous=None, project_index=None):
    """Assemble a manifest dict; call save_project() to persist it."""
    chunks = [dict(c) for c in (chunks or []) if isinstance(c, dict)]
    for c in chunks:
        _refresh_record_status(c)
    summary = summarize_chunks(chunks, clips)
    if previous is None:
        try:
            previous = load_project(base_folder)
        except Exception:
            previous = None
    if final is None and isinstance(previous, dict):
        pf = previous.get("final")
        if isinstance(pf, dict) and pf.get("path") and _video_ready(pf.get("path"), need_sidecar=False):
            final = dict(pf)
    idx = project_index
    if idx is None and isinstance(previous, dict):
        idx = previous.get("project_index")
    if idx is None and isinstance(settings, dict):
        idx = settings.get("project_index")
    idx = int(idx) if idx else max(1, latest_project_index(base_folder))
    data = {
        "version": PROJECT_VERSION,
        "kind": str(kind or ""),
        "base_folder": norm_base_folder(base_folder),
        "project_index": idx,
        "project_file": project_rel_path(base_folder, idx),
        "timeline": timeline if isinstance(timeline, dict) else {},
        "settings": settings if isinstance(settings, dict) else {},
        "chunks": chunks,
        "clips": list(clips or []),
        "summary": summary,
        "final": final,
        "last_run": last_run,
    }
    return data


# ---------------------------------------------------------------------------
# incremental updates from the decode / autocut stages
# ---------------------------------------------------------------------------
def update_decode(base_folder, takes):
    """Merge decoded-take results into an existing project manifest.

    ``takes`` items: {index, latent, video, raw_video, face_refined, cached}.
    """
    proj = load_project(base_folder)
    if not isinstance(proj, dict):
        return None
    chunks = proj.get("chunks") or []
    by_index = {int(c.get("index")): c for c in chunks
                if isinstance(c, dict) and c.get("index") is not None}
    by_latent = {str(c.get("latent")): c for c in chunks
                 if isinstance(c, dict) and c.get("latent")}
    changed = False
    for t in takes or []:
        if not isinstance(t, dict):
            continue
        rec = None
        if t.get("index") is not None:
            rec = by_index.get(int(t["index"]))
        if rec is None and t.get("latent"):
            rec = by_latent.get(str(t["latent"]))
        if rec is None:
            continue
        video = out_rel(t.get("video") or "")
        raw = out_rel(t.get("raw_video") or rec.get("raw_video") or "")
        if raw and os.path.isfile(out_abs(raw)):
            rec["raw_video"] = raw
        if video and os.path.isfile(out_abs(video)):
            rec["video"] = video
            rec["decoded"] = True
            refined = bool(t.get("face_refined")) or (
                "/face_refined/" in video.replace("\\", "/"))
            if refined:
                rec["face_refined"] = True
            rec["decoded_cached"] = bool(t.get("cached"))
            changed = True
        # keep latent_exists accurate if manifest was stale
        if rec.get("latent"):
            from . import latent_store
            if not rec.get("latent_exists") and latent_store.read_bundle_meta(rec["latent"]) is not None:
                rec["latent_exists"] = True
                changed = True
        _refresh_record_status(rec)
    if changed:
        proj["chunks"] = chunks
        proj["summary"] = summarize_chunks(chunks, proj.get("clips"))
        return save_project(base_folder, proj, project_index=proj.get("project_index"))
    # still return the loaded manifest so callers can reuse it
    return proj


def mark_final(base_folder, final_rel, frames=None, cached=False,
               project_index=None):
    """Record an H3AutoCut result in the project manifest (if one exists)."""
    proj = load_project(base_folder, project_index=project_index)
    if not isinstance(proj, dict):
        return None
    rel = out_rel(final_rel)
    exists = bool(rel) and os.path.isfile(out_abs(rel))
    prev = proj.get("final") if isinstance(proj.get("final"), dict) else {}
    proj["final"] = {
        "path": rel,
        "exists": exists,
        "frames": int(frames) if frames is not None else prev.get("frames"),
        "cached": bool(cached),
        "updated_at": _now_iso(),
    }
    return save_project(base_folder, proj, project_index=proj.get("project_index"))


def update_timeline(base_folder, kind, timeline, settings=None):
    """Save a widget timeline into the latest project_NNN.json without touching cache."""
    proj = load_project(base_folder)
    if not isinstance(proj, dict) or proj.get("kind") != kind:
        chunks = []
        clips = []
        idx = max(1, latest_project_index(base_folder))
        proj = {
            "version": PROJECT_VERSION,
            "kind": kind,
            "base_folder": norm_base_folder(base_folder),
            "project_index": idx,
            "project_file": project_rel_path(base_folder, idx),
            "timeline": timeline,
            "settings": settings or {},
            "chunks": chunks,
            "clips": clips,
            "summary": summarize_chunks(chunks, clips),
            "final": None,
            "last_run": None,
        }
    else:
        proj["timeline"] = timeline
        if settings is not None:
            merged = dict(proj.get("settings") or {})
            merged.update(settings)
            proj["settings"] = merged
    return save_project(base_folder, proj, project_index=proj.get("project_index"))


def canonical_timeline(value):
    """Parse a JSON string widget value into a dict (or return dict copy)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            d = json.loads(value)
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}
