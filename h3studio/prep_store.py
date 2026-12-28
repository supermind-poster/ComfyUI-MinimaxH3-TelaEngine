"""Persistent per-chunk conditioning/preparation cache for H3 Studio.

The first stage of the H3 Studio Timeline node builds heavy VAE/CLIP conditioning
before sampling starts.  Previously that work lived only in RAM: cancelling a
run threw it away and the next run rebuilt every chunk even though seed /
steps / denoise / sampler settings do not affect conditioning at all.

This module persists each prepared chunk immediately to:

    output/<project>/<stage>/_preps/<save_prefix>.h3prep.safetensors

The file contains the conditioning tree, target/masked latents and the raw /
delivered audio slices -- a small generic safetensors tree serializer stores
tensors plus a JSON structure blob (same idea as the compatibility cond store, without
depending on it).  A per-chunk cache ``key`` is stored in the header: drivers
build that key from the conditioning inputs only (prompt, refs, source/audio
stamps or tensor digests, chunk geometry, resolution) and deliberately exclude
seed/steps/cfg/sampler/scheduler/sigmas/denoise/crf.  So:

  * cancellation in the prepass keeps every completed chunk;
  * changing the seed or denoise reuses baked conditions (only sampling runs);
  * changing a prompt/ref/audio invalidates only affected chunks;
  * a cached key mismatch / corrupt file simply falls back to recomputing.
"""

import hashlib
import json
import os

FORMAT = "h3studio_prep_v1"
SUFFIX = ".h3prep.safetensors"
STRUCTURE_KEY = "_structure"


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def _root():
    try:
        from . import latent_store
        return latent_store.output_root()
    except Exception:
        try:
            import folder_paths
            return os.path.abspath(folder_paths.get_output_directory())
        except Exception:
            return os.path.abspath("output")


def _norm_base(folder):
    return str(folder or "").strip().replace("\\", "/").strip("/")


def prep_rel_path(folder, save_prefix_text):
    folder = _norm_base(folder)
    name = str(save_prefix_text or "take").replace("\\", "/").strip("/")
    if folder:
        return "%s/%s%s" % (folder, name, SUFFIX)
    return "%s%s" % (name, SUFFIX)


def prep_abs_path(folder, save_prefix_text):
    rel = prep_rel_path(folder, save_prefix_text)
    root = _root()
    ap = os.path.abspath(os.path.join(root, rel.replace("/", os.sep)))
    if os.path.commonpath([root, ap]) != root:
        raise ValueError("H3 prep cache path escapes output: %r" % rel)
    return ap


def out_rel(path):
    if not path:
        return ""
    try:
        from . import project_store
        return project_store.out_rel(path)
    except Exception:
        return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# generic tensor-tree serializer (supports NestedTensor via .tensors)
# ---------------------------------------------------------------------------
_SCALARS = (str, int, float, bool)


def _is_tensor(obj):
    return hasattr(obj, "dtype") and hasattr(obj, "shape") and hasattr(obj, "detach")


def _tensor_key(n):
    return "t%d" % n


def flatten_tree(obj, tensors=None, seen=None):
    """Python tree -> (tensors dict, JSON-able structure)."""
    if tensors is None:
        tensors = {}
    if seen is None:
        seen = {}
    if obj is None or isinstance(obj, _SCALARS):
        return obj
    if _is_tensor(obj):
        tid = id(obj)
        key = seen.get(tid)
        if key is None:
            key = _tensor_key(len(tensors))
            seen[tid] = key
            # clone so differently-shared storages never collide in safetensors
            tensors[key] = obj.detach().cpu().contiguous().clone()
        return {"__tensor__": key}
    if isinstance(obj, dict):
        return {"__dict__": {str(k): flatten_tree(v, tensors, seen)
                             for k, v in obj.items()}}
    if isinstance(obj, tuple):
        return {"__tuple__": [flatten_tree(v, tensors, seen) for v in obj]}
    if isinstance(obj, list):
        return {"__list__": [flatten_tree(v, tensors, seen) for v in obj]}
    tensors_attr = getattr(obj, "tensors", None)
    if tensors_attr is not None and not isinstance(obj, (bytes, bytearray)):
        return {"__nested__": [flatten_tree(v, tensors, seen)
                               for v in tensors_attr]}
    raise ValueError("H3 prep cache cannot store object of type %s"
                     % type(obj).__name__)


def _make_nested(parts):
    try:
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor(tuple(parts))
    except Exception:
        class _Nested(object):
            def __init__(self, tensors):
                self.tensors = tuple(tensors)
                self.is_nested = True
            def unbind(self):
                return self.tensors
        return _Nested(parts)


def unflatten_tree(node, tensors):
    if node is None or isinstance(node, _SCALARS):
        return node
    if not isinstance(node, dict):
        raise ValueError("H3 prep cache: malformed structure node")
    if "__tensor__" in node:
        key = node["__tensor__"]
        if key not in tensors:
            raise ValueError("H3 prep cache: missing tensor %r" % key)
        return tensors[key]
    if "__dict__" in node:
        return {k: unflatten_tree(v, tensors)
                for k, v in node["__dict__"].items()}
    if "__tuple__" in node:
        return tuple(unflatten_tree(v, tensors) for v in node["__tuple__"])
    if "__list__" in node:
        return [unflatten_tree(v, tensors) for v in node["__list__"]]
    if "__nested__" in node:
        return _make_nested([unflatten_tree(v, tensors)
                             for v in node["__nested__"]])
    raise ValueError("H3 prep cache: unknown structure node")


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def save_prep(base_folder, save_prefix_text, key, prep, raw_slice=None,
              delivered_slice=None, extra_meta=None):
    """Atomically save one prepared chunk immediately; returns rel path."""
    import torch
    from safetensors.torch import save_file
    rel = prep_rel_path(base_folder, save_prefix_text)
    ap = prep_abs_path(base_folder, save_prefix_text)
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    payload = {
        "prep": prep,
        "raw_slice": raw_slice,
        "delivered_slice": delivered_slice,
    }
    tensors = {}
    structure = flatten_tree(payload, tensors, {})
    blob = json.dumps(structure, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    if STRUCTURE_KEY in tensors:
        raise ValueError("H3 prep cache: tensor key collision")
    tensors[STRUCTURE_KEY] = torch.frombuffer(bytearray(blob),
                                              dtype=torch.uint8)
    meta = {"format": FORMAT, "key": str(key or ""), "version": "1"}
    for k, v in (extra_meta or {}).items():
        if v is not None:
            meta[str(k)] = str(v)
    tmp = ap + ".tmp"
    try:
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, ap)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
    return rel


def load_prep(base_folder, save_prefix_text, key=None):
    """Load a prepared chunk if valid (and key matches when given).

    Returns dict(prep, raw_slice, delivered_slice, meta, rel) or None.
    Never raises on missing/corrupt/mismatched cache files.
    """
    ap = prep_abs_path(base_folder, save_prefix_text)
    if not os.path.isfile(ap):
        return None
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(ap, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        if meta.get("format") != FORMAT:
            return None
        if key is not None and meta.get("key") != str(key):
            return None
        tensors = load_file(ap, device="cpu")
        blob = tensors.pop(STRUCTURE_KEY, None)
        if blob is None:
            return None
        structure = json.loads(bytes(blob.numpy().tobytes()).decode("utf-8"))
        payload = unflatten_tree(structure, tensors)
        if not isinstance(payload, dict) or "prep" not in payload:
            return None
        return {
            "prep": payload.get("prep"),
            "raw_slice": payload.get("raw_slice"),
            "delivered_slice": payload.get("delivered_slice"),
            "meta": meta,
            "rel": prep_rel_path(base_folder, save_prefix_text),
        }
    except Exception:
        return None


def has_prep(base_folder, save_prefix_text):
    return os.path.isfile(prep_abs_path(base_folder, save_prefix_text))


# ---------------------------------------------------------------------------
# keys + lightweight input fingerprints (conditioning is seed-independent)
# ---------------------------------------------------------------------------
def stable_key(payload):
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                     default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def tensor_digest(t, sample_cap=262144):
    """Lightweight deterministic digest of a tensor (images/audio inputs).

    Full content is hashed for normal-size tensors (images, audio slices);
    huge tensors (e.g. a long video batch) are sampled evenly at ~256k values
    so a run does not copy gigabytes just to build a cache key.
    """
    if t is None:
        return None
    try:
        import numpy as np
        shape = tuple(int(x) for x in t.shape)
        dtype = str(t.dtype)
        flat = t.detach().reshape(-1)
        n = int(flat.numel())
        if n <= int(sample_cap):
            sample = flat.cpu()
        else:
            import torch
            idx = torch.linspace(0, n - 1, int(sample_cap), dtype=torch.long)
            sample = flat.index_select(0, idx.to(flat.device)).cpu()
        try:
            arr = sample.numpy()
        except Exception:
            arr = sample.float().numpy()
        h = hashlib.sha256()
        h.update(("%s|%s|" % (shape, dtype)).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()
    except Exception:
        return None


def audio_digest(audio):
    if not isinstance(audio, dict):
        return None
    return {
        "sample_rate": int(audio.get("sample_rate") or 0),
        "waveform": tensor_digest(audio.get("waveform")),
    }


def audio_list_digest(audios):
    return [audio_digest(a) for a in (audios or [])]


def file_stamp(path):
    try:
        from . import project_store
        return project_store.file_stamp(path)
    except Exception:
        return {"path": str(path or "")}
