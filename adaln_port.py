"""Port dense MiniMax-H3 AdaLN LoRA adapters onto pruned (curve-form) checkpoints.

A pruned H3 base stores AdaLN in curve form: a shared ``adaln_t_table [1025, 8]``
plus per-block ``adaln_proj.linear.weight [out, 8]``. A LoRA trained on a dense
base carries ``lora_A [r, 2688]`` for that weight, so Tela skips it as
"unmatched/incompatible" — for a turbo distillation that is the time-modulation
half that matters most.

This module rewrites such adapters into full-rank ``.diff`` / ``.diff_b`` tensors
in the checkpoint's table basis — exactly what Tela's LoRA stack accepts
(``AdapterKind::diff`` on the shadow-fold AdaLN linears, ``lora/stack.cpp``).

Math mirrors the ComfyUI-H3-AdaLN-LoRA-Fix node: solve the dense silu(t_emb)
curve as ``c + V @ table`` over the 1025-point grid (``t = i/1024``), then

    dW = scale * B @ (A @ V)     -> [out, 8]   (``.diff``)
    db = scale * B @ (A @ c)     -> [out]      (``.diff_b``)

``scale`` folds the per-adapter alpha/rank so the ported file can run at
strength 1.0. All file I/O is raw header+offset reads/writes (torch's
safetensors mmap crashes on some multi-GB checkpoints).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from typing import Optional

import torch
import torch.nn.functional as F

GRID_ROWS = 1025
FREQ_DIM = 256
MAX_RESIDUAL = 5e-3
BASIS_SUBDIR = "h3_adaln"
PORTED_SUBDIR = "ported"
GRID_FILENAME = "h3_silu_temb_grid.safetensors"
GRID_TENSOR_KEY = "silu_t_emb_grid"
TE_IN_W = "time_embedder.proj_in.weight"
TE_IN_B = "time_embedder.proj_in.bias"
TE_OUT_W = "time_embedder.proj_out.weight"
TE_OUT_B = "time_embedder.proj_out.bias"

_FLOAT_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
_SAVE_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64"}


# --- raw safetensors I/O -------------------------------------------------------
def _header(path: str) -> tuple[dict, int]:
    """(tensor entries, data offset). Tensors live at data_offset + entry offsets."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n <= 0 or n > (64 << 20):
            raise ValueError(f"{path}: bad safetensors header size")
        header = json.loads(fh.read(n))
    return header, 8 + n


def _read_tensor(path: str, header: dict, base: int, key: str) -> torch.Tensor:
    """One tensor as an owned float32 tensor (raw seek; no mmap)."""
    entry = header[key]
    dtype = _FLOAT_DTYPES[entry["dtype"]]
    lo, hi = entry["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(base + lo)
        raw = fh.read(hi - lo)
    t = torch.frombuffer(bytearray(raw), dtype=dtype)
    return t.reshape(entry["shape"]).to(torch.float32).clone()


def _bf16_bytes(t: torch.Tensor) -> bytes:
    """Raw bytes of a bf16 tensor (numpy has no bf16; reinterpret as int16)."""
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def _write_lora(path: str, kept: list[tuple[str, dict, bytes]], added: list[tuple[str, torch.Tensor]]):
    """Write a LoRA safetensors: kept tensors byte-identical, added as BF16."""
    entries: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, entry, blob in kept:
        entries[name] = {"dtype": entry["dtype"], "shape": entry["shape"],
                         "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    for name, t in added:
        blob = _bf16_bytes(t)
        entries[name] = {"dtype": "BF16", "shape": list(t.shape),
                         "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(entries).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(head)))
        fh.write(head)
        for blob in blobs:
            fh.write(blob)


# --- basis (dense curve <-> table) ---------------------------------------------
def table_hash(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _silu_grid(proj_in_w, proj_in_b, proj_out_w, proj_out_b,
               rows: int = GRID_ROWS, freq_dim: int = FREQ_DIM) -> torch.Tensor:
    """Dense silu(t_emb(t)) on the table grid — mirrors the H3 time embedder."""
    t = torch.arange(rows, dtype=torch.float32) / float(rows - 1)
    half = freq_dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    hidden = F.silu(emb @ proj_in_w.float().T + proj_in_b.float())
    temb = hidden @ proj_out_w.float().T + proj_out_b.float()
    return F.silu(temb)


def _solve_basis(table: torch.Tensor, grid: torch.Tensor):
    """Fit ``grid ~= c + V @ table``; returns (c [D], V [D, k], rel_residual)."""
    if table.shape[0] != grid.shape[0]:
        raise ValueError(f"table {table.shape[0]} rows vs grid {grid.shape[0]}")
    x = torch.cat([torch.ones(table.shape[0], 1), table], dim=1)
    y = torch.linalg.lstsq(x, grid).solution            # [1+k, D]
    rel = float((x @ y - grid).norm() / grid.norm()) if float(grid.norm()) > 0 else float("inf")
    return y[0].contiguous(), y[1:].T.contiguous(), rel


def _read_basis_cache(cache_dir: str, key: str):
    path = os.path.join(cache_dir, f"basis_{key}.safetensors")
    if not os.path.isfile(path):
        return None
    try:
        header, base = _header(path)
        c = _read_tensor(path, header, base, "c")
        v = _read_tensor(path, header, base, "V")
        meta = header.get("__metadata__") or {}
        rel = float(meta.get("residual", "nan"))
        source = str(meta.get("source", "?"))
        sidecar = path + ".meta"
        if os.path.isfile(sidecar):
            with open(sidecar, encoding="utf-8") as fh:
                meta2 = json.load(fh)
            rel = float(meta2.get("residual", rel))
            source = str(meta2.get("source", source))
        return c, v, rel, source
    except Exception:
        return None


def _write_basis_cache(cache_dir: str, key: str, c, v, rel, source):
    try:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"basis_{key}.safetensors")
        kept = [("c", {"dtype": "F32", "shape": list(c.shape)}, c.numpy().tobytes()),
                ("V", {"dtype": "F32", "shape": list(v.shape)}, v.numpy().tobytes())]
        added = []
        _write_lora(path, kept, added)
        # stash residual/source as a sidecar meta file (header metadata needs rewrite;
        # simpler: keep a tiny json next to it)
        with open(path + ".meta", "w", encoding="utf-8") as fh:
            json.dump({"residual": rel, "source": source}, fh)
    except Exception:
        pass


def _dense_grids(scan_dirs: list[str]):
    """Yield dense silu(t_emb) grids from non-pruned H3 checkpoints + pre-baked files."""
    for directory in scan_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        for root, _dirs, files in os.walk(directory):
            for fn in files:
                if not fn.lower().endswith(".safetensors"):
                    continue
                path = os.path.join(root, fn)
                try:
                    header, base = _header(path)
                    if any(k.endswith("adaln_t_table") for k in header):
                        continue  # pruned: no time embedder
                    if not any(k.endswith(TE_OUT_W) for k in header):
                        continue
                    tensors = [_read_tensor(path, header, base, k)
                               for k in (TE_IN_W, TE_IN_B, TE_OUT_W, TE_OUT_B)]
                    yield _silu_grid(*tensors)
                except Exception:
                    continue
    # pre-baked grid
    for directory in scan_dirs:
        path = os.path.join(directory or "", GRID_FILENAME)
        if os.path.isfile(path):
            try:
                header, base = _header(path)
                key = GRID_TENSOR_KEY if GRID_TENSOR_KEY in header else next(iter(header))
                yield _read_tensor(path, header, base, key)
            except Exception:
                continue


def resolve_basis(table: torch.Tensor, cache_dir: str, scan_dirs: list[str]):
    """(c, V, residual, source) for the checkpoint's table, or None if untrustworthy."""
    key = table_hash(table)
    cached = _read_basis_cache(cache_dir, key)
    if cached is not None and cached[2] <= MAX_RESIDUAL:
        return cached
    best = None
    for grid in _dense_grids(scan_dirs):
        try:
            c, v, rel = _solve_basis(table, grid)
        except Exception:
            continue
        if best is None or rel < best[2]:
            best = (c, v, rel, "scan")
    if best is not None and best[2] <= MAX_RESIDUAL:
        _write_basis_cache(cache_dir, key, *best)
        return best
    return None


# --- the port ------------------------------------------------------------------
_ADALN_ROLES = {".lora_A.weight": "A", ".lora_B.weight": "B", ".lora_alpha": "alpha"}
_ADALN_STEM = "adaln_proj.linear"


def port_lora(lora_path: str, ckpt_path: str, strength: float, cache_dir: str,
              scan_dirs: Optional[list[str]] = None) -> tuple[Optional[str], str]:
    """Rewrite a dense-AdaLN LoRA for a curve-form checkpoint.

    Returns ``(ported_path, report)``; ``(None, reason)`` when no port is needed
    (dense base / no AdaLN adapters) or impossible (no trustworthy basis).
    """
    scan_dirs = scan_dirs or [cache_dir]
    if not ckpt_path or not os.path.isfile(ckpt_path):
        return None, "no checkpoint"
    try:
        ckpt_header, ckpt_base = _header(ckpt_path)
    except Exception as exc:
        return None, f"checkpoint header: {exc}"
    table_key = next((k for k in ckpt_header if k.endswith("adaln_t_table")), None)
    if table_key is None:
        return None, "checkpoint is not curve-form (dense base)"

    lora_header, lora_base = _header(lora_path)
    groups: dict[str, dict] = {}
    for k in lora_header:
        if k == "__metadata__":
            continue
        for suffix, role in _ADALN_ROLES.items():
            if k.endswith(suffix):
                stem = k[: -len(suffix)]
                if stem.endswith(_ADALN_STEM):
                    groups.setdefault(stem, {})[role] = k
    adaln_groups = {stem: g for stem, g in groups.items() if "A" in g and "B" in g}
    if not adaln_groups:
        return None, "no dense AdaLN adapters"

    try:
        table = _read_tensor(ckpt_path, ckpt_header, ckpt_base, table_key)
    except Exception as exc:
        return None, f"table read: {exc}"
    basis = resolve_basis(table, cache_dir, scan_dirs)
    if basis is None:
        return None, "no trustworthy dense-curve basis (adapters stay skipped)"
    c, v, rel, source = basis

    # Stable cache key: identity of (lora file, checkpoint table, strength).
    # The "|no-config-v2" suffix invalidates caches written before metadata
    # blobs were stripped (those misclassify the lora as a DiT overlay).
    st = os.stat(lora_path)
    th = table_hash(table)
    port_key = hashlib.sha256(
        f"{os.path.abspath(lora_path)}|{st.st_size}|{int(st.st_mtime)}|{th}|{strength}|no-config-v2".encode()
    ).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, PORTED_SUBDIR)
    out_path = os.path.join(out_dir, f"{port_key}.safetensors")
    if os.path.isfile(out_path):
        return out_path, f"cached (basis {source}, residual {rel:.2e})"

    removed = set()
    added: list[tuple[str, torch.Tensor]] = []
    unportable = 0
    for stem, g in adaln_groups.items():
        a_key, b_key = g["A"], g["B"]
        try:
            a = _read_tensor(lora_path, lora_header, lora_base, a_key)   # [r, D]
            b = _read_tensor(lora_path, lora_header, lora_base, b_key)   # [out, r]
        except Exception:
            unportable += 1
            continue
        alpha_key = g.get("alpha")
        alpha = _read_tensor(lora_path, lora_header, lora_base, alpha_key)[0] if alpha_key else None
        scale = strength * (float(alpha) / a.shape[0] if alpha is not None else 1.0)
        if a.shape[1] != v.shape[0]:
            unportable += 1
            continue
        dw = (b @ (a @ v)) * scale          # [out, k]
        db = (b @ (a @ c)) * scale          # [out]
        added.append((stem + ".diff", dw))
        added.append((stem + ".diff_b", db))
        removed.update((a_key, b_key) + ((alpha_key,) if alpha_key else ()))

    # Drop ComfyUI metadata blobs (comfy_attention.config etc.): they are not
    # weights, and their "blocks.*" names make the engine classify the whole
    # lora as a DiT adapter overlay (which pre-quantized checkpoints reject).
    kept = [(k, entry, _raw_blob(lora_path, lora_header, lora_base, entry))
            for k, entry in lora_header.items()
            if k != "__metadata__" and k not in removed and not k.endswith(".config")]
    try:
        os.makedirs(out_dir, exist_ok=True)
        _write_lora(out_path, kept, added)
    except Exception as exc:
        return None, f"write: {exc}"
    return out_path, (f"{len(added) // 2} AdaLN adapter(s) -> .diff/.diff_b "
                      f"(basis {source}, residual {rel:.2e}"
                      + (f", {unportable} unportable" if unportable else "") + ")")


def _raw_blob(path: str, header: dict, base: int, entry: dict) -> bytes:
    lo, hi = entry["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(base + lo)
        return fh.read(hi - lo)
