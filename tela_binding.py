"""ctypes binding to the Tela C++/CUDA engine (tela.dll).

Mirrors the public C ABI declared in tela's ``native/include/tela/engine.h``
(TELA_ABI_VERSION 5). The engine is opened once and reused across renders via
``tela_set`` so repeated generations skip the cold weight load.

Layout safety: every struct's ``sizeof`` is checked against the engine's own
``tela_*_bytes()`` probes on load. A mismatch raises immediately instead of
feeding garbage pointers to ``tela_render``.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_size_t,
    c_uint,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path

logger = logging.getLogger(__name__)

TELA_ABI_VERSION = 5

# --- default locations for the engine + its CUDA runtime deps -----------------
# Priority: explicit TELA_DLL env (handled in _find_bin_dir), then the engine
# installed into this node's own folder by install.py (<pack>/bin), then
# TELA_BIN env, then a machine-wide Tela install.
_PACK_DIR = Path(__file__).resolve().parent
_DEFAULT_BIN_CANDIDATES = (
    _PACK_DIR / "bin",
    Path(os.environ.get("TELA_BIN", "")),
    Path.home() / "AppData" / "Local" / "tela" / "bin",
    Path.home() / ".tela" / "bin",
    Path("C:/Users/yezho/AppData/Local/tela/bin"),
)


class TelaError(RuntimeError):
    """Raised when the engine reports a failure or the ABI/layout check fails."""


# --- struct definitions (engine.h) -------------------------------------------
class TelaPicture(Structure):
    _fields_ = [
        ("rgb", c_void_p),          # const uint8_t* RGB24 [height, width]
        ("width", c_int),
        ("height", c_int),
        ("megapixels", c_double),
        ("window_mask", c_uint64),
    ]


class TelaVideo(Structure):
    _fields_ = [
        ("rgb", c_void_p),          # const uint8_t* RGB24 [frames, height, width]
        ("frames", c_int),
        ("width", c_int),
        ("height", c_int),
        ("fps", c_float),
        ("megapixels", c_double),
        ("audio", c_void_p),        # const float* PCM [audio_samples, audio_channels]
        ("audio_samples", c_int),
        ("audio_rate", c_int),
        ("audio_channels", c_int),
        ("window_mask", c_uint64),
    ]


class TelaAudioRef(Structure):
    _fields_ = [
        ("pcm", c_void_p),          # const float* [samples, channels]
        ("samples", c_int),
        ("rate", c_int),
        ("channels", c_int),
    ]


class TelaInputs(Structure):
    _fields_ = [
        ("guide", c_void_p),
        ("guide_frames", c_int),
        ("guide_width", c_int),
        ("guide_height", c_int),
        ("guide_fps", c_float),
        ("sheet", c_void_p),
        ("sheet_width", c_int),
        ("sheet_height", c_int),
        ("prompt", c_char_p),
        ("audio", c_void_p),
        ("audio_samples", c_int),
        ("audio_rate", c_int),
        ("audio_channels", c_int),
        ("width", c_int),
        ("height", c_int),
        ("frames", c_int),
        ("seed", c_uint64),
        ("request", c_char_p),
        ("sheets", POINTER(TelaPicture)),
        ("sheet_count", c_int),
        ("prompt_neg", c_char_p),
        ("cfg_scale", c_float),
        ("guides", POINTER(TelaVideo)),
        ("guide_count", c_int),
        ("audio_refs", POINTER(TelaAudioRef)),
        ("audio_ref_count", c_int),
    ]


class TelaOutputs(Structure):
    _fields_ = [
        ("frames", c_void_p),       # const uint8_t* RGB24 [frame_count, height, width]
        ("frame_count", c_int),
        ("width", c_int),
        ("height", c_int),
        ("audio", c_void_p),        # const float* PCM [audio_samples, 2]
        ("audio_samples", c_int),
        ("audio_rate", c_int),
        ("latent", c_void_p),       # const float* [24, t, h/16, w/16] host
        ("latent_floats", c_size_t),
        ("is_cache_hit", c_int),
        ("encode_ms", c_double),
        ("pack_ms", c_double),
        ("sample_ms", c_double),
        ("decode_ms", c_double),
        ("restore_ms", c_double),
        ("step_ms", POINTER(c_double)),
        ("steps", c_int),
        ("peak_bytes", c_size_t),
    ]


class TelaOutputSpec(Structure):
    _fields_ = [
        ("fps", c_float),
        ("latent_c", c_int),
        ("latent_t", c_int),
        ("latent_h", c_int),
        ("latent_w", c_int),
        ("family", c_char_p),
    ]


class TelaProgressEvent(Structure):
    _fields_ = [
        ("stage", c_int),
        ("step", c_int),
        ("steps", c_int),
        ("block", c_int),
        ("blocks", c_int),
        ("frames", c_int),
        ("width", c_int),
        ("height", c_int),
        ("video_t", c_int),
        ("video_h", c_int),
        ("video_w", c_int),
        ("packed_rows", c_int),
        ("resident_blocks", c_int),
        ("total_blocks", c_int),
        ("is_spark", c_int),
        ("spark_topk", c_float),
        ("cc", c_int),
        ("gpu_name", c_char_p),
        ("quant", c_char_p),
        ("vram_budget", c_size_t),
        ("stream_bytes", c_size_t),
        ("stage_ms", c_double),
        ("encode_ms", c_double),
        ("dit_ms", c_double),
        ("decode_ms", c_double),
        ("denoised", c_void_p),
        ("is_device", c_int),
        ("cuda_stream", c_void_p),
        ("label", c_char_p),
        ("decoded_rgb", c_void_p),
        ("decoded_w", c_int),
        ("decoded_h", c_int),
        ("latent_channels", c_int),
        ("step_tflops", c_double),
    ]


TelaProgressFn = CFUNCTYPE(None, c_void_p, POINTER(TelaProgressEvent))

_NULL_PROGRESS_CB = None


def _null_progress_cb() -> "TelaProgressFn":
    """A NULL ``tela_progress_fn`` instance for unregistering the progress callback.

    Passing plain ``None`` into a CFUNCTYPE argtype slot raises
    ``ArgumentError: expected CFunctionType instance`` on some ctypes builds;
    a casted null pointer is type-correct and hands the engine a NULL fn.
    """
    global _NULL_PROGRESS_CB
    if _NULL_PROGRESS_CB is None:
        _NULL_PROGRESS_CB = ctypes.cast(0, TelaProgressFn)
    return _NULL_PROGRESS_CB


# --- library loading ----------------------------------------------------------
def _find_bin_dir() -> Path | None:
    env = os.environ.get("TELA_DLL")
    if env:
        p = Path(env)
        if p.is_file():
            return p.parent
    for cand in _DEFAULT_BIN_CANDIDATES:
        try:
            if cand and (cand / "tela.dll").is_file():
                return cand
        except OSError:
            continue
    return None


class _Library:
    """Holds the loaded tela.dll plus the prototypes, with layout validation."""

    def __init__(self, dll_path: str):
        dll_path = os.path.abspath(dll_path)
        bin_dir = os.path.dirname(dll_path)

        # Make the engine's bundled CUDA runtime deps (cublasLt/cudart) findable.
        self._dll_dir_handle = None
        try:
            self._dll_dir_handle = os.add_dll_directory(bin_dir)
        except (AttributeError, OSError):
            self._dll_dir_handle = None
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

        # Tela's log/banner lines are UTF-8 (block glyphs, middots). Legacy Windows
        # consoles default to CP866/CP1251, which garbles them into mojibake boxes.
        # Switch the process output codepage to UTF-8 before the engine prints.
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            except Exception:
                pass

        self.lib = ctypes.CDLL(dll_path)
        self._define_prototypes()
        self._validate_layout()

    def _define_prototypes(self):
        lib = self.lib
        lib.tela_open.restype = c_void_p
        lib.tela_open.argtypes = [POINTER(c_char_p), c_int]
        lib.tela_open_ex.restype = c_void_p
        lib.tela_open_ex.argtypes = [POINTER(c_char_p), c_int, TelaProgressFn, c_void_p]
        lib.tela_set.restype = c_int
        lib.tela_set.argtypes = [c_void_p, POINTER(c_char_p), c_int]
        lib.tela_render.restype = c_int
        lib.tela_render.argtypes = [c_void_p, POINTER(TelaInputs), POINTER(TelaOutputs)]
        lib.tela_close.restype = None
        lib.tela_close.argtypes = [c_void_p]
        lib.tela_error.restype = c_char_p
        lib.tela_error.argtypes = [c_void_p]
        lib.tela_inputs_bytes.restype = c_size_t
        lib.tela_inputs_bytes.argtypes = []
        lib.tela_outputs_bytes.restype = c_size_t
        lib.tela_outputs_bytes.argtypes = []
        lib.tela_picture_bytes.restype = c_size_t
        lib.tela_picture_bytes.argtypes = []
        lib.tela_video_bytes.restype = c_size_t
        lib.tela_video_bytes.argtypes = []
        lib.tela_audio_ref_bytes.restype = c_size_t
        lib.tela_audio_ref_bytes.argtypes = []
        lib.tela_abi_version.restype = c_uint32
        lib.tela_abi_version.argtypes = []
        lib.tela_set_progress.restype = None
        lib.tela_set_progress.argtypes = [c_void_p, TelaProgressFn, c_void_p]
        lib.tela_progress_event_bytes.restype = c_size_t
        lib.tela_progress_event_bytes.argtypes = []
        lib.tela_free_vram.restype = c_int
        lib.tela_free_vram.argtypes = [c_void_p]
        lib.tela_cancel.restype = None
        lib.tela_cancel.argtypes = [c_void_p]
        lib.tela_get_audio_latent.restype = c_int
        lib.tela_get_audio_latent.argtypes = [
            c_void_p, POINTER(c_void_p), POINTER(c_size_t), POINTER(c_int), POINTER(c_int),
        ]
        try:
            lib.tela_get_preview_frames.restype = c_int
            lib.tela_get_preview_frames.argtypes = [
                c_void_p, POINTER(c_void_p), POINTER(c_int), POINTER(c_int), POINTER(c_int), POINTER(c_float),
            ]
        except AttributeError:
            pass  # tela.dll too old to export it; get_preview_frames() returns (None, 0.0).
        lib.tela_get_output_spec.restype = c_int
        lib.tela_get_output_spec.argtypes = [c_void_p, POINTER(TelaOutputSpec)]
        lib.tela_output_spec_bytes.restype = c_size_t
        lib.tela_output_spec_bytes.argtypes = []

    def _validate_layout(self):
        abi = self.lib.tela_abi_version()
        if abi != TELA_ABI_VERSION:
            raise TelaError(
                f"Tela ABI version mismatch: engine reports {abi}, this binding expects {TELA_ABI_VERSION}."
            )
        checks = (
            ("tela_inputs", TelaInputs, self.lib.tela_inputs_bytes()),
            ("tela_outputs", TelaOutputs, self.lib.tela_outputs_bytes()),
            ("tela_picture", TelaPicture, self.lib.tela_picture_bytes()),
            ("tela_video", TelaVideo, self.lib.tela_video_bytes()),
            ("tela_audio_ref", TelaAudioRef, self.lib.tela_audio_ref_bytes()),
            ("tela_progress_event", TelaProgressEvent, self.lib.tela_progress_event_bytes()),
        )
        bad = [f"{name}: ctypes={ctypes.sizeof(cls)} engine={size}"
               for name, cls, size in checks if ctypes.sizeof(cls) != size]
        if bad:
            raise TelaError(
                "Tela struct layout mismatch (binding vs engine.h): " + "; ".join(bad)
            )
        logger.info("Tela engine loaded: ABI v%d, struct layouts verified.", abi)


_LIBRARY: _Library | None = None
_LIBRARY_LOCK = threading.Lock()


def get_library() -> _Library:
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        bin_dir = _find_bin_dir()
        if bin_dir is None:
            raise TelaError(
                "tela.dll not found. Run install.py in this node's folder to install the engine "
                "into <node>/bin, or set TELA_DLL to its full path / TELA_BIN to its folder."
            )
        _LIBRARY = _Library(str(bin_dir / "tela.dll"))
        return _LIBRARY


# --- engine handle ------------------------------------------------------------
# tela_stage values (engine.h)
STAGE_ENCODE_START = 0
STAGE_ENCODE_DONE = 1
STAGE_SAMPLE_START = 2
STAGE_BLOCK = 3
STAGE_STEP_X0 = 4
STAGE_DECODE_START = 5
STAGE_DECODE_DONE = 6
STAGE_DONE = 7
STAGE_CALIBRATE = 8


def _cstr(value) -> str:
    if not value:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, (bytes, bytearray)) else str(value)


def progress_event_to_dict(ev_ptr) -> dict:
    """Copy a tela_progress_event snapshot into plain Python values.

    The decoded_rgb preview (mid-frame RGB24, valid only during the callback
    when the engine's TAE preview is active) is copied out immediately.
    """
    if hasattr(ev_ptr, "contents"):
        ev = ev_ptr.contents
    else:
        ev = ctypes.cast(ev_ptr, POINTER(TelaProgressEvent)).contents
    d = {
        "stage": int(ev.stage),
        "step": int(ev.step), "steps": int(ev.steps),
        "block": int(ev.block), "blocks": int(ev.blocks),
        "frames": int(ev.frames), "width": int(ev.width), "height": int(ev.height),
        "video_t": int(ev.video_t), "video_h": int(ev.video_h), "video_w": int(ev.video_w),
        "packed_rows": int(ev.packed_rows),
        "resident_blocks": int(ev.resident_blocks), "total_blocks": int(ev.total_blocks),
        "is_spark": int(ev.is_spark), "spark_topk": float(ev.spark_topk),
        "stage_ms": float(ev.stage_ms),
        "encode_ms": float(ev.encode_ms), "dit_ms": float(ev.dit_ms), "decode_ms": float(ev.decode_ms),
        "step_tflops": float(ev.step_tflops),
        "gpu_name": _cstr(ev.gpu_name), "quant": _cstr(ev.quant), "label": _cstr(ev.label),
        "preview_rgb": None,
    }
    if ev.decoded_rgb and int(ev.decoded_w) > 0 and int(ev.decoded_h) > 0:
        n = int(ev.decoded_w) * int(ev.decoded_h) * 3
        buf = (c_uint8 * n).from_address(ev.decoded_rgb)
        import numpy as np
        d["preview_rgb"] = np.array(buf, dtype=np.uint8).reshape(int(ev.decoded_h), int(ev.decoded_w), 3)
    d["decoded_w"], d["decoded_h"] = int(ev.decoded_w), int(ev.decoded_h)
    return d


def _options_array(options: list[str]):
    """Build a ``const char* const*`` array of 'key=value' strings."""
    encoded = [o.encode("utf-8") for o in options]
    return (c_char_p * len(encoded))(*encoded)


class TelaEngine:
    """A persistent engine handle. Opened once, reconfigured via ``set``."""

    def __init__(self, options: list[str]):
        self._lock = threading.Lock()
        lib = get_library()
        arr = _options_array(options)
        handle = lib.lib.tela_open(arr, len(options))
        if not handle:
            err = lib.lib.tela_error(None)
            raise TelaError(f"tela_open failed: {err.decode('utf-8', 'replace') if err else 'unknown error'}")
        self._handle = handle
        self._options = list(options)
        self._progress_cb = None
        self._progress_handler = None
        self._pending_interrupt = None

    def set(self, options: list[str]) -> None:
        with self._lock:
            lib = get_library()
            arr = _options_array(options)
            rc = lib.lib.tela_set(self._handle, arr, len(options))
            if rc != 0:
                err = lib.lib.tela_error(self._handle)
                raise TelaError(f"tela_set failed: {err.decode('utf-8', 'replace') if err else 'unknown error'}")
            self._options = list(options)

    def set_progress(self, handler) -> None:
        """Register (or clear with None) a live progress handler.

        The handler receives a plain dict per tela_progress_event (see
        progress_event_to_dict): stage/step/block counters plus, on
        STAGE_STEP_X0 events, a copied ``preview_rgb`` frame when the engine's
        TAE preview produced one. Ordinary handler exceptions are swallowed —
        a broken UI hook must never crash the render thread.

        BaseException from the handler is different: ComfyUI raises
        InterruptProcessingException (a BaseException) to cancel a running
        prompt. It must not cross the C callback boundary (ctypes prints
        "Exception ignored" and drops it), so it is caught here, the engine's
        cancel flag is set immediately, and render() re-raises the same
        exception on the calling thread once tela_render returns.
        """
        with self._lock:
            if not getattr(self, "_handle", None):
                return
            lib = get_library()
            if handler is None:
                lib.lib.tela_set_progress(self._handle, _null_progress_cb(), None)
                self._progress_cb = None
                self._progress_handler = None
                return

            def _cb(ctx, ev_ptr):
                if self._pending_interrupt is not None:
                    # Interrupt already requested: ignore further events while
                    # the engine unwinds its cancellation path.
                    return
                try:
                    handler(progress_event_to_dict(ev_ptr))
                except Exception:
                    pass
                except BaseException as exc:
                    # ComfyUI interrupt / KeyboardInterrupt: remember it for
                    # render() to re-raise, and signal tela_cancel so the C++
                    # render stops at its next cancellation checkpoint.
                    self._pending_interrupt = exc
                    try:
                        self.cancel()
                    except Exception:
                        pass

            # Keep the CFUNCTYPE alive for as long as the engine may call it.
            self._progress_cb = TelaProgressFn(_cb)
            self._progress_handler = handler
            lib.lib.tela_set_progress(self._handle, self._progress_cb, None)

    def render(self, inputs: TelaInputs) -> TelaOutputs:
        lib = get_library()
        outputs = TelaOutputs()
        with self._lock:
            self._pending_interrupt = None
            rc = lib.lib.tela_render(self._handle, ctypes.byref(inputs), ctypes.byref(outputs))
            pending, self._pending_interrupt = self._pending_interrupt, None
            if pending is not None:
                # Raised on the render thread, not inside the ctypes callback:
                # ComfyUI's execution loop catches InterruptProcessingException
                # here and marks the prompt interrupted.
                raise pending
            if rc != 0:
                err = lib.lib.tela_error(self._handle)
                raise TelaError(f"tela_render failed: {err.decode('utf-8', 'replace') if err else 'unknown error'}")
        return outputs

    def get_audio_latent(self):
        """Return (numpy_float_array, shape_tuple) for the last render's audio latent."""
        lib = get_library()
        data = c_void_p()
        floats = c_size_t()
        shape = (c_int * 4)()
        ndim = c_int()
        rc = lib.lib.tela_get_audio_latent(self._handle, ctypes.byref(data), ctypes.byref(floats), shape, ctypes.byref(ndim))
        if rc != 0 or not data or ndim.value <= 0:
            return None, None
        import numpy as np
        n = floats.value
        buf = (c_float * n).from_address(data.value)
        arr = np.array(buf, dtype=np.float32)
        dims = tuple(shape[i] for i in range(ndim.value))
        return arr.reshape(dims), dims

    def get_preview_frames(self):
        """Return (numpy RGB24 [frame_count, H, W, 3], fps) for the current STEP_X0.

        The buffer is engine-owned and valid only during the progress callback, so
        it is copied immediately. Returns (None, 0.0) when the engine has no
        multi-frame preview for this step, or when tela.dll is too old to export
        the symbol (older builds only expose the mid frame via the event struct).
        """
        lib = get_library()
        try:
            fn = lib.lib.tela_get_preview_frames
        except AttributeError:
            return None, 0.0
        rgb = c_void_p()
        fc, w, h = c_int(), c_int(), c_int()
        fps = c_float()
        rc = fn(self._handle, ctypes.byref(rgb), ctypes.byref(fc), ctypes.byref(w), ctypes.byref(h), ctypes.byref(fps))
        if rc != 0 or not rgb or fc.value <= 0 or w.value <= 0 or h.value <= 0:
            return None, 0.0
        import numpy as np
        n = fc.value * w.value * h.value * 3
        buf = (c_uint8 * n).from_address(rgb.value)
        return np.array(buf, dtype=np.uint8).reshape(fc.value, h.value, w.value, 3), fps.value

    def free_vram(self) -> int:
        lib = get_library()
        return lib.lib.tela_free_vram(self._handle)

    def cancel(self) -> None:
        lib = get_library()
        lib.lib.tela_cancel(self._handle)

    def close(self) -> None:
        try:
            self.set_progress(None)
        except Exception:
            pass
        with self._lock:
            if getattr(self, "_handle", None):
                get_library().lib.tela_close(self._handle)
                self._handle = None


# --- persistent engine cache --------------------------------------------------
_ENGINE: TelaEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(options: list[str]) -> TelaEngine:
    """Return a reusable engine, reconfiguring it when the options change."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = TelaEngine(options)
        else:
            if _ENGINE._options != options:
                _ENGINE.set(options)
        return _ENGINE


def close_engine() -> None:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None
