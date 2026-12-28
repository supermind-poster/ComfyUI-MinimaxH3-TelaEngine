"""Tela engine installer node backend and UI routes.

The node itself has no inputs/outputs: the browser widget polls
``/tela/installer/status`` and posts ``/tela/installer/start``.  Installation
runs the existing ``install.py`` as a subprocess so progress can be streamed
without blocking ComfyUI and without loading ``tela.dll`` into the ComfyUI
process while it is being replaced.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
INSTALL_SCRIPT = PACK_DIR / "install.py"
EXPECTED_BIN_DIR = PACK_DIR / "bin"
EXPECTED_ABI = 5
_LOG_LIMIT = 80
_DOWNLOAD_RE = re.compile(
    r"downloaded\s+([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)\s*MB",
    re.IGNORECASE)
_VERSION_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_CUDA_BUILDS = ("cu134", "cu128")

_LOCK = threading.Lock()
_STATE = {
    "busy": False,
    "phase": "idle",
    "message": "",
    "percent": 0.0,
    "ok": None,
    "force": False,
    "cuda": "cu134",
    "version": "",
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "pid": None,
    "log": [],
}
_PROCESS = None
_ROUTES_REGISTERED = False


class TelaH3EngineInstaller:
    """Visual installer card for the Tela engine (``bin/tela.dll``).

    No inputs or outputs: the JS widget on this node runs ``install.py`` and
    shows download/install progress, plus an explicit ``--force reinstall``
    action.
    """

    CATEGORY = "tela"
    FUNCTION = "noop"
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def noop(self, **_kwargs):
        return ()


def _engine_status() -> dict:
    bin_dir = None
    try:
        from . import tela_binding
        found = tela_binding._find_bin_dir()
        if found is not None:
            bin_dir = Path(found)
    except Exception:
        bin_dir = None
    if bin_dir is None:
        cand = EXPECTED_BIN_DIR
        if (cand / "tela.dll").is_file():
            bin_dir = cand
    installed = bool(bin_dir and (bin_dir / "tela.dll").is_file())
    dll_count = 0
    total_bytes = 0
    if installed:
        try:
            dlls = [p for p in bin_dir.glob("*.dll") if p.is_file()]
            dll_count = len(dlls)
            total_bytes = sum(p.stat().st_size for p in dlls)
        except OSError:
            pass
    return {
        "installed": installed,
        "bin_dir": str(bin_dir or EXPECTED_BIN_DIR),
        "dll_count": dll_count,
        "total_bytes": total_bytes,
        "expected_abi": EXPECTED_ABI,
    }


def status_snapshot() -> dict:
    with _LOCK:
        state = {k: (list(v) if isinstance(v, list) else v) for k, v in _STATE.items()}
    state.update(_engine_status())
    return state


def _set_state(**updates) -> None:
    with _LOCK:
        _STATE.update(updates)


def _reset_state(force: bool, cuda: str, version: str) -> None:
    with _LOCK:
        _STATE.update({
            "busy": True,
            "phase": "starting",
            "message": "Starting install.py…",
            "percent": 1.0,
            "ok": None,
            "force": bool(force),
            "cuda": cuda,
            "version": version,
            "started_at": time.time(),
            "finished_at": None,
            "returncode": None,
            "pid": None,
            "log": [],
        })


def _append_log(line: str) -> None:
    with _LOCK:
        log = _STATE["log"]
        log.append(line)
        if len(log) > _LOG_LIMIT:
            del log[: len(log) - _LOG_LIMIT]


def _update_progress(**updates) -> None:
    with _LOCK:
        _STATE.update(updates)


def _consume_line(raw: str) -> None:
    line = (raw or "").strip()
    if not line:
        return
    _append_log(line)
    message = line
    if message.startswith("[tela-install]"):
        message = message[len("[tela-install]"):].strip()
    low = message.lower()

    download = _DOWNLOAD_RE.search(message)
    if download:
        done = float(download.group(1))
        total = float(download.group(2))
        if total > 0:
            pct = 12.0 + 73.0 * min(1.0, max(0.0, done / total))
        else:
            pct = 40.0
        _update_progress(
            phase="downloading",
            percent=round(pct, 1),
            message=f"Downloading Tela engine… {done:.0f} / {total:.0f} MB",
        )
        return

    if "resolving latest tela release" in low:
        _update_progress(phase="resolving", percent=4.0,
                         message="Finding the latest Tela release…")
    elif "latest-release redirect lookup failed" in low:
        _update_progress(phase="resolving", percent=6.0,
                         message="Checking latest Tela release via GitHub API…")
    elif low.startswith("using tela release"):
        _update_progress(phase="resolving", percent=8.0, message=message)
    elif low.startswith("latest tela release is"):
        _update_progress(phase="resolving", percent=10.0, message=message)
    elif low.startswith("downloading "):
        _update_progress(phase="downloading", percent=12.0, message=message)
    elif "using cached " in low:
        _update_progress(phase="verifying", percent=85.0,
                         message="Using cached Tela archive…")
    elif "archive cached in comfyui/temp" in low:
        with _LOCK:
            phase = _STATE.get("phase") or "verifying"
        _update_progress(phase=phase)
    elif "checksum file unavailable" in low:
        _update_progress(phase="verifying", percent=86.0,
                         message="Checksum list unavailable; using downloaded archive")
    elif "sha256 verified" in low:
        _update_progress(phase="verifying", percent=88.0, message="SHA-256 verified")
    elif "sha256 checksum not available" in low:
        cached = "using cached archive" in low
        _update_progress(phase="verifying", percent=88.0,
                         message=("SHA-256 list unavailable; using cached archive" if cached
                                  else "SHA-256 list unavailable; archive downloaded"))
    elif "extracting" in low:
        _update_progress(phase="extracting", percent=91.0, message="Extracting engine files…")
    elif low.startswith("copying engine dlls"):
        _update_progress(phase="copying", percent=92.0, message=message)
    elif low.startswith("copied "):
        with _LOCK:
            cur = float(_STATE.get("percent") or 92.0)
        _update_progress(phase="copying", percent=min(97.0, max(cur + 1.0, 92.0)),
                         message=message)
    elif low.startswith("verified "):
        _update_progress(phase="verifying", percent=99.0, message=message)
    elif "done. engine installed" in low:
        _update_progress(phase="done", percent=100.0, message=message)
    elif "already installed" in low:
        _update_progress(phase="done", percent=100.0,
                         message="Already installed — use --force reinstall to update")
    elif "verification failed" in low or "abi mismatch" in low or "mismatch" in low:
        _update_progress(phase="error", message=message)
    else:
        with _LOCK:
            phase = _STATE.get("phase") or "installing"
        _update_progress(phase=phase, message=message)


def _pump_process(proc: subprocess.Popen) -> None:
    global _PROCESS
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                _consume_line(line)
        rc = proc.wait()
        with _LOCK:
            last = _STATE["log"][-1] if _STATE["log"] else ""
        if rc == 0:
            with _LOCK:
                phase = _STATE.get("phase")
                msg = _STATE.get("message") or ""
            if phase != "done":
                msg = msg or "Tela engine installed"
            _update_progress(
                busy=False,
                ok=True,
                returncode=0,
                phase="done",
                percent=100.0,
                finished_at=time.time(),
                message=msg or "Tela engine installed",
            )
        else:
            with _LOCK:
                log_tail = "\n".join(_STATE["log"][-30:])
            detail = last.strip()
            if detail.startswith("[tela-install]"):
                detail = detail[len("[tela-install]"):].strip()
            if not detail:
                detail = f"install.py exited with code {rc}"
            if any(sig in log_tail for sig in (
                    "PermissionError", "WinError 32", "WinError 5",
                    "being used by another process", "занят другим процессом")):
                detail = (
                    "DLL is busy: unload the Tela model or restart ComfyUI, "
                    "then click --force reinstall again (archive is cached in "
                    "ComfyUI/temp, no re-download needed).")
            _update_progress(
                busy=False,
                ok=False,
                returncode=rc,
                phase="error",
                finished_at=time.time(),
                message=detail,
            )
    except Exception as exc:  # noqa: BLE001
        _update_progress(
            busy=False,
            ok=False,
            returncode=-1,
            phase="error",
            finished_at=time.time(),
            message=f"Installer error: {exc}",
        )
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        _PROCESS = None


def start_install(force: bool = False, cuda: str = "cu134", version: str = "") -> dict:
    global _PROCESS
    cuda = (cuda or "cu134").strip()
    if cuda not in _CUDA_BUILDS:
        raise ValueError(f"unsupported CUDA build {cuda!r}; use cu134 or cu128")
    version = (version or "").strip()
    if version and not _VERSION_RE.match(version):
        raise ValueError("invalid version tag")
    with _LOCK:
        if _STATE["busy"]:
            raise RuntimeError("Tela engine installation is already running")
    cmd = [sys.executable, "-u", str(INSTALL_SCRIPT), "--cuda", cuda]
    if version:
        cmd += ["--version", version]
    if force:
        cmd += ["--download", "--force"]
    _reset_state(force, cuda, version)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PACK_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **kwargs,
        )
    except Exception as exc:  # noqa: BLE001
        _update_progress(
            busy=False,
            ok=False,
            returncode=-1,
            phase="error",
            finished_at=time.time(),
            message=f"Could not start install.py: {exc}",
        )
        raise RuntimeError(f"Could not start install.py: {exc}") from exc
    _PROCESS = proc
    _update_progress(pid=proc.pid)
    threading.Thread(
        target=_pump_process,
        args=(proc,),
        name="tela-engine-installer",
        daemon=True,
    ).start()
    return status_snapshot()


def register_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    from server import PromptServer
    from aiohttp import web

    if getattr(PromptServer.instance, "_tela_installer_routes", False):
        _ROUTES_REGISTERED = True
        return
    PromptServer.instance._tela_installer_routes = True
    routes = PromptServer.instance.routes

    @routes.get("/tela/installer/status")
    async def tela_installer_status(_request):
        return web.json_response(status_snapshot(),
                                 headers={"Cache-Control": "no-store"})

    @routes.post("/tela/installer/start")
    async def tela_installer_start(request):
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception as exc:
            return web.json_response({"error": f"invalid JSON: {exc}"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"}, status=400)
        force = bool(body.get("force", False))
        cuda = str(body.get("cuda") or "cu134")
        version = str(body.get("version") or "")
        try:
            snapshot = start_install(force=force, cuda=cuda, version=version)
        except RuntimeError as exc:
            return web.json_response(
                {"error": str(exc), **status_snapshot()}, status=409,
                headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"started": True, **snapshot},
                                 headers={"Cache-Control": "no-store"})

    _ROUTES_REGISTERED = True
