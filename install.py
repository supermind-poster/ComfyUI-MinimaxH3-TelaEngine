#!/usr/bin/env python3
"""Install the Tela engine (tela.dll + CUDA runtime deps) into this node's folder.

Usage (from this folder, with the same Python ComfyUI uses):

    python install.py                 # copy from a local Tela install if present, else download
    python install.py --download      # download the latest GitHub release (cu134 by default)
    python install.py --version v0.6.1 --force  # download an explicit release tag
    python install.py --cuda cu128    # download the CUDA 12.8 build instead
    python install.py --source DIR    # copy DLLs from an explicit folder (e.g. a Tela install)
    python install.py --dest DIR      # install somewhere else (default: <node>/bin)
    python install.py --force         # overwrite an existing install

Targets Tela v0.6.0 (ABI v5; request format unchanged from PR #500). The
engine lands in ``bin/`` next to this script; ``tela_binding.py`` looks
there first. Only the DLLs the C ABI needs are copied (tela.dll, the w4a4
runtime if present, cublasLt/cudart, and Tela v0.6.0's FFmpeg codec-gazer
DLLs avcodec-59/avformat-59/avutil-57). Afterwards the DLL is loaded once to
verify ABI v5 and report its sizes.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
DEFAULT_DEST = PACK_DIR / "bin"
RELEASE_API = "https://api.github.com/repos/sfumato-ai/tela/releases/latest"
RELEASES_URL = "https://github.com/sfumato-ai/tela/releases"
LATEST_RELEASE_URL = RELEASES_URL + "/latest"
EXPECTED_ABI = 5
DLL_PREFIXES = ("tela", "libtela_w4a4", "cublasLt", "cudart", "avcodec", "avformat", "avutil")


def log(msg: str) -> None:
    print(f"[tela-install] {msg}", flush=True)


def is_engine_dll(name: str) -> bool:
    return name.endswith(".dll") and any(name.startswith(p) for p in DLL_PREFIXES)


def collect_dlls(src_dir: Path) -> list[Path]:
    return sorted(p for p in src_dir.rglob("*.dll") if is_engine_dll(p.name))


def copy_dlls(src_dir: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for dll in collect_dlls(src_dir):
        target = dest / dll.name
        shutil.copy2(dll, target)
        copied.append(target)
        log(f"copied {dll.name} ({dll.stat().st_size / 1e6:.1f} MB)")
    return copied


def local_install_dirs() -> list[Path]:
    dirs = []
    env_bin = os.environ.get("TELA_BIN", "").strip()
    if env_bin:
        dirs.append(Path(env_bin))
    env_dll = os.environ.get("TELA_DLL", "").strip()
    if env_dll:
        dirs.append(Path(env_dll).parent)
    home = Path.home()
    dirs += [
        home / "AppData" / "Local" / "tela" / "bin",
        home / ".tela" / "bin",
        Path("tela/bin"),
    ]
    return [d for d in dirs if d.is_dir() and (d / "tela.dll").is_file()]


def _github_headers(accept: str = "") -> dict:
    headers = {"User-Agent": "ComfyUI-TelaEngine-install"}
    if accept:
        headers["Accept"] = accept
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=_github_headers("application/vnd.github+json"))
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def http_get_text(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers=_github_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def resolve_latest_tag() -> str:
    """Resolve the latest release tag without spending GitHub API quota.

    GitHub's web ``/releases/latest`` redirects to ``/releases/tag/<tag>``;
    that is not subject to the unauthenticated API's 60-requests/hour limit.
    Falls back to the API (which can use GITHUB_TOKEN/GH_TOKEN) if the
    redirect cannot be parsed.
    """
    try:
        req = urllib.request.Request(
            LATEST_RELEASE_URL, headers=_github_headers())
        with urllib.request.urlopen(req, timeout=60) as resp:
            final_url = resp.geturl()
        m = re.search(r"/releases/tag/([^/?#]+)", final_url)
        if m:
            return urllib.parse.unquote(m.group(1))
    except Exception as exc:
        log(f"latest-release redirect lookup failed ({exc}); trying GitHub API")
    try:
        rel = http_get_json(RELEASE_API)
        tag = str(rel.get("tag_name") or "").strip()
        if tag:
            return tag
    except Exception as exc:
        raise SystemExit(
            "could not determine the latest Tela release tag "
            f"({exc}). Pass --version <tag> (for example --version v0.6.1) "
            "or set TELA_RELEASE_TAG."
        )
    raise SystemExit(
        "could not determine the latest Tela release tag. "
        "Pass --version <tag> (for example --version v0.6.1) or set TELA_RELEASE_TAG."
    )


def release_checksums(tag: str) -> dict:
    """Best-effort SHA256SUMS.txt map for a release tag."""
    url = f"{RELEASES_URL}/download/{urllib.parse.quote(tag)}/SHA256SUMS.txt"
    try:
        text = http_get_text(url)
    except Exception as exc:
        log(f"checksum file unavailable ({exc}); skipping SHA256SUMS verification")
        return {}
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            name = parts[-1].lstrip("*").replace("\\", "/").split("/")[-1]
            out[name] = parts[0].lower()
    return out


def http_download(url: str, dest: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-TelaEngine-install"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                log(f"downloaded {done / 1e6:.0f} / {total / 1e6:.0f} MB")
    return dest


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def temp_cache_dir() -> Path:
    """Where downloaded release archives are cached.

    Under ComfyUI/temp (cleaned automatically by ComfyUI on startup) so a
    failed install can be retried without downloading the archive again.
    """
    override = os.environ.get("TELA_INSTALL_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    root = PACK_DIR.parent.parent
    if (root / "custom_nodes").is_dir():
        return root / "temp" / "tela-install-cache"
    return Path(tempfile.gettempdir()) / "tela-install-cache"


def _cache_archive_name(tag: str, want: str) -> str:
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", str(tag or "").strip()) or "release"
    safe_want = re.sub(r"[^A-Za-z0-9._-]+", "_", str(want or "").strip()) or "tela.zip"
    return f"{safe_tag}__{safe_want}"


def _cached_archive_ok(path: Path, expected_sha256: str = "") -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if expected_sha256:
            return sha256_of(path) == expected_sha256
        with zipfile.ZipFile(path) as zf:
            return bool(zf.namelist())
    except Exception:
        return False


def download_release(cuda: str, dest: Path, version: str = "") -> list[Path]:
    tag = (version or os.environ.get("TELA_RELEASE_TAG") or "").strip()
    if tag:
        log(f"using Tela release {tag}")
    else:
        log(f"resolving latest Tela release ({LATEST_RELEASE_URL})")
        tag = resolve_latest_tag()
        log(f"latest Tela release is {tag}")
    want = f"tela-windows-x86_64-{cuda}.zip"
    url = f"{RELEASES_URL}/download/{urllib.parse.quote(tag)}/{want}"
    sums = release_checksums(tag)
    expected = sums.get(want, "")
    cache_dir = temp_cache_dir()
    cache_path = cache_dir / _cache_archive_name(tag, want)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log(f"cache folder unavailable ({exc}); using temporary download")
        cache_path = None
    archive = None
    part = None
    work_td = None
    if cache_path is not None and cache_path.is_file():
        if _cached_archive_ok(cache_path, expected):
            archive = cache_path
            log(f"using cached {cache_path.name}")
            if expected:
                log("sha256 verified (cached archive)")
            else:
                log("sha256 checksum not available; using cached archive")
        else:
            try:
                cache_path.unlink()
            except OSError:
                pass
    if archive is None:
        log(f"downloading {want} from {url}")
        if cache_path is not None:
            part = cache_path.with_name(cache_path.name + ".part")
            download_dest = part
        else:
            work_td = tempfile.TemporaryDirectory(prefix="tela-install-")
            download_dest = Path(work_td.name) / want
        try:
            archive = http_download(url, download_dest)
        except urllib.error.HTTPError as exc:
            try:
                if download_dest.is_file():
                    download_dest.unlink()
            except OSError:
                pass
            if work_td is not None:
                work_td.cleanup()
            raise SystemExit(
                f"could not download {want} for release {tag}: HTTP {exc.code} ({url}). "
                "Check --version and --cuda (cu134/cu128)."
            )
        except Exception:
            try:
                if download_dest.is_file():
                    download_dest.unlink()
            except OSError:
                pass
            if work_td is not None:
                work_td.cleanup()
            raise
        if expected:
            actual = sha256_of(archive)
            if actual != expected:
                try:
                    archive.unlink()
                except OSError:
                    pass
                if work_td is not None:
                    work_td.cleanup()
                raise SystemExit(f"SHA256 mismatch for {want}: got {actual}, expected {expected}")
            log("sha256 verified")
        else:
            log("sha256 checksum not available; archive downloaded")
        if cache_path is not None and part is not None:
            try:
                os.replace(part, cache_path)
                archive = cache_path
                log(f"archive cached in ComfyUI/temp: {cache_path}")
            except OSError as exc:
                log(f"could not cache archive ({exc}); using temporary copy")
    try:
        with tempfile.TemporaryDirectory(prefix="tela-install-") as td:
            tmp = Path(td)
            log("extracting...")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(tmp / "extracted")
            return copy_dlls(tmp / "extracted", dest)
    finally:
        if work_td is not None:
            try:
                work_td.cleanup()
            except Exception:
                pass
        if archive is not None and archive.name.endswith(".part"):
            try:
                archive.unlink()
            except OSError:
                pass


def verify(dest: Path) -> None:
    dll = dest / "tela.dll"
    if not dll.is_file():
        raise SystemExit(f"verification failed: {dll} missing")
    bin_dir = str(dest)
    try:
        os.add_dll_directory(bin_dir)
    except (AttributeError, OSError):
        pass
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    lib = ctypes.CDLL(str(dll))
    abi = lib.tela_abi_version()
    sizes = {
        "inputs": lib.tela_inputs_bytes(),
        "outputs": lib.tela_outputs_bytes(),
        "progress_event": lib.tela_progress_event_bytes(),
    }
    log(f"verified {dll.name}: ABI v{abi}, struct sizes {sizes}")
    if abi != EXPECTED_ABI:
        raise SystemExit(f"ABI mismatch: engine reports v{abi}, this node expects v{EXPECTED_ABI}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Install the Tela engine into this ComfyUI node's bin/ folder.")
    ap.add_argument("--dest", default=str(DEFAULT_DEST), help="install folder (default: <node>/bin)")
    ap.add_argument("--source", default="", help="copy DLLs from this existing Tela install folder")
    ap.add_argument("--download", action="store_true", help="force downloading the latest GitHub release")
    ap.add_argument("--version", default="", help="Tela release tag to download (default: latest)")
    ap.add_argument("--cuda", choices=["cu134", "cu128"], default="cu134", help="CUDA build to download")
    ap.add_argument("--force", action="store_true", help="overwrite an existing install")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    if (dest / "tela.dll").is_file() and not args.force and not args.download and not args.source:
        log(f"already installed at {dest} (use --force to reinstall)")
        verify(dest)
        return 0

    if args.source:
        src = Path(args.source)
        if not (src / "tela.dll").is_file() and not collect_dlls(src):
            raise SystemExit(f"no Tela DLLs found under {src}")
        log(f"copying engine DLLs from {src}")
        copy_dlls(src, dest)
    elif args.download:
        download_release(args.cuda, dest, args.version)
    else:
        locals_found = local_install_dirs()
        if locals_found:
            log(f"copying engine DLLs from local install {locals_found[0]}")
            copy_dlls(locals_found[0], dest)
        else:
            download_release(args.cuda, dest, args.version)

    verify(dest)
    log(f"done. Engine installed to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
