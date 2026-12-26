#!/usr/bin/env python3
"""Stage CUDA 12 / cuDNN 9 redistributable shared libraries using Python stdlib only.

Fetches manylinux x86_64 wheels directly from PyPI JSON API (no pip / PEP-668 issues),
extracts *.so* while strictly excluding host driver libraries (libcuda.so*, libnvidia-*,
libGL*.so*, libEGL*.so*, libX11*.so*, libc.so*), and normalizes major-version soname
symlinks (e.g. libcudnn.so.9 -> libcudnn.so.9.x.y).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

CUDA_PACKAGES = [
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-nvjitlink-cu12",
    "nvidia-cuda-nvrtc-cu12",
]

FORBIDDEN_PREFIXES = (
    "libcuda.so",
    "libnvidia-",
    "libGL.so",
    "libGLX.so",
    "libGLES",
    "libGLdispatch.so",
    "libEGL.so",
    "libX11",
    "libc.so",
)

VERSIONED_SO_RE = re.compile(r"^(lib[^/]+\.so)\.(\d+)(?:\.(\d+).*)$")


def is_forbidden(filename: str) -> bool:
    return any(filename.startswith(prefix) for prefix in FORBIDDEN_PREFIXES)


def normalize_soname_symlinks(dest_dir: Path) -> list[str]:
    """Create major-version soname symlinks (e.g. libfoo.so.9 -> libfoo.so.9.10.2)."""
    created: list[str] = []
    entries = sorted(p for p in dest_dir.iterdir() if p.is_file() or p.is_symlink())
    for entry in entries:
        m = VERSIONED_SO_RE.match(entry.name)
        if not m:
            continue
        base, major = m.group(1), m.group(2)
        soname = f"{base}.{major}"
        link_path = dest_dir / soname
        if not link_path.exists() and not link_path.is_symlink():
            link_path.symlink_to(entry.name)
            created.append(f"{soname} -> {entry.name}")
    return created


def pick_manylinux_wheel(pkg_json: dict) -> tuple[str, str]:
    """Select the latest manylinux x86_64 wheel URL and filename from PyPI JSON metadata."""
    urls = pkg_json.get("urls") or []
    candidates: list[tuple[int, str, str]] = []
    for item in urls:
        fname = item.get("filename", "")
        url = item.get("url", "")
        if item.get("packagetype") != "bdist_wheel" or not fname.endswith(".whl"):
            continue
        if "manylinux" not in fname or "x86_64" not in fname:
            continue
        # Prefer manylinux_2_28 or manylinux2014 broadly compatible wheels
        score = 1
        if "manylinux_2_28" in fname:
            score = 3
        elif "manylinux2014" in fname or "manylinux_2_17" in fname:
            score = 2
        candidates.append((score, fname, url))
    if not candidates:
        raise RuntimeError("No compatible manylinux x86_64 wheel found")
    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return candidates[0][2], candidates[0][1]


def _retry(desc: str, fn):
    last_err: Exception | None = None
    for attempt in range(1, 6):
        try:
            return fn()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == 5:
                break
            delay = 2 * attempt
            print(f"[stage_cuda] {desc} failed (attempt {attempt}/5): {exc}; retrying in {delay}s...", flush=True)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def fetch_json(url: str) -> dict:
    def _do() -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "OpenCast-CUDA-Stager/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return _retry(f"GET {url}", _do)


def download_file(url: str, dest: Path) -> None:
    def _do() -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "OpenCast-CUDA-Stager/0.1"})
        with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    _retry(f"download {dest.name}", _do)


def extract_so_from_wheel(whl_path: Path, dest_dir: Path) -> int:
    count = 0
    with zipfile.ZipFile(whl_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = os.path.basename(info.filename)
            if ".so" not in fname:
                continue
            if is_forbidden(fname):
                print(f"[stage_cuda] Skipping forbidden host lib: {fname}")
                continue
            target = dest_dir / fname
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.chmod(target, 0o755)
            count += 1
    return count


def run_self_test() -> int:
    print("[stage_cuda] Running self-test...")
    with tempfile.TemporaryDirectory(prefix="opencast-cuda-test-") as td:
        d = Path(td)
        fake_whl = d / "fake-cu12-manylinux_2_28_x86_64.whl"
        with zipfile.ZipFile(fake_whl, "w") as zf:
            zf.writestr("nvidia/cudnn/lib/libcudnn.so.9.10.2", b"fake-cudnn")
            zf.writestr("nvidia/cublas/lib/libcublasLt.so.12.8.4", b"fake-cublaslt")
            zf.writestr("nvidia/cuda_runtime/lib/libcudart.so.12.8.90", b"fake-cudart")
            zf.writestr("nvidia/bad/libcuda.so.1", b"must-be-skipped")
            zf.writestr("nvidia/bad/libnvidia-ml.so.1", b"must-be-skipped")
            zf.writestr("nvidia/bad/libGL.so.1", b"must-be-skipped")
            zf.writestr("nvidia/bad/libc.so.6", b"must-be-skipped")

        dest = d / "out"
        dest.mkdir()
        extracted = extract_so_from_wheel(fake_whl, dest)
        assert extracted == 3, f"Expected 3 extracted libs, got {extracted}"
        for bad in ("libcuda.so.1", "libnvidia-ml.so.1", "libGL.so.1", "libc.so.6"):
            assert not (dest / bad).exists(), f"Forbidden lib leaked: {bad}"

        links = normalize_soname_symlinks(dest)
        assert (dest / "libcudnn.so.9").is_symlink(), "Missing libcudnn.so.9 symlink"
        assert (dest / "libcublasLt.so.12").is_symlink(), "Missing libcublasLt.so.12 symlink"
        assert (dest / "libcudart.so.12").is_symlink(), "Missing libcudart.so.12 symlink"
        assert os.readlink(dest / "libcudnn.so.9") == "libcudnn.so.9.10.2"
        # Idempotency check
        links2 = normalize_soname_symlinks(dest)
        assert len(links2) == 0, f"Expected idempotent second pass, got {links2}"
        print(f"[stage_cuda] Created symlinks: {links}")
    print("[stage_cuda] PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage CUDA 12 / cuDNN 9 redist shared libs from PyPI.")
    parser.add_argument("--dest", type=Path, help="Output directory for extracted .so files and soname symlinks")
    parser.add_argument("--self-test", action="store_true", help="Run offline symlink and filter self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.dest:
        parser.error("--dest is required unless --self-test is passed")

    dest_dir: Path = args.dest.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="opencast-cuda-whl-") as td:
        tmp = Path(td)
        total_libs = 0
        for pkg in CUDA_PACKAGES:
            print(f"[stage_cuda] Querying PyPI for {pkg}...")
            meta = fetch_json(f"https://pypi.org/pypi/{pkg}/json")
            url, fname = pick_manylinux_wheel(meta)
            whl = tmp / fname
            print(f"[stage_cuda] Downloading {fname}...")
            download_file(url, whl)
            n = extract_so_from_wheel(whl, dest_dir)
            print(f"[stage_cuda] Extracted {n} shared libraries from {pkg}")
            total_libs += n
            whl.unlink(missing_ok=True)

    links = normalize_soname_symlinks(dest_dir)
    total_bytes = sum(p.stat().st_size for p in dest_dir.iterdir() if p.is_file() and not p.is_symlink())
    total_mb = total_bytes / (1024 * 1024)
    print(f"[stage_cuda] Total extracted: {total_libs} libs, {len(links)} soname symlinks created, {total_mb:.1f} MB in {dest_dir}")

    # Sanity verify required host-excluded guard
    for p in dest_dir.iterdir():
        if is_forbidden(p.name):
            raise RuntimeError(f"Forbidden host driver library found in output: {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
