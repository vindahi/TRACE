from __future__ import annotations

import ctypes
import importlib.metadata
import os
import re
import sys
from functools import lru_cache
from pathlib import Path


_SKIP_PRELOAD_ENV = "SKILLEVOMEDVQA_SKIP_CUDA_PRELOAD"
_DEBUG_PRELOAD_ENV = "SKILLEVOMEDVQA_CUDA_PRELOAD_DEBUG"
_LIBRARY_BASENAMES = (
    "libnvJitLink.so",
    "libnvrtc.so",
    "libnvrtc-builtins.so",
    "libcudart.so",
)


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _candidate_prefixes() -> list[Path]:
    prefixes: list[Path] = []
    for raw_prefix in (os.environ.get("CONDA_PREFIX"), sys.prefix, sys.base_prefix):
        if not raw_prefix:
            continue
        path = Path(raw_prefix).resolve()
        if path not in prefixes:
            prefixes.append(path)
    return prefixes


def _candidate_lib_dirs() -> list[Path]:
    lib_dirs: dict[str, Path] = {}
    for prefix in _candidate_prefixes():
        for nvidia_root in (prefix / "lib").glob("python*/site-packages/nvidia"):
            for lib_dir in nvidia_root.glob("*/lib"):
                if lib_dir.is_dir():
                    lib_dirs[str(lib_dir.resolve())] = lib_dir.resolve()
    return sorted(lib_dirs.values(), key=_lib_dir_priority)


@lru_cache(maxsize=1)
def _torch_cuda_major_hint() -> int | None:
    """Read the torch wheel CUDA tag without importing torch/CUDA libraries."""
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    match = re.search(r"\+cu(\d+)", torch_version)
    if match is None:
        return None
    digits = match.group(1)
    return int(digits[:2]) if len(digits) >= 2 else int(digits)


def _lib_dir_cuda_major(path: Path) -> int | None:
    for candidate in path.glob("libcudart.so*"):
        match = re.search(r"libcudart\.so\.(\d+)", candidate.name)
        if match is not None:
            return int(match.group(1))
    match = re.search(r"/nvidia/cu(\d+)(?:/|$)", path.as_posix())
    if match is not None:
        digits = match.group(1)
        return int(digits[:2]) if len(digits) >= 2 else int(digits)
    return None


def _lib_dir_priority(path: Path) -> tuple[int, int, str]:
    normalized = path.as_posix()
    expected_major = _torch_cuda_major_hint()
    detected_major = _lib_dir_cuda_major(path)
    version_priority = 0 if expected_major is None or detected_major in {None, expected_major} else 1
    if "/nvidia/cu" in normalized:
        return (version_priority, 0, normalized)
    if "/nvidia/nvjitlink/" in normalized:
        return (version_priority, 1, normalized)
    if "/nvidia/cuda_nvrtc/" in normalized:
        return (version_priority, 2, normalized)
    if "/nvidia/cuda_runtime/" in normalized:
        return (version_priority, 3, normalized)
    return (version_priority, 9, normalized)


def _version_key(path: Path) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", path.name)
    if not numbers:
        return (-1,)
    return tuple(int(number) for number in numbers)


def _pick_library(lib_dir: Path, basename: str) -> Path | None:
    matches = [
        candidate
        for candidate in lib_dir.glob(f"{basename}*")
        if candidate.is_file() and not candidate.name.endswith(".a") and ".alt." not in candidate.name
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda candidate: (_version_key(candidate), len(candidate.name)), reverse=True)[0]


@lru_cache(maxsize=1)
def preload_cuda_libraries() -> tuple[str, ...]:
    """Best-effort preload for CUDA wheel libraries before importing torch."""
    if _is_truthy(os.environ.get(_SKIP_PRELOAD_ENV)):
        return ()

    loaded: list[str] = []
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    candidate_dirs = _candidate_lib_dirs()
    for basename in _LIBRARY_BASENAMES:
        for lib_dir in candidate_dirs:
            library_path = _pick_library(lib_dir, basename)
            if library_path is None:
                continue
            try:
                ctypes.CDLL(str(library_path), mode=rtld_global)
            except OSError:
                continue
            loaded.append(str(library_path))
            break

    if loaded and _is_truthy(os.environ.get(_DEBUG_PRELOAD_ENV)):
        print(f"[skillevomedvqa] preloaded CUDA libraries: {loaded}", file=sys.stderr)
    return tuple(loaded)
