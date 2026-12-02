"""Find the CUDA toolkit. No root needed: user-space installs and conda are searched too."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

NVCC_ENV = "CUDA_LIVE_CHECK_NVCC"
_ROOT_ENVS = ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR")
_VERSION_RE = re.compile(r"release\s+(\d+\.\d+),\s+V(\d+\.\d+\.\d+)")


@dataclass(frozen=True)
class Toolkit:
    nvcc: Path
    source: str  # how it was found, for `doctor`
    version: Optional[str] = None  # e.g. "12.4.131"


def _is_exe(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)


def _version_key(path: str) -> tuple:
    nums = re.findall(r"\d+", os.path.basename(path.rstrip("/")))
    return tuple(int(n) for n in nums)


def candidates(explicit: Optional[str] = None, env: Optional[Mapping[str, str]] = None):
    """Yield ``(path, source)`` in priority order. Not filtered for existence."""
    env = os.environ if env is None else env
    if explicit:
        yield Path(explicit), "--nvcc option"
    if env.get(NVCC_ENV):
        yield Path(env[NVCC_ENV]), f"${NVCC_ENV}"
    for name in _ROOT_ENVS:
        if env.get(name):
            yield Path(env[name]) / "bin" / "nvcc", f"${name}"
    on_path = shutil.which("nvcc", path=env.get("PATH"))
    if on_path:
        yield Path(on_path), "PATH"
    if env.get("CONDA_PREFIX"):
        yield Path(env["CONDA_PREFIX"]) / "bin" / "nvcc", "conda environment"
    yield Path("/usr/local/cuda/bin/nvcc"), "/usr/local/cuda"
    home = str(Path.home())
    patterns = ["/usr/local/cuda-*", "/opt/cuda*", f"{home}/cuda*", f"{home}/.local/cuda*"]
    for pattern in patterns:
        for root in sorted(glob.glob(pattern), key=_version_key, reverse=True):
            yield Path(root) / "bin" / "nvcc", f"{pattern} (newest first)"


def nvcc_version(nvcc: Path, timeout: float = 20) -> Optional[str]:
    """Run ``nvcc --version``; this never compiles or runs user code."""
    try:
        proc = subprocess.run(
            [str(nvcc), "--version"], capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = _VERSION_RE.search(proc.stdout + proc.stderr)
    return m.group(2) if m else None


def find_toolkit(
    explicit: Optional[str] = None, env: Optional[Mapping[str, str]] = None
) -> Optional[Toolkit]:
    for path, source in candidates(explicit, env):
        if _is_exe(path):
            return Toolkit(path, source, nvcc_version(path))
        if explicit and source == "--nvcc option":
            return None  # an explicit choice that does not exist must not fall through
    return None
