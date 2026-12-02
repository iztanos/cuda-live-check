"""``doctor``: check that this machine can run cuda-live-check."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

from .compiler import CheckOptions, check_source
from .config import Toolkit, find_toolkit

OK, WARN, FAIL = "ok", "warn", "fail"

_SMOKE = b"__global__ void k(int *p) { p[threadIdx.x] = 1; }\nint main() { return 0; }\n"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _first_line(cmd: list[str]) -> Optional[str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = (p.stdout or p.stderr).strip().splitlines()
    return lines[0] if lines else None


def run_doctor(nvcc: Optional[str] = None) -> list[Check]:
    checks: list[Check] = []

    v = sys.version_info
    checks.append(Check("python", OK if v >= (3, 10) else FAIL, f"{v.major}.{v.minor}.{v.micro} (need 3.10+)"))

    system, machine = platform.system(), platform.machine()
    if system == "Linux" and machine in ("x86_64", "aarch64", "arm64"):
        checks.append(Check("platform", OK, f"{system} {machine}"))
    else:
        checks.append(Check("platform", WARN, f"{system} {machine}: only Linux x86_64/aarch64 is supported yet"))

    tk: Optional[Toolkit] = find_toolkit(nvcc)
    if tk is None:
        checks.append(Check(
            "nvcc", FAIL,
            "not found. Put it on PATH, set CUDA_HOME, or pass --nvcc /path/to/nvcc "
            "(user-space installs under ~/cuda* are searched too)",
        ))
    else:
        checks.append(Check("nvcc", OK, f"{tk.nvcc} (version {tk.version or 'unknown'}, found via {tk.source})"))

    host = next((c for c in ("g++", "c++", "clang++", "cl") if shutil.which(c)), None)
    if host is None:
        checks.append(Check("host compiler", FAIL, "no g++, clang++ or cl on PATH; nvcc needs one"))
    else:
        ver = _first_line([host, "--version"]) if host != "cl" else "cl"
        checks.append(Check("host compiler", OK, f"{host}: {ver or 'version unknown'}"))

    if tk is not None and host is not None:
        res = check_source(_SMOKE, "doctor-smoke.cu", CheckOptions(nvcc=tk.nvcc, timeout=60))
        errs = [d for d in res.diagnostics if d.severity == "error"]
        if errs:
            checks.append(Check(
                "test compile", FAIL,
                f"{errs[0].message} (toolkit and host compiler may be incompatible; "
                "try -ccbin via `check ... -- -ccbin /path/to/g++`)",
            ))
        else:
            checks.append(Check("test compile", OK, "compiled a tiny kernel"))

    gpu = shutil.which("nvidia-smi")
    checks.append(Check("gpu", OK, "driver tools present" if gpu else "none detected (not needed to compile)"))
    return checks
