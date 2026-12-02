"""Compile a temporary copy of a source file with nvcc and parse the result.

The user's file is never modified and never built in place: its bytes are written
to a private temp directory under the same name, so line numbers are unchanged.
The original directory is added with ``-I`` so ``#include "local.h"`` still works.
Nothing that nvcc produces is executed.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from .diagnostics import Diagnostic
from .parser import has_errors, parse_nvcc_output


@dataclass
class CheckOptions:
    nvcc: Path
    include_dirs: Sequence[str] = ()
    defines: Sequence[str] = ()  # "NAME" or "NAME=value"
    extra_flags: Sequence[str] = ()  # passed to nvcc verbatim
    timeout: float = 120.0


@dataclass
class CheckResult:
    path: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    returncode: Optional[int] = None
    raw_output: str = ""

    @property
    def ok(self) -> bool:
        return not has_errors(self.diagnostics)


def build_command(nvcc: Path, src: Path, out: Path, orig_dir: Path, opts: CheckOptions) -> list[str]:
    cmd = [str(nvcc), "-x", "cu", "-I", str(orig_dir)]
    for inc in opts.include_dirs:
        cmd += ["-I", inc]
    for d in opts.defines:
        cmd += ["-D", d]
    cmd += list(opts.extra_flags)
    cmd += ["-c", str(src), "-o", str(out)]
    return cmd


def check_source(data: bytes, path: str, opts: CheckOptions) -> CheckResult:
    """Check ``data`` as if it were the contents of ``path`` (which need not exist)."""
    orig = Path(path).absolute()
    result = CheckResult(path=str(orig))
    with tempfile.TemporaryDirectory(prefix="cuda-live-check-") as tmp:
        tmpdir = Path(tmp)
        src = tmpdir / orig.name
        src.write_bytes(data)
        cmd = build_command(opts.nvcc, src, tmpdir / "out.o", orig.parent, opts)
        cwd = orig.parent if orig.parent.is_dir() else None
        try:
            proc = subprocess.run(
                cmd, capture_output=True, timeout=opts.timeout, cwd=cwd, stdin=subprocess.DEVNULL
            )
        except subprocess.TimeoutExpired:
            result.diagnostics.append(
                Diagnostic(str(orig), None, None, "error", f"nvcc timed out after {opts.timeout:g}s")
            )
            return result
        except OSError as e:
            result.diagnostics.append(
                Diagnostic(None, None, None, "error", f"could not run {opts.nvcc}: {e}")
            )
            return result

        text = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace")
        # Report the user's path, not the temporary copy.
        text = text.replace(str(src), str(orig))
        result.returncode = proc.returncode
        result.raw_output = text
        result.diagnostics = parse_nvcc_output(text)

    if proc.returncode != 0 and not has_errors(result.diagnostics):
        # Never report a failed build as clean just because the output was unrecognised.
        tail = " | ".join(l.strip() for l in text.splitlines() if l.strip())[-300:]
        result.diagnostics.append(
            Diagnostic(
                str(orig), None, None, "error",
                f"nvcc exited with status {proc.returncode} but no error could be parsed: {tail}",
            )
        )
    return result


def check_file(path: str, opts: CheckOptions) -> CheckResult:
    return check_source(Path(path).read_bytes(), path, opts)
