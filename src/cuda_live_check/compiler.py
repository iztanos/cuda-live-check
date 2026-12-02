"""Compile a temporary copy of a source file with nvcc and parse the result.

The user's file is never modified and never built in place: its bytes are written
to a private temp directory under the same name, so line numbers are unchanged.
The original directory is added with ``-I`` so ``#include "local.h"`` still works.
Nothing that nvcc produces is executed.
"""

from __future__ import annotations

import asyncio
import os
import signal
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
    variants: str = "off"  # "off" or "auto": check every #if variant separately
    manual_variants: Sequence = ()  # ((name, (defines...)), ...) overrides auto detection
    max_variants: int = 8


@dataclass
class CheckResult:
    path: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    returncode: Optional[int] = None
    raw_output: str = ""
    variants: list[str] = field(default_factory=list)  # names, when several #if variants were checked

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


def _timeout_result(result: CheckResult, orig: Path, opts: CheckOptions) -> CheckResult:
    result.diagnostics.append(
        Diagnostic(str(orig), None, None, "error", f"nvcc timed out after {opts.timeout:g}s")
    )
    return result


def _launch_error(result: CheckResult, opts: CheckOptions, e: OSError) -> CheckResult:
    result.diagnostics.append(Diagnostic(None, None, None, "error", f"could not run {opts.nvcc}: {e}"))
    return result


def _finish(result: CheckResult, orig: Path, src: Path, returncode: int, stdout: bytes, stderr: bytes) -> CheckResult:
    text = (stdout + b"\n" + stderr).decode("utf-8", errors="replace")
    # Report the user's path, not the temporary copy.
    text = text.replace(str(src), str(orig))
    result.returncode = returncode
    result.raw_output = text
    result.diagnostics = parse_nvcc_output(text)
    if returncode != 0 and not has_errors(result.diagnostics):
        # Never report a failed build as clean just because the output was unrecognised.
        tail = " | ".join(l.strip() for l in text.splitlines() if l.strip())[-300:]
        result.diagnostics.append(
            Diagnostic(
                str(orig), None, None, "error",
                f"nvcc exited with status {returncode} but no error could be parsed: {tail}",
            )
        )
    return result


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
            return _timeout_result(result, orig, opts)
        except OSError as e:
            return _launch_error(result, opts, e)
        return _finish(result, orig, src, proc.returncode, proc.stdout, proc.stderr)


def _kill_group(proc: "asyncio.subprocess.Process") -> None:
    """nvcc starts child tools (cudafe, cicc, gcc...), so kill the whole process group."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


async def check_source_async(data: bytes, path: str, opts: CheckOptions) -> CheckResult:
    """Like :func:`check_source`, but cancelling the task kills nvcc and its children."""
    orig = Path(path).absolute()
    result = CheckResult(path=str(orig))
    with tempfile.TemporaryDirectory(prefix="cuda-live-check-") as tmp:
        tmpdir = Path(tmp)
        src = tmpdir / orig.name
        src.write_bytes(data)
        cmd = build_command(opts.nvcc, src, tmpdir / "out.o", orig.parent, opts)
        cwd = orig.parent if orig.parent.is_dir() else None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=(os.name == "posix"),
            )
        except OSError as e:
            return _launch_error(result, opts, e)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), opts.timeout)
        except asyncio.TimeoutError:
            _kill_group(proc)
            await proc.wait()
            return _timeout_result(result, orig, opts)
        except BaseException:  # cancelled (a newer edit arrived) or interrupted
            _kill_group(proc)
            await proc.wait()
            raise
        return _finish(result, orig, src, proc.returncode, stdout, stderr)


def check_file(path: str, opts: CheckOptions) -> CheckResult:
    return check_source(Path(path).read_bytes(), path, opts)
