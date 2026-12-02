"""Convert our diagnostics to LSP diagnostics for one open buffer."""

from __future__ import annotations

import os
import re
from typing import Iterable

from lsprotocol import types as t

from .diagnostics import Diagnostic

_SEVERITY = {
    "error": t.DiagnosticSeverity.Error,
    "warning": t.DiagnosticSeverity.Warning,
    "note": t.DiagnosticSeverity.Information,
}
_IDENT = re.compile(r"\w+")


def _same_file(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:  # the buffer may not exist on disk yet
        return os.path.normpath(a) == os.path.normpath(b)


def to_lsp(diagnostics: Iterable[Diagnostic], path: str, text: str) -> list[t.Diagnostic]:
    """Diagnostics for ``path``'s buffer.

    Messages located in this file keep their position. Messages from another file (a header),
    or with no position (ptxas, nvcc), cannot be drawn there, so they are shown on the first
    line with their origin in the text, which keeps them visible instead of silently dropped.
    """
    lines = text.split("\n")
    out: list[t.Diagnostic] = []
    for d in diagnostics:
        mine = _same_file(d.file, path) and d.line is not None
        if mine:
            idx = min(max(d.line - 1, 0), len(lines) - 1)
            line = lines[idx].rstrip("\r")
            if d.column is not None:
                start = min(max(d.column - 1, 0), len(line))
                m = _IDENT.match(line, start)
                end = m.end() if m else min(start + 1, len(line))
            else:
                start = len(line) - len(line.lstrip())
                end = len(line)
            message = d.message
        else:
            idx, start, end = 0, 0, len(lines[0].rstrip("\r"))
            origin = d.source
            if d.file and d.line is not None:
                origin = f"{os.path.basename(d.file)}:{d.line}"
            elif d.file:
                origin = os.path.basename(d.file)
            message = f"[{origin}] {d.message}"
        if d.variant:
            message += f" (only when: {d.variant})"
        out.append(
            t.Diagnostic(
                range=t.Range(t.Position(idx, start), t.Position(idx, max(end, start))),
                message=message,
                severity=_SEVERITY.get(d.severity, t.DiagnosticSeverity.Error),
                code=d.code,
                source="nvcc" if d.source in ("cudafe", "nvcc") else d.source,
            )
        )
    return out
