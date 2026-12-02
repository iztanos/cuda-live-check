"""Parse nvcc output into diagnostics.

nvcc is a driver, so its output is a mix of formats:

* the CUDA front end (cudafe/EDG):  ``f.cu(12): error: identifier "x" is undefined``
  and ``f.cu(3): warning #177-D: variable "x" was declared but never referenced``
* the host compiler, gcc/clang:     ``f.cu:12:5: error: expected ';' before 'y'``
* the host compiler, MSVC:          ``f.cu(12): error C2065: 'x': undeclared identifier``
* the device tools:                 ``ptxas error   : Entry function ... uses too much shared data``
                                    ``nvcc fatal   : Unknown option '-foo'``
"""

from __future__ import annotations

import re
from typing import Iterable

from .diagnostics import Diagnostic

# f.cu(12): error: msg   |   f.cu(12): warning #177-D: msg   |   f.cu(12): error C2065: msg
_EDG = re.compile(
    r"^(?P<file>.+?)\((?P<line>\d+)(?:,(?P<col>\d+))?\):\s+"
    r"(?P<sev>error|warning|note|remark)(?:\s+(?P<code>[#\w-]+))?:\s*(?P<msg>.*)$"
)
# f.cu:12:5: error: msg   (column optional)
_GCC = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?:(?P<col>\d+):)?\s+"
    r"(?P<sev>fatal error|error|warning|note):\s*(?P<msg>.*)$"
)
# ptxas error   : msg   |   nvcc fatal   : msg   |   nvlink warning : msg
_TOOL = re.compile(
    r"^(?P<tool>ptxas|nvlink|fatbinary|nvcc|cicc|cudafe\+\+|nvdisasm)\s+"
    r"(?P<sev>fatal|error|warning|info)\s*:\s*(?P<msg>.*)$"
)
# ptxas /tmp/x.ptx, line 5; error   : msg   (line refers to the PTX, not the user's file)
_PTXAS_LINE = re.compile(
    r"^ptxas\s+.+?,\s+line\s+\d+;\s+(?P<sev>error|warning|info)\s*:\s*(?P<msg>.*)$"
)
_GCC_FLAG = re.compile(r"\s*\[(-W[\w+-]+)\]\s*$")

_SEVERITY = {
    "fatal error": "error",
    "fatal": "error",
    "error": "error",
    "warning": "warning",
    "note": "note",
    "remark": "note",
    "info": "note",
}


def parse_nvcc_output(text: str) -> list[Diagnostic]:
    """Return the diagnostics in ``text``, in order, without duplicates.

    nvcc runs the front end more than once for some inputs and repeats
    messages, so identical diagnostics are collapsed.
    """
    out: list[Diagnostic] = []
    seen: set[Diagnostic] = set()
    for raw in text.splitlines():
        diag = _parse_line(raw.rstrip())
        if diag is not None and diag not in seen:
            seen.add(diag)
            out.append(diag)
    return out


def _parse_line(line: str) -> Diagnostic | None:
    if not line or line[0].isspace():
        return None  # source excerpts, carets, "detected during ..." context

    m = _PTXAS_LINE.match(line)
    if m:
        return Diagnostic(None, None, None, _SEVERITY[m["sev"]], m["msg"].strip(), source="ptxas")

    m = _TOOL.match(line)
    if m:
        return Diagnostic(
            None, None, None, _SEVERITY[m["sev"]], m["msg"].strip(), source=m["tool"]
        )

    m = _EDG.match(line)
    if m:
        code = m["code"]
        source = "msvc" if code and re.fullmatch(r"C\d+", code) else "cudafe"
        return Diagnostic(
            m["file"],
            int(m["line"]),
            int(m["col"]) if m["col"] else None,
            _SEVERITY[m["sev"]],
            m["msg"].strip(),
            code,
            source,
        )

    m = _GCC.match(line)
    if m:
        msg = m["msg"].strip()
        code = None
        fm = _GCC_FLAG.search(msg)
        if fm:
            code = fm.group(1)
            msg = msg[: fm.start()].rstrip()
        return Diagnostic(
            m["file"],
            int(m["line"]),
            int(m["col"]) if m["col"] else None,
            _SEVERITY[m["sev"]],
            msg,
            code,
            "gcc",
        )
    return None


def has_errors(diagnostics: Iterable[Diagnostic]) -> bool:
    return any(d.severity == "error" for d in diagnostics)
