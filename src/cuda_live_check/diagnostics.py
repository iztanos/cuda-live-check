"""The diagnostic format shared by the parser, the CLI and (later) the LSP server."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

SEVERITIES = ("error", "warning", "note")


@dataclass(frozen=True)
class Diagnostic:
    """One message from the toolchain.

    ``line`` and ``column`` are 1-based. ``column`` is ``None`` when the tool
    does not report one (nvcc's own front end only reports lines). ``line`` is
    ``None`` for messages that have no source position (ptxas, nvlink, nvcc).
    """

    file: Optional[str]
    line: Optional[int]
    column: Optional[int]
    severity: str  # one of SEVERITIES
    message: str
    code: Optional[str] = None  # e.g. "#177-D", "C2065", "-Wunused-variable"
    source: str = "nvcc"  # "cudafe", "gcc", "msvc", "ptxas", "nvlink", "nvcc"
    variant: Optional[str] = None  # set when the message only appears in some #if variants

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        """gcc-style one-liner, understood by editors' quickfix/problem matchers."""
        loc = self.file or "<nvcc>"
        if self.line is not None:
            loc += f":{self.line}"
            if self.column is not None:
                loc += f":{self.column}"
        code = f" [{self.code}]" if self.code else ""
        variant = f" (only when: {self.variant})" if self.variant else ""
        return f"{loc}: {self.severity}: {self.message}{code}{variant}"
