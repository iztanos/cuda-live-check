"""Language server (stdio). Requires the ``lsp`` extra: ``pip install 'cuda-live-check[lsp]'``.

Settings (``initializationOptions`` or ``workspace/didChangeConfiguration``, either flat
or under a ``cudaLiveCheck`` key)::

    nvcc         path to nvcc               (default: auto-detect)
    includeDirs  list of -I directories
    defines      list of NAME or NAME=VALUE
    extraFlags   list of raw nvcc flags
    variants     "off" (default) or "auto": check every #if variant separately
    maxVariants  most variants to check per file (default 8)
    delayMs      quiet time before checking while typing   (default 500)
    timeoutS     kill nvcc after this long                  (default 120)

A ``.cuda-live-check.toml`` next to your code and a ``compile_commands.json`` are also read;
settings given here are added on top.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from lsprotocol import types as t
from pygls.lsp.server import LanguageServer
from pygls.uris import to_fs_path

from . import __version__
from .compiler import CheckOptions
from .config import Toolkit, find_toolkit
from . import project
from .diagnostics import Diagnostic
from .lsp_convert import to_lsp
from .service import CheckService

log = logging.getLogger("cuda_live_check")

_LANGUAGE_IDS = {"cuda", "cuda-cpp", "cu"}
_SUFFIXES = {".cu", ".cuh"}


def is_cuda(uri: str, language_id: Optional[str] = None) -> bool:
    return (language_id or "").lower() in _LANGUAGE_IDS or Path(uri).suffix.lower() in _SUFFIXES


class CudaLiveCheckServer(LanguageServer):
    def __init__(self) -> None:
        super().__init__("cuda-live-check", __version__)
        self.settings: dict[str, Any] = {}
        self._toolkits: dict[Optional[str], Optional[Toolkit]] = {}
        self.cuda_uris: set[str] = set()
        self.service = CheckService(self.options, self._publish, self._delay)

    # -- settings ---------------------------------------------------------------------

    def apply_settings(self, raw: Any) -> None:
        if isinstance(raw, dict):
            self.settings = raw.get("cudaLiveCheck", raw) if isinstance(raw.get("cudaLiveCheck", raw), dict) else {}
        else:
            self.settings = {}
        self._toolkits.clear()
        self.service.forget_cache()

    def _list(self, key: str) -> list[str]:
        v = self.settings.get(key) or []
        return [str(x) for x in v] if isinstance(v, list) else []

    def _delay(self) -> float:
        try:
            return max(0.0, float(self.settings.get("delayMs", 500))) / 1000
        except (TypeError, ValueError):
            return 0.5

    def _toolkit(self, explicit: Optional[str]) -> Optional[Toolkit]:
        if explicit not in self._toolkits:
            self._toolkits[explicit] = find_toolkit(explicit)
        return self._toolkits[explicit]

    def _number(self, key: str) -> Optional[float]:
        try:
            return float(self.settings[key]) if key in self.settings else None
        except (TypeError, ValueError):
            return None

    def options(self, path: str) -> Optional[CheckOptions]:
        """Options for one file; raises OptionsError for a broken config file."""
        cfg = project.load_for(path)
        explicit = str(self.settings["nvcc"]) if self.settings.get("nvcc") else cfg.nvcc
        toolkit = self._toolkit(explicit)
        if toolkit is None:
            return None
        mode = self.settings.get("variants")
        max_variants = self._number("maxVariants")
        return project.build_options(
            path, toolkit.nvcc, cfg,
            include_dirs=self._list("includeDirs"),
            defines=self._list("defines"),
            extra_flags=self._list("extraFlags"),
            variants=mode if isinstance(mode, str) and mode else None,
            max_variants=int(max_variants) if max_variants else None,
            timeout=self._number("timeoutS"),
        )

    # -- publishing -------------------------------------------------------------------

    async def _publish(self, uri: str, version: int, path: str, diags: list[Diagnostic]) -> None:
        text = self.workspace.get_text_document(uri).source if uri in self.workspace.text_documents else ""
        self.text_document_publish_diagnostics(
            t.PublishDiagnosticsParams(
                uri=uri,
                diagnostics=to_lsp(diags, path, text),
                version=version if version >= 0 else None,
            )
        )

    def check(self, uri: str, immediate: bool) -> None:
        if uri not in self.cuda_uris and not is_cuda(uri):
            return
        doc = self.workspace.get_text_document(uri)
        path = to_fs_path(uri) or doc.path
        self.service.update(uri, path, doc.version or 0, doc.source, immediate)


server = CudaLiveCheckServer()


@server.feature(t.INITIALIZE)
def _initialize(ls: CudaLiveCheckServer, params: t.InitializeParams) -> None:
    ls.apply_settings(params.initialization_options)


@server.feature(t.WORKSPACE_DID_CHANGE_CONFIGURATION)
def _config(ls: CudaLiveCheckServer, params: t.DidChangeConfigurationParams) -> None:
    ls.apply_settings(params.settings)
    for uri in list(ls.workspace.text_documents):
        ls.check(uri, immediate=False)


@server.feature(t.TEXT_DOCUMENT_DID_OPEN)
def _open(ls: CudaLiveCheckServer, params: t.DidOpenTextDocumentParams) -> None:
    if is_cuda(params.text_document.uri, params.text_document.language_id):
        ls.cuda_uris.add(params.text_document.uri)
        ls.check(params.text_document.uri, immediate=True)


@server.feature(t.TEXT_DOCUMENT_DID_CHANGE)
def _change(ls: CudaLiveCheckServer, params: t.DidChangeTextDocumentParams) -> None:
    ls.check(params.text_document.uri, immediate=False)


@server.feature(t.TEXT_DOCUMENT_DID_SAVE)
def _save(ls: CudaLiveCheckServer, params: t.DidSaveTextDocumentParams) -> None:
    # A saved file may be a header that other open files include, and our cache only knows
    # each file's own text, so check every open CUDA buffer again.
    docs = {}
    for uri in ls.cuda_uris:
        doc = ls.workspace.get_text_document(uri)
        docs[uri] = (to_fs_path(uri) or doc.path, doc.version or 0, doc.source)
    ls.service.recheck_all(docs, immediate_uri=params.text_document.uri)


@server.feature(t.TEXT_DOCUMENT_DID_CLOSE)
async def _close(ls: CudaLiveCheckServer, params: t.DidCloseTextDocumentParams) -> None:
    ls.cuda_uris.discard(params.text_document.uri)
    await ls.service.close(params.text_document.uri)


def main() -> int:
    logging.basicConfig(level=os.environ.get("CUDA_LIVE_CHECK_LOG", "WARNING"))  # stderr, never stdout
    server.start_io()
    return 0
