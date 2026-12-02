"""Schedules checks for open editor buffers.

Rules that keep results trustworthy while the user types:

* **Delay**: a burst of edits runs one check, after the buffer has been quiet for ``delay``.
* **Cancel**: a new edit kills the nvcc run for the older text.
* **No stale results**: a result is published only if it is for the newest version of the buffer.
* **Cache**: identical text (and flags) is answered without running nvcc again.

This module knows nothing about LSP, so it is testable without an editor.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from .compiler import CheckOptions, CheckResult
from .diagnostics import Diagnostic
from .project import OptionsError
from .variants import check_async

log = logging.getLogger("cuda_live_check")

Checker = Callable[[bytes, str, CheckOptions], Awaitable[CheckResult]]
# publish(uri, version, path, diagnostics)
Publisher = Callable[[str, int, str, "list[Diagnostic]"], Awaitable[None]]


@dataclass
class _Doc:
    path: str
    version: int = -1
    task: Optional["asyncio.Task[None]"] = None


def _cache_key(text: bytes, path: str, opts: CheckOptions) -> tuple:
    # The path matters: it decides the -I directory and how messages are labelled.
    return (
        hashlib.sha256(text).hexdigest(), path, str(opts.nvcc),
        tuple(opts.include_dirs), tuple(opts.defines), tuple(opts.extra_flags),
        opts.variants, tuple(opts.manual_variants), opts.max_variants,
    )


class CheckService:
    def __init__(
        self,
        options: Callable[[str], Optional[CheckOptions]],
        publish: Publisher,
        delay: Callable[[], float] = lambda: 0.5,
        checker: Checker = check_async,
        cache_size: int = 64,
        max_parallel: int = 2,
    ):
        self._options = options
        self._publish = publish
        self._delay = delay
        self._checker = checker
        self._cache: "OrderedDict[tuple, list[Diagnostic]]" = OrderedDict()
        self._cache_size = cache_size
        self._sem = asyncio.Semaphore(max_parallel)
        self._docs: dict[str, _Doc] = {}

    # -- called by the editor integration ---------------------------------------------

    def update(self, uri: str, path: str, version: int, text: str, immediate: bool = False) -> None:
        """The buffer changed (or was opened/saved). ``immediate`` skips the typing delay."""
        doc = self._docs.setdefault(uri, _Doc(path))
        doc.path = path
        doc.version = version
        if doc.task is not None:
            doc.task.cancel()  # kills the nvcc run for older text
        doc.task = asyncio.get_running_loop().create_task(
            self._run(uri, doc, version, text.encode("utf-8"), immediate)
        )

    async def close(self, uri: str) -> None:
        doc = self._docs.pop(uri, None)
        if doc is None:
            return
        doc.version = -2  # nothing in flight may publish any more
        if doc.task is not None:
            doc.task.cancel()
            await asyncio.gather(doc.task, return_exceptions=True)
        await self._publish(uri, -1, doc.path, [])  # clear what the editor is showing

    async def shutdown(self) -> None:
        for uri in list(self._docs):
            await self.close(uri)

    def recheck_all(self, open_docs: "dict[str, tuple[str, int, str]]", immediate_uri: Optional[str] = None) -> None:
        """Something on disk may have changed (a header was saved): forget the cache and check the
        open buffers again. ``open_docs`` maps uri -> (path, version, text)."""
        self._cache.clear()
        for uri, (path, version, text) in open_docs.items():
            self.update(uri, path, version, text, immediate=(uri == immediate_uri))

    def forget_cache(self) -> None:
        """Call when settings change: cached results may no longer apply."""
        self._cache.clear()

    # -- internals --------------------------------------------------------------------

    async def _run(self, uri: str, doc: _Doc, version: int, data: bytes, immediate: bool) -> None:
        try:
            if not immediate and self._delay() > 0:
                await asyncio.sleep(self._delay())
            try:
                opts = self._options(doc.path)
                problem = None
            except OptionsError as e:  # e.g. a broken .cuda-live-check.toml: tell the user, don't go quiet
                opts, problem = None, str(e)
            if problem is not None:
                diags = [Diagnostic(None, None, None, "error", f"cuda-live-check settings: {problem}")]
            elif opts is None:
                diags = [Diagnostic(None, None, None, "error",
                                    "nvcc not found; run `cuda-live-check doctor` or set the nvcc path")]
            else:
                key = _cache_key(data, doc.path, opts)
                diags = self._cache.get(key)
                if diags is not None:
                    self._cache.move_to_end(key)
                else:
                    async with self._sem:
                        if doc.version != version:
                            return
                        diags = (await self._checker(data, doc.path, opts)).diagnostics
                    self._remember(key, diags)
            if doc.version == version:  # still the newest text: not stale
                await self._publish(uri, version, doc.path, diags)
        except asyncio.CancelledError:
            raise
        except Exception:  # a bug here must never kill the server
            log.exception("check failed for %s", uri)

    def _remember(self, key: tuple, diags: "list[Diagnostic]") -> None:
        self._cache[key] = diags
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
