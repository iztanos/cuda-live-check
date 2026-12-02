"""Command line: ``cuda-live-check check FILE...`` and ``cuda-live-check doctor``.

Exit codes: 0 no errors, 1 errors found (or doctor failed), 2 could not run
(no nvcc, bad arguments, unreadable file).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import __version__
from .compiler import CheckOptions, check_file, check_source
from .config import find_toolkit
from .doctor import FAIL, OK, run_doctor


def _split_passthrough(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    argv = list(argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cuda-live-check",
        description="Show nvcc errors without building your project. "
        "Extra nvcc flags go after `--`.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="compile temporary copies of files and report diagnostics")
    c.add_argument("files", nargs="*", metavar="FILE")
    c.add_argument("--stdin", action="store_true",
                   help="read the file contents from stdin (an unsaved buffer); give its name with --stdin-filename")
    c.add_argument("--stdin-filename", metavar="PATH",
                   help="path the stdin contents should be treated as (sets include dir and reported name)")
    c.add_argument("--nvcc", metavar="PATH", help="nvcc to use (default: auto-detect)")
    c.add_argument("-I", dest="include_dirs", action="append", default=[], metavar="DIR")
    c.add_argument("-D", dest="defines", action="append", default=[], metavar="NAME[=VALUE]")
    c.add_argument("--format", choices=("text", "json"), default="text")
    c.add_argument("--timeout", type=float, default=120.0, metavar="SECONDS")

    sub.add_parser("lsp", help="run the language server on stdio (needs the 'lsp' extra)")

    d = sub.add_parser("doctor", help="check that nvcc and a host compiler work")
    d.add_argument("--nvcc", metavar="PATH")
    d.add_argument("--format", choices=("text", "json"), default="text")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_in, passthrough = _split_passthrough(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(args_in)
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "lsp":
        return _lsp()
    return _check(args, passthrough)


def _lsp() -> int:
    try:
        from .server import main as serve
    except ImportError:
        print("error: the language server needs pygls: pip install 'cuda-live-check[lsp]'", file=sys.stderr)
        return 2
    return serve()


def _doctor(args) -> int:
    checks = run_doctor(args.nvcc)
    if args.format == "json":
        print(json.dumps([c.__dict__ for c in checks], indent=2))
    else:
        mark = {OK: "ok  ", "warn": "warn", FAIL: "FAIL"}
        for c in checks:
            print(f"[{mark[c.status]}] {c.name}: {c.detail}")
    return 1 if any(c.status == FAIL for c in checks) else 0


def _check(args, passthrough: list[str]) -> int:
    if args.stdin and (args.files or not args.stdin_filename):
        print("error: --stdin takes exactly one buffer: use --stdin-filename PATH and no FILE", file=sys.stderr)
        return 2
    if not args.stdin and not args.files:
        print("error: no files given", file=sys.stderr)
        return 2

    tk = find_toolkit(args.nvcc)
    if tk is None:
        print("error: nvcc not found. Run `cuda-live-check doctor` for help.", file=sys.stderr)
        return 2
    opts = CheckOptions(
        nvcc=tk.nvcc, include_dirs=args.include_dirs, defines=args.defines,
        extra_flags=passthrough, timeout=args.timeout,
    )

    results = []
    try:
        if args.stdin:
            results.append(check_source(sys.stdin.buffer.read(), args.stdin_filename, opts))
        else:
            for f in args.files:
                results.append(check_file(f, opts))
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    ok = all(r.ok for r in results)
    if args.format == "json":
        print(json.dumps({
            "ok": ok,
            "nvcc": str(tk.nvcc),
            "nvcc_version": tk.version,
            "files": [{"path": r.path, "ok": r.ok, "diagnostics": [d.to_dict() for d in r.diagnostics]}
                      for r in results],
        }, indent=2))
    else:
        for r in results:
            for d in r.diagnostics:
                print(d.format())
        n_err = sum(d.severity == "error" for r in results for d in r.diagnostics)
        n_warn = sum(d.severity == "warning" for r in results for d in r.diagnostics)
        print(f"{n_err} error(s), {n_warn} warning(s) in {len(results)} file(s)", file=sys.stderr)
    return 0 if ok else 1
