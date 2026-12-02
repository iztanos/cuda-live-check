"""Command line: ``cuda-live-check check FILE...`` and ``cuda-live-check doctor``.

Exit codes: 0 no errors, 1 errors found (or doctor failed), 2 could not run
(no nvcc, bad arguments, unreadable file).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from . import project
from .compiler import check_file, check_source
from .config import find_toolkit
from .doctor import FAIL, OK, run_doctor
from .variants import check_async, defined_names, plan_variants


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
    c.add_argument("--timeout", type=float, metavar="SECONDS", help="give up on nvcc after this long (default 120)")
    c.add_argument("--variants", choices=("off", "auto"),
                   help="auto: check every #if/#ifdef variant separately (default: off, or the config file)")
    c.add_argument("--max-variants", type=int, metavar="N", help="most variants to check per file (default 8)")
    c.add_argument("--no-compile-commands", action="store_true", help="do not read compile_commands.json")

    v = sub.add_parser("variants", help="list the #if variants that `check --variants auto` would check")
    v.add_argument("files", nargs="+", metavar="FILE")
    v.add_argument("-D", dest="defines", action="append", default=[], metavar="NAME[=VALUE]")
    v.add_argument("--max-variants", type=int, metavar="N")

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
    if args.command == "variants":
        return _variants(args, passthrough)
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


def _variants(args, passthrough: list[str]) -> int:
    """Show which variants would be checked. Does not need nvcc."""
    for f in args.files:
        try:
            text = Path(f).read_text(encoding="utf-8", errors="replace")
            cfg = project.load_for(f)
        except (OSError, project.OptionsError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        fixed = defined_names([*cfg.defines, *args.defines], [*cfg.flags, *passthrough])
        plan = plan_variants(text, fixed, args.max_variants or cfg.max_variants or 8)
        if cfg.manual_variants:
            print(f"{f}: {len(cfg.manual_variants)} variant(s) named in {cfg.path.name}")
            for name, defs in cfg.manual_variants:
                print(f"  {name}" + (f"   (-D {' -D '.join(defs)})" if defs else ""))
            continue
        print(f"{f}: {len(plan.variants)} variant(s)")
        for v in plan.variants:
            print(f"  {v.name}" + (f"   (-D {' -D '.join(v.defines)})" if v.defines else ""))
        if plan.not_varied:
            print("  not varied (condition too complex to decide), lines: " + ", ".join(map(str, plan.not_varied)))
        if plan.truncated:
            print("  more variants are needed than the limit; raise --max-variants")
    return 0


def _check(args, passthrough: list[str]) -> int:
    if args.stdin and (args.files or not args.stdin_filename):
        print("error: --stdin takes exactly one buffer: use --stdin-filename PATH and no FILE", file=sys.stderr)
        return 2
    if not args.stdin and not args.files:
        print("error: no files given", file=sys.stderr)
        return 2

    jobs = [(args.stdin_filename, None)] if args.stdin else [(f, None) for f in args.files]
    stdin_data = sys.stdin.buffer.read() if args.stdin else None

    toolkits: dict = {}
    results = []
    first_toolkit = None
    try:
        for path, _ in jobs:
            cfg = project.load_for(path)
            explicit = args.nvcc or cfg.nvcc
            if explicit not in toolkits:
                toolkits[explicit] = find_toolkit(explicit)
            tk = toolkits[explicit]
            if tk is None:
                print("error: nvcc not found. Run `cuda-live-check doctor` for help.", file=sys.stderr)
                return 2
            first_toolkit = first_toolkit or tk
            opts = project.build_options(
                path, tk.nvcc, cfg, include_dirs=args.include_dirs, defines=args.defines,
                extra_flags=passthrough, variants=args.variants, max_variants=args.max_variants,
                timeout=args.timeout, use_compile_commands=not args.no_compile_commands,
            )
            data = stdin_data if args.stdin else Path(path).read_bytes()
            if opts.variants == "auto" or opts.manual_variants:
                results.append(asyncio.run(check_async(data, path, opts)))
            elif args.stdin:
                results.append(check_source(data, path, opts))
            else:
                results.append(check_file(path, opts))
    except project.OptionsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    ok = all(r.ok for r in results)
    if args.format == "json":
        print(json.dumps({
            "ok": ok,
            "nvcc": str(first_toolkit.nvcc),
            "nvcc_version": first_toolkit.version,
            "files": [{"path": r.path, "ok": r.ok, "variants": r.variants,
                       "diagnostics": [d.to_dict() for d in r.diagnostics]} for r in results],
        }, indent=2))
    else:
        for r in results:
            for d in r.diagnostics:
                print(d.format())
            if len(r.variants) > 1:
                print(f"{r.path}: checked {len(r.variants)} variants: {', '.join(r.variants)}", file=sys.stderr)
        n_err = sum(d.severity == "error" for r in results for d in r.diagnostics)
        n_warn = sum(d.severity == "warning" for r in results for d in r.diagnostics)
        print(f"{n_err} error(s), {n_warn} warning(s) in {len(results)} file(s)", file=sys.stderr)
    return 0 if ok else 1
