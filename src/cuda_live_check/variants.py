"""Find the ``#if`` variants of a file and check each one separately.

A file with ``#ifdef FAST ... #else ... #endif`` is really two programs, and one nvcc run only
compiles one of them. This module reads the file's preprocessor conditions, picks a small set
of ``-D`` choices that together switch on *every* branch at least once, and (in
:func:`check_async`) compiles one variant per choice and merges the results, labelling
each message with the variants it appears in.

Limits, on purpose: macros are tried as "not defined" or "defined as 1". Conditions that need
real values (``#if N > 2``), function-like macros or ``__has_include`` are left alone and
reported. ``__CUDA_ARCH__`` is not varied because nvcc already compiles both its host and
device passes in a single run.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import re
from dataclasses import dataclass, field
from typing import Optional

from .compiler import CheckOptions, CheckResult, check_source_async
from .diagnostics import Diagnostic

DEFAULT_MAX_VARIANTS = 8
_EXHAUSTIVE_LIMIT = 12  # up to 2**12 combinations are tried; beyond that, a smaller search
_OPAQUE = object()  # a macro with a value we can't evaluate

_PREDEFINED = {"__CUDACC__": 1, "__NVCC__": 1, "__linux__": 1, "__cplusplus": _OPAQUE}
_NVCC_MANAGED = ("__CUDA_ARCH__", "__CUDA_ARCH_LIST__", "__CUDACC_VER_MAJOR__",
                 "__CUDACC_VER_MINOR__", "__CUDACC_RDC__", "__CUDACC_DEBUG__")


@dataclass(frozen=True)
class Variant:
    name: str
    defines: tuple[str, ...] = ()


@dataclass
class Plan:
    variants: list[Variant]
    candidates: list[str] = field(default_factory=list)  # macros that were varied
    not_varied: list[int] = field(default_factory=list)  # lines whose condition was too complex
    truncated: bool = False  # more variants were needed than max_variants


# ---- reading the file ----------------------------------------------------------------


def _strip_comments(text: str) -> str:
    """Blank out comments and string contents, keeping every newline so line numbers hold."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        two = text[i:i + 2]
        if two == "//":
            while i < n and text[i] != "\n":
                i += 1
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append("".join("\n" if ch == "\n" else " " for ch in text[i:j + 1]))
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


_DIRECTIVE = re.compile(r"^\s*#\s*([a-z]+)\b(.*)$", re.S)


@dataclass
class _Directive:
    kind: str  # if ifdef ifndef elif else endif define undef
    line: int  # 1-based line of the directive
    arg: str


def _directives(text: str) -> list[_Directive]:
    wanted = {"if", "ifdef", "ifndef", "elif", "else", "endif", "define", "undef"}
    lines = _strip_comments(text).split("\n")
    out, i = [], 0
    while i < len(lines):
        start, logical = i, lines[i]
        while logical.rstrip().endswith("\\") and i + 1 < len(lines):  # line continuation
            i += 1
            logical = logical.rstrip()[:-1] + " " + lines[i]
        i += 1
        m = _DIRECTIVE.match(logical)
        if m and m.group(1) in wanted:
            out.append(_Directive(m.group(1), start + 1, m.group(2).strip()))
    return out


# ---- evaluating conditions -----------------------------------------------------------


class _Unknown(Exception):
    """A condition we can't decide (needs a real value, a function-like macro, ...)."""


_TOKEN = re.compile(
    r"\s*(?:(0[xX][0-9a-fA-F]+|\d+)[uUlL]*|([A-Za-z_]\w*)|(\|\||&&|==|!=|<=|>=|<<|>>|[-+*/%<>!~()?:|^&]))"
)


def _tokens(expr: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    expr = expr.rstrip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise _Unknown(expr)
        num, ident, op = m.groups()
        out.append(("num", num) if num else ("id", ident) if ident else ("op", op))
        pos = m.end()
    return out


class _Parser:
    """Precedence-climbing parser producing a small tuple AST, evaluated lazily so that
    ``defined(X) && X > 2`` does not need a value for X when X is undefined."""

    _BINARY = [["||"], ["&&"], ["|"], ["^"], ["&"], ["==", "!="], ["<", ">", "<=", ">="],
               ["<<", ">>"], ["+", "-"], ["*", "/", "%"]]

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, op=None):
        tok = self.peek()
        if op is not None and tok != ("op", op):
            raise _Unknown("syntax")
        self.i += 1
        return tok

    def parse(self):
        node = self.ternary()
        if self.i != len(self.t):
            raise _Unknown("trailing tokens")
        return node

    def ternary(self):
        cond = self.binary(0)
        if self.peek() == ("op", "?"):
            self.take()
            a = self.ternary()
            self.take(":")
            b = self.ternary()
            return ("?", cond, a, b)
        return cond

    def binary(self, level):
        if level == len(self._BINARY):
            return self.unary()
        node = self.binary(level + 1)
        while self.peek()[0] == "op" and self.peek()[1] in self._BINARY[level]:
            op = self.take()[1]
            node = (op, node, self.binary(level + 1))
        return node

    def unary(self):
        kind, val = self.peek()
        if kind == "op" and val in ("!", "~", "-", "+"):
            self.take()
            return (val, self.unary())
        if kind == "op" and val == "(":
            self.take()
            node = self.ternary()
            self.take(")")
            return node
        if kind == "num":
            self.take()
            return ("n", int(val, 0))
        if kind == "id":
            self.take()
            if val == "defined":
                paren = self.peek() == ("op", "(")
                if paren:
                    self.take()
                name = self.take()
                if name[0] != "id":
                    raise _Unknown("defined")
                if paren:
                    self.take(")")
                return ("defined", name[1])
            if self.peek() == ("op", "("):
                return ("call", val)
            return ("id", val)
        raise _Unknown("syntax")


def _eval(node, macros: dict):
    k = node[0]
    if k == "n":
        return node[1]
    if k == "defined":
        return 1 if node[1] in macros or node[1] in _PREDEFINED else 0
    if k == "id":
        name = node[1]
        if name in _NVCC_MANAGED:
            raise _Unknown(name)
        if name in ("true", "false"):
            return 1 if name == "true" else 0
        if name in macros:
            v = macros[name]
        elif name in _PREDEFINED:
            v = _PREDEFINED[name]
        else:
            return 0
        if v is _OPAQUE:
            raise _Unknown(name)
        return v
    if k == "call":
        raise _Unknown(node[1])
    if k in ("!", "~", "-", "+") and len(node) == 2:
        v = _eval(node[1], macros)
        return {"!": int(not v), "~": ~v, "-": -v, "+": v}[k]
    if k == "?":
        return _eval(node[2] if _eval(node[1], macros) else node[3], macros)
    if k == "||":
        return int(bool(_eval(node[1], macros)) or bool(_eval(node[2], macros)))
    if k == "&&":
        return int(bool(_eval(node[1], macros)) and bool(_eval(node[2], macros)))
    a, b = _eval(node[1], macros), _eval(node[2], macros)
    try:
        return int({
            "|": lambda: a | b, "^": lambda: a ^ b, "&": lambda: a & b,
            "==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b, ">": lambda: a > b,
            "<=": lambda: a <= b, ">=": lambda: a >= b, "<<": lambda: a << b, ">>": lambda: a >> b,
            "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
            "/": lambda: a // b, "%": lambda: a % b,
        }[k]())
    except (ZeroDivisionError, ValueError):
        raise _Unknown("arithmetic")


def _idents(expr: str) -> set[str]:
    try:
        return {v for kind, v in _tokens(expr) if kind == "id" and v not in ("defined", "true", "false")}
    except _Unknown:
        return set()


def _condition(d: _Directive, macros: dict) -> bool:
    if d.kind == "ifdef":
        return d.arg.split()[0] in macros if d.arg.split() else False
    if d.kind == "ifndef":
        return d.arg.split()[0] not in macros if d.arg.split() else True
    return bool(_eval(_Parser(_tokens(d.arg)).parse(), macros))


def _define_value(arg: str):
    parts = arg.split(None, 1)
    if not parts:
        return None, 1
    name, rest = parts[0], (parts[1].strip() if len(parts) > 1 else "")
    if "(" in name:  # function-like macro: only its name matters
        return name.split("(")[0], _OPAQUE
    if not rest:
        return name, 1
    try:
        return name, int(rest.rstrip("uUlL"), 0)
    except ValueError:
        return name, _OPAQUE


def _active_arms(directives: list[_Directive], initial: dict) -> tuple[set[int], set[int]]:
    """Return (lines of the branches that are switched on, lines whose condition was unknown)."""
    macros = dict(initial)
    arms: set[int] = set()
    unknown: set[int] = set()
    stack: list[list[bool]] = []  # per open #if: [parent_active, taken, active]
    active = True
    for d in directives:
        if d.kind in ("if", "ifdef", "ifndef"):
            cond = False
            if active:
                try:
                    cond = _condition(d, macros)
                except _Unknown:
                    unknown.add(d.line)
                    cond = True
            stack.append([active, cond, cond])
            active = active and cond
            if active:
                arms.add(d.line)
        elif d.kind == "elif" and stack:
            f = stack[-1]
            cond = False
            if f[0] and not f[1]:
                try:
                    cond = _condition(d, macros)
                except _Unknown:
                    unknown.add(d.line)
                    cond = True
            f[2] = cond
            f[1] = f[1] or cond
            active = f[0] and cond
            if active:
                arms.add(d.line)
        elif d.kind == "else" and stack:
            f = stack[-1]
            f[2] = f[0] and not f[1]
            f[1] = True
            active = f[2]
            if active:
                arms.add(d.line)
        elif d.kind == "endif" and stack:
            active = stack.pop()[0]
        elif d.kind == "define" and active:
            name, value = _define_value(d.arg)
            if name:
                macros[name] = value
        elif d.kind == "undef" and active and d.arg.split():
            macros.pop(d.arg.split()[0], None)
    return arms, unknown


# ---- choosing variants ---------------------------------------------------------------


def defined_names(defines, flags) -> set[str]:
    """Macro names the user already fixed with -D (so they are not varied)."""
    names = {str(d).split("=", 1)[0] for d in defines}
    flags = list(flags)
    for i, f in enumerate(flags):
        if f.startswith("-D") and len(f) > 2:
            names.add(f[2:].split("=", 1)[0])
        elif f == "-D" and i + 1 < len(flags):
            names.add(flags[i + 1].split("=", 1)[0])
    return names


def plan_variants(text: str, fixed: set[str] = frozenset(), max_variants: int = DEFAULT_MAX_VARIANTS) -> Plan:
    """Pick a small set of -D choices that switches on every reachable branch."""
    dirs = _directives(text)
    universe = {d.line for d in dirs if d.kind in ("if", "ifdef", "ifndef", "elif", "else")}
    in_file = {_define_value(d.arg)[0] for d in dirs if d.kind in ("define", "undef") and d.arg.split()}
    in_file |= {d.arg.split()[0] for d in dirs if d.kind == "undef" and d.arg.split()}

    candidates: set[str] = set()
    for d in dirs:
        if d.kind in ("ifdef", "ifndef") and d.arg.split():
            candidates.add(d.arg.split()[0])
        elif d.kind in ("if", "elif"):
            candidates |= _idents(d.arg)
    candidates = sorted(c for c in candidates
                        if c not in fixed and c not in in_file and not c.startswith("__")
                        and c not in ("true", "false"))

    base = {n: 1 for n in fixed}  # user-fixed macros count as defined
    if len(candidates) <= _EXHAUSTIVE_LIMIT:
        subsets = [s for r in range(len(candidates) + 1) for s in itertools.combinations(candidates, r)]
    else:  # too many to try all: none, all, one on, one off
        subsets = [()] + [(c,) for c in candidates] + [tuple(candidates)] + \
                  [tuple(x for x in candidates if x != c) for c in candidates]

    seen: dict[frozenset, tuple[str, ...]] = {}
    unknown: set[int] = set()
    for s in subsets:
        arms, unk = _active_arms(dirs, {**base, **{n: 1 for n in s}})
        unknown |= unk
        seen.setdefault(frozenset(arms), s)  # first (fewest macros defined) wins

    chosen: list[tuple[str, ...]] = []
    covered: set[int] = set()
    options = sorted(seen.items(), key=lambda kv: (len(kv[1]), kv[1]))
    while True:
        best = max(options, key=lambda kv: len(kv[0] - covered), default=None)
        if best is None or not (best[0] - covered):
            break
        chosen.append(best[1])
        covered |= best[0]
    if not chosen:
        chosen = [()]

    chosen.sort(key=lambda s: (len(s), s))
    truncated = len(chosen) > max_variants
    chosen = chosen[:max_variants]
    variants = [Variant("+".join(s) if s else "default", s) for s in chosen]
    managed = {d.line for d in dirs if any(m in d.arg for m in _NVCC_MANAGED)}
    return Plan(variants, candidates, sorted(unknown - managed), truncated)


def manual_variants(table) -> list[Variant]:
    return [Variant(str(name), tuple(str(x) for x in defs)) for name, defs in table]


# ---- running them --------------------------------------------------------------------


def merge_results(results: list[tuple[Variant, CheckResult]], path: str) -> CheckResult:
    """One result for the file: a message found in every variant is shown plain; one found in
    only some is labelled with those variants."""
    names: dict[Diagnostic, list[str]] = {}
    for v, r in results:
        for d in r.diagnostics:
            lst = names.setdefault(d, [])
            if v.name not in lst:
                lst.append(v.name)
    merged = CheckResult(path=path, variants=[v.name for v, _ in results])
    for d, vs in names.items():
        merged.diagnostics.append(d if len(vs) == len(results) else dataclasses.replace(d, variant=", ".join(vs)))
    merged.returncode = max((r.returncode or 0 for _, r in results), default=0)
    merged.raw_output = "\n".join(f"--- variant {v.name} ---\n{r.raw_output}" for v, r in results)
    return merged


def variants_for(data: bytes, opts: CheckOptions) -> list[Variant]:
    """The variants to compile for this text under these options (empty means just one run)."""
    if opts.manual_variants:
        return manual_variants(opts.manual_variants)
    if opts.variants == "auto":
        text = data.decode("utf-8", errors="replace")
        return plan_variants(text, defined_names(opts.defines, opts.extra_flags), opts.max_variants).variants
    return []


async def check_async(data: bytes, path: str, opts: CheckOptions) -> CheckResult:
    """Check ``data``; with variants enabled, compile each variant separately and merge."""
    variants = variants_for(data, opts)
    if len(variants) <= 1:
        if variants and variants[0].defines:
            opts = dataclasses.replace(opts, defines=(*opts.defines, *variants[0].defines))
        return await check_source_async(data, path, opts)

    gate = asyncio.Semaphore(4)

    async def one(v: Variant):
        async with gate:
            o = dataclasses.replace(opts, defines=(*opts.defines, *v.defines))
            return v, await check_source_async(data, path, o)

    results = await asyncio.gather(*(one(v) for v in variants))
    return merge_results(list(results), str(path))
