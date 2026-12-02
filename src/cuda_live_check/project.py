"""Per-project settings: a ``.cuda-live-check.toml`` file and ``compile_commands.json``.

``compile_commands.json`` is only *read* for the flags it lists. No build command from it
(or from a Makefile or CMake) is ever run.

Precedence, lowest to highest: compile_commands.json, the config file, then command-line
options or editor settings. List settings are joined; for the rest, the higher one wins.
"""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .compiler import CheckOptions

CONFIG_NAME = ".cuda-live-check.toml"
_KNOWN = {"nvcc", "include_dirs", "defines", "flags", "variants", "max_variants", "compile_commands", "timeout"}


class OptionsError(Exception):
    """A problem with the user's settings, worded to be shown to them as-is."""


@dataclass
class ProjectConfig:
    path: Optional[Path] = None
    nvcc: Optional[str] = None
    include_dirs: list[str] = field(default_factory=list)
    defines: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    variants: str = ""  # "", "off" or "auto"
    manual_variants: tuple = ()  # ((name, (defines...)), ...)
    max_variants: Optional[int] = None
    compile_commands: Optional[Path] = None
    timeout: Optional[float] = None


def find_config(start: Path) -> Optional[Path]:
    """Nearest ``.cuda-live-check.toml`` in ``start`` or any parent folder."""
    d = start if start.is_dir() else start.parent
    for folder in (d, *d.parents):
        candidate = folder / CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def _str_list(cfg: dict, key: str, where: Path) -> list[str]:
    v = cfg.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, (str, int)) for x in v):
        raise OptionsError(f"{where}: '{key}' must be a list of strings")
    return [str(x) for x in v]


def load_config(path: Path) -> ProjectConfig:
    try:
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise OptionsError(f"cannot read {path}: {e}") from e
    except tomllib.TOMLDecodeError as e:
        raise OptionsError(f"{path} is not valid TOML: {e}") from e
    unknown = sorted(set(cfg) - _KNOWN)
    if unknown:
        raise OptionsError(f"{path}: unknown setting(s): {', '.join(unknown)}")

    base = path.parent
    out = ProjectConfig(path=path)
    if "nvcc" in cfg:
        if not isinstance(cfg["nvcc"], str):
            raise OptionsError(f"{path}: 'nvcc' must be a string")
        out.nvcc = str((base / cfg["nvcc"]) if not os.path.isabs(cfg["nvcc"]) and os.sep in cfg["nvcc"] else cfg["nvcc"])
    out.include_dirs = [str(base / d) if not os.path.isabs(d) else d for d in _str_list(cfg, "include_dirs", path)]
    out.defines = _str_list(cfg, "defines", path)
    out.flags = _str_list(cfg, "flags", path)

    v = cfg.get("variants", "")
    if isinstance(v, str):
        if v not in ("", "off", "auto"):
            raise OptionsError(f"{path}: 'variants' must be \"off\", \"auto\", or a table of named variants")
        out.variants = v
    elif isinstance(v, dict):
        named = []
        for name, defs in v.items():
            if not isinstance(defs, list) or not all(isinstance(x, (str, int)) for x in defs):
                raise OptionsError(f"{path}: variant '{name}' must be a list of defines")
            named.append((name, tuple(str(x) for x in defs)))
        out.manual_variants = tuple(named)
    else:
        raise OptionsError(f"{path}: 'variants' must be \"off\", \"auto\", or a table of named variants")

    if "max_variants" in cfg:
        if not isinstance(cfg["max_variants"], int) or cfg["max_variants"] < 1:
            raise OptionsError(f"{path}: 'max_variants' must be a whole number, 1 or more")
        out.max_variants = cfg["max_variants"]
    if "timeout" in cfg:
        if not isinstance(cfg["timeout"], (int, float)) or cfg["timeout"] <= 0:
            raise OptionsError(f"{path}: 'timeout' must be a number of seconds")
        out.timeout = float(cfg["timeout"])
    if "compile_commands" in cfg:
        if not isinstance(cfg["compile_commands"], str):
            raise OptionsError(f"{path}: 'compile_commands' must be a path")
        out.compile_commands = base / cfg["compile_commands"]
    return out


# ---- compile_commands.json -----------------------------------------------------------

_TAKES_VALUE = {"-I", "-isystem", "-iquote", "-D", "-U", "-include", "-arch", "-ccbin", "-Xcompiler",
                "-gencode", "--generate-code", "-std", "--std", "-Xptxas", "-Xnvlink"}
_PATH_FLAGS = {"-I", "-isystem", "-iquote", "-include"}
_JOINED = ("-I", "-isystem", "-iquote", "-D", "-U", "-std=", "--std=", "-arch=", "-gencode=",
           "--generate-code=", "-ccbin=", "--compiler-bindir=", "-Xcompiler=", "--expt-", "-rdc=",
           "--relocatable-device-code=", "-use_fast_math", "--use_fast_math", "--extended-lambda")
_CACHE: dict[tuple[str, float], list] = {}


def _absolute(value: str, directory: Path) -> str:
    return value if os.path.isabs(value) else str(directory / value)


def _relevant_flags(tokens: Sequence[str], directory: Path) -> list[str]:
    """Keep only the flags that change what the compiler *accepts* (includes, defines, standard,
    architecture), not output, dependency or optimisation flags. Relative paths become absolute."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _TAKES_VALUE and i + 1 < len(tokens):
            v = tokens[i + 1]
            out += [t, _absolute(v, directory) if t in _PATH_FLAGS else v]
            i += 2
            continue
        if any(t.startswith(p) for p in _JOINED) and t not in _TAKES_VALUE:
            for p in ("-isystem", "-iquote", "-I"):
                if t.startswith(p) and len(t) > len(p):
                    t = p + _absolute(t[len(p):], directory)
                    break
            out.append(t)
        i += 1
    return out


def _load_entries(path: Path) -> list:
    key = (str(path), path.stat().st_mtime)
    if key not in _CACHE:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise OptionsError(f"cannot read {path}: {e}") from e
        if not isinstance(data, list):
            raise OptionsError(f"{path} is not a compile_commands.json list")
        _CACHE.clear()
        _CACHE[key] = data
    return _CACHE[key]


def find_compile_commands(source: Path, config: ProjectConfig) -> Optional[Path]:
    if config.compile_commands is not None:
        if not config.compile_commands.is_file():
            raise OptionsError(f"{config.path}: compile_commands file not found: {config.compile_commands}")
        return config.compile_commands
    start = source.parent
    for folder in (start, *list(start.parents)[:5]):
        for rel in ("compile_commands.json", "build/compile_commands.json"):
            if (folder / rel).is_file():
                return folder / rel
    return None


def flags_from_compile_commands(cc_path: Path, source: Path) -> list[str]:
    """Flags the project's build uses for ``source``; empty if it is not listed."""
    target = source.resolve()
    for entry in _load_entries(cc_path):
        if not isinstance(entry, dict) or "file" not in entry:
            continue
        directory = Path(entry.get("directory", cc_path.parent))
        if (directory / entry["file"]).resolve() != target:
            continue
        if "arguments" in entry:
            tokens = [str(a) for a in entry["arguments"]]
        else:
            try:
                tokens = shlex.split(entry.get("command", ""))
            except ValueError as e:
                raise OptionsError(f"{cc_path}: cannot read the command for {source.name}: {e}") from e
        return _relevant_flags(tokens[1:], directory)
    return []


# ---- putting it together -------------------------------------------------------------


def load_for(source: str) -> ProjectConfig:
    """The config that applies to ``source`` (an empty one if there is no config file)."""
    cfg_path = find_config(Path(source).absolute())
    return load_config(cfg_path) if cfg_path else ProjectConfig()


def build_options(
    source: str,
    nvcc: Path,
    config: ProjectConfig,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    variants: Optional[str] = None,
    max_variants: Optional[int] = None,
    timeout: Optional[float] = None,
    use_compile_commands: bool = True,
) -> CheckOptions:
    src = Path(source).absolute()
    cc_flags: list[str] = []
    if use_compile_commands:
        cc = find_compile_commands(src, config)
        if cc is not None:
            cc_flags = flags_from_compile_commands(cc, src)
    mode = variants if variants is not None else (config.variants or "off")
    if mode not in ("off", "auto"):
        raise OptionsError(f"variants must be \"off\" or \"auto\", not {mode!r}")
    return CheckOptions(
        nvcc=nvcc,
        include_dirs=[*config.include_dirs, *include_dirs],
        defines=[*config.defines, *defines],
        extra_flags=[*cc_flags, *config.flags, *extra_flags],
        timeout=timeout if timeout is not None else (config.timeout or 120.0),
        variants=mode,
        manual_variants=config.manual_variants,
        max_variants=max_variants if max_variants is not None else (config.max_variants or 8),
    )
