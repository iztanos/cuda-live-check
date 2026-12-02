# cuda-live-check: project plan

## Purpose
Show `nvcc` errors in an editor while you type, including inside `#ifdef` variants.

## Scope
- **In:** compile errors and warnings, unsaved files, variant detection, command line and LSP.
- **Out:** logic errors, races, out-of-bounds access, bad launch sizes.

## Design
`editor → LSP server → core → nvcc → diagnostics`

Stack: Python 3.10+, `pygls`, `pytest`. Linux x86_64 and aarch64 first, Windows later. No GPU needed to compile.

## Safety
Never run the user's program automatically. Ask before running project build commands. No telemetry.

## Stages

| Stage | Work | Done when | State |
|---|---|---|---|
| 0 Setup | Repo, diagnostic format, samples | Empty tests run | done |
| 1 CLI | Compile, parse, `doctor` | Lines are correct | done (checked against a fake nvcc; real-nvcc tests skip without a toolkit) |
| 2 Variants | Config file, `compile_commands.json`, all variants | Each kernel checks separately | |
| 3 LSP | Unsaved buffers, delay, cancel, cache | No stale errors | done (tested over stdio with a fake nvcc; not yet in a real editor) |
| 4 Editors | Neovim, VS Code, setup notes | First error within 5 minutes | written, not yet tried in a real editor (VS Code extension tested against stand-ins) |
| 5 Release | Install, uninstall, CI, docs, license | Clean install works | |
| 6 Extras | clangd, lint rules, opt-in `compute-sanitizer` | Each can be disabled | |
