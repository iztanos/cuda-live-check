# cuda-live-check

Show `nvcc` errors in an editor while you type, including inside `#ifdef` variants.

`check` and `doctor` work from the command line. See [docs/PLAN.md](docs/PLAN.md) for the plan.

## Install

Needs Python 3.10+ and a CUDA toolkit (`nvcc`) with a host compiler. No GPU and no root needed.

```sh
# from GitHub, in a virtual environment (the [lsp] extra adds the language server)
python -m venv ~/.venvs/cuda-live-check
~/.venvs/cuda-live-check/bin/pip install "cuda-live-check[lsp] @ git+https://github.com/iztanos/createCompiler.git@main"
~/.venvs/cuda-live-check/bin/cuda-live-check doctor

# or isolated, with the command on your PATH (needs pipx)
pipx install "cuda-live-check[lsp] @ git+https://github.com/iztanos/createCompiler.git@main"

# from a local clone, for development
pip install -e '.[dev]'
```

Leave out `[lsp]` for the command line only. Use `@some-branch` or a tag instead of `@main` to pick another version.
If the repository is private, pip needs your GitHub credentials (for example a token in `~/.netrc`).

Uninstall: `pip uninstall cuda-live-check` (or `pipx uninstall cuda-live-check`).

## Use

```sh
cuda-live-check check src/kernel.cu
cuda-live-check check -I include -D USE_FAST=1 src/kernel.cu -- -arch=sm_80 -ccbin /usr/bin/g++-12
cuda-live-check check --format json src/kernel.cu
cat buffer.cu | cuda-live-check check --stdin --stdin-filename src/kernel.cu   # unsaved text
```

Output is gcc-style (`file:line:col: severity: message [code]`) so editors' quickfix lists
understand it. Exit status: `0` no errors, `1` errors found, `2` could not run (e.g. no nvcc).
Flags after `--` go to `nvcc` unchanged.

How it works: your file's bytes are written to a private temp directory under the same name
(so line numbers are identical), the original directory is added with `-I`, and
`nvcc -c` is run on that copy. Your file is never modified, and nothing nvcc produces is
executed. No GPU is needed. No telemetry.

`nvcc` is found from `--nvcc`, `$CUDA_LIVE_CHECK_NVCC`, `$CUDA_HOME`/`$CUDA_PATH`, `PATH`, conda,
`/usr/local/cuda*`, `/opt/cuda*`, then `~/cuda*` (so SSH users without `sudo` are covered).

## Language server

```sh
cuda-live-check lsp          # needs the [lsp] extra; speaks LSP on stdin/stdout; point your editor at this command
```

While you type it checks your unsaved text, not the file on disk:

* waits until you stop typing (`delayMs`, default 500) and then runs one check
* kills the running `nvcc` when you type again, and never shows a result for older text
* answers repeated identical text from a cache instead of running `nvcc` again
* a save, or opening a file, checks immediately
* messages located in a header, or with no position (`ptxas`), appear on line 1 of your file as `[bad.h:3] ...`

Settings go in `initializationOptions` (or `workspace/didChangeConfiguration`):
`nvcc`, `includeDirs`, `defines`, `extraFlags`, `delayMs`, `timeoutS`.

Neovim (0.11+), untested in a real editor so far:

```lua
vim.lsp.config("cuda_live_check", {
  cmd = { "cuda-live-check", "lsp" },
  filetypes = { "cuda" },
  root_markers = { ".git" },
  init_options = { delayMs = 500, extraFlags = { "-arch=sm_80" } },
})
vim.lsp.enable("cuda_live_check")
```

## Limitations (so far)

* The nvcc output parser was written from the documented/known message formats and tested
  against hand-written fixtures. It has not yet been validated against real nvcc output from
  several toolkit versions; `tests/test_real_nvcc.py` runs automatically when nvcc is present.
* The server is tested end to end against a fake `nvcc` over stdio, not yet in a real editor.
* Columns assume ASCII text; with non-ASCII characters before the error, the underline can be off.
* Linux only. Each run is a full `nvcc -c`, so it is as slow as nvcc is.
* One variant per run: pass `-D` yourself. Automatic `#if` variant detection is not built yet.

## Development

```sh
pip install -e '.[dev]' && pytest
```
