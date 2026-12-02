# cuda-live-check

Show `nvcc` errors in an editor while you type, including inside `#ifdef` variants.

**Status: Stage 1 (CLI) of 6.** `check` and `doctor` work; variants, the LSP server and
editor plugins are not built yet. See [docs/PLAN.md](docs/PLAN.md).

## Install

```sh
pip install -e .          # Python 3.10+; no root needed, works in a venv or `--user`
cuda-live-check doctor    # checks nvcc, host compiler and a tiny test compile
```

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

## Limitations (so far)

* The nvcc output parser was written from the documented/known message formats and tested
  against hand-written fixtures. It has not yet been validated against real nvcc output from
  several toolkit versions; `tests/test_real_nvcc.py` runs automatically when nvcc is present.
* Linux only. Each run is a full `nvcc -c`, so it is as slow as nvcc is.
* One variant per run: pass `-D` yourself. Automatic `#if` variant detection is Stage 2.

## Development

```sh
pip install -e '.[dev]' && pytest
```
