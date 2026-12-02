# cuda-live-check

Show `nvcc` errors in an editor while you type, including inside `#ifdef` variants.

**Status: Stage 0 (setup) of 6.** This repository currently holds the project skeleton, the
diagnostic format and sample files. There is no command to run yet; the CLI is Stage 1.
See [docs/PLAN.md](docs/PLAN.md) for the plan and stages.

## Layout

| Path | Contents |
|---|---|
| `src/cuda_live_check/diagnostics.py` | The `Diagnostic` record every later part produces and consumes |
| `samples/` | Small `.cu` files: a clean one, a missing semicolon, an unknown type, a header error, `#ifdef` variants, a path with spaces |
| `tests/` | pytest suite |

## Development

```sh
pip install -e '.[dev]'   # Python 3.10+
pytest
```
