# cuda-live-check

See CUDA compiler errors in your editor while you type, before you build.

It runs `nvcc` on a temporary copy of your file, so it also checks text you haven't saved.
Your files are never changed, and your program is never run. You don't need a graphics card.

## Install

You need the NVIDIA CUDA Toolkit (it provides `nvcc`; check with `nvcc --version`). Linux only for now.
No `sudo` needed. Everything goes in your home folder.

```sh
curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh
```

Then check that your setup works:

```sh
cuda-live-check doctor
```

**Other ways to install**

```sh
uv tool install "cuda-live-check[lsp] @ git+https://github.com/iztanos/cuda-live-check"
# or
pipx install "cuda-live-check[lsp] @ git+https://github.com/iztanos/cuda-live-check"
```

**Update:** run the install command again.

**Remove:** `curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh -s -- --uninstall`

## Check a file

```sh
cuda-live-check check kernel.cu
```

```text
kernel.cu:3: error: expected a ";"
kernel.cu:9: error: identifier "Foo" is undefined
2 error(s), 0 warning(s) in 1 file(s)
```

Add your usual compiler settings like this: `-I` for include folders, `-D` for defines, and
anything after `--` goes straight to `nvcc`.

```sh
cuda-live-check check -I include -D USE_FAST=1 kernel.cu -- -arch=sm_80
```

Code inside `#ifdef` blocks is only checked for the choices you pass. To check every version of it, add
`--variants auto`. See [docs/CONFIG.md](docs/CONFIG.md) for that and for a project settings file
(`.cuda-live-check.toml`), which can also reuse your build's `compile_commands.json`.

The command exits with `0` when there are no errors and `1` when there are, so scripts can use it.
`--format json` gives output for other programs to read.

## Show errors in your editor

Editors that support language servers (Neovim, VS Code and others) can run `cuda-live-check lsp`.
It waits until you stop typing, checks, and shows the errors on the right lines. If you keep typing,
it stops the old check and starts a new one, so you never see errors for text you already changed.

Neovim 0.11 or newer:

```lua
vim.lsp.config("cuda_live_check", {
  cmd = { "cuda-live-check", "lsp" },
  filetypes = { "cuda" },
  root_markers = { ".git" },
  init_options = { delayMs = 500, extraFlags = { "-arch=sm_80" } },
})
vim.lsp.enable("cuda_live_check")
```

Settings you can give the editor: `nvcc` (path to use), `includeDirs`, `defines`, `extraFlags`,
`variants` (`"off"` or `"auto"`), `maxVariants`, `delayMs` (wait before checking, default 500) and `timeoutS` (give up on `nvcc` after this long).

If an error is inside a header file, or has no line number, it shows on line 1 of your file with
the header name in front.

## Good to know

* **Linux only** for now (x86_64 and aarch64).
* **Not tried in a real editor yet.** The editor part was tested with a stand-in for `nvcc`, and
  the command line was tested the same way. It still needs testing with several real CUDA versions.
  If a line number looks wrong, please open an issue.
* **It is as slow as `nvcc`.** Each check runs the real compiler.
* **`#ifdef` versions are off by default.** `--variants auto` checks every version, but each one is a
  full compile, so it is slower. Numeric conditions like `#if N > 2` need named variants.
* **It finds only compile errors and warnings.** It does not find bugs that show up when the
  program runs.
* **Privacy:** nothing is sent anywhere.

`cuda-live-check doctor` tells you what is missing if something doesn't work.

## For developers

```sh
git clone https://github.com/iztanos/cuda-live-check
cd cuda-live-check
pip install -e '.[dev]'
pytest
```

The plan and progress are in [docs/PLAN.md](docs/PLAN.md).
