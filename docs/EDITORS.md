# Setting up your editor

Goal: your first error on screen in about five minutes.

1. Install: `curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh`
2. Run `cuda-live-check doctor`. Fix anything marked `FAIL` (usually it just needs to know where `nvcc` is).
3. Add the setup for your editor below.
4. Open a `.cu` file and type something wrong, like `int x = 1` with no semicolon. An error should appear after you pause typing.

If nothing shows up, see "Nothing appears" at the bottom.

> **Status:** these setups are written to match each editor's documentation and the server was tested
> by talking to it directly with a stand-in for `nvcc`. They have **not** been tried in a real
> Neovim or VS Code yet. If a step doesn't work, please open an issue.

## Neovim (0.11 or newer)

Add to your `init.lua`:

```lua
vim.lsp.config("cuda_live_check", {
  cmd = { "cuda-live-check", "lsp" },
  filetypes = { "cuda" },
  root_markers = { ".git" },
  init_options = {
    delayMs = 500,                 -- wait this long after you stop typing
    extraFlags = { "-arch=sm_80" } -- your usual nvcc flags
  },
})
vim.lsp.enable("cuda_live_check")
```

This runs next to clangd or any other language server you already use. They don't conflict.
If `cuda-live-check` is not on Neovim's PATH, put the full path in `cmd`.

## VS Code

There is a small extension in [`editors/vscode`](../editors/vscode). It is not on the Marketplace yet,
so build and install it yourself (needs Node.js):

```sh
cd editors/vscode
npm install
npx @vscode/vsce package
code --install-extension cuda-live-check-0.1.0.vsix
```

Then open Settings and search for "cuda-live-check" to set the `nvcc` path, include folders,
defines and extra flags. The extension only starts `cuda-live-check lsp` and passes these settings on.

## Any other editor

Anything that can run a language server over standard input/output can use
`cuda-live-check lsp`. Point it at `.cu` and `.cuh` files. Settings go in the editor's
"initialization options" (or its settings message) using these names:

| Setting | Meaning | Default |
|---|---|---|
| `nvcc` | Path to `nvcc` | found automatically |
| `includeDirs` | Include folders (`-I`) | none |
| `defines` | Defines (`-D`), like `FAST` or `N=4` | none |
| `extraFlags` | Flags passed straight to `nvcc` | none |
| `delayMs` | Wait after typing stops, in milliseconds | 500 |
| `timeoutS` | Give up on `nvcc` after this many seconds | 120 |

## Nothing appears

* Run `cuda-live-check doctor`. If `nvcc` is missing, set the `nvcc` setting to its full path.
* Run `cuda-live-check check yourfile.cu` in a terminal. If that shows errors but the editor doesn't,
  the editor isn't starting the server: check its language server log.
* For a log from the server itself, start your editor with `CUDA_LIVE_CHECK_LOG=INFO` set.
* Errors inside a header file, or ones with no line number, appear on line 1 of your file.
