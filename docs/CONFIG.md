# Settings for your project

You can tell cuda-live-check how your project is built in two ways. Both are optional.

## 1. A settings file: `.cuda-live-check.toml`

Put it in your project folder (or any folder above your code). The nearest one wins.
Folders in it are relative to the file itself.

```toml
nvcc = "/usr/local/cuda-12.4/bin/nvcc"   # which nvcc to use (default: find it automatically)
include_dirs = ["include", "third_party/cub"]
defines = ["USE_FAST_PATH", "BLOCK=256"]
flags = ["-arch=sm_80", "--expt-relaxed-constexpr"]   # passed straight to nvcc
variants = "auto"        # check every #if / #ifdef version of your code (see below)
max_variants = 8         # most versions to check per file
timeout = 120            # give up on nvcc after this many seconds
compile_commands = "build/compile_commands.json"   # optional, see below
```

If the file has a mistake (a typo in a setting name, a wrong type), you get a clear error naming the
file, in the terminal and as a message at the top of your file in the editor. Nothing is silently ignored.

## 2. `compile_commands.json`

Many build tools (CMake with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, Bear, and others) write this file.
It lists the exact flags used for each source file. cuda-live-check finds it in your project
(or in `build/`) and reuses the flags that matter for errors: include folders, defines, `-std`,
`-arch`/`-gencode`, `-ccbin`, `-Xcompiler` and similar.

It only **reads** the file. It never runs anything from it, and it never runs your build.
A file that is not listed in it (such as a header) simply gets no extra flags.
Turn it off with `--no-compile-commands`.

## Which setting wins

From weakest to strongest: `compile_commands.json`, then `.cuda-live-check.toml`, then options you give
on the command line or in your editor. Lists (include folders, defines, flags) are added together.

## Checking every `#ifdef` version ("variants")

Code like this is really two programs, and one compile only sees one of them:

```cpp
#ifdef FAST
__global__ void k(float *p) { p[0] = 1.0f }   // missing ;  (only broken when FAST is on)
#else
__global__ void k(float *p) { p[0] = 2.0f; }
#endif
```

With `variants = "auto"` (or `--variants auto`) cuda-live-check reads your `#if`, `#ifdef`, `#ifndef`,
`#elif` and `#else` lines and picks the smallest set of `-D` choices that switches on every branch at
least once. It compiles each one separately and labels any message that only appears in some of them:

```text
k.cu:2: error: expected a ";" (only when: FAST)
```

See what it would check, without compiling anything:

```sh
cuda-live-check variants k.cu
```

Or name the versions yourself, which replaces the automatic choice:

```toml
[variants]
fast  = ["FAST"]
plain = []
double = ["USE_DOUBLE", "FAST"]
```

How it decides, and where it stops:

* Each macro is tried as "not defined" or "defined as 1". Conditions that need a real number
  (`#if BLOCK > 128`) can't be varied automatically; use named variants for those.
* Macros you already set with `-D` (on the command line, in the file, or in `compile_commands.json`),
  and macros the file defines itself, are not varied.
* Conditions it can't work out (`__has_include`, function-like macros) are listed by
  `cuda-live-check variants` and left alone.
* `__CUDA_ARCH__` is not varied. nvcc already checks both its host and device sides in one run.
* Each variant is a full nvcc run, so a file with 4 variants takes about 4 times the CPU
  (they run side by side, up to 4 at once). This is why variants are **off by default**.

## In your editor

The editor setting names are `variants` (`"off"` or `"auto"`), `maxVariants`, `nvcc`, `includeDirs`,
`defines`, `extraFlags`, `delayMs` and `timeoutS`. The settings file and `compile_commands.json` are read
for each file as you work, so you rarely need editor settings at all.
When you save a file, every open CUDA file is checked again, because the saved file might be a header
the others include.
