#!/usr/bin/env python3
"""A stand-in for nvcc used by the tests (no CUDA toolkit needed).

Behaviour is driven by environment variables:
  FAKE_NVCC_OUTPUT   file whose contents are printed to stderr; "{src}" is replaced
                     by the source path nvcc was given
  FAKE_NVCC_RC       exit status (default: 1 if the output contains "error", else 0)
  FAKE_NVCC_LOG      if set, the full argv and the source text are written there as JSON
  FAKE_NVCC_SLEEP    seconds to sleep before answering
  FAKE_NVCC_APPEND_LOG  if set, the source text (newlines -> spaces) is appended there, one line per run
  FAKE_NVCC_RULES    JSON list of {"define": NAME | "undefined": NAME, "line": N, "msg": TEXT}: print an
                     error at that line only when -D NAME is (or is not) among the arguments
  FAKE_NVCC_ARGS_LOG if set, each run's arguments are appended there as one JSON line
  FAKE_NVCC_PIDFILE  if set, this process's pid is written there before sleeping
"""
import json, os, sys, time

args = sys.argv[1:]
if "--version" in args:
    print("nvcc: NVIDIA (R) Cuda compiler driver")
    print("Cuda compilation tools, release 12.4, V12.4.131")
    sys.exit(0)

src = args[args.index("-c") + 1]
if os.environ.get("FAKE_NVCC_LOG"):
    with open(os.environ["FAKE_NVCC_LOG"], "w") as f:
        json.dump({"argv": args, "cwd": os.getcwd(), "text": open(src, errors="replace").read()}, f)
if os.environ.get("FAKE_NVCC_PIDFILE"):
    open(os.environ["FAKE_NVCC_PIDFILE"], "w").write(str(os.getpid()))
if os.environ.get("FAKE_NVCC_APPEND_LOG"):
    with open(os.environ["FAKE_NVCC_APPEND_LOG"], "a") as f:
        f.write(open(src, errors="replace").read().replace("\n", " ") + "\n")
time.sleep(float(os.environ.get("FAKE_NVCC_SLEEP", "0")))
out = ""
defs = set()
for i, a in enumerate(args):
    if a.startswith("-D") and len(a) > 2:
        defs.add(a[2:].split("=")[0])
    elif a == "-D" and i + 1 < len(args):
        defs.add(args[i + 1].split("=")[0])
if os.environ.get("FAKE_NVCC_ARGS_LOG"):
    with open(os.environ["FAKE_NVCC_ARGS_LOG"], "a") as f:
        f.write(json.dumps(args) + "\n")
for rule in json.loads(os.environ.get("FAKE_NVCC_RULES", "[]")):
    hit = rule["define"] in defs if "define" in rule else rule["undefined"] not in defs
    if hit:
        out += "%s(%d): error: %s\n" % (src, rule["line"], rule["msg"])
if os.environ.get("FAKE_NVCC_OUTPUT"):
    out = open(os.environ["FAKE_NVCC_OUTPUT"]).read().replace("{src}", src)
sys.stderr.write(out)
rc = os.environ.get("FAKE_NVCC_RC")
sys.exit(int(rc) if rc is not None else (1 if "error" in out else 0))
