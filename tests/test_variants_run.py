import asyncio

import pytest

from cuda_live_check.compiler import CheckOptions
from cuda_live_check.variants import check_async

SRC = b"""#ifdef FAST
__global__ void k(float *p) { p[0] = 1.0f }
#else
__global__ void k(float *p) { p[0] = 2.0f; }
#endif
int always;
"""
FAST_ERR = {"define": "FAST", "line": 2, "msg": 'expected a ";"'}


def run(data, opts, path="/w/k.cu"):
    return asyncio.run(check_async(data, path, opts))


def runs(args_log):
    return [" ".join(a) for a in args_log()]


def test_error_in_one_variant_is_labelled_with_it(fake_nvcc, rules, args_log):
    rules(FAST_ERR)
    r = run(SRC, CheckOptions(nvcc=fake_nvcc, variants="auto"))
    assert not r.ok and r.variants == ["default", "FAST"]
    (d,) = r.diagnostics
    assert (d.line, d.variant) == (2, "FAST")
    assert len(args_log()) == 2


def test_without_variants_the_default_build_misses_the_error(fake_nvcc, rules, args_log):
    rules(FAST_ERR)
    r = run(SRC, CheckOptions(nvcc=fake_nvcc, variants="off"))
    assert r.ok and len(args_log()) == 1  # exactly why variants exist


def test_error_in_every_variant_is_shown_once_without_a_label(fake_nvcc, rules):
    rules({"undefined": "NEVER_DEFINED", "line": 6, "msg": "bad"})
    (d,) = run(SRC, CheckOptions(nvcc=fake_nvcc, variants="auto")).diagnostics
    assert d.variant is None


def test_each_variant_gets_its_own_defines(fake_nvcc, args_log):
    run(SRC, CheckOptions(nvcc=fake_nvcc, variants="auto", defines=["N=2"]))
    a = args_log()
    assert all("N=2" in x for x in a)
    assert sorted("FAST" in x for x in a) == [False, True]


def test_user_defined_macros_are_not_varied(fake_nvcc, args_log):
    r = run(SRC, CheckOptions(nvcc=fake_nvcc, variants="auto", defines=["FAST"]))
    assert r.variants == [] and len(args_log()) == 1  # FAST is always on, so there is only one program


def test_file_without_conditions_runs_once_and_has_no_labels(fake_nvcc, rules, args_log):
    rules({"undefined": "X", "line": 1, "msg": "bad"})
    r = run(b"int x;\n", CheckOptions(nvcc=fake_nvcc, variants="auto"))
    assert len(args_log()) == 1 and r.diagnostics[0].variant is None


def test_single_needed_variant_still_defines_its_macros(fake_nvcc, rules, args_log):
    # "#ifdef A ... #endif" only needs the A variant, and it must actually be compiled with -D A
    r = run(b"#ifdef A\nint x\n#endif\n", CheckOptions(nvcc=fake_nvcc, variants="auto"))
    (a,) = args_log()
    assert a[a.index("-D") + 1] == "A"


def test_manual_variants_from_config(fake_nvcc, rules, args_log):
    rules(FAST_ERR)
    opts = CheckOptions(nvcc=fake_nvcc, manual_variants=(("plain", ()), ("quick", ("FAST",))))
    r = run(SRC, opts)
    assert r.variants == ["plain", "quick"] and r.diagnostics[0].variant == "quick"


def test_a_new_edit_cancels_every_variant_run(fake_nvcc, monkeypatch, tmp_path):
    import os, time
    monkeypatch.setenv("FAKE_NVCC_SLEEP", "30")
    pidfile = tmp_path / "pid"
    monkeypatch.setenv("FAKE_NVCC_PIDFILE", str(pidfile))

    async def go():
        t = asyncio.create_task(check_async(SRC, "/w/k.cu", CheckOptions(nvcc=fake_nvcc, variants="auto")))
        await asyncio.sleep(1.0)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    t0 = time.time()
    asyncio.run(go())
    assert time.time() - t0 < 8  # not 30 seconds: the runs were killed
    # the last pid written belongs to a variant run that must be gone
    try:
        os.kill(int(pidfile.read_text()), 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive
