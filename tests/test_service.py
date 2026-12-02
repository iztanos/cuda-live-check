import asyncio

from cuda_live_check.compiler import CheckOptions, CheckResult
from cuda_live_check.diagnostics import Diagnostic
from cuda_live_check.service import CheckService

OPTS = CheckOptions(nvcc="nvcc")


class Harness:
    """A service with a fake checker that records what it was asked and what was published."""

    def __init__(self, delay=0.05, check_time=0.0, opts=OPTS, **kw):
        self.calls, self.cancelled, self.published = [], [], []
        self.check_time = check_time

        async def checker(data, path, o):
            text = data.decode()
            self.calls.append(text)
            try:
                await asyncio.sleep(self.check_time)
            except asyncio.CancelledError:
                self.cancelled.append(text)
                raise
            return CheckResult(path, [Diagnostic(path, 1, None, "error", f"err for {text!r}")])

        async def publish(uri, version, path, diags):
            self.published.append((uri, version, [d.message for d in diags]))

        self.svc = CheckService(lambda path: opts, publish, lambda: delay, checker, **kw)

    async def settle(self, t=0.3):
        await asyncio.sleep(t)


def run(coro):
    return asyncio.run(coro)


def test_burst_of_edits_runs_one_check_on_the_last_text():
    async def go():
        h = Harness(delay=0.1)
        for i, t in enumerate(["a", "ab", "abc", "abcd"], 1):
            h.svc.update("u", "/x/k.cu", i, t)
            await asyncio.sleep(0.02)
        await h.settle()
        assert h.calls == ["abcd"]
        assert h.published == [("u", 4, ["err for 'abcd'"])]
    run(go())


def test_new_edit_cancels_the_running_check_and_its_result_is_dropped():
    async def go():
        h = Harness(delay=0.0, check_time=0.3)
        h.svc.update("u", "/x/k.cu", 1, "old")
        await asyncio.sleep(0.05)  # "old" is now running
        h.svc.update("u", "/x/k.cu", 2, "new")
        await h.settle(0.6)
        assert h.cancelled == ["old"]
        assert h.published == [("u", 2, ["err for 'new'"])]  # never a result for "old"
    run(go())


def test_identical_text_is_served_from_cache():
    async def go():
        h = Harness(delay=0.0)
        h.svc.update("u", "/x/k.cu", 1, "same")
        await h.settle(0.1)
        h.svc.update("u", "/x/k.cu", 2, "same", immediate=True)  # e.g. a save
        await h.settle(0.1)
        assert h.calls == ["same"]
        assert [p[1] for p in h.published] == [1, 2]
        h.svc.forget_cache()
        h.svc.update("u", "/x/k.cu", 3, "same")
        await h.settle(0.1)
        assert h.calls == ["same", "same"]
    run(go())


def test_cache_is_keyed_on_path_and_flags():
    async def go():
        h = Harness(delay=0.0)
        h.svc.update("a", "/x/a.cu", 1, "t")
        h.svc.update("b", "/y/b.cu", 1, "t")
        await h.settle(0.1)
        assert h.calls == ["t", "t"]
    run(go())


def test_cache_is_bounded():
    async def go():
        h = Harness(delay=0.0, cache_size=2)
        for i in range(5):
            h.svc.update("u", "/x/k.cu", i, f"t{i}", immediate=True)
            await h.settle(0.05)
        assert len(h.svc._cache) == 2
    run(go())


def test_immediate_skips_the_delay():
    async def go():
        h = Harness(delay=5.0)
        h.svc.update("u", "/x/k.cu", 1, "t", immediate=True)
        await h.settle(0.1)
        assert h.published
    run(go())


def test_close_cancels_work_and_clears_diagnostics():
    async def go():
        h = Harness(delay=0.0, check_time=1.0)
        h.svc.update("u", "/x/k.cu", 1, "t")
        await asyncio.sleep(0.05)
        await h.svc.close("u")
        assert h.cancelled == ["t"]
        assert h.published == [("u", -1, [])]
        await h.settle(0.2)
        assert len(h.published) == 1  # nothing arrives after close
    run(go())


def test_missing_nvcc_is_reported_as_a_diagnostic():
    async def go():
        h = Harness(delay=0.0, opts=None)
        h.svc.update("u", "/x/k.cu", 1, "t")
        await h.settle(0.1)
        assert h.calls == [] and "nvcc not found" in h.published[0][2][0]
    run(go())


def test_checker_exception_does_not_kill_the_service():
    async def go():
        h = Harness(delay=0.0)
        boom = {"on": True}
        orig = h.svc._checker

        async def flaky(data, path, o):
            if boom["on"]:
                boom["on"] = False
                raise RuntimeError("bug")
            return await orig(data, path, o)

        h.svc._checker = flaky
        h.svc.update("u", "/x/k.cu", 1, "a")
        await h.settle(0.1)
        h.svc.update("u", "/x/k.cu", 2, "b")
        await h.settle(0.1)
        assert [p[1] for p in h.published] == [2]
    run(go())


def test_documents_are_independent():
    async def go():
        h = Harness(delay=0.0)
        h.svc.update("a", "/x/a.cu", 1, "A")
        h.svc.update("b", "/x/b.cu", 1, "B")
        await h.settle(0.1)
        assert sorted(p[0] for p in h.published) == ["a", "b"]
    run(go())


def test_broken_settings_are_shown_as_a_diagnostic_not_silence():
    from cuda_live_check.project import OptionsError

    async def go():
        h = Harness(delay=0.0)

        def bad(path):
            raise OptionsError("/w/.cuda-live-check.toml: 'defines' must be a list of strings")

        h.svc._options = bad
        h.svc.update("u", "/w/k.cu", 1, "t")
        await h.settle(0.1)
        assert h.calls == []
        assert h.published[0][2] == ["cuda-live-check settings: /w/.cuda-live-check.toml: 'defines' must be a list of strings"]
    run(go())


def test_options_are_asked_for_per_file():
    async def go():
        h = Harness(delay=0.0)
        seen = []
        h.svc._options = lambda path: seen.append(path) or OPTS
        h.svc.update("a", "/x/a.cu", 1, "t")
        h.svc.update("b", "/y/b.cu", 1, "t")
        await h.settle(0.1)
        assert sorted(seen) == ["/x/a.cu", "/y/b.cu"]
    run(go())


def test_recheck_all_ignores_the_cache_and_rechecks_every_open_file():
    async def go():
        h = Harness(delay=0.0)
        h.svc.update("a", "/x/a.cu", 1, "A")
        h.svc.update("b", "/x/b.cu", 1, "B")
        await h.settle(0.1)
        assert sorted(h.calls) == ["A", "B"]
        h.svc.recheck_all({"a": ("/x/a.cu", 1, "A"), "b": ("/x/b.cu", 1, "B")}, immediate_uri="a")
        await h.settle(0.1)
        assert sorted(h.calls) == ["A", "A", "B", "B"]  # same text, but a header may have changed
    run(go())
