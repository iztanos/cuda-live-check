import asyncio
import os
import time

import pytest

from cuda_live_check.compiler import CheckOptions, check_file, check_source_async
from conftest import SAMPLES


def test_async_matches_sync(fake_nvcc, fake_output):
    fake_output("edg_errors.txt")
    path = str(SAMPLES / "missing_semicolon.cu")
    sync = check_file(path, CheckOptions(nvcc=fake_nvcc))
    got = asyncio.run(check_source_async((SAMPLES / "missing_semicolon.cu").read_bytes(), path, CheckOptions(nvcc=fake_nvcc)))
    assert got.diagnostics == sync.diagnostics and got.returncode == sync.returncode


def test_cancelling_kills_nvcc(fake_nvcc, monkeypatch, tmp_path):
    pidfile = tmp_path / "pid"
    monkeypatch.setenv("FAKE_NVCC_SLEEP", "30")
    monkeypatch.setenv("FAKE_NVCC_PIDFILE", str(pidfile))

    async def go():
        t = asyncio.create_task(check_source_async(b"x", str(SAMPLES / "k.cu"), CheckOptions(nvcc=fake_nvcc)))
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text():
                break
            await asyncio.sleep(0.05)
        pid = int(pidfile.read_text())
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        return pid

    start = time.time()
    pid = asyncio.run(go())
    assert time.time() - start < 10
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_timeout_kills_and_reports(fake_nvcc, monkeypatch):
    monkeypatch.setenv("FAKE_NVCC_SLEEP", "30")
    r = asyncio.run(check_source_async(b"x", str(SAMPLES / "k.cu"), CheckOptions(nvcc=fake_nvcc, timeout=0.5)))
    assert not r.ok and "timed out" in r.diagnostics[0].message


def test_missing_binary_async(tmp_path):
    r = asyncio.run(check_source_async(b"x", "k.cu", CheckOptions(nvcc=tmp_path / "nope")))
    assert not r.ok and "could not run" in r.diagnostics[0].message
