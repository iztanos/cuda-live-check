import json
import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures"
SAMPLES = HERE.parent / "samples"


@pytest.fixture
def fake_nvcc(tmp_path, monkeypatch):
    """Path to an nvcc stand-in; also makes it the only nvcc visible to detection."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    exe = bindir / "nvcc"
    exe.write_text(f"#!{sys.executable}\n" + (HERE / "fake_nvcc.py").read_text().split("\n", 1)[1])
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CUDA_LIVE_CHECK_NVCC", str(exe))
    return exe


@pytest.fixture
def fake_output(monkeypatch):
    def _set(name: str):
        monkeypatch.setenv("FAKE_NVCC_OUTPUT", str(FIXTURES / name))
    return _set


@pytest.fixture
def fake_log(tmp_path, monkeypatch):
    log = tmp_path / "invocation.json"
    monkeypatch.setenv("FAKE_NVCC_LOG", str(log))
    return lambda: json.loads(log.read_text())


@pytest.fixture
def samples() -> Path:
    return SAMPLES


@pytest.fixture
def args_log(tmp_path, monkeypatch):
    """Every nvcc run's argument list, as a list of lists."""
    log = tmp_path / "args.log"
    monkeypatch.setenv("FAKE_NVCC_ARGS_LOG", str(log))
    return lambda: [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture
def rules(monkeypatch):
    def _set(*rs):
        monkeypatch.setenv("FAKE_NVCC_RULES", json.dumps(list(rs)))
    return _set
