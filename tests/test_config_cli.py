import json
import os
import stat
import subprocess
import sys

from cuda_live_check import cli
from cuda_live_check.config import find_toolkit
from conftest import SAMPLES


def make_nvcc(root):
    (root / "bin").mkdir(parents=True)
    exe = root / "bin" / "nvcc"
    exe.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 11.8, V11.8.89'\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def test_explicit_path_wins_and_reports_version(tmp_path):
    exe = make_nvcc(tmp_path / "a")
    tk = find_toolkit(str(exe), env={"PATH": ""})
    assert tk.nvcc == exe and tk.version == "11.8.89" and tk.source == "--nvcc option"


def test_explicit_but_missing_does_not_fall_back(tmp_path):
    exe = make_nvcc(tmp_path / "a")
    assert find_toolkit(str(tmp_path / "nope"), env={"CUDA_HOME": str(tmp_path / "a")}) is None


def test_cuda_home_and_user_space_install(tmp_path):
    make_nvcc(tmp_path / "cuda-12.1")
    tk = find_toolkit(None, env={"PATH": "", "CUDA_HOME": str(tmp_path / "cuda-12.1")})
    assert tk and tk.source == "$CUDA_HOME"


def run(argv, capsys):
    code = cli.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_check_clean_exit_0(fake_nvcc, capsys):
    code, out, err = run(["check", str(SAMPLES / "ok.cu")], capsys)
    assert code == 0 and out == "" and "0 error(s)" in err


def test_check_errors_exit_1_text(fake_nvcc, fake_output, capsys):
    fake_output("edg_errors.txt")
    p = str(SAMPLES / "unknown_type.cu")
    code, out, _ = run(["check", p], capsys)
    assert code == 1
    assert f'{p}:9: error: identifier "Foo" is undefined' in out.splitlines()


def test_check_json(fake_nvcc, fake_output, capsys):
    fake_output("edg_errors.txt")
    code, out, _ = run(["check", "--format", "json", str(SAMPLES / "ok.cu")], capsys)
    data = json.loads(out)
    assert code == 1 and data["ok"] is False and data["nvcc_version"] == "12.4.131"
    assert data["files"][0]["diagnostics"][0]["line"] == 3


def test_passthrough_flags_after_double_dash(fake_nvcc, fake_log, capsys):
    run(["check", "-D", "FAST", str(SAMPLES / "ok.cu"), "--", "-arch=sm_80", "-ccbin", "/x/g++"], capsys)
    argv = fake_log()["argv"]
    assert "-arch=sm_80" in argv and "/x/g++" in argv and "FAST" in argv


def test_stdin_buffer(fake_nvcc, fake_log, capsys, monkeypatch):
    import io
    monkeypatch.setattr(sys, "stdin", type("S", (), {"buffer": io.BytesIO(b"unsaved text")})())
    code, _, _ = run(["check", "--stdin", "--stdin-filename", str(SAMPLES / "x.cu")], capsys)
    assert code == 0 and fake_log()["text"] == "unsaved text"


def test_usage_errors_exit_2(fake_nvcc, capsys):
    assert run(["check"], capsys)[0] == 2
    assert run(["check", "--stdin"], capsys)[0] == 2
    assert run(["check", str(SAMPLES / "nonexistent.cu")], capsys)[0] == 2


def test_missing_nvcc_exit_2(monkeypatch, capsys):
    monkeypatch.delenv("CUDA_LIVE_CHECK_NVCC", raising=False)
    monkeypatch.setattr(cli, "find_toolkit", lambda explicit=None: None)
    code, _, err = run(["check", str(SAMPLES / "ok.cu")], capsys)
    assert code == 2 and "nvcc not found" in err


def test_doctor(fake_nvcc, capsys):
    code, out, _ = run(["doctor"], capsys)
    assert "[ok  ] nvcc" in out and "12.4.131" in out
    assert "test compile" in out
    assert code == 0 or "FAIL" in out  # host compiler may be absent on some machines


def test_doctor_without_nvcc_fails(monkeypatch, capsys):
    from cuda_live_check import doctor
    monkeypatch.setattr(doctor, "find_toolkit", lambda explicit=None: None)
    code, out, _ = run(["doctor", "--format", "json"], capsys)
    assert code == 1
    assert any(c["name"] == "nvcc" and c["status"] == "fail" for c in json.loads(out))


def test_module_entry_point(fake_nvcc):
    p = subprocess.run([sys.executable, "-m", "cuda_live_check", "check", str(SAMPLES / "ok.cu")],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SAMPLES.parent / "src")})
    assert p.returncode == 0, p.stderr
