import shutil
import time

from cuda_live_check.compiler import CheckOptions, check_file, check_source
from conftest import SAMPLES


def opts(fake, **kw):
    return CheckOptions(nvcc=fake, **kw)


def test_clean_file_has_no_diagnostics(fake_nvcc):
    r = check_file(str(SAMPLES / "ok.cu"), opts(fake_nvcc))
    assert r.ok and r.diagnostics == [] and r.returncode == 0


def test_errors_are_mapped_back_to_the_original_path(fake_nvcc, fake_output):
    fake_output("edg_errors.txt")
    path = str(SAMPLES / "missing_semicolon.cu")
    r = check_file(path, opts(fake_nvcc))
    assert not r.ok
    assert {d.file for d in r.diagnostics} == {path}
    assert [d.line for d in r.diagnostics] == [3, 9, 12]
    assert "cuda-live-check-" not in r.raw_output  # no temp path leaks


def test_compiles_a_copy_with_identical_bytes_and_never_touches_the_original(fake_nvcc, fake_log, tmp_path):
    src = tmp_path / "w" / "k.cu"
    src.parent.mkdir()
    src.write_bytes(b"line1\r\nline2 \xff\n")
    before = src.read_bytes()
    check_file(str(src), opts(fake_nvcc))
    inv = fake_log()
    c = inv["argv"][inv["argv"].index("-c") + 1]
    assert c != str(src) and c.endswith("k.cu")
    assert src.read_bytes() == before
    assert not list(src.parent.glob("*.o"))
    assert not __import__("os").path.exists(c)  # temp dir cleaned up


def test_unsaved_buffer_is_what_gets_compiled(fake_nvcc, fake_log, tmp_path):
    f = tmp_path / "k.cu"
    f.write_text("on disk")
    check_source(b"in editor", str(f), opts(fake_nvcc))
    assert fake_log()["text"] == "in editor"
    assert f.read_text() == "on disk"


def test_path_with_spaces_and_include_dir(fake_nvcc, fake_log):
    path = SAMPLES / "dir with spaces" / "ok.cu"
    r = check_file(str(path), opts(fake_nvcc, include_dirs=["/inc dir"], defines=["FAST", "N=2"], extra_flags=["-O2"]))
    assert r.ok
    argv = fake_log()["argv"]
    assert argv[argv.index("-I") + 1] == str(path.parent)
    assert ["-I", "/inc dir"] == argv[argv.index("/inc dir") - 1: argv.index("/inc dir") + 1]
    assert "N=2" in argv and "-O2" in argv
    assert fake_log()["cwd"] == str(path.parent)


def test_unparseable_failure_is_never_reported_clean(fake_nvcc, monkeypatch):
    monkeypatch.setenv("FAKE_NVCC_RC", "3")
    r = check_file(str(SAMPLES / "ok.cu"), opts(fake_nvcc))
    assert not r.ok
    assert "status 3" in r.diagnostics[0].message


def test_warnings_alone_are_ok(fake_nvcc, fake_output):
    fake_output("warnings_only.txt")
    r = check_file(str(SAMPLES / "ok.cu"), opts(fake_nvcc))
    assert r.ok and r.returncode == 0
    assert [d.severity for d in r.diagnostics] == ["warning"]


def test_timeout(fake_nvcc, monkeypatch):
    monkeypatch.setenv("FAKE_NVCC_SLEEP", "5")
    t = time.time()
    r = check_file(str(SAMPLES / "ok.cu"), opts(fake_nvcc, timeout=0.5))
    assert time.time() - t < 4
    assert not r.ok and "timed out" in r.diagnostics[0].message


def test_missing_nvcc_binary(tmp_path):
    r = check_source(b"", "k.cu", CheckOptions(nvcc=tmp_path / "nope"))
    assert not r.ok and "could not run" in r.diagnostics[0].message
