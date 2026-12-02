"""Run the samples through a real nvcc. Skipped when no toolkit is installed."""
import pytest

from cuda_live_check.compiler import CheckOptions, check_file
from cuda_live_check.config import find_toolkit
from conftest import SAMPLES

tk = find_toolkit()
pytestmark = pytest.mark.skipif(tk is None, reason="no nvcc installed")


def run(name, **kw):
    return check_file(str(SAMPLES / name), CheckOptions(nvcc=tk.nvcc, **kw))


def errors(r):
    return [d for d in r.diagnostics if d.severity == "error"]


def test_ok_sample_is_clean():
    assert errors(run("ok.cu")) == []


def test_missing_semicolon_is_on_line_2_or_3():
    e = errors(run("missing_semicolon.cu"))
    assert e and all(d.line in (2, 3) for d in e if d.file.endswith("missing_semicolon.cu"))


def test_unknown_type_is_on_line_1():
    assert any(d.line == 1 for d in errors(run("unknown_type.cu")))


def test_header_error_points_into_the_header():
    assert any(d.file.endswith("bad.h") and d.line == 1 for d in errors(run("header_error.cu")))


def test_ifdef_branch_only_fails_when_selected():
    assert errors(run("ifdef_variants.cu")) == []
    assert errors(run("ifdef_variants.cu", defines=["FAST"]))
