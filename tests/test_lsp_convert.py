import pytest

pytest.importorskip("lsprotocol")

from lsprotocol import types as t  # noqa: E402

from cuda_live_check.diagnostics import Diagnostic  # noqa: E402
from cuda_live_check.lsp_convert import to_lsp  # noqa: E402

TEXT = "int a;\n    foo(bar);\nint c;"
P = "/w/k.cu"


def one(d, text=TEXT):
    (r,) = to_lsp([d], P, text)
    return r


def pos(r):
    return (r.range.start.line, r.range.start.character, r.range.end.line, r.range.end.character)


def test_line_only_underlines_the_code_on_that_line():
    r = one(Diagnostic(P, 2, None, "error", "m"))
    assert pos(r) == (1, 4, 1, 13)
    assert r.severity == t.DiagnosticSeverity.Error and r.source == "nvcc"


def test_column_underlines_the_token():
    r = one(Diagnostic(P, 2, 5, "warning", "m", "-Wx", "gcc"))
    assert pos(r) == (1, 4, 1, 7)  # "foo"
    assert r.severity == t.DiagnosticSeverity.Warning and r.code == "-Wx" and r.source == "gcc"


def test_note_is_information():
    assert one(Diagnostic(P, 1, 1, "note", "m")).severity == t.DiagnosticSeverity.Information


def test_line_past_end_is_clamped_not_crashing():
    assert one(Diagnostic(P, 99, None, "error", "m")).range.start.line == 2
    assert one(Diagnostic(P, 1, 999, "error", "m")).range.start.character == 6


def test_header_and_positionless_messages_stay_visible_on_line_one():
    h = one(Diagnostic("/w/bad.h", 3, 1, "error", "oops", source="gcc"))
    assert h.range.start.line == 0 and h.message == "[bad.h:3] oops"
    p = one(Diagnostic(None, None, None, "error", "too much shared", source="ptxas"))
    assert p.range.start.line == 0 and p.message == "[ptxas] too much shared"


def test_empty_buffer():
    assert pos(one(Diagnostic(P, 1, None, "error", "m"), "")) == (0, 0, 0, 0)
