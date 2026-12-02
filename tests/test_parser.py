from cuda_live_check.diagnostics import Diagnostic
from cuda_live_check.parser import parse_nvcc_output

from conftest import FIXTURES


def load(name, src="/w/k.cu"):
    return parse_nvcc_output((FIXTURES / name).read_text().replace("{src}", src))


def test_edg_errors_lines_and_dedup():
    d = load("edg_errors.txt")
    assert [(x.line, x.severity, x.message) for x in d] == [
        (3, "error", 'expected a ";"'),
        (9, "error", 'identifier "Foo" is undefined'),  # reported twice by nvcc, kept once
        (12, "warning", 'variable "unused" was declared but never referenced'),
    ]
    assert d[2].code == "#177-D"
    assert all(x.file == "/w/k.cu" and x.column is None and x.source == "cudafe" for x in d)


def test_summary_line_is_not_a_diagnostic():
    assert all("detected in the compilation" not in x.message for x in load("edg_errors.txt"))


def test_gcc_errors_columns_flags_and_header_file():
    d = load("gcc_errors.txt")
    assert d[0] == Diagnostic("/work/bad.h", 1, 31, "error", "expected ';' before '}' token", None, "gcc")
    assert d[1] == Diagnostic("/w/k.cu", 7, 9, "warning", "unused variable 'y'", "-Wunused-variable", "gcc")
    assert (d[2].line, d[2].column, d[2].severity) == (8, 3, "note")
    assert len(d) == 3  # include chains, source excerpts and carets are skipped


def test_tool_messages_have_no_position():
    d = load("tools.txt")
    assert [(x.source, x.severity) for x in d] == [
        ("nvcc", "warning"), ("ptxas", "error"), ("ptxas", "error"), ("nvcc", "error"), ("nvlink", "error"),
    ]
    assert all(x.file is None and x.line is None for x in d)
    assert d[1].message.startswith("Entry function")


def test_msvc_with_drive_letter_and_spaces():
    d = load("msvc.txt")
    assert d == [Diagnostic(r"C:\Users\me\my proj\k.cu", 12, None, "error", "'x': undeclared identifier", "C2065", "msvc")]


def test_empty_and_noise():
    assert parse_nvcc_output("") == []
    assert parse_nvcc_output("k.cu\n  some indented text\nrandom words: here\n") == []


def test_format_is_gcc_style():
    d = Diagnostic("a.cu", 3, 5, "error", "boom", "X1")
    assert d.format() == "a.cu:3:5: error: boom [X1]"
    assert Diagnostic(None, None, None, "warning", "w").format() == "<nvcc>: warning: w"
