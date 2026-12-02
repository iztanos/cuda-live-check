import cuda_live_check
from cuda_live_check.diagnostics import Diagnostic


def test_package_imports():
    assert cuda_live_check.__version__


def test_format_is_gcc_style():
    assert Diagnostic("a.cu", 3, 5, "error", "boom", "X1").format() == "a.cu:3:5: error: boom [X1]"


def test_format_without_column_or_code():
    assert Diagnostic("a.cu", 3, None, "warning", "w").format() == "a.cu:3: warning: w"


def test_format_without_position():
    assert Diagnostic(None, None, None, "error", "e", source="ptxas").format() == "<nvcc>: error: e"


def test_to_dict_has_every_field():
    d = Diagnostic("a.cu", 1, 2, "note", "m", "c", "gcc").to_dict()
    assert d == {"file": "a.cu", "line": 1, "column": 2, "severity": "note",
                 "message": "m", "code": "c", "source": "gcc", "variant": None}


def test_variant_is_shown_when_set():
    d = Diagnostic("a.cu", 3, None, "error", "boom", variant="FAST")
    assert d.format() == "a.cu:3: error: boom (only when: FAST)"
