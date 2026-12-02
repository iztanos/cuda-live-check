import pytest

EXPECTED = [
    "ok.cu", "missing_semicolon.cu", "unknown_type.cu", "header_error.cu", "bad.h",
    "ifdef_variants.cu", "dir with spaces/ok.cu",
]


@pytest.mark.parametrize("name", EXPECTED)
def test_sample_exists_and_is_not_empty(samples, name):
    assert (samples / name).read_text().strip()


def test_ifdef_sample_has_both_branches(samples):
    text = (samples / "ifdef_variants.cu").read_text()
    assert "#if defined(FAST)" in text and "#else" in text and "#endif" in text
