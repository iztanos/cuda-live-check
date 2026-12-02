import pytest

pytest.importorskip("pygls")

from cuda_live_check.server import CudaLiveCheckServer  # noqa: E402


def server_with(raw):
    s = CudaLiveCheckServer()
    s.apply_settings(raw)
    return s


def test_flat_settings_from_initialization_options():
    s = server_with({"delayMs": 250, "defines": ["FAST"]})
    assert s._delay() == 0.25 and s._list("defines") == ["FAST"]


def test_nested_settings_as_sent_by_vscode():
    s = server_with({"cudaLiveCheck": {"delayMs": 100, "extraFlags": ["-arch=sm_80"]}})
    assert s._delay() == 0.1 and s._list("extraFlags") == ["-arch=sm_80"]


@pytest.mark.parametrize("raw", [None, {}, "junk", 5, {"cudaLiveCheck": None}, {"cudaLiveCheck": "x"}])
def test_missing_or_bad_settings_use_defaults(raw):
    s = server_with(raw)
    assert s._delay() == 0.5 and s._list("includeDirs") == []


def test_bad_values_do_not_crash():
    s = server_with({"delayMs": "soon", "timeoutS": "never", "includeDirs": "not-a-list", "nvcc": ""})
    assert s._delay() == 0.5 and s._list("includeDirs") == []
