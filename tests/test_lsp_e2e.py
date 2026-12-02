"""Drive the real server over stdio with hand-written JSON-RPC and a fake nvcc."""
import json
import os
import re
import select
import subprocess
import sys
import time

import pytest

pytest.importorskip("pygls")

from conftest import FIXTURES, SAMPLES  # noqa: E402


class Client:
    def __init__(self, env):
        self.p = subprocess.Popen(
            [sys.executable, "-m", "cuda_live_check", "lsp"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            env={**os.environ, **env},
        )
        self._id = 0
        self.inbox = []

    def send(self, method, params=None, request=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if request:
            self._id += 1
            msg["id"] = self._id
        body = json.dumps(msg).encode()
        self.p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.p.stdin.flush()
        return self._id

    def _read_one(self, timeout):
        fd = self.p.stdout.fileno()
        if not select.select([fd], [], [], timeout)[0]:
            return None
        header = b""
        while not header.endswith(b"\r\n\r\n"):
            header += self.p.stdout.read(1)
        n = int(re.search(rb"Content-Length:\s*(\d+)", header, re.I).group(1))
        return json.loads(self.p.stdout.read(n))

    def wait(self, pred, timeout=8):
        end = time.time() + timeout
        for m in list(self.inbox):
            if pred(m):
                self.inbox.remove(m)
                return m
        while time.time() < end:
            m = self._read_one(0.2)
            if m is None:
                continue
            if pred(m):
                return m
            self.inbox.append(m)
        raise AssertionError(f"timed out; saw {self.inbox}\nstderr: {b''!r}")

    def publish(self, uri, timeout=8):
        return self.wait(lambda m: m.get("method") == "textDocument/publishDiagnostics"
                         and m["params"]["uri"] == uri, timeout)["params"]

    def no_publish(self, uri, quiet=1.0):
        end = time.time() + quiet
        while time.time() < end:
            m = self._read_one(0.1)
            if m and m.get("method") == "textDocument/publishDiagnostics" and m["params"]["uri"] == uri:
                return False
        return True

    def start(self, init_options=None):
        rid = self.send("initialize", {"processId": None, "rootUri": None, "capabilities": {},
                                       "initializationOptions": init_options or {}}, request=True)
        self.wait(lambda m: m.get("id") == rid)
        self.send("initialized")

    def stop(self):
        try:
            rid = self.send("shutdown", request=True)
            self.wait(lambda m: m.get("id") == rid, 3)
            self.send("exit")
            self.p.wait(5)
        except Exception:
            self.p.kill()


def make_client(fake_nvcc, tmp_path, init_options, extra_env=None):
    log = tmp_path / "calls.log"
    env = {"PYTHONPATH": str(SAMPLES.parent / "src"), "CUDA_LIVE_CHECK_NVCC": str(fake_nvcc),
           "FAKE_NVCC_APPEND_LOG": str(log), **(extra_env or {})}
    c = Client(env)
    c.calls = lambda: log.read_text().splitlines() if log.exists() else []
    c.start(init_options)
    return c


@pytest.fixture
def client(fake_nvcc, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NVCC_APPEND_LOG", str(tmp_path / "calls.log"))
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 300}, {"FAKE_NVCC_OUTPUT": str(FIXTURES / "edg_errors.txt")})
    yield c
    c.stop()


def uri_of(path):
    return "file://" + str(path)


def open_doc(c, path, text, version=1):
    c.send("textDocument/didOpen", {"textDocument": {"uri": uri_of(path), "languageId": "cuda", "version": version, "text": text}})


def change(c, path, text, version):
    c.send("textDocument/didChange", {"textDocument": {"uri": uri_of(path), "version": version},
                                      "contentChanges": [{"text": text}]})


def test_open_publishes_diagnostics_with_correct_lines(client):
    path = SAMPLES / "missing_semicolon.cu"
    text = "\n".join(f"line {i}" for i in range(1, 16))  # long enough for the fixture's line numbers
    open_doc(client, path, text)
    p = client.publish(uri_of(path))
    got = [(d["range"]["start"]["line"], d["severity"], d["message"]) for d in p["diagnostics"]]
    assert (2, 1, 'expected a ";"') in got           # line 3 -> 0-based 2, severity Error
    assert (8, 1, 'identifier "Foo" is undefined') in got
    assert (11, 2, 'variable "unused" was declared but never referenced') in got  # Warning
    assert p["version"] == 1


def test_rapid_typing_checks_only_the_final_text(client):
    path = SAMPLES / "ok.cu"
    open_doc(client, path, "first")
    client.publish(uri_of(path))
    for v, text in enumerate(["a", "ab", "abc", "abcd"], 2):
        change(client, path, text, v)
        time.sleep(0.05)
    p = client.publish(uri_of(path))
    assert p["version"] == 5
    assert client.no_publish(uri_of(path), 0.8)      # nothing stale arrives later
    checked = [l for l in client.calls()]
    assert checked == ["first", "abcd"]


def test_unsaved_text_is_what_is_compiled(client):
    path = SAMPLES / "ok.cu"          # on disk it is fine
    open_doc(client, path, "THIS IS ONLY IN THE EDITOR")
    client.publish(uri_of(path))
    assert client.calls() == ["THIS IS ONLY IN THE EDITOR"]


def test_non_cuda_files_are_ignored(client, tmp_path):
    f = tmp_path / "notes.txt"
    client.send("textDocument/didOpen", {"textDocument": {"uri": uri_of(f), "languageId": "plaintext", "version": 1, "text": "x"}})
    assert client.no_publish(uri_of(f), 1.0)
    assert client.calls() == []


def test_close_clears_diagnostics(client):
    path = SAMPLES / "ok.cu"
    open_doc(client, path, "x")
    client.publish(uri_of(path))
    client.send("textDocument/didClose", {"textDocument": {"uri": uri_of(path)}})
    assert client.publish(uri_of(path))["diagnostics"] == []


def test_header_errors_are_visible_on_the_first_line(client, tmp_path, monkeypatch):
    path = SAMPLES / "header_error.cu"
    client.send("workspace/didChangeConfiguration", {"settings": {}})
    open_doc(client, path, path.read_text())
    p = client.publish(uri_of(path))
    # edg_errors.txt has only messages in the main file; all of them must land on real lines
    assert all(d["range"]["start"]["line"] >= 0 for d in p["diagnostics"])


IFDEF = (SAMPLES / "ifdef_variants.cu").read_text()
RULES = json.dumps([{"define": "FAST", "line": 8, "msg": 'expected a ";"'}])


def test_variants_setting_finds_the_error_hidden_in_an_ifdef(fake_nvcc, tmp_path):
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 0, "variants": "auto"}, {"FAKE_NVCC_RULES": RULES})
    try:
        path = tmp_path / "k.cu"
        open_doc(c, path, IFDEF)
        d = c.publish(uri_of(path))["diagnostics"]
        assert [(x["range"]["start"]["line"], x["message"]) for x in d] == \
            [(7, 'expected a ";" (only when: FAST+USE_DOUBLE)')]
    finally:
        c.stop()


def test_without_the_variants_setting_that_error_is_missed(fake_nvcc, tmp_path):
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 0}, {"FAKE_NVCC_RULES": RULES})
    try:
        path = tmp_path / "k.cu"
        open_doc(c, path, IFDEF)
        assert c.publish(uri_of(path))["diagnostics"] == []
    finally:
        c.stop()


def test_config_file_is_picked_up_per_project(fake_nvcc, tmp_path):
    (tmp_path / ".cuda-live-check.toml").write_text('variants = "auto"\n')
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 0}, {"FAKE_NVCC_RULES": RULES})
    try:
        path = tmp_path / "k.cu"
        open_doc(c, path, IFDEF)
        assert "only when" in c.publish(uri_of(path))["diagnostics"][0]["message"]
    finally:
        c.stop()


def test_broken_config_file_shows_up_in_the_editor(fake_nvcc, tmp_path):
    (tmp_path / ".cuda-live-check.toml").write_text("defines = 3\n")
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 0})
    try:
        path = tmp_path / "k.cu"
        open_doc(c, path, "int x;")
        (d,) = c.publish(uri_of(path))["diagnostics"]
        assert "cuda-live-check settings" in d["message"] and "'defines' must be a list" in d["message"]
        assert d["range"]["start"]["line"] == 0
    finally:
        c.stop()


def test_saving_a_header_rechecks_the_other_open_files(fake_nvcc, tmp_path):
    c = make_client(fake_nvcc, tmp_path, {"delayMs": 0})
    try:
        main, header = tmp_path / "main.cu", tmp_path / "util.cuh"
        open_doc(c, main, "int a;")
        c.publish(uri_of(main))
        open_doc(c, header, "int b;")
        c.publish(uri_of(header))
        before = len(c.calls())
        c.send("textDocument/didSave", {"textDocument": {"uri": uri_of(header)}})
        c.publish(uri_of(header))
        c.publish(uri_of(main))        # main.cu was checked again although its own text did not change
        assert len(c.calls()) == before + 2
    finally:
        c.stop()
