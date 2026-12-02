import json
import os

import pytest

from cuda_live_check import project
from cuda_live_check.project import OptionsError, ProjectConfig, build_options, find_config, load_config


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_find_config_walks_up(tmp_path):
    cfg = write(tmp_path / ".cuda-live-check.toml", "")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert find_config(deep) == cfg
    assert find_config(write(deep / "k.cu", "")) == cfg


def test_nearest_config_wins(tmp_path):
    write(tmp_path / ".cuda-live-check.toml", "")
    near = write(tmp_path / "sub" / ".cuda-live-check.toml", "")
    assert find_config(tmp_path / "sub" / "k.cu") == near


def test_load_full_config_with_relative_paths(tmp_path):
    p = write(tmp_path / "proj" / ".cuda-live-check.toml", """
        nvcc = "tools/nvcc"
        include_dirs = ["include", "/abs/inc"]
        defines = ["N=4", "FAST"]
        flags = ["-arch=sm_80"]
        variants = "auto"
        max_variants = 3
        timeout = 30
        compile_commands = "build/compile_commands.json"
    """)
    c = load_config(p)
    base = p.parent
    assert c.nvcc == str(base / "tools/nvcc")
    assert c.include_dirs == [str(base / "include"), "/abs/inc"]
    assert (c.defines, c.flags, c.variants, c.max_variants, c.timeout) == (["N=4", "FAST"], ["-arch=sm_80"], "auto", 3, 30.0)
    assert c.compile_commands == base / "build/compile_commands.json"


def test_named_variants_table(tmp_path):
    c = load_config(write(tmp_path / ".cuda-live-check.toml", '[variants]\nfast = ["FAST"]\nplain = []\n'))
    assert c.manual_variants == (("fast", ("FAST",)), ("plain", ()))


@pytest.mark.parametrize("text,needle", [
    ("nvcc = 5", "'nvcc' must be a string"),
    ("defines = 'X'", "'defines' must be a list"),
    ("variants = 'sometimes'", "'variants' must be"),
    ("variants = 3", "'variants' must be"),
    ("[variants]\nx = 'FAST'", "variant 'x'"),
    ("max_variants = 0", "'max_variants'"),
    ("timeout = -1", "'timeout'"),
    ("colour = 'red'", "unknown setting(s): colour"),
    ("this is not toml", "not valid TOML"),
])
def test_bad_config_gives_a_readable_error(tmp_path, text, needle):
    with pytest.raises(OptionsError) as e:
        load_config(write(tmp_path / ".cuda-live-check.toml", text))
    assert needle in str(e.value) and str(tmp_path) in str(e.value)


def entry(directory, file, **kw):
    return {"directory": str(directory), "file": file, **kw}


def test_compile_commands_command_string(tmp_path):
    src = write(tmp_path / "src" / "k.cu", "")
    cc = write(tmp_path / "build" / "compile_commands.json", json.dumps([
        entry(tmp_path / "build", "../src/k.cu",
              command="nvcc -I../include -isystem /sys/inc -DFAST -D N=2 -std=c++17 -arch sm_80 -O2 -g "
                      "-Xcompiler -fPIC --expt-relaxed-constexpr -MD -MF k.d -o k.o -c ../src/k.cu")]))
    flags = project.flags_from_compile_commands(cc, src)
    assert flags == [f"-I{tmp_path}/build/../include", "-isystem", "/sys/inc", "-DFAST", "-D", "N=2",
                     "-std=c++17", "-arch", "sm_80", "-Xcompiler", "-fPIC", "--expt-relaxed-constexpr"]


def test_compile_commands_arguments_form_and_relative_include_dir(tmp_path):
    src = write(tmp_path / "k.cu", "")
    cc = write(tmp_path / "compile_commands.json", json.dumps([
        entry(tmp_path, "k.cu", arguments=["nvcc", "-I", "inc", "-include", "pre.h", "-c", "k.cu", "-o", "k.o"])]))
    assert project.flags_from_compile_commands(cc, src) == ["-I", f"{tmp_path}/inc", "-include", f"{tmp_path}/pre.h"]


def test_file_not_listed_gives_no_flags(tmp_path):
    cc = write(tmp_path / "compile_commands.json", json.dumps([entry(tmp_path, "other.cu", command="nvcc -DX")]))
    assert project.flags_from_compile_commands(cc, write(tmp_path / "k.cu", "")) == []


def test_compile_commands_is_found_in_build_folder(tmp_path):
    src = write(tmp_path / "src" / "k.cu", "")
    cc = write(tmp_path / "build" / "compile_commands.json", "[]")
    assert project.find_compile_commands(src, ProjectConfig()) == cc


def test_broken_compile_commands_is_an_error(tmp_path):
    cc = write(tmp_path / "compile_commands.json", "{not json")
    with pytest.raises(OptionsError):
        project.flags_from_compile_commands(cc, tmp_path / "k.cu")
    cc.write_text('{"a": 1}')
    os.utime(cc, (1, 2))  # a new mtime so the cache is not used
    with pytest.raises(OptionsError, match="list"):
        project.flags_from_compile_commands(cc, tmp_path / "k.cu")


def test_missing_configured_compile_commands_is_an_error(tmp_path):
    cfg = ProjectConfig(path=tmp_path / ".cuda-live-check.toml", compile_commands=tmp_path / "nope.json")
    with pytest.raises(OptionsError, match="not found"):
        project.find_compile_commands(tmp_path / "k.cu", cfg)


def test_build_options_joins_lists_in_precedence_order(tmp_path):
    src = write(tmp_path / "k.cu", "")
    write(tmp_path / "compile_commands.json", json.dumps([entry(tmp_path, "k.cu", command="nvcc -DFROM_CC")]))
    cfg = ProjectConfig(include_dirs=["cfg_inc"], defines=["CFG"], flags=["-cfg"], variants="auto", max_variants=5)
    o = build_options(str(src), "nvcc", cfg, include_dirs=["cli_inc"], defines=["CLI"], extra_flags=["-cli"])
    assert o.include_dirs == ["cfg_inc", "cli_inc"] and o.defines == ["CFG", "CLI"]
    assert o.extra_flags == ["-DFROM_CC", "-cfg", "-cli"]
    assert (o.variants, o.max_variants, o.timeout) == ("auto", 5, 120.0)
    # the caller can override the config file
    o2 = build_options(str(src), "nvcc", cfg, variants="off", max_variants=2, timeout=9, use_compile_commands=False)
    assert (o2.variants, o2.max_variants, o2.timeout, o2.extra_flags) == ("off", 2, 9, ["-cfg"])


def test_bad_variants_mode_is_rejected(tmp_path):
    with pytest.raises(OptionsError):
        build_options(str(tmp_path / "k.cu"), "nvcc", ProjectConfig(), variants="all")
