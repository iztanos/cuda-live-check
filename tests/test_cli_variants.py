import json

from cuda_live_check import cli
from conftest import SAMPLES

ERR = {"define": "FAST", "line": 8, "msg": 'expected a ";"'}


def run(argv, capsys):
    code = cli.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_variants_command_lists_them_without_needing_nvcc(monkeypatch, capsys):
    monkeypatch.delenv("CUDA_LIVE_CHECK_NVCC", raising=False)
    code, out, _ = run(["variants", str(SAMPLES / "ifdef_variants.cu")], capsys)
    assert code == 0
    assert "2 variant(s)" in out and "  default" in out and "FAST+USE_DOUBLE   (-D FAST -D USE_DOUBLE)" in out


def test_variants_command_respects_fixed_defines(capsys):
    _, out, _ = run(["variants", "-D", "FAST", "-D", "USE_DOUBLE", str(SAMPLES / "ifdef_variants.cu")], capsys)
    assert "1 variant(s)" in out


def test_variants_command_reports_complex_conditions(tmp_path, capsys):
    f = tmp_path / "k.cu"
    f.write_text("#if __has_include(<x.h>)\n#endif\n")
    _, out, _ = run(["variants", str(f)], capsys)
    assert "not varied" in out and "lines: 1" in out


def test_variants_command_lists_named_variants_from_config(tmp_path, capsys):
    (tmp_path / ".cuda-live-check.toml").write_text('[variants]\nfast = ["FAST"]\n')
    f = tmp_path / "k.cu"
    f.write_text("int x;\n")
    _, out, _ = run(["variants", str(f)], capsys)
    assert "named in .cuda-live-check.toml" in out and "fast   (-D FAST)" in out


def test_check_variants_auto_labels_and_fails(fake_nvcc, rules, capsys):
    rules(ERR)
    p = str(SAMPLES / "ifdef_variants.cu")
    code, out, err = run(["check", "--variants", "auto", p], capsys)
    assert code == 1
    assert f"{p}:8: error: expected a \";\" (only when: FAST+USE_DOUBLE)" in out.splitlines()
    assert "checked 2 variants: default, FAST+USE_DOUBLE" in err


def test_check_default_is_one_variant_and_misses_it(fake_nvcc, rules, capsys):
    rules(ERR)
    code, out, _ = run(["check", str(SAMPLES / "ifdef_variants.cu")], capsys)
    assert code == 0 and out == ""


def test_check_json_includes_variants(fake_nvcc, rules, capsys):
    rules(ERR)
    _, out, _ = run(["check", "--variants", "auto", "--format", "json", str(SAMPLES / "ifdef_variants.cu")], capsys)
    f = json.loads(out)["files"][0]
    assert f["variants"] == ["default", "FAST+USE_DOUBLE"]
    assert f["diagnostics"][0]["variant"] == "FAST+USE_DOUBLE"


def test_config_file_turns_variants_on_and_sets_flags(fake_nvcc, rules, args_log, tmp_path, capsys):
    rules(ERR)
    (tmp_path / ".cuda-live-check.toml").write_text('variants = "auto"\nflags = ["-arch=sm_80"]\ninclude_dirs = ["inc"]\n')
    f = tmp_path / "k.cu"
    f.write_text((SAMPLES / "ifdef_variants.cu").read_text())
    code, out, _ = run(["check", str(f)], capsys)
    assert code == 1 and "only when" in out
    argv = args_log()[0]
    assert "-arch=sm_80" in argv and str(tmp_path / "inc") in argv


def test_command_line_overrides_config_file(fake_nvcc, rules, tmp_path, capsys):
    rules(ERR)
    (tmp_path / ".cuda-live-check.toml").write_text('variants = "auto"\n')
    f = tmp_path / "k.cu"
    f.write_text((SAMPLES / "ifdef_variants.cu").read_text())
    assert run(["check", "--variants", "off", str(f)], capsys)[0] == 0


def test_compile_commands_flags_reach_nvcc_unless_disabled(fake_nvcc, args_log, tmp_path, capsys):
    f = tmp_path / "k.cu"
    f.write_text("int x;\n")
    (tmp_path / "compile_commands.json").write_text(json.dumps(
        [{"directory": str(tmp_path), "file": "k.cu", "command": "nvcc -DFROM_BUILD -I inc -c k.cu"}]))
    run(["check", str(f)], capsys)
    assert "-DFROM_BUILD" in args_log()[0] and str(tmp_path / "inc") in args_log()[0]
    run(["check", "--no-compile-commands", str(f)], capsys)
    assert "-DFROM_BUILD" not in args_log()[1]


def test_broken_config_is_exit_2_with_a_clear_message(fake_nvcc, tmp_path, capsys):
    (tmp_path / ".cuda-live-check.toml").write_text("variants = 'maybe'")
    f = tmp_path / "k.cu"
    f.write_text("int x;\n")
    code, _, err = run(["check", str(f)], capsys)
    assert code == 2 and "'variants' must be" in err


def test_nvcc_from_config_file(tmp_path, fake_nvcc, monkeypatch, capsys):
    monkeypatch.delenv("CUDA_LIVE_CHECK_NVCC")
    (tmp_path / ".cuda-live-check.toml").write_text(f'nvcc = "{fake_nvcc}"\n')
    f = tmp_path / "k.cu"
    f.write_text("int x;\n")
    assert run(["check", str(f)], capsys)[0] == 0
