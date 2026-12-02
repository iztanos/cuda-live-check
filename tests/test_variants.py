import textwrap

import pytest

from cuda_live_check.variants import (
    Plan, Variant, _active_arms, _directives, defined_names, plan_variants,
)


def plan(src, **kw):
    return plan_variants(textwrap.dedent(src), **kw)


def names(p: Plan):
    return [v.name for v in p.variants]


def test_no_conditions_is_one_default_variant():
    assert names(plan("int x;\n")) == ["default"]


def test_ifdef_else_needs_two_variants():
    p = plan("""
        #ifdef FAST
        int a;
        #else
        int b;
        #endif
    """)
    assert names(p) == ["default", "FAST"] and p.candidates == ["FAST"]


def test_ifdef_without_else_needs_only_the_defined_variant():
    # compiling with FAST also compiles everything outside the #ifdef, so "default" adds nothing
    assert names(plan("#ifdef FAST\nint a;\n#endif\n")) == ["FAST"]


def test_independent_macros_are_covered_together_not_multiplied():
    p = plan("""
        #ifdef A
        #endif
        #ifdef B
        #endif
        #ifdef C
        #endif
    """)
    # one variant with everything on covers all three arms
    assert [v.defines for v in p.variants] == [("A", "B", "C")]


def test_elif_chain_gets_one_variant_per_arm():
    p = plan("""
        #if defined(A)
        #elif defined(B)
        #elif defined(C)
        #else
        #endif
    """)
    assert sorted(names(p)) == ["A", "B", "C", "default"]


def test_nested_and_exclusive_conditions():
    p = plan("""
        #ifdef OUTER
          #ifdef INNER
          #else
          #endif
        #endif
    """)
    # inner arms only exist when OUTER is on
    assert set(names(p)) == {"INNER+OUTER", "OUTER"}


def test_contradictory_conditions_do_not_hang_or_invent_variants():
    p = plan("#if defined(A) && !defined(A)\nint x;\n#endif\n")
    assert names(p) == ["default"]


def test_include_guard_and_in_file_defines_are_not_varied():
    p = plan("""
        #ifndef K_H
        #define K_H
        #define MODE 2
        #if MODE == 2
        int a;
        #endif
        #endif
    """)
    assert names(p) == ["default"] and p.candidates == []


def test_user_defined_macros_are_fixed():
    src = "#ifdef FAST\n#else\n#endif\n"
    assert names(plan(src, fixed={"FAST"})) == ["default"]  # FAST is always on, else-arm unreachable
    assert plan(src, fixed={"FAST"}).candidates == []


def test_cuda_arch_is_left_to_nvcc_and_not_reported():
    p = plan("#ifdef __CUDA_ARCH__\nint d;\n#else\nint h;\n#endif\n")
    assert names(p) == ["default"] and p.not_varied == []


def test_too_complex_conditions_are_reported_not_varied():
    p = plan("#if __has_include(<foo.h>)\nint a;\n#endif\n#if FOO(3)\n#endif\n")
    assert p.not_varied == [1, 4]


def test_comments_and_strings_do_not_create_conditions():
    p = plan("""
        // #ifdef NOPE
        /* #ifdef ALSO_NOPE
        #endif */
        const char *s = "#ifdef STRING";
        int x;
    """)
    assert names(p) == ["default"] and p.candidates == []


def test_line_continuations():
    p = plan("#if defined(A) && \\\n    defined(B)\nint x;\n#endif\n")
    assert "A+B" in names(p)


def test_numeric_expressions_and_short_circuit():
    p = plan("#if defined(N) && N > 2\nint x;\n#endif\n")
    assert names(p) == ["default"]  # N is tried as 1, which is not > 2, so the arm stays unreachable
    assert names(plan("#if !defined(Q) || Q\n#endif\n")) == ["default"]


def test_max_variants_truncates_and_says_so():
    src = "#if defined(A)\n#elif defined(B)\n#elif defined(C)\n#elif defined(D)\n#endif\n"
    p = plan(src, max_variants=2)
    assert len(p.variants) == 2 and p.truncated


def test_many_macros_use_the_smaller_search():
    src = "".join(f"#ifdef M{i}\n#else\n#endif\n" for i in range(20))
    p = plan(src)
    assert len(p.candidates) == 20 and 2 <= len(p.variants) <= 8


def test_arm_lines_are_one_based():
    arms, _ = _active_arms(_directives("#ifdef A\nx\n#else\ny\n#endif\n"), {"A": 1})
    assert arms == {1}
    arms, _ = _active_arms(_directives("#ifdef A\nx\n#else\ny\n#endif\n"), {})
    assert arms == {3}


def test_defined_names_from_flags_and_defines():
    assert defined_names(["X=2", "Y"], ["-DZ", "-D", "W=1", "-O2"]) == {"X", "Y", "Z", "W"}


@pytest.mark.parametrize("cond,defs,expected", [
    ("defined(A)", {"A": 1}, True), ("defined A", {}, False), ("A", {"A": 1}, True), ("A", {}, False),
    ("A == 1 && B", {"A": 1, "B": 1}, True), ("(A || B) && !C", {"B": 1}, True),
    ("1 ? 0 : 1", {}, False), ("2 + 3 * 2 == 8", {}, True), ("0x10 > 15", {}, True),
])
def test_condition_evaluation(cond, defs, expected):
    arms, unknown = _active_arms(_directives(f"#if {cond}\n#endif\n"), defs)
    assert (1 in arms) is expected and not unknown


def test_sample_file(samples):
    p = plan_variants((samples / "ifdef_variants.cu").read_text())
    assert set(names(p)) == {"default", "FAST+USE_DOUBLE"}
    assert not p.not_varied
