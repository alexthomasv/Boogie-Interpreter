"""Bounded quantified assumes in the native interpreter.

`assume (forall k: int :: lo <= k && k < hi ==> body)` with a quantifier-free
body lowers to an ordinary enforced assume whose condition holds iff `body`
holds at every `k` in `[lo, hi)` (`lowering::lower_bounded_forall`,
`Expr::ForallRange`).  A violation is reported exactly as for an ordinary
assume.  A quantified assume of any other shape (not a memset/memcpy contract)
still stops the lowering, now naming the part of the shape it lacks.
"""
from __future__ import annotations

import pytest

from interpreter.tests.helpers.boogie_cases import (
    assert_ok,
    assert_violation,
    run_native_case,
    scalar_inputs,
)

pytest.importorskip("swoosh_interp")

# `type i32 = int` makes it the integer encoding (`detect_integer_encoding`),
# as SMACK's int-mode packages are.
_HEADER = """
type i8 = int;
type i32 = int;
type i64 = int;
type ref = int;
var $M.0: [ref] i8;
function {:inline} $load.i8(M: [ref] i8, p: ref) returns (i8) { M[p] }
"""


def _program(prelude: str, assume: str) -> str:
    return _HEADER + f"""
procedure main($p: ref, $n: int);
implementation {{:entrypoint}} main($p: ref, $n: int) {{
entry:
  {prelude}
  {assume}
  return;
}}
"""


_FILL = "$M.0 := $M.0[$p := 10][($p + 1) := 20][($p + 2) := 30];"
_AT_MOST_30 = ("assume (forall k: int :: ((0 <= k) && (k < 3)) ==> "
               "($load.i8($M.0, ($p + k)) <= 30));")


def _run(source, *, p=1000, n=3, tmp_path, name, **kwargs):
    return run_native_case(source, scalar_inputs({"$p": p, "$n": n}),
                           tmp_path=tmp_path, test_name=name, **kwargs)


def test_holds_when_every_instance_holds(tmp_path):
    result = _run(_program(_FILL, _AT_MOST_30), tmp_path=tmp_path, name="holds")
    assert_ok(result, blocks={"entry"})


def test_false_at_one_instance_is_an_ordinary_assume_violation(tmp_path):
    fill = "$M.0 := $M.0[$p := 10][($p + 1) := 31][($p + 2) := 30];"
    result = _run(_program(fill, _AT_MOST_30), tmp_path=tmp_path, name="violated")
    assert_violation(result, "assume_violation", "entry")
    assert result["invalid_input"] is True
    assert result["invalid_reason"] == "assume"
    assert "[false at #0:k=1 of [0, 3)]" in result["invalid_detail"]
    assert "$p=1000" in result["invalid_detail"]


@pytest.mark.parametrize("guard", [
    "((5 <= k) && (k < 5))",       # lo == hi
    "((5 <= k) && (k < 2))",       # lo > hi
    "(($n <= k) && (k < $n))",     # lo == hi from a program variable
])
def test_an_empty_range_holds_whatever_the_body(tmp_path, guard):
    assume = f"assume (forall k: int :: {guard} ==> false);"
    result = _run(_program(_FILL, assume), tmp_path=tmp_path, name="empty")
    assert_ok(result, blocks={"entry"})


def test_nested_arithmetic_in_the_index_and_inclusive_or_mirrored_bounds(tmp_path):
    # k in [1, $n] (`k <= $n`, written `$n >= k`; lower bound mirrored as
    # `k >= 1`): cells $p + 2k - 1 = $p+1, $p+3, $p+5; the even cells may
    # exceed 30
    fill = ("$M.0 := $M.0[$p := 99][($p + 1) := 1][($p + 2) := 99]"
            "[($p + 3) := 2][($p + 4) := 99][($p + 5) := %d];")
    assume = ("assume (forall k: int :: ((k >= 1) && ($n >= k)) ==> "
              "($load.i8($M.0, (($p + (2 * k)) - 1)) <= 30));")
    ok = _run(_program(fill % 3, assume), tmp_path=tmp_path, name="nested_ok")
    assert_ok(ok, blocks={"entry"})
    bad = _run(_program(fill % 31, assume), tmp_path=tmp_path, name="nested_bad")
    assert_violation(bad, "assume_violation", "entry")
    assert "[false at #0:k=3 of [1, 4)]" in bad["invalid_detail"]


_ENTRY_RANGE = ("assume (forall k: int :: ((0 <= k) && (k < 4)) ==> "
                "((0 <= $load.i8($M.0, ($p + k))) && ($load.i8($M.0, ($p + k)) <= 255)));")
_ENTRY_UNROLLED = " ".join(
    f"assume ((0 <= $load.i8($M.0, ($p + {k}))) && ($load.i8($M.0, ($p + {k})) <= 255));"
    for k in range(4))


def test_model_semantics_an_entry_cell_out_of_byte_range_violates_it(tmp_path):
    # The integer model's entry cell can hold any int; the quantified type
    # fact admits only 0..255.  The overlay is the crafted out-of-range byte.
    source = _program("", _ENTRY_RANGE)
    held = _run(source, tmp_path=tmp_path, name="model_held", model_semantics=True,
                check_verifier_assumes=True)
    assert held["status"] == "ok"
    assert held["memory_semantics"] == "model"
    assert [row[1] for row in held["entry_cells_fixed"]] == [1000, 1001, 1002, 1003]
    for value in (256, -1):
        bad = _run(source, tmp_path=tmp_path, name="model_bad", model_semantics=True,
                   check_verifier_assumes=True, entry_cells=[("$M.0", 1002, value)])
        assert_violation(bad, "assume_violation", "entry")
        assert bad["invalid_reason"] == "assume"
        assert "[false at #0:k=2 of [0, 4)]" in bad["invalid_detail"]


def test_model_semantics_the_quantified_form_fixes_what_the_unrolled_form_fixes(tmp_path):
    quantified = _run(_program("", _ENTRY_RANGE), tmp_path=tmp_path, name="q",
                      model_semantics=True, check_verifier_assumes=True)
    unrolled = _run(_program("", _ENTRY_UNROLLED), tmp_path=tmp_path, name="u",
                    model_semantics=True, check_verifier_assumes=True)
    assert quantified["status"] == unrolled["status"] == "ok"
    assert quantified["entry_cells_fixed"] == unrolled["entry_cells_fixed"]
    for overlay in ([("$M.0", 1001, 300)], [("$M.0", 1003, -5)]):
        q = _run(_program("", _ENTRY_RANGE), tmp_path=tmp_path, name="qb",
                 model_semantics=True, check_verifier_assumes=True, entry_cells=overlay)
        u = _run(_program("", _ENTRY_UNROLLED), tmp_path=tmp_path, name="ub",
                 model_semantics=True, check_verifier_assumes=True, entry_cells=overlay)
        assert q["status"] == u["status"] == "assume_violation"
        assert q["invalid_reason"] == u["invalid_reason"] == "assume"


@pytest.mark.parametrize("assume, reason", [
    ("assume (forall k: int :: ($load.i8($M.0, k) == 0));",
     "its body is not an implication"),
    ("assume (forall k: int :: (0 <= k) ==> ($load.i8($M.0, k) == 0));",
     "its guard has 1 conjuncts"),
    ("assume (forall k: int :: ((0 <= k) && (1 <= k)) ==> ($load.i8($M.0, k) == 0));",
     "bounds `k` twice from the same side"),
    ("assume (forall k: int :: ((0 <= k) && (k < (k + 1))) ==> ($load.i8($M.0, k) == 0));",
     "by an expression that mentions it"),
    ("assume (forall k: ref :: ((0 <= k) && (k < 4)) ==> ($load.i8($M.0, k) == 0));",
     "has type `ref`, not `int`"),
    ("assume (exists k: int :: ((0 <= k) && (k < 4)) ==> ($load.i8($M.0, k) == 0));",
     "the quantifier is `exists`"),
])
def test_other_quantified_assumes_still_stop_the_lowering(tmp_path, assume, reason):
    with pytest.raises(BaseException, match="Unknown quantified assume pattern") as err:
        _run(_program("", assume), tmp_path=tmp_path, name="unsupported")
    assert reason in str(err.value)


def test_a_nested_quantifier_in_the_body_stops_the_lowering(tmp_path):
    assume = ("assume (forall k: int :: ((0 <= k) && (k < 4)) ==> "
              "(forall j: int :: ((0 <= j) && (j < 4)) ==> ($load.i8($M.0, (k + j)) == 0)));")
    with pytest.raises(BaseException, match="Unsupported quantified expression"):
        _run(_program("", assume), tmp_path=tmp_path, name="nested")
