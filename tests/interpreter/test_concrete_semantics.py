import pytest

from interpreter.tests.helpers.boogie_cases import (
    assert_ok,
    assert_violation,
    run_native_case,
    scalar_inputs,
)

pytestmark = [pytest.mark.interpreter, pytest.mark.native]


def test_branch_selection_records_expected_path(tmp_path):
    source = """
    procedure main($x: int);
    implementation {:entrypoint} main($x: int) {
    entry:
      goto low, high;
    low:
      assume $x < 10;
      return;
    high:
      assume $x >= 10;
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 11}),
        tmp_path=tmp_path,
        test_name="branch_case",
    )

    assert_ok(result, blocks={"entry", "high"})


def test_assert_violation_has_structured_location(tmp_path):
    source = """
    procedure main($x: int);
    implementation {:entrypoint} main($x: int) {
    entry:
      goto ok, bad;
    ok:
      assume $x == 0;
      return;
    bad:
      assume $x != 0;
      assert false;
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 5}),
        tmp_path=tmp_path,
        test_name="assert_case",
    )

    assert_violation(result, "assert_violation", "bad")
    assert result["invalid_input"] is False
    assert "bad" in result["explored_blocks"]


def test_requires_violation_is_reported_as_assume_violation(tmp_path):
    source = """
    procedure main($x: int);
      requires $x == 1;
    implementation {:entrypoint} main($x: int) {
    entry:
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 0}),
        tmp_path=tmp_path,
        test_name="requires_case",
    )

    assert_violation(result, "assume_violation", "entry")
    assert result["invalid_input"] is True
    assert result["invalid_reason"] == "requires"


def test_missing_scalar_shadow_is_not_synthesized(tmp_path):
    source = """
    procedure main($x: int, $x.shadow: int);
      requires $x == $x.shadow;
    implementation {:entrypoint} main($x: int, $x.shadow: int) {
    entry:
      return;
    }
    """

    with pytest.raises(
        ValueError,
        match=r'requires explicit shadow input "\$x\.shadow"',
    ):
        run_native_case(
            source,
            scalar_inputs({"$x": 25}),
            tmp_path=tmp_path,
            test_name="missing_scalar_shadow_case",
        )


def test_explicit_scalar_shadow_remains_authoritative(tmp_path):
    source = """
    procedure main($x: int, $x.shadow: int);
      requires $x != $x.shadow;
    implementation {:entrypoint} main($x: int, $x.shadow: int) {
    entry:
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 25, "$x.shadow": 7}),
        tmp_path=tmp_path,
        test_name="explicit_scalar_shadow_case",
    )

    assert_ok(result, blocks={"entry"})


def test_assume_violation_is_reported_as_invalid_input(tmp_path):
    source = """
    procedure main($x: int);
    implementation {:entrypoint} main($x: int) {
    entry:
      assume $x == 1;
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 0}),
        tmp_path=tmp_path,
        test_name="assume_invalid_case",
    )

    assert_violation(result, "assume_violation", "entry")
    assert result["invalid_input"] is True
    assert result["invalid_reason"] == "assume"


def test_infeasible_goto_is_reported_as_invalid_input(tmp_path):
    source = """
    procedure main($x: int);
    implementation {:entrypoint} main($x: int) {
    entry:
      goto left, right;
    left:
      assume $x == 1;
      return;
    right:
      assume $x == 2;
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 0}),
        tmp_path=tmp_path,
        test_name="goto_invalid_case",
    )

    assert_violation(result, "assume_violation", "entry")
    assert result["invalid_input"] is True
    assert result["invalid_reason"] == "infeasible_goto"


def test_final_scalar_summary_reports_return_values(tmp_path):
    source = """
    procedure main($x: int) returns ($r: int);
    implementation {:entrypoint} main($x: int) returns ($r: int) {
    entry:
      $r := $x + 7;
      return;
    }
    """

    result = run_native_case(
        source,
        scalar_inputs({"$x": 5}),
        tmp_path=tmp_path,
        test_name="final_scalar_case",
        return_scalar_summary=True,
    )

    assert_ok(result, blocks={"entry"})
    assert result["final_scalars"]["$x"] == 5
    assert result["final_scalars"]["$r"] == 12


# ---------------------------------------------------------------------------
# Input channels (P25): a .shadow name is an input only when it is a channel
# ---------------------------------------------------------------------------

_NONDET_COPY_SOURCE = """
procedure __SMACK_nondet_int() returns (r: int);
procedure __VERIFIER_nondet_int() returns (r: int);
procedure main($p: int, $p.shadow: int);
implementation {:entrypoint} main($p: int, $p.shadow: int) {
  var $i: int;
  var $i.shadow: int;
  var $j: int;
  var $j.shadow: int;
entry:
  call $i := __SMACK_nondet_int();
  $i.shadow := $i;
  call $j.shadow := __VERIFIER_nondet_int();
  assert $i == 5;
  assert $i.shadow == 5;
  return;
}
"""


def _nondet_inputs(**sequences):
    from interpreter.utils.inputs import Input, ProgramInputs

    variables = {
        "$p": Input(name="$p", private=False, value=1),
        "$p.shadow": Input(name="$p.shadow", private=False, value=1),
    }
    for name, seq in sequences.items():
        name = name.replace("_shadow", ".shadow").replace("S_", "$")
        variables[name] = Input(name=name, private=False, havoc_seq=list(seq))
    return ProgramInputs(variables)


def test_a_nondet_result_the_program_copies_needs_no_shadow_payload(tmp_path):
    # fail-before (P25): `$i.shadow` exists, so the loader demanded an
    # explicit `$i.shadow` havoc_seq although the program computes it.
    result = run_native_case(
        _NONDET_COPY_SOURCE,
        _nondet_inputs(S_i=[5], S_j_shadow=[0]),
        tmp_path=tmp_path,
        test_name="nondet_copy_case",
    )
    assert_ok(result, blocks={"entry"})


def test_a_payload_for_a_computed_shadow_is_refused_naming_the_channels(tmp_path):
    # fail-before: such a payload silently replaced `$i`'s sequence
    # (`havoc_output_aliases` maps `$i.shadow` to `$i`).
    with pytest.raises(ValueError) as caught:
        run_native_case(
            _NONDET_COPY_SOURCE,
            _nondet_inputs(S_i=[5], S_i_shadow=[7]),
            tmp_path=tmp_path,
            test_name="computed_shadow_case",
        )
    message = str(caught.value)
    assert '"$i.shadow", which is not an input channel' in message
    assert ".shadow entry formals: $p.shadow" in message
    assert ".shadow nondet results: $j.shadow" in message


def test_native_meta_shadow_channels_are_the_channel_owner_s(tmp_path):
    from interpreter.parser.boogie_parser import parse_boogie
    from interpreter.runner import prepare_native
    from interpreter.utils.inputs import compiled_input_channels

    pytest.importorskip("swoosh_interp")
    program = parse_boogie(_NONDET_COPY_SOURCE)
    channels = compiled_input_channels(program)
    assert channels.entry_parameters == ("$p",)
    assert channels.entry_shadow_parameters == ("$p.shadow",)
    assert [symbol for _pc, symbol in channels.nondet_calls] == ["$i"]
    assert [symbol for _pc, symbol in channels.shadow_nondet_calls] == ["$j.shadow"]
    expected = {"$j.shadow": "nondet", "$p.shadow": "entry"}
    assert channels.shadow_channel_kinds() == expected
    assert prepare_native(program).native_meta["shadow_input_channels"] == expected


def test_sidecar_metadata_without_shadow_channels_is_refused():
    from interpreter.utils.swcp_metadata import _validate_native_meta_shape

    meta = {"static_scalars": {}, "arr_inputs": {}, "field_inputs": {},
            "ptr_aliases": {}}
    with pytest.raises(ValueError, match="rebuild the sidecar"):
        _validate_native_meta_shape(meta)
    _validate_native_meta_shape(dict(meta, shadow_input_channels={}))


# ---------------------------------------------------------------------------
# An assertion over a value a false verifier assumption left unknown (G5)
# ---------------------------------------------------------------------------

_CONSTRAINED_ASSERT_SOURCE = """
procedure main();
implementation {:entrypoint} main() {
  var y: int;
entry:
  havoc y;
  assume {:hhoudini} (y == 5);
  assert %s;
  return;
}
"""


@pytest.mark.parametrize("condition", ["(y == 5)", "(y != 5)"])
def test_an_assert_reading_an_unknown_value_ends_the_run_as_unknown(
        tmp_path, condition):
    # fail-before: both conditions ended `assert_violation` with checks on,
    # although `y == 5` holds on every state of the model.
    result = run_native_case(
        _CONSTRAINED_ASSERT_SOURCE % condition,
        tmp_path=tmp_path,
        test_name="constrained_assert_case",
        check_verifier_assumes=True,
    )
    assert result["status"] == "assume_violation"
    assert result["invalid_reason"] == "verifier_assume_value"


def test_an_assert_over_known_values_still_reports_its_violation(tmp_path):
    result = run_native_case(
        _CONSTRAINED_ASSERT_SOURCE % "false",
        tmp_path=tmp_path,
        test_name="plain_assert_case",
        check_verifier_assumes=True,
    )
    assert_violation(result, "assert_violation", "entry")


# ---------------------------------------------------------------------------
# Audit results (root-refutation confirmation runs)
# ---------------------------------------------------------------------------


def test_every_result_counts_effect_calls_and_an_audit_adds_its_records(tmp_path):
    source = """
    procedure main($x: int);
    implementation {:entrypoint} main($x: int) {
      var $y: int;
    entry:
      $y := $x;
      return;
    }
    """
    plain = run_native_case(source, scalar_inputs({"$x": 3}),
                            tmp_path=tmp_path, test_name="effects_case")
    assert plain["effect_calls"] == {"read": 0, "write": 0, "time": 0,
                                     "memmove": 0}
    assert "entry_reads" not in plain
    audited = run_native_case(source, scalar_inputs({"$x": 3}),
                              tmp_path=tmp_path, test_name="audit_case",
                              audit=True)
    assert audited["entry_reads"] == {"$x": 3}
    assert audited["mem_folds"] == []
    assert audited["mem_folds_truncated"] is False
    assert audited["mem_fold_conflicts"] == []


_MASK_SOURCE = """
type i8 = int;
type i32 = int;
type ref = int;
var $M.0: [ref] i8;
procedure main($x: int);
implementation {:entrypoint} main($x: int) {
  var $y: int;
entry:
  $M.0 := $M.0[0 := $x];
  $y := $M.0[0];
  assert $y == $x;
  return;
}
"""


def test_model_semantics_stores_the_integer_model_s_value(tmp_path):
    # fail-before (root refutation review F1): the interpreter masks an i8
    # cell to 8 bits (300 -> 44), so `assert $y == $x` failed although the
    # integer model's `M[0 := x]` holds 300.
    plain = run_native_case(_MASK_SOURCE, scalar_inputs({"$x": 300}),
                            tmp_path=tmp_path, test_name="mask_plain")
    assert plain["status"] == "assert_violation"
    assert plain["memory_semantics"] == "interpreter"
    model = run_native_case(_MASK_SOURCE, scalar_inputs({"$x": 300}),
                            tmp_path=tmp_path, test_name="mask_model",
                            model_semantics=True)
    assert model["status"] == "ok"
    assert model["memory_semantics"] == "model"
    assert model["mem_undetermined"] == 0


def test_an_audit_lists_values_a_false_verifier_assumption_left_unknown(tmp_path):
    result = run_native_case(
        _CONSTRAINED_ASSERT_SOURCE % "true", tmp_path=tmp_path,
        test_name="unknowns_case", check_verifier_assumes=True, audit=True)
    assert result["status"] == "ok"
    assert [row["name"] for row in result["verifier_assume_unknowns"]] == ["y"]
    assert result["entry_reads_unrepresentable"] == []


_ENTRY_CELL_SOURCE = """
type i8 = int;
type i32 = int;
type ref = int;
var $M.0: [ref] i8;
procedure main();
implementation {:entrypoint} main() {
  var $y: int;
entry:
  $y := $M.0[5];
  assert $y == 0;
  return;
}
"""


def test_model_semantics_reports_the_entry_cells_it_fixed_and_takes_an_overlay(tmp_path):
    fixed = run_native_case(_ENTRY_CELL_SOURCE, tmp_path=tmp_path,
                            test_name="entry_fixed", model_semantics=True)
    assert fixed["status"] == "ok"
    assert fixed["entry_cells_fixed"] == [["$M.0", 5, 8, 0]]
    overlaid = run_native_case(_ENTRY_CELL_SOURCE, tmp_path=tmp_path,
                               test_name="entry_overlay", model_semantics=True,
                               entry_cells=[("$M.0", 5, 7)])
    assert overlaid["status"] == "assert_violation"
    assert overlaid["entry_cells_fixed"] == []
    plain = run_native_case(_ENTRY_CELL_SOURCE, tmp_path=tmp_path,
                            test_name="entry_plain")
    assert "entry_cells_fixed" not in plain
    with pytest.raises(ValueError, match="model_semantics"):
        run_native_case(_ENTRY_CELL_SOURCE, tmp_path=tmp_path,
                        test_name="entry_overlay_plain",
                        entry_cells=[("$M.0", 5, 7)])


_IS_EXTERNAL_SOURCE = """
type i32 = int;
type ref = int;
function {:inline} $isExternal(p: ref) returns (bool) { false }
procedure main($x: int);
implementation {:entrypoint} main($x: int) {
  var $y: int;
entry:
  $y := (if $isExternal($x) then 1 else 0);
  return;
}
"""


def test_every_result_counts_is_external_evaluations(tmp_path):
    # N2: the interpreter reads `$isExternal(p)` as 0, the verifier's
    # encoding as true; a confirmation refuses a run that evaluated one.
    result = run_native_case(_IS_EXTERNAL_SOURCE, scalar_inputs({"$x": -200}),
                             tmp_path=tmp_path, test_name="is_external")
    assert result["status"] == "ok"
    assert result["unmodelled_evals"] == {"is_external": 1}
    plain = run_native_case(_MASK_SOURCE, scalar_inputs({"$x": 3}),
                            tmp_path=tmp_path, test_name="no_is_external")
    assert plain["unmodelled_evals"] == {"is_external": 0}
