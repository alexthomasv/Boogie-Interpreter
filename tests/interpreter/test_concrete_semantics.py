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
