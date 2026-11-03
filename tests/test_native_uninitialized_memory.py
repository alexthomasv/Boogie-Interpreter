"""Never-written memory cells read their initial contents (input overlay, else
seeded random, else 0) instead of a fixed 0, and each read is recorded."""

import pytest

from interpreter.tests.helpers.boogie_cases import run_native_case
from interpreter.utils.input_parser import parse_input_text
from interpreter.utils.inputs import ProgramInputs, UninitializedMemory


pytestmark = pytest.mark.native


READ_UNWRITTEN = """
procedure main();
implementation {:entrypoint} main() {
  var M: [ref]i8;
entry:
  assert $load.i8(M, 1300) == 0;
  return;
}
"""

WRITE_THEN_READ = """
procedure main();
implementation {:entrypoint} main() {
  var M: [ref]i8;
entry:
  M := $store.i8(M, 1300, 5);
  assert $load.i8(M, 1300) == 5;
  return;
}
"""

READ_TWICE = """
procedure main();
implementation {:entrypoint} main() {
  var M: [ref]i8;
  var a: i8;
  var b: i8;
entry:
  a := $load.i8(M, 1300);
  b := $load.i8(M, 1300);
  assert a == b;
  return;
}
"""

# The product program's lane-equality shape: both lanes read a cell neither
# lane wrote.  Reading both as 0 makes the lanes agree by construction.
LANES_READ_UNWRITTEN = """
procedure main();
implementation {:entrypoint} main() {
  var M: [ref]i8;
  var M.shadow: [ref]i8;
entry:
  assert $load.i8(M, 1300) == $load.i8(M.shadow, 1300);
  return;
}
"""


def _with(uninitialized):
    return ProgramInputs({}, uninitialized_memory=uninitialized)


def test_default_reads_zero_and_reports_nothing(tmp_path):
    result = run_native_case(READ_UNWRITTEN, tmp_path=tmp_path)
    assert result["status"] == "ok"
    assert "uninitialized_reads" not in result
    assert "uninitialized_memory" not in result


def test_overlay_value_is_read_and_recorded(tmp_path):
    result = run_native_case(
        READ_UNWRITTEN,
        _with(UninitializedMemory.from_overlay({"M": {1300: 152}})),
        tmp_path=tmp_path)
    assert result["status"] == "assert_violation"
    assert result["uninitialized_memory"] == {
        "policy": "zero", "seed": None, "overlay_cells": 1}
    [read] = result["uninitialized_reads"]
    assert {k: read[k] for k in ("map", "address", "value", "source")} == {
        "map": "M", "address": 1300, "value": 152, "source": "overlay"}
    assert read["pc"] == result["violation_pc"]


def test_overlay_from_input_file_directives(tmp_path):
    inputs = parse_input_text("// @uninitialized M[1300] = 0x98\n")
    result = run_native_case(READ_UNWRITTEN, inputs, tmp_path=tmp_path)
    assert result["status"] == "assert_violation"
    assert [r["value"] for r in result["uninitialized_reads"]] == [0x98]


def test_write_then_read_ignores_the_overlay(tmp_path):
    result = run_native_case(
        WRITE_THEN_READ,
        _with(UninitializedMemory.from_overlay({"M": {1300: 152}})),
        tmp_path=tmp_path)
    assert result["status"] == "ok"
    assert result["uninitialized_reads"] == []


def test_random_is_memoized_and_deterministic_by_seed(tmp_path):
    runs = [run_native_case(READ_TWICE,
                            _with(UninitializedMemory(policy="random", seed=seed)),
                            tmp_path=tmp_path / str(i))
            for i, seed in enumerate((7, 7, 8))]
    assert all(r["status"] == "ok" for r in runs)
    assert runs[0]["uninitialized_reads"] == runs[1]["uninitialized_reads"]
    assert runs[0]["uninitialized_memory"] == {
        "policy": "random", "seed": 7, "overlay_cells": 0}
    [read] = runs[0]["uninitialized_reads"]
    assert read["source"] == "random" and 0 <= read["value"] < 256


def test_lanes_no_longer_agree_by_construction(tmp_path):
    zero = run_native_case(LANES_READ_UNWRITTEN, tmp_path=tmp_path / "zero")
    assert zero["status"] == "ok"
    overlay = run_native_case(
        LANES_READ_UNWRITTEN,
        _with(UninitializedMemory.from_overlay({"M.shadow": {1300: 1}})),
        tmp_path=tmp_path / "overlay")
    assert overlay["status"] == "assert_violation"
    assert sorted((r["map"], r["value"]) for r in overlay["uninitialized_reads"]) == [
        ("M", 0), ("M.shadow", 1)]
    seeds = [run_native_case(LANES_READ_UNWRITTEN,
                             _with(UninitializedMemory(policy="random", seed=s)),
                             tmp_path=tmp_path / f"r{s}")["status"]
             for s in range(4)]
    assert "assert_violation" in seeds


@pytest.mark.parametrize("overlay, message", [
    ({"Q": {1: 1}}, "not a program variable"),
    ({"M": {1: 256}}, "is not a 8-bit cell value"),
])
def test_overlay_errors_are_exact(tmp_path, overlay, message):
    with pytest.raises(ValueError, match=message):
        run_native_case(READ_UNWRITTEN,
                        _with(UninitializedMemory.from_overlay(overlay)),
                        tmp_path=tmp_path)

