"""SMACK's memset/memcpy contracts (three quantified assumes over the result
map) executed by the native interpreter, with every length sign.

In the Boogie model the contract is: in ``[dst, dst + len)`` the written
cells; ``M.ret[x] == M.dst[x]`` for ``x < dst`` and for ``dst + len <= x``.
For ``len <= 0`` the written range is empty and the two preserve ranges cover
every address, so the result is exactly the destination memory.  For
``len > 0`` the interpreter's behaviour is unchanged.

These cases check the result values through the Boogie lowering of the
idiom (both semantics).  That each result cell is set exactly once for
``len < 0`` (the ``dst + len <= x`` half used to set ``[dst + len, dst)`` a
second time) is checked on the memory-state records by ``vm::tests`` and by
G10 (``tests/unit/test_model_step_check.py``).
"""
from __future__ import annotations

import pytest

from interpreter.tests.helpers.boogie_cases import assert_ok, run_native_case

pytest.importorskip("swoosh_interp")

_C = "inline$$memcpy.i8.cross_product$1$"
_S = "inline$$memset.i8.cross_product$1$"
_HEADER = """
type i8 = int;
type i32 = int;
type ref = int;
var $M.0: [ref] i8;
"""


def _memcpy(dst, src, length, checks):
    return _HEADER + f"""
procedure main();
implementation {{:entrypoint}} main() {{
  var {_C}dst: ref; var {_C}src: ref; var {_C}len: ref;
  var {_C}M.ret: [ref] i8; var {_C}M.src: [ref] i8; var {_C}M.dst: [ref] i8;
entry:
  $M.0 := $M.0[5 := 15][6 := 16][7 := 17][8 := 18][9 := 19][10 := 20][11 := 21];
  {_C}dst := {dst}; {_C}src := {src}; {_C}len := {length};
  havoc {_C}M.ret; {_C}M.dst := $M.0; {_C}M.src := $M.0;
  assume (forall x: ref :: ((({_C}dst <= x) && (x < ({_C}dst + {_C}len))) ==> ({_C}M.ret[x] == {_C}M.src[(({_C}src - {_C}dst) + x)])));
  assume (forall x: ref :: ((x < {_C}dst) ==> ({_C}M.ret[x] == {_C}M.dst[x])));
  assume (forall x: ref :: ((({_C}dst + {_C}len) <= x) ==> ({_C}M.ret[x] == {_C}M.dst[x])));
  $M.0 := {_C}M.ret;
  {checks}
  return;
}}
"""


def _memset(dst, length, value, checks):
    return _HEADER + f"""
procedure main();
implementation {{:entrypoint}} main() {{
  var {_S}dst: ref; var {_S}len: ref; var {_S}val: i8;
  var {_S}M.ret: [ref] i8; var {_S}M: [ref] i8;
entry:
  $M.0 := $M.0[5 := 15][6 := 16][7 := 17][8 := 18][9 := 19][10 := 20][11 := 21];
  {_S}dst := {dst}; {_S}len := {length}; {_S}val := {value};
  havoc {_S}M.ret; {_S}M := $M.0;
  assume (forall x: ref :: ((({_S}dst <= x) && (x < ({_S}dst + {_S}len))) ==> ({_S}M.ret[x] == {_S}val)));
  assume (forall x: ref :: ((x < {_S}dst) ==> ({_S}M.ret[x] == {_S}M[x])));
  assume (forall x: ref :: ((({_S}dst + {_S}len) <= x) ==> ({_S}M.ret[x] == {_S}M[x])));
  $M.0 := {_S}M.ret;
  {checks}
  return;
}}
"""


def _asserts(expected):
    return " ".join(f"assert $M.0[{a}] == {v};" for a, v in expected.items())


_ORIGINAL = {a: 10 + a for a in range(5, 12)}


@pytest.mark.parametrize("model", [False, True])
@pytest.mark.parametrize("length", ["0", "(0 - 2)", "(0 - 5)"])
def test_a_nonpositive_length_leaves_the_destination_memory(tmp_path, length, model):
    for name, source in (("memcpy", _memcpy(9, 6, length, _asserts(_ORIGINAL))),
                         ("memset", _memset(9, length, 99, _asserts(_ORIGINAL)))):
        result = run_native_case(source, tmp_path=tmp_path, test_name=f"{name}_nonpos",
                                 model_semantics=model, check_verifier_assumes=model)
        assert_ok(result, blocks={"entry"})


@pytest.mark.parametrize("model", [False, True])
def test_a_positive_length_is_unchanged(tmp_path, model):
    # memcpy [8, 11) <- [6, 9): source and destination ranges overlap
    copied = {**_ORIGINAL, 8: 16, 9: 17, 10: 18}
    result = run_native_case(_memcpy(8, 6, 3, _asserts(copied)), tmp_path=tmp_path,
                             test_name="memcpy_pos", model_semantics=model,
                             check_verifier_assumes=model)
    assert_ok(result, blocks={"entry"})
    filled = {**_ORIGINAL, 8: 99, 9: 99}
    result = run_native_case(_memset(8, 2, 99, _asserts(filled)), tmp_path=tmp_path,
                             test_name="memset_pos", model_semantics=model,
                             check_verifier_assumes=model)
    assert_ok(result, blocks={"entry"})
