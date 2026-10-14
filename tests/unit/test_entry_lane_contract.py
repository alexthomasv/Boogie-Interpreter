"""The entry lane contract: private_in ranges, lane classification, the draw.

The verifier's entry axioms make every public input equal across the lanes
and every ``private_in`` element DISTINCT
(``AbductionState.initialize_annotated_vars``).  ``interpreter.utils.inputs``
owns that relation on the input side; generated seeds, the runner and the
trace index's lane record all use it.
"""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import pytest

from interpreter.parser.boogie_parser import parse_boogie
from interpreter.utils import gen_input
from interpreter.utils.input_parser import parse_input_text
from interpreter.utils.inputs import (
    ENTRY_LANE_OUTSIDE_PRECONDITION,
    ENTRY_LANE_PRECONDITION,
    ENTRY_LANE_PRIVATE_COPY,
    ENTRY_LANE_PUBLIC_COPY,
    ENTRY_LANE_RELATIONS,
    ENTRY_LANE_RELATION_MEANINGS,
    ENTRY_LANE_SINGLE,
    ENTRY_LANE_UNRESOLVED,
    Input,
    PrivateRegion,
    ProgramInputs,
    checks_verifier_assumes,
    classify_entry_lanes,
    complete_declared_shadow_inputs,
    draw_distinct_bytes,
    draw_distinct_scalar,
    entry_lane_contract,
    scalar_in_declared_domain,
)

_KEY_PROGRAM = """
procedure main($k: ref, $k.shadow: ref, $n: i64, $n.shadow: i64,
               $s: i64, $s.shadow: i64);
requires {:public_in $k} true;
requires {:public_in $n} true;
requires {:private_in "$load.i8", $M.0, $add.ref($k, $mul.ref(2, 1)), 1, 4} true;
requires {:private_in $s} true;
requires ($n == $n.shadow);
implementation {:entrypoint} main($k: ref, $k.shadow: ref, $n: i64,
                                  $n.shadow: i64, $s: i64, $s.shadow: i64) {
entry:
  return;
}
"""


def _buffer(name, data, *, private=False):
    return Input(name=name, private=private,
                 buffers=[{"contents": "0x" + bytes(data).hex(), "size": len(data)}])


def _inputs(k, k_shadow=None, *, s=7, s_shadow=None, n=2, n_shadow=None):
    variables = {
        "$k": _buffer("$k", k, private=True),
        "$n": Input(name="$n", private=False, value=n),
        "$s": Input(name="$s", private=True, value=s),
    }
    if k_shadow is not None:
        variables["$k.shadow"] = _buffer("$k.shadow", k_shadow, private=True)
    if s_shadow is not None:
        variables["$s.shadow"] = Input(name="$s.shadow", private=True, value=s_shadow)
    if n_shadow is not None:
        variables["$n.shadow"] = Input(name="$n.shadow", private=False, value=n_shadow)
    program = parse_boogie(_KEY_PROGRAM)
    return program, complete_declared_shadow_inputs(program, ProgramInputs(variables))


def test_private_in_ranges_resolve_to_entry_inputs():
    contract = entry_lane_contract(parse_boogie(_KEY_PROGRAM))

    assert contract.resolved
    assert contract.private_regions == (
        PrivateRegion("$k", "buffer", offset=2, byte_size=4),
        PrivateRegion("$s", "scalar", bits=64),
    )
    assert contract.private_params == ("$k", "$s")
    assert contract.shadow_params == frozenset(
        {"$k.shadow", "$n.shadow", "$s.shadow"})


def test_a_range_through_a_local_pointer_is_unresolved():
    program = parse_boogie("""
procedure main($p: ref, $p.shadow: ref);
requires {:private_in "$load.i8", $M.0, $add.ref($p19, $mul.ref(2, 1)), 1, 254} true;
implementation {:entrypoint} main($p: ref, $p.shadow: ref) {
entry:
  return;
}
""")
    contract = entry_lane_contract(program)

    assert not contract.resolved
    assert contract.private_regions == ()
    assert "$p19" in contract.unresolved[0]
    copied = complete_declared_shadow_inputs(program, ProgramInputs(
        {"$p": _buffer("$p", b"\x01" * 8)}))
    assert classify_entry_lanes(contract, copied).relation == ENTRY_LANE_PRIVATE_COPY
    differing = ProgramInputs({
        "$p": _buffer("$p", b"\x01" * 8),
        "$p.shadow": _buffer("$p.shadow", b"\x02" * 8),
    })
    assert classify_entry_lanes(contract, differing).relation == ENTRY_LANE_UNRESOLVED


def test_lane_copy_violates_the_private_distinct_axioms():
    program, inputs = _inputs(b"\x00\x01\x02\x03\x04\x05\x06")
    relation = classify_entry_lanes(entry_lane_contract(program), inputs)

    assert relation.relation == ENTRY_LANE_PRIVATE_COPY


def test_faithful_lanes_satisfy_the_entry_precondition():
    base = b"\x00\x01\x02\x03\x04\x05\x06"
    shadow = b"\x00\x01\xf2\xf3\xf4\xf5\x06"  # bytes 2..5 differ, 0,1,6 equal
    program, inputs = _inputs(base, shadow, s_shadow=9)
    relation = classify_entry_lanes(entry_lane_contract(program), inputs)

    assert relation.relation == ENTRY_LANE_PRECONDITION


@pytest.mark.parametrize("shadow,s_shadow,n_shadow,detail", [
    # one private byte equal across the lanes
    (b"\x00\x01\xf2\x03\xf4\xf5\x06", 9, None, "private_in byte(s) equal"),
    # a byte outside the private_in range differs
    (b"\xff\x01\xf2\xf3\xf4\xf5\x06", 9, None, "outside private_in differ"),
    # the private scalar is equal
    (b"\x00\x01\xf2\xf3\xf4\xf5\x06", 7, None, "private_in scalar equal"),
    # a public input differs
    (b"\x00\x01\xf2\xf3\xf4\xf5\x06", 9, 3, "lanes differ outside private_in"),
])
def test_lanes_outside_the_precondition_are_named(shadow, s_shadow, n_shadow, detail):
    program, inputs = _inputs(
        b"\x00\x01\x02\x03\x04\x05\x06", shadow, s_shadow=s_shadow,
        n_shadow=n_shadow)
    relation = classify_entry_lanes(entry_lane_contract(program), inputs)

    assert relation.relation == ENTRY_LANE_OUTSIDE_PRECONDITION
    assert detail in relation.detail


def test_without_private_inputs_equal_lanes_are_a_public_copy():
    program = parse_boogie("""
procedure main($n: i64, $n.shadow: i64);
requires {:public_in $n} true;
implementation {:entrypoint} main($n: i64, $n.shadow: i64) {
entry:
  return;
}
""")
    inputs = complete_declared_shadow_inputs(program, ProgramInputs(
        {"$n": Input(name="$n", private=False, value=4)}))

    relation = classify_entry_lanes(entry_lane_contract(program), inputs)
    # The precondition holds, but no private lane was drawn: such an
    # execution runs and is read exactly as a lane copy always was.
    assert relation.relation == ENTRY_LANE_PUBLIC_COPY
    assert not checks_verifier_assumes(relation.relation)


def test_only_entry_precondition_executions_run_model_faithful():
    assert [relation for relation in ENTRY_LANE_RELATIONS
            if checks_verifier_assumes(relation)] == [ENTRY_LANE_PRECONDITION]


_FLAG_PROGRAM = """
procedure main($b: i1, $b.shadow: i1, $w: i8, $w.shadow: i8);
requires {:private_in $b} true;
requires {:private_in $w} true;
implementation {:entrypoint} main($b: i1, $b.shadow: i1, $w: i8, $w.shadow: i8) {
entry:
  return;
}
"""


def test_a_private_scalar_is_drawn_and_classified_within_its_declared_width():
    program = parse_boogie(_FLAG_PROGRAM)
    contract = entry_lane_contract(program)
    assert contract.private_regions == (
        PrivateRegion("$b", "scalar", bits=1),
        PrivateRegion("$w", "scalar", bits=8),
    )
    for seed in range(50):
        assert draw_distinct_scalar(0, random.Random(seed), bits=1) == 1
        assert draw_distinct_scalar(1, random.Random(seed), bits=1) == 0
        assert 0 <= draw_distinct_scalar(255, random.Random(seed), bits=8) < 255

    def lanes(b, b_shadow, w=7, w_shadow=9):
        return classify_entry_lanes(contract, ProgramInputs({
            "$b": Input(name="$b", private=True, value=b),
            "$b.shadow": Input(name="$b.shadow", private=True, value=b_shadow),
            "$w": Input(name="$w", private=True, value=w),
            "$w.shadow": Input(name="$w.shadow", private=True, value=w_shadow),
        }))

    assert lanes(0, 1).relation == ENTRY_LANE_PRECONDITION
    # The verifier types an i1 secret {0, 1}: 137 is no value of it, in
    # either lane.
    outside = lanes(0, 137)
    assert outside.relation == ENTRY_LANE_OUTSIDE_PRECONDITION
    assert "shadow private_in scalar 137 is outside its declared 1-bit type" in (
        outside.detail)
    outside = lanes(170, 1)
    assert outside.relation == ENTRY_LANE_OUTSIDE_PRECONDITION
    assert "base private_in scalar 170 is outside" in outside.detail
    assert lanes(0, 1, w_shadow=256).relation == ENTRY_LANE_OUTSIDE_PRECONDITION
    assert scalar_in_declared_domain(-1, 8) and not scalar_in_declared_domain(256, 8)
    assert scalar_in_declared_domain(10 ** 30, None)


def test_the_distinct_draw_is_deterministic_independent_and_exact():
    base = bytes(range(64))
    private = range(8, 40)
    first = draw_distinct_bytes(base, private, random.Random(11))

    assert first == draw_distinct_bytes(base, private, random.Random(11))
    assert first != draw_distinct_bytes(base, private, random.Random(12))
    assert all(first[i] != base[i] for i in private)
    assert all(first[i] == base[i] for i in range(64) if i not in private)
    # Each private byte is uniform over the 255 values other than the base
    # byte: over many draws of one byte every other value appears.
    rng = random.Random(5)
    seen = {draw_distinct_bytes(b"\x07", [0], rng)[0] for _ in range(20000)}
    assert seen == set(range(256)) - {7}
    assert draw_distinct_scalar(3, random.Random(1)) != 3


def _context(contract, *, private_kind="buffer", equalities=()):
    template = [
        {"var": "$k", "private": True, "_comment": "k - buffer (8 bytes)",
         "buffers": [{"contents": "zeros(8)", "size": 8}]},
        {"var": "$n", "private": False, "_comment": "n - scalar", "value": 0},
        {"var": "$s", "private": True, "_comment": "s - scalar", "value": 0},
        {"var": "$m", "private": False, "_comment": "m - buffer (8 bytes)",
         "buffers": [{"contents": "zeros(8)", "size": 8}]},
    ]
    return {
        "name": "unit",
        "json_template": template,
        "params_map": [("k", "$k"), ("n", "$n"), ("s", "$s"), ("m", "$m")],
        "c_params": {"k": "unsigned char *", "n": "size_t", "s": "size_t",
                     "m": "unsigned char *"},
        "havoc_vars": [],
        "input_equalities": list(equalities),
        "lane_contract": contract,
    }


def test_generated_seeds_keep_lane_copies_and_add_distinct_secret_twins(monkeypatch):
    program = parse_boogie(_KEY_PROGRAM)
    contract = entry_lane_contract(program)
    monkeypatch.setattr(
        gen_input, "_load_template_context",
        lambda *_args, **_kwargs: _context(contract))

    seeds = gen_input.generate_seed_inputs(Path("unit_pkg"), program=program)
    again = gen_input.generate_seed_inputs(Path("unit_pkg"), program=program)

    assert seeds == again  # deterministic
    copies = [name for name in seeds if "distinct_secret" not in name]
    twins = sorted(name for name in seeds if "distinct_secret" in name)
    assert copies == [
        "seed_00_zeros.input", "seed_01_ones.input",
        "seed_02_boundaries.input", "seed_03_alternating.input",
        "seed_04_random.input"]
    assert twins == [
        "seed_05_zeros_distinct_secret.input",
        "seed_06_ones_distinct_secret.input",
        "seed_07_boundaries_distinct_secret.input",
        "seed_08_alternating_distinct_secret.input",
        "seed_09_random_distinct_secret.input"]
    for copy_name, twin_name in zip(copies, twins):
        lane_copy = complete_declared_shadow_inputs(
            program, parse_input_text(seeds[copy_name]))
        twin = complete_declared_shadow_inputs(
            program, parse_input_text(seeds[twin_name]))
        assert classify_entry_lanes(
            contract, lane_copy).relation == ENTRY_LANE_PRIVATE_COPY
        assert classify_entry_lanes(
            contract, twin).relation == ENTRY_LANE_PRECONDITION
        # Same base lane; public shadows are copies; only private differs.
        for name in ("$k", "$n", "$s", "$n.shadow"):
            assert twin.variables[name] == lane_copy.variables[name] or (
                twin.variables[name].buffers == lane_copy.variables[name].buffers
                and twin.variables[name].value == lane_copy.variables[name].value)
        k = bytes.fromhex(twin.variables["$k"].buffers[0]["contents"][2:])
        k_shadow = bytes.fromhex(
            twin.variables["$k.shadow"].buffers[0]["contents"][2:])
        assert [k[i] != k_shadow[i] for i in range(8)] == [
            False, False, True, True, True, True, False, False]
        assert twin.variables["$s.shadow"].value != twin.variables["$s"].value
    # The lane-copy seeds are exactly what a contract without private_in gives.
    monkeypatch.setattr(
        gen_input, "_load_template_context",
        lambda *_args, **_kwargs: _context(None))
    assert {name: text for name, text in seeds.items() if name in copies} == (
        gen_input.generate_seed_inputs(Path("unit_pkg"), program=program))


def test_no_twin_when_a_private_input_cannot_be_drawn_exactly(monkeypatch):
    program = parse_boogie(_KEY_PROGRAM)
    contract = entry_lane_contract(program)
    for context in (
        _context(contract, equalities=[("$k", "$m")]),
        {**_context(contract), "lane_contract": dataclasses.replace(
            contract, unresolved=("{:private_in ...}",))},
    ):
        monkeypatch.setattr(
            gen_input, "_load_template_context",
            lambda *_args, _context=context, **_kwargs: _context)
        seeds = gen_input.generate_seed_inputs(Path("unit_pkg"), program=program)
        assert not [name for name in seeds if "distinct_secret" in name]


_BRANCH_PROGRAM = """
procedure main($k: i64, $k.shadow: i64, $n: i64, $n.shadow: i64);
requires {:public_in $n} true;
requires {:private_in $k} true;
requires ($n == $n.shadow);
implementation {:entrypoint} main($k: i64, $k.shadow: i64, $n: i64, $n.shadow: i64) {
  var $x: i64;
  var $x.shadow: i64;
entry:
  $x := $n + 1;
  $x.shadow := $n.shadow + 1;
  assert {:branch_assertion} (($k > 4) == ($k.shadow > 4));
  goto left, right;
left:
  assume ($k > 4);
  return;
right:
  assume !($k > 4);
  return;
}
"""


@pytest.mark.parametrize("name,text,relation,explored", [
    ("faithful",
     "// @params k:$k k_shadow:$k.shadow n:$n\n// @private\nsize_t k = 3;\n"
     "// @private\nsize_t k_shadow = 5;\nsize_t n = 2;\n",
     ENTRY_LANE_PRECONDITION, {"entry"}),
    ("lane_copy",
     "// @params k:$k n:$n\n// @private\nsize_t k = 3;\nsize_t n = 2;\n",
     ENTRY_LANE_PRIVATE_COPY, {"entry", "right"}),
])
def test_runner_keeps_the_prefix_of_a_faithful_execution_that_diverges(
        monkeypatch, tmp_path, capsys, name, text, relation, explored):
    pytest.importorskip("swoosh_interp")
    from interpreter import runner

    monkeypatch.setenv("SWOOSH_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    program = parse_boogie(_BRANCH_PROGRAM)
    input_file = tmp_path / f"{name}.input"
    input_file.write_text(text)

    result = runner.process_single_input(
        input_file, test_name="demo", test_path=tmp_path / "demo.pkl",
        program=program, field_sizes={})

    out = capsys.readouterr().out
    assert f"[TRACE_LANES] input={name} relation={relation}" in out
    assert result[0] == name and result[2] == explored
    trace_dir = tmp_path / "out" / "traces" / "demo"
    marker = trace_dir / f"{name}.explored_blocks.txt"
    assert marker.read_text().split() == sorted(explored)
    assert (trace_dir / f"{name}.trace.raw.zst").stat().st_size > 0
    if relation == ENTRY_LANE_PRECONDITION:
        assert (f"[ENTRY_PRECONDITION_PREFIX] input={name} "
                "status=assert_violation pc=3") in out
    else:
        assert "[ENTRY_PRECONDITION_PREFIX]" not in out


def test_runner_still_drops_a_lane_copy_that_fails_an_assertion(
        monkeypatch, tmp_path):
    pytest.importorskip("swoosh_interp")
    from interpreter import runner

    monkeypatch.setenv("SWOOSH_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    program = parse_boogie(_BRANCH_PROGRAM.replace(
        "assert {:branch_assertion} (($k > 4) == ($k.shadow > 4));",
        "assert ($k > 4);"))
    input_file = tmp_path / "copy.input"
    input_file.write_text(
        "// @params k:$k n:$n\n// @private\nsize_t k = 3;\nsize_t n = 2;\n")

    result = runner.process_single_input(
        input_file, test_name="demo", test_path=tmp_path / "demo.pkl",
        program=program, field_sizes={})

    assert result == ("copy", None, set())
    assert not (tmp_path / "out" / "traces" / "demo"
                / "copy.explored_blocks.txt").exists()


def test_runner_refuses_a_faithful_input_that_violates_the_entry_requires(
        monkeypatch, tmp_path):
    pytest.importorskip("swoosh_interp")
    from interpreter import runner
    from interpreter.errors import AssumeViolation

    monkeypatch.setenv("SWOOSH_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    program = parse_boogie(_BRANCH_PROGRAM.replace(
        "requires ($n == $n.shadow);",
        "requires ($n == $n.shadow);\nrequires ($n > 5);"))
    input_file = tmp_path / "faithful.input"
    input_file.write_text(
        "// @params k:$k k_shadow:$k.shadow n:$n\n// @private\nsize_t k = 3;\n"
        "// @private\nsize_t k_shadow = 5;\nsize_t n = 2;\n")

    with pytest.raises(AssumeViolation):
        runner.process_single_input(
            input_file, test_name="demo", test_path=tmp_path / "demo.pkl",
            program=program, field_sizes={})


_PUBLIC_PROGRAM = """
procedure main($x: i64, $x.shadow: i64);
requires {:public_in $x} true;
requires ($x == $x.shadow);
implementation {:entrypoint} main($x: i64, $x.shadow: i64) {
entry:
  CHECK;
  return;
}
"""


@pytest.mark.parametrize("check", ["assert ($x == 5)", "assume ($x > 5)"])
def test_a_target_without_private_inputs_rejects_inputs_as_before(
        monkeypatch, tmp_path, capsys, check):
    """No private lane is drawn there, so nothing about its runs changes:
    a failing assertion drops the input and a failing assumption raises."""
    pytest.importorskip("swoosh_interp")
    from interpreter import runner
    from interpreter.errors import AssumeViolation

    monkeypatch.setenv("SWOOSH_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    program = parse_boogie(_PUBLIC_PROGRAM.replace("CHECK", check))
    input_file = tmp_path / "seed_00.input"
    input_file.write_text("// @params x:$x\nsize_t x = 2;\n")

    if check.startswith("assume"):
        with pytest.raises(AssumeViolation):
            runner.process_single_input(
                input_file, test_name="demo", test_path=tmp_path / "demo.pkl",
                program=program, field_sizes={})
    else:
        result = runner.process_single_input(
            input_file, test_name="demo", test_path=tmp_path / "demo.pkl",
            program=program, field_sizes={})
        assert result == ("seed_00", None, set())
    out = capsys.readouterr().out
    assert "[TRACE_LANES] input=seed_00 relation=public_copy" in out
    assert "[ENTRY_PRECONDITION_PREFIX]" not in out


_INVARIANT_PROGRAM = """
procedure main($k: i64, $k.shadow: i64, $n: i64, $n.shadow: i64);
requires {:public_in $n} true;
requires {:private_in $k} true;
requires ($n == $n.shadow);
implementation {:entrypoint} main($k: i64, $k.shadow: i64, $n: i64, $n.shadow: i64) {
  var $c: i64;
  var $c.shadow: i64;
  var $c.pre: i64;
  var $y: i64;
entry:
  $c := $n + 1;
  $c.shadow := $n.shadow + 1;
  INVARIANT;
  $c.pre := $c;
  $y := $c.pre;
  return;
}
"""


@pytest.mark.parametrize("invariant,explored,reason", [
    # False on the stand-in of a never-assigned snapshot: the run goes on.
    ("assume {:loop_invariant} ($c.pre == $c);", {"entry"}, None),
    # False on assigned values: the model has no such run; it ends there.
    ("assume {:loop_invariant} ($c == 0);", {"entry"}, "verifier_assume"),
    # Holds: nothing changes.
    ("assume {:loop_invariant} ($c == $n + 1);", {"entry"}, None),
])
def test_a_faithful_execution_checks_the_verifier_assumptions(
        monkeypatch, tmp_path, capsys, invariant, explored, reason):
    pytest.importorskip("swoosh_interp")
    from interpreter import runner

    monkeypatch.setenv("SWOOSH_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)
    program = parse_boogie(_INVARIANT_PROGRAM.replace("INVARIANT;", invariant))
    faithful = tmp_path / "faithful.input"
    faithful.write_text(
        "// @params k:$k k_shadow:$k.shadow n:$n\n// @private\nsize_t k = 3;\n"
        "// @private\nsize_t k_shadow = 5;\nsize_t n = 2;\n")
    lane_copy = tmp_path / "copy.input"
    lane_copy.write_text(
        "// @params k:$k n:$n\n// @private\nsize_t k = 3;\nsize_t n = 2;\n")

    result = runner.process_single_input(
        faithful, test_name="demo", test_path=tmp_path / "demo.pkl",
        program=program, field_sizes={})
    out = capsys.readouterr().out
    assert result[2] == explored
    if reason is None:
        assert "[ENTRY_PRECONDITION_PREFIX]" not in out
    else:
        assert ("[ENTRY_PRECONDITION_PREFIX] input=faithful "
                f"status=assume_violation pc=3 block='entry' reason={reason}") in out
    # A lane copy never checks them: it runs to the end, as before.
    result = runner.process_single_input(
        lane_copy, test_name="demo", test_path=tmp_path / "demo.pkl",
        program=program, field_sizes={})
    out = capsys.readouterr().out
    assert result[2] == {"entry"}
    assert "[ENTRY_PRECONDITION_PREFIX]" not in out


def test_a_one_bit_secret_gets_a_one_bit_twin_or_none(monkeypatch):
    program = parse_boogie(_FLAG_PROGRAM.replace(
        "requires {:private_in $w} true;\n", ""))
    contract = entry_lane_contract(program)
    context = {
        "name": "unit",
        "json_template": [
            {"var": "$b", "private": True, "_comment": "b - scalar", "value": 0},
            {"var": "$w", "private": False, "_comment": "w - scalar", "value": 0},
        ],
        "params_map": [("b", "$b"), ("w", "$w")],
        "c_params": {"b": "_Bool", "w": "unsigned char"},
        "havoc_vars": [],
        "input_equalities": [],
        "lane_contract": contract,
    }
    monkeypatch.setattr(
        gen_input, "_load_template_context", lambda *_a, **_k: context)

    seeds = gen_input.generate_seed_inputs(Path("unit_pkg"), program=program)

    twins = {name: complete_declared_shadow_inputs(
                 program, parse_input_text(text))
             for name, text in seeds.items() if "distinct_secret" in name}
    assert twins  # zeros/ones/boundaries give in-width base values
    for twin in twins.values():
        base = twin.variables["$b"].value
        assert base in (0, 1)
        assert twin.variables["$b.shadow"].value == 1 - base
        assert classify_entry_lanes(
            contract, twin).relation == ENTRY_LANE_PRECONDITION
    # A seed variant whose base value is no one-bit value gets no twin.
    copies = {name: complete_declared_shadow_inputs(
                  program, parse_input_text(text))
              for name, text in seeds.items() if "distinct_secret" not in name}
    in_width = {name.split("_")[2].removesuffix(".input")
                for name, inputs in copies.items()
                if inputs.variables["$b"].value in (0, 1)}
    assert {name.split("_")[2] for name in twins} == in_width


def test_a_program_without_shadow_formals_is_one_execution():
    # Generality (2026-10-13): a program that is not a self-composed product has
    # no lanes; its executions classify single_execution (fix10: unresolved),
    # which is never model-faithful, exactly as before.
    program = parse_boogie("""
procedure main($x: i64, $y: i64);
requires {:public_in $x} true;
implementation {:entrypoint} main($x: i64, $y: i64) {
entry:
  return;
}
""")
    contract = entry_lane_contract(program)

    assert not contract.self_composed
    relation = classify_entry_lanes(contract, ProgramInputs({
        "$x": Input(name="$x", private=False, value=3),
        "$y": Input(name="$y", private=False, value=4)}))
    assert relation.relation == ENTRY_LANE_SINGLE
    assert relation.detail == "the entrypoint declares no shadow formal"
    assert not checks_verifier_assumes(relation.relation)
    assert ENTRY_LANE_SINGLE in ENTRY_LANE_RELATIONS
    assert set(ENTRY_LANE_RELATION_MEANINGS) == set(ENTRY_LANE_RELATIONS)
    product = entry_lane_contract(parse_boogie(_KEY_PROGRAM))
    assert product.self_composed
