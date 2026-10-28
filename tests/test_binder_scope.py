"""Quantifier binders in the Boogie -> cvc5 lowering and the term wire.

``utils_cvc5.convert_expr_cvc5`` scopes a quantifier's binders to its body:
they never enter ``state_cache.cached_id_to_cvc5`` (the program-symbol cache
a state cache's ``cvc5_var`` reads first), a binder named like a program
symbol is refused, and ``exists`` lowers to EXISTS.  ``cvc5_serde`` rebuilds
bound variables from the same ``(name, sort)`` registry and never decodes a
CONSTANT node as a bound variable or as a constant of another sort.
"""
from __future__ import annotations

import cvc5
import pytest
from cvc5 import Kind

import interpreter.utils.utils_cvc5 as U
from interpreter.parser.boogie_parser import bpl
from interpreter.utils.cvc5_serde import (
    Cvc5SerdeError,
    bound_variable,
    deserialize_cvc5_term,
    serialize_cvc5_term,
)

#: solvers outlive every term of this module (cvc5 crashes when a term is
#: collected after its solver)
_SOLVERS: list = []


def _solver():
    solver = cvc5.Solver()
    solver.setLogic("ALL")
    _SOLVERS.append(solver)
    return solver


@pytest.fixture(autouse=True)
def _integer_encoding(monkeypatch):
    monkeypatch.setattr(U, "_INTEGER_ENCODING", True)


class _Cache:
    def __init__(self, solver, names=()):
        self.solver = solver
        self.cached_id_to_cvc5 = {}
        integer = solver.getIntegerSort()
        self.declared = {name: solver.mkConst(integer, name) for name in names}
        self.declared["$M.0"] = solver.mkConst(solver.mkArraySort(integer, integer), "$M.0")

    def cvc5_var(self, name):
        if name in self.cached_id_to_cvc5:
            return self.cached_id_to_cvc5[name]
        term = self.declared.get(name)
        if term is not None:
            self.cached_id_to_cvc5[name] = term
        return term


def _lower(cache, text):
    to_cvc5 = U.make_to_cvc5(U.generate_cvc5_function_map(cache.solver), cache)
    return to_cvc5(bpl(text, kind="expr"), quantifier_handling=True)


def test_a_binder_named_like_a_program_symbol_is_refused():
    cache = _Cache(_solver(), ["$i2"])
    with pytest.raises(U.BinderScopeError, match="name of a program symbol"):
        _lower(cache, "(forall $i2: int :: $M.0[$i2] == 0)")
    assert cache.cvc5_var("$i2").getKind() == Kind.CONSTANT


def test_binders_are_scoped_and_shared_by_name_and_sort():
    solver = _solver()
    cache = _Cache(solver, ["$p"])
    text = "(forall k: int :: (($p <= k) && (k < ($p + 4))) ==> ($M.0[k] == 0))"
    first, second = _lower(cache, text), _lower(cache, text)
    assert first.getKind() == Kind.FORALL and first == second
    assert "k" not in cache.cached_id_to_cvc5
    assert first[0][0] == bound_variable(cache, solver, "k", solver.getIntegerSort())
    with pytest.raises(ValueError):
        _lower(cache, "k == 0")


def test_exists_lowers_to_exists_and_defaults_to_true():
    cache = _Cache(_solver())
    text = "(exists j: int :: $M.0[j] == 9)"
    assert _lower(cache, text).getKind() == Kind.EXISTS
    to_cvc5 = U.make_to_cvc5(U.generate_cvc5_function_map(cache.solver), cache)
    default = to_cvc5(bpl(text, kind="expr"))
    assert default.isBooleanValue() and default.getBooleanValue()


def test_wire_constant_never_decodes_as_a_bound_variable_or_another_sort():
    src = _solver()
    integer = src.getIntegerSort()
    wire = serialize_cvc5_term(src.mkTerm(
        Kind.EQUAL, src.mkConst(integer, "$a"), src.mkConst(integer, "$b")))
    dst = _solver()
    variable_cache = _Cache(dst, ["$b"])
    variable_cache.cached_id_to_cvc5["$a"] = dst.mkVar(dst.getIntegerSort(), "$a")
    with pytest.raises(Cvc5SerdeError):
        deserialize_cvc5_term(variable_cache, wire)
    other = _solver()
    sorted_cache = _Cache(other)
    bv32 = other.mkBitVectorSort(32)
    sorted_cache.declared.update({"$a": other.mkConst(bv32, "$a"),
                                  "$b": other.mkConst(bv32, "$b")})
    with pytest.raises(Cvc5SerdeError):
        deserialize_cvc5_term(sorted_cache, wire)


def test_wire_bound_variables_are_per_sort_and_stay_out_of_the_cache():
    src = _solver()
    xi = src.mkVar(src.getIntegerSort(), "x")
    xb = src.mkVar(src.mkBitVectorSort(64), "x")
    first = src.mkTerm(Kind.FORALL, src.mkTerm(Kind.VARIABLE_LIST, xi),
                       src.mkTerm(Kind.GEQ, xi, src.mkInteger(0)))
    second = src.mkTerm(Kind.EXISTS, src.mkTerm(Kind.VARIABLE_LIST, xb),
                        src.mkTerm(Kind.EQUAL, xb, src.mkBitVector(64, 0)))
    dst = _Cache(_solver())
    a = deserialize_cvc5_term(dst, serialize_cvc5_term(first))
    b = deserialize_cvc5_term(dst, serialize_cvc5_term(second))
    assert a[0][0].getSort().isInteger() and b[0][0].getSort().isBitVector()
    assert b.getKind() == Kind.EXISTS
    assert "x" not in dst.cached_id_to_cvc5
