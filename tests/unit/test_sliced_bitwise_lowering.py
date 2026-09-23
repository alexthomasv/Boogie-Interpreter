"""Simplification can create widths absent from the SMACK intrinsic table."""
from types import SimpleNamespace

import cvc5
import pytest
from cvc5 import Kind

from interpreter.utils import utils_cvc5 as u
from interpreter.utils.cvc5_serde import canonical_wire


@pytest.mark.parametrize("width", [3, 7, 13, 16, 31, 65, 129, 257])
@pytest.mark.parametrize("kind", [Kind.BITVECTOR_AND, Kind.BITVECTOR_OR, Kind.BITVECTOR_XOR])
@pytest.mark.parametrize("arity", [2, 3])
def test_slice_live_and_serialized_exact_integer_roundtrip(width, kind, arity):
    solver = cvc5.Solver()
    solver.setLogic("ALL")
    operands = [solver.mkTerm(solver.mkOp(Kind.INT_TO_BITVECTOR, width), solver.mkInteger(str(v)))
                for v in [-1, (1 << (width - 1)) + 1, -(1 << width) + 6][:arity]]
    original = solver.mkTerm(Kind.BITVECTOR_UBV_TO_INT, solver.mkTerm(kind, *operands))
    previous = u._INTEGER_ENCODING
    u.set_integer_encoding(True)
    try:
        for term in [original, canonical_wire(original)]:
            ast = u.cvc5_to_boogie_ast(term)
            converted = u.convert_expr_cvc5(u.generate_cvc5_function_map(solver),
                SimpleNamespace(cvc5_var=lambda name: None), solver, ast, True)
            assert solver.simplify(converted) == solver.simplify(original)
    finally:
        u.set_integer_encoding(previous)
