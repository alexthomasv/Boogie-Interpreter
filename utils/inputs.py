"""Program input parsing and array/field metadata extraction."""

import copy
import os
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from interpreter.parser.declaration import (
    ImplementationDeclaration,
    ProcedureDeclaration,
)
from interpreter.parser.expression import BinaryExpression, StorageIdentifier
from interpreter.parser.statement import CallStatement
from interpreter.parser.specifications import RequiresClause

from interpreter.utils.program import (
    RE_SMACK,
    extract_boogie_variables,
    find_entry_point,
)

# ---------------------------------------------------------------------------
# Value helpers — expand shorthand in buffer contents / struct field values
# ---------------------------------------------------------------------------

_HELPER_RE = re.compile(r'^(zeros|ones|random)\((\d+)\)$')


def _expand_contents(value):
    """Expand value helper syntax in buffer/field contents.

    Supported:
      "zeros(N)"      -> "0x" + "00" * N
      "ones(N)"       -> "0x" + "ff" * N
      "random(N)"     -> "0x" + <N random bytes as hex>
      [0x00, 0x01, …] -> "0x" + hex-encoded bytes (C-style array)
      "0x..."         -> pass through unchanged
    """
    if isinstance(value, list):
        return "0x" + "".join(f"{b & 0xff:02x}" for b in value)
    if isinstance(value, str):
        m = _HELPER_RE.match(value.strip())
        if m:
            func, n = m.group(1), int(m.group(2))
            if func == "zeros":
                return "0x" + "00" * n
            elif func == "ones":
                return "0x" + "ff" * n
            elif func == "random":
                return "0x" + os.urandom(n).hex()
    return value


@dataclass
class Input:
    """Program input variable.

    Four kinds:
      - Scalar:    value is set (int)
      - Buffer:    buffers is a list of {"contents": "0x...", "size": N}
      - Struct:    struct is an ordered list of fields, each either:
                     {"name": ..., "size": N, "value": "0x..."}           — scalar field
                     {"name": ..., "size": N, "buffer": {"contents":..}}  — pointer field
      - Havoc seq: havoc_seq is a list[int] consumed in order by
                   successive havocs of the named variable.  Used to
                   pin SMACK-inlined ``__VERIFIER_nondet_int()``
                   calls (e.g. ``inline$__VERIFIER_nondet_int$0$$i0``)
                   so the interpreter can drive a specific concrete
                   counterexample path through nondet-driven loops.
                   When the sequence is exhausted, the interpreter
                   falls back to 0 (which naturally exits
                   ``while(__VERIFIER_nondet_int())`` loops).
    """
    name: str
    private: bool
    value: int | None = None
    buffers: list | None = None
    struct: list | None = None
    havoc_seq: list | None = None

    def __str__(self):
        if self.value is not None:
            return f"{self.name} <- {self.value}"
        if self.buffers:
            return f"{self.name} <- {len(self.buffers)} buffer(s)"
        if self.struct:
            return f"{self.name} <- struct({len(self.struct)} fields)"
        if self.havoc_seq is not None:
            return f"{self.name} <- havoc_seq({len(self.havoc_seq)})"
        return f"{self.name} <- (empty)"

    @property
    def struct_buffers(self):
        """Return the list of buffer dicts from pointer fields, in order."""
        if not self.struct:
            return []
        return [f['buffer'] for f in self.struct if 'buffer' in f]

    @property
    def struct_scalars(self):
        """Return the list of scalar field dicts, in order."""
        if not self.struct:
            return []
        return [f for f in self.struct if 'value' in f]


#: Policies for the initial value of a never-written memory cell
#: (``UninitializedMemory.policy``).
UNINITIALIZED_POLICIES = ("zero", "random")
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1


@dataclass(frozen=True)
class UninitializedMemory:
    """Initial values of never-written memory cells for one execution.

    In the Boogie model a memory map's entry contents are unconstrained: a
    cell no input, static or store initialized holds an arbitrary value that
    every read before the first write observes.  Without this (the default,
    ``ProgramInputs.uninitialized_memory is None``) the interpreter reads such
    a cell as 0.  With it, the cell reads its ``overlay`` value
    (``(map, address, value)``, the map named by its entry variable, e.g.
    ``$M.0.shadow``), else under ``policy="random"`` the value the seeded
    random function gives ``(seed, map, cell)`` (an element-width value),
    else 0; the run is fixed at that value from the first read on.  In the
    interpreter's byte-level memory an overlay value is the cell's element
    value and must fit the element width; in model memory (``model_semantics``
    runs of an integer-encoding package: the root-refutation confirmation)
    an overlay cell is the model's entry cell ``M[p]`` itself, any integer,
    read whole by a load of any width.  The native result then carries ``uninitialized_memory``
    (this configuration) and ``uninitialized_reads`` (every never-written
    cell the run read, with its value, first-read pc and source).  An overlay
    cell an input already initializes is an error, not an override.

    ``.input`` files state it with directives (``input_parser``)::

        // @uninitialized_policy random 12345
        // @uninitialized $M.0.shadow[1300] = 0x98
    """

    policy: str = "zero"
    seed: int | None = None
    overlay: tuple = ()

    def __post_init__(self):
        if self.policy not in UNINITIALIZED_POLICIES:
            raise ValueError(
                f"uninitialized-memory policy must be one of "
                f"{', '.join(UNINITIALIZED_POLICIES)}, got {self.policy!r}")
        if self.policy == "random":
            if type(self.seed) is not int or not 0 <= self.seed < (1 << 64):
                raise ValueError(
                    "uninitialized-memory policy 'random' needs a seed in [0, 2^64)")
        elif self.seed is not None:
            raise ValueError("an uninitialized-memory seed applies only to policy 'random'")
        cells: dict[tuple[str, int], int] = {}
        for row in self.overlay:
            if (type(row) is not tuple or len(row) != 3 or type(row[0]) is not str
                    or not row[0] or type(row[1]) is not int or type(row[2]) is not int):
                raise ValueError(
                    "an uninitialized-memory overlay row is (map name, address, value)")
            map_name, address, value = row
            if not (_I64_MIN <= address <= _I64_MAX and _I64_MIN <= value <= _I64_MAX):
                raise ValueError(
                    f"uninitialized-memory overlay {map_name}[{address}] = {value} "
                    "is outside 64 bits")
            previous = cells.setdefault((map_name, address), value)
            if previous != value:
                raise ValueError(
                    f"uninitialized-memory overlay names {map_name}[{address}] twice, "
                    f"with {previous} and {value}")
        object.__setattr__(self, "overlay", tuple(
            (m, a, v) for (m, a), v in sorted(cells.items())))

    @classmethod
    def from_overlay(cls, overlay, *, policy: str = "zero", seed: int | None = None):
        """From ``{map: {address: value}}`` (or ``(map, address, value)`` rows)."""
        if isinstance(overlay, dict):
            rows = [(str(m), int(a), int(v))
                    for m, cells in overlay.items() for a, v in dict(cells).items()]
        else:
            rows = [(str(m), int(a), int(v)) for m, a, v in overlay]
        return cls(policy=policy, seed=seed, overlay=tuple(rows))

    def payload(self) -> dict:
        """Canonical JSON form (the input digest and records carry it)."""
        return {"policy": self.policy, "seed": self.seed,
                "overlay": [list(row) for row in self.overlay]}

    def native_kwargs(self) -> dict:
        """``swoosh_interp.execute_inputs`` keyword arguments."""
        return {"uninitialized_policy": self.policy,
                "uninitialized_seed": self.seed,
                "uninitialized_overlay": list(self.overlay)}


class ProgramInputs:
    """Canonical input payload passed to the native interpreter.

    Shadow lanes are explicit data, not derived aliases. If the compiled
    program exposes ``name.shadow`` for a supplied input, ``variables`` must
    contain a separate ``Input`` under that exact key with the same payload
    kind. The native boundary rejects omitted or structurally mismatched
    shadow rows.  ``uninitialized_memory`` (``UninitializedMemory``; ``None``:
    a never-written cell reads 0) gives never-written memory cells their
    initial values.
    """

    #: (class default: objects pickled before the field existed read None)
    uninitialized_memory = None

    def __init__(self, variables: dict[str, Input], extra_data: bytes | None = None,
                 uninitialized_memory: UninitializedMemory | None = None):
        if type(variables) is not dict:
            raise TypeError("ProgramInputs.variables must be a dict")
        for name, value in variables.items():
            if type(name) is not str or not name:
                raise TypeError(
                    "ProgramInputs variable names must be non-empty strings")
            if type(value) is not Input:
                raise TypeError(
                    f"ProgramInputs[{name!r}] must be Input, got "
                    f"{type(value).__name__}")
            if value.name != name:
                raise ValueError(
                    f"ProgramInputs key {name!r} does not match Input.name "
                    f"{value.name!r}")
        if extra_data is not None and type(extra_data) is not bytes:
            raise TypeError("ProgramInputs.extra_data must be bytes or None")
        if (uninitialized_memory is not None
                and type(uninitialized_memory) is not UninitializedMemory):
            raise TypeError(
                "ProgramInputs.uninitialized_memory must be UninitializedMemory or None")
        self.variables = dict(variables)
        self.extra_data = extra_data
        self.uninitialized_memory = uninitialized_memory


def complete_declared_shadow_inputs(
    program,
    program_inputs: ProgramInputs,
) -> ProgramInputs:
    """Materialize omitted entrypoint shadow lanes at a pipeline boundary.

    Input files may compactly specify only a base lane.  Coverage and trace
    preparation call this helper before the strict native boundary so the
    executed payload still contains every shadow formal declared by the
    cross-product entrypoint.  An explicitly supplied shadow remains
    authoritative; an omitted one is a copy of its base lane.  A generated
    distinct-secret seed therefore states its private shadow lanes explicitly
    (``gen_input``) and leaves every other shadow lane to this copy.
    """
    return complete_shadow_lanes(
        _entry_shadow_parameter_names(program), program_inputs)


def complete_shadow_lanes(
    shadow_names,
    program_inputs: ProgramInputs,
) -> ProgramInputs:
    """Copy each omitted shadow lane in ``shadow_names`` from its base lane."""
    if not shadow_names:
        return program_inputs
    if type(program_inputs) is not ProgramInputs:
        raise TypeError("shadow completion requires ProgramInputs")

    missing = []
    for shadow_name in sorted(shadow_names):
        if shadow_name in program_inputs.variables:
            continue
        base_name = shadow_name.removesuffix(".shadow")
        if base_name in program_inputs.variables:
            missing.append((shadow_name, base_name))

    if not missing:
        return program_inputs

    variables = copy.deepcopy(program_inputs.variables)
    for shadow_name, base_name in missing:
        clone = copy.deepcopy(variables[base_name])
        clone.name = shadow_name
        variables[shadow_name] = clone
    return ProgramInputs(variables, extra_data=program_inputs.extra_data,
                         uninitialized_memory=program_inputs.uninitialized_memory)


# ---------------------------------------------------------------------------
# Compiled input channels: which names an input file may give a value
# ---------------------------------------------------------------------------
#
# The one owner of the channel contract.  A compiled program reads input
# values through exactly two kinds of channel: an entry formal of its
# entrypoint (``.shadow`` formals included), and the result of a nondet call
# (``__VERIFIER_nondet_*`` / ``__SMACK_nondet_*``; a ``havoc_seq`` / ``int_seq``
# of the input file, one value per execution of a call that assigns it).
# A ``.shadow`` name is a channel exactly when it is one of these: an entry
# ``.shadow`` formal, or the result of a nondet call (in a self-composed
# region the shadow lane calls its own nondet procedure).  Every other
# ``.shadow`` variable is computed by the program -- after a nondet call in
# the cross product the shadowing pass writes ``X.shadow := X``
# (``passes.transform.shadowing``) -- and is not an input.
#
# The materializer (``src.proof_receipt.counterexample``) and the native
# loader's shadow check (``build_native_input_meta`` ->
# ``shadow_input_channels`` -> ``input_state.rs``) both read this.


@dataclass(frozen=True)
class InputChannels:
    """The compiled entry implementation's input channels.

    ``nondet_calls`` / ``shadow_nondet_calls`` are ``(pc, symbol)`` pairs in
    the entry implementation's statement numbering
    (``initialize_code_metadata``).
    """

    entry_parameters: tuple[str, ...]
    entry_shadow_parameters: tuple[str, ...]
    nondet_calls: tuple[tuple[int, str], ...]
    shadow_nondet_calls: tuple[tuple[int, str], ...]

    def shadow_channel_kinds(self) -> dict[str, str]:
        """Every ``.shadow`` channel name -> ``entry`` | ``nondet``."""
        kinds = {name: "entry" for name in self.entry_shadow_parameters}
        for _pc, symbol in self.shadow_nondet_calls:
            kinds.setdefault(symbol, "nondet")
        return dict(sorted(kinds.items()))


def compiled_input_channels(program, implementation=None) -> InputChannels:
    """The input channels of ``program``'s entry implementation.

    ``implementation`` defaults to the ``{:entrypoint}`` implementation
    (``find_entry_point``).  Raises ``ValueError`` when there is none or an
    entry formal does not have exactly one name.
    """
    from interpreter.utils.program import (
        RE_SMACK_NONDET,
        RE_VERIFIER,
        initialize_code_metadata,
    )

    if implementation is None:
        implementation = find_entry_point(program)
    if implementation is None:
        raise ValueError("compiled program has no entrypoint")
    names = []
    shadow_names = []
    for parameter in getattr(implementation, "parameters", ()) or ():
        if len(parameter.names) != 1:
            raise ValueError("entry parameter does not have a singular name")
        symbol = str(parameter.names[0])
        (shadow_names if symbol.endswith(SHADOW_SUFFIX) else names).append(symbol)

    pc_to_stmt = initialize_code_metadata(implementation)[0]
    nondet_calls = []
    shadow_nondet_calls = []
    for pc, statement in sorted(pc_to_stmt.items()):
        if not isinstance(statement, CallStatement):
            continue
        procedure = str(getattr(
            getattr(statement, "procedure", None), "name", ""))
        if not (RE_VERIFIER.fullmatch(procedure)
                or RE_SMACK_NONDET.fullmatch(procedure)):
            continue
        for assignment in getattr(statement, "assignments", ()) or ():
            symbol = str(getattr(assignment, "name", assignment))
            if not symbol:
                continue
            pair = (int(pc), symbol)
            destination = (shadow_nondet_calls if symbol.endswith(SHADOW_SUFFIX)
                           else nondet_calls)
            if pair in destination:
                raise ValueError(
                    "compiled nondet call assigns one channel more than once")
            destination.append(pair)
    return InputChannels(
        entry_parameters=tuple(sorted(names)),
        entry_shadow_parameters=tuple(sorted(shadow_names)),
        nondet_calls=tuple(nondet_calls),
        shadow_nondet_calls=tuple(shadow_nondet_calls),
    )


def _entry_procedure_contract(program):
    """The entrypoint's procedure declaration (its contract), else the entry."""
    try:
        entry = find_entry_point(program)
    except Exception:
        return None
    if entry is None:
        return None
    for declaration in getattr(program, "declarations", ()) or ():
        if (
            isinstance(declaration, ProcedureDeclaration)
            and not isinstance(declaration, ImplementationDeclaration)
            and getattr(declaration, "name", None) == getattr(entry, "name", None)
            and getattr(declaration, "parameters", None)
        ):
            return declaration
    return entry


def _entry_shadow_parameter_names(program) -> frozenset[str]:
    """Return the shadow formals from the entrypoint's procedure contract."""
    source = _entry_procedure_contract(program)
    if source is None:
        return frozenset()

    names = []
    for parameter in getattr(source, "parameters", ()) or ():
        raw_names = getattr(parameter, "names", ()) or ()
        if len(raw_names) != 1:
            continue
        name = str(raw_names[0])
        if name.endswith(".shadow"):
            names.append(name)
    return frozenset(names)


# ---------------------------------------------------------------------------
# Entry lane contract: how the cross-product precondition relates the lanes
# ---------------------------------------------------------------------------
#
# The verifier's entry axioms (``AbductionState.initialize_annotated_vars``)
# relate the two lanes of the self-composed program:
#
# * every ``public_in`` input, and every memory map that no ``private_in``
#   names, is EQUAL across the lanes (the public ones are also materialized as
#   ordinary ``requires`` equalities, which the interpreter checks at entry);
# * every ``private_in`` element is DISTINCT across the lanes:
#   ``{:private_in $x}`` gives ``$x != $x.shadow``, and
#   ``{:private_in "$load.iN", $M, base, elem, bytes}`` (or the 4-attribute
#   per-byte form) gives ``M[base + i] != M.shadow[base.shadow + i]`` for
#   every element of the range.
#
# This section is the one owner of that relation on the input side: it
# resolves each ``private_in`` element range to an entry input, classifies a
# completed ``ProgramInputs`` against it, and draws a shadow lane that
# satisfies it.  Input generation (``gen_input``), the trace runner and the
# trace index's per-execution lane record all call it.

ENTRY_LANE_PRECONDITION = "entry_precondition"
ENTRY_LANE_PRIVATE_COPY = "private_copy"
ENTRY_LANE_PUBLIC_COPY = "public_copy"
ENTRY_LANE_OUTSIDE_PRECONDITION = "outside_precondition"
ENTRY_LANE_UNRESOLVED = "unresolved"
#: The program is not a self-composed product (its entrypoint declares no
#: ``.shadow`` formal): an execution is one run of it and has no second lane,
#: so no relation between lanes applies to it.
ENTRY_LANE_SINGLE = "single_execution"
ENTRY_LANE_RELATIONS = (
    ENTRY_LANE_PRECONDITION,
    ENTRY_LANE_PRIVATE_COPY,
    ENTRY_LANE_PUBLIC_COPY,
    ENTRY_LANE_OUTSIDE_PRECONDITION,
    ENTRY_LANE_UNRESOLVED,
    ENTRY_LANE_SINGLE,
)
ENTRY_LANE_RELATION_MEANINGS = {
    ENTRY_LANE_PRECONDITION: (
        "the lanes satisfy the entry precondition: the entry contract names "
        "private_in elements and, over the entry formals that have a .shadow "
        "formal, every private_in element (a byte of a buffer, or a scalar "
        "within its declared width) differs across the lanes and every other "
        "value is equal"),
    ENTRY_LANE_PRIVATE_COPY: (
        "the shadow lane is a copy of the base lane although private_in "
        "elements exist, so the lanes violate the private_in DISTINCT axioms"),
    ENTRY_LANE_PUBLIC_COPY: (
        "the entry contract names no private_in input and the shadow lane is "
        "a copy of the base lane: the lanes satisfy the precondition, but no "
        "private lane was drawn"),
    ENTRY_LANE_OUTSIDE_PRECONDITION: (
        "the lanes differ outside what the entry precondition admits"),
    ENTRY_LANE_UNRESOLVED: (
        "a private_in element range names no entry input, so the relation "
        "of differing lanes to the precondition is not determined"),
    ENTRY_LANE_SINGLE: (
        "the entrypoint declares no .shadow formal: the program is not a "
        "self-composed product, the execution is one run of the program, and "
        "no relation between lanes applies to it"),
}
_PRIVATE_IN_KEYS = ("private_in", "private_in.ref")
SHADOW_SUFFIX = ".shadow"


def checks_verifier_assumes(relation: str) -> bool:
    """Whether an execution with this entry lane relation runs model-faithful.

    An ``entry_precondition`` execution is the evidence for relations
    between the lanes, so the interpreter evaluates the verifier assumptions
    it otherwise skips (``{:loop_invariant}``, ``{:hhoudini}``,
    ``{:external_in}``, ``$isExternal`` and unmodelled quantified assumes):
    where one is false, either the free variables it constrains are recorded
    unknown or the run ends there, and the records published are that run's
    prefix.  Every other execution runs exactly as before.  The runner and
    the trace index both read this decision from here.
    """
    return relation == ENTRY_LANE_PRECONDITION


@dataclass(frozen=True)
class PrivateRegion:
    """One ``private_in`` element range resolved to an entry input.

    ``kind`` is ``scalar`` (``{:private_in $x}``: the input's value) or
    ``buffer`` (bytes ``[offset, offset + byte_size)`` of the input's single
    buffer).  A shadow lane that differs from the base lane in every byte of
    a buffer range differs in every element of it, whatever the element
    width, so the input side tracks bytes.  ``bits`` is a scalar's declared
    width (``i1``/``bv1`` -> 1, ``i8`` -> 8, ...); ``None`` for an unbounded
    ``int`` or a buffer.
    """

    param: str
    kind: str
    offset: int = 0
    byte_size: int = 0
    bits: int | None = None


def _declared_scalar_bits(type_) -> int | None:
    """The bit width of a declared scalar type, or ``None`` when unbounded."""
    name = getattr(type_, "name", None)
    if type(type_).__name__ == "BitvectorType":
        width = getattr(type_, "width", None)
        return int(width) if isinstance(width, int) and width > 0 else None
    if isinstance(name, str):
        match = re.fullmatch(r"(?:i|bv)(\d+)", name)
        if match:
            return int(match.group(1))
        if name == "ref":
            return 64
        if name == "bool":
            return 1
    if type(type_).__name__ == "BooleanType":
        return 1
    return None


def scalar_in_declared_domain(value: int, bits: int | None) -> bool:
    """Whether ``value`` is a value of a scalar declared ``bits`` wide.

    A one-bit scalar is ``{0, 1}`` (the verifier types ``i1``/``bv1`` so);
    a wider one admits its signed or unsigned reading; an unbounded ``int``
    admits every integer.
    """
    if bits is None:
        return True
    if bits == 1:
        return value in (0, 1)
    return -(1 << (bits - 1)) <= value < (1 << bits)


@dataclass(frozen=True)
class EntryLaneContract:
    """The entry ``private_in`` element ranges of one cross-product program.

    A program whose entrypoint declares no ``.shadow`` formal is not a
    self-composed product (``self_composed`` false): it has no lanes, and
    every execution of it classifies ``single_execution``.
    """

    shadow_params: frozenset[str]
    private_regions: tuple[PrivateRegion, ...]
    unresolved: tuple[str, ...]

    @property
    def resolved(self) -> bool:
        return not self.unresolved

    @property
    def self_composed(self) -> bool:
        """Whether the entrypoint declares a ``.shadow`` formal (two lanes)."""
        return bool(self.shadow_params)

    def regions_for(self, param: str) -> tuple[PrivateRegion, ...]:
        return tuple(
            region for region in self.private_regions if region.param == param)

    @property
    def private_params(self) -> tuple[str, ...]:
        return tuple(sorted({region.param for region in self.private_regions}))


@dataclass(frozen=True)
class EntryLaneRelation:
    """How one execution's entry inputs relate its two lanes (``single_execution``:
    the program has one lane)."""

    relation: str
    detail: str

    def __post_init__(self) -> None:
        if self.relation not in ENTRY_LANE_RELATIONS:
            raise ValueError(f"unknown entry lane relation {self.relation!r}")


def _literal_int(expression) -> int | None:
    from interpreter.parser.expression import FunctionApplication, IntegerLiteral

    if isinstance(expression, IntegerLiteral):
        return int(expression.value)
    if isinstance(expression, FunctionApplication):
        name = str(getattr(expression.function, "name", expression.function))
        values = [_literal_int(argument) for argument in (expression.arguments or ())]
        if len(values) == 2 and None not in values:
            if name.startswith("$mul."):
                return values[0] * values[1]
            if name.startswith("$add."):
                return values[0] + values[1]
    if isinstance(expression, BinaryExpression) and expression.op in ("+", "*"):
        lhs, rhs = _literal_int(expression.lhs), _literal_int(expression.rhs)
        if lhs is not None and rhs is not None:
            return lhs + rhs if expression.op == "+" else lhs * rhs
    return None


def _entry_param_offset(expression, params: frozenset[str]) -> tuple[str, int] | None:
    """``P`` or ``P + c`` (``$add.ref(P, c)``) for an entry parameter ``P``."""
    from interpreter.parser.expression import FunctionApplication

    if isinstance(expression, StorageIdentifier):
        name = str(expression.name)
        return (name, 0) if name in params else None
    lhs = rhs = None
    if isinstance(expression, FunctionApplication):
        name = str(getattr(expression.function, "name", expression.function))
        arguments = list(expression.arguments or ())
        if name.startswith("$add.") and len(arguments) == 2:
            lhs, rhs = arguments
    elif isinstance(expression, BinaryExpression) and expression.op == "+":
        lhs, rhs = expression.lhs, expression.rhs
    if lhs is None:
        return None
    for base, offset in ((lhs, rhs), (rhs, lhs)):
        resolved = _entry_param_offset(base, params)
        constant = _literal_int(offset)
        if resolved is not None and constant is not None:
            return resolved[0], resolved[1] + constant
    return None


def entry_lane_contract(program) -> EntryLaneContract:
    """Resolve the entrypoint's ``private_in`` ranges to entry inputs.

    A range whose base is not an entry parameter (or a constant offset from
    one) is recorded in ``unresolved`` with its attribute text: no input
    lane can be drawn for it, and lanes that differ cannot be classified.
    """
    source = _entry_procedure_contract(program)
    if source is None:
        return EntryLaneContract(frozenset(), (), ())
    shadow_params = _entry_shadow_parameter_names(program)
    params = frozenset(
        name.removesuffix(SHADOW_SUFFIX) for name in shadow_params)
    declared_types = {}
    for parameter in getattr(source, "parameters", ()) or ():
        for name in getattr(parameter, "names", ()) or ():
            declared_types[str(name)] = getattr(parameter, "type", None)
    regions: list[PrivateRegion] = []
    unresolved: list[str] = []
    for spec in getattr(source, "specifications", ()) or ():
        if not isinstance(spec, RequiresClause):
            continue
        for attribute in getattr(spec, "attributes", ()) or ():
            if getattr(attribute, "key", None) not in _PRIVATE_IN_KEYS:
                continue
            values = list(getattr(attribute, "values", ()) or ())
            text = str(attribute)
            if len(values) == 1:
                base = _entry_param_offset(values[0], params)
                if base is None or base[1] != 0:
                    unresolved.append(text)
                    continue
                regions.append(PrivateRegion(
                    base[0], "scalar",
                    bits=_declared_scalar_bits(declared_types.get(base[0]))))
                continue
            if len(values) in (4, 5):
                base = _entry_param_offset(values[2], params)
                byte_size = _literal_int(values[-1])
                if (base is None or byte_size is None or byte_size <= 0
                        or base[1] < 0):
                    unresolved.append(text)
                    continue
                regions.append(PrivateRegion(
                    base[0], "buffer", offset=base[1], byte_size=byte_size))
                continue
            unresolved.append(text)
    return EntryLaneContract(
        shadow_params=shadow_params,
        private_regions=tuple(regions),
        unresolved=tuple(unresolved),
    )


def _buffer_bytes(buffer) -> bytes | None:
    """The exact bytes of one buffer payload (contents padded to its size)."""
    try:
        size = int(buffer.get("size", 0) or 0)
        text = _expand_contents(buffer.get("contents", "0x"))
        if not isinstance(text, str):
            return None
        text = text[2:] if text.startswith("0x") else text
        data = bytes.fromhex(text)
    except (TypeError, ValueError, AttributeError):
        return None
    if size < 0:
        return None
    return (data + bytes(max(0, size - len(data))))[:size]


def _payload(value: "Input | None"):
    """Comparable payload of one input lane (name and privacy flag excluded)."""
    if value is None:
        return None
    if value.buffers is not None:
        buffers = []
        for buffer in value.buffers:
            data = _buffer_bytes(buffer)
            buffers.append(("unreadable", repr(buffer)) if data is None else data)
        return ("buffers", tuple(buffers))
    if value.struct is not None:
        return ("struct", repr(value.struct))
    if value.havoc_seq is not None:
        return ("havoc_seq", tuple(value.havoc_seq))
    return ("value", value.value)


def classify_entry_lanes(
    contract: EntryLaneContract,
    program_inputs: ProgramInputs,
) -> EntryLaneRelation:
    """Classify a completed ``ProgramInputs`` against the entry lane contract.

    ``entry_precondition`` requires private_in ranges and, for every entry
    parameter with a shadow formal: the two lanes have the same payload
    shape; every byte outside the parameter's private_in ranges (every value,
    for a parameter with none) is equal; and every private_in byte (or
    private scalar, within its declared width) differs.  With no private_in
    range, identical lanes are ``public_copy``.  A program without shadow
    formals is one execution with no lanes (``single_execution``).
    """
    if not contract.self_composed:
        return EntryLaneRelation(
            ENTRY_LANE_SINGLE, "the entrypoint declares no shadow formal")
    if type(program_inputs) is not ProgramInputs:
        raise TypeError("lane classification requires ProgramInputs")
    variables = program_inputs.variables
    identical = True
    violations: list[str] = []
    for shadow_name in sorted(contract.shadow_params):
        base_name = shadow_name.removesuffix(SHADOW_SUFFIX)
        base = variables.get(base_name)
        shadow = variables.get(shadow_name)
        base_payload, shadow_payload = _payload(base), _payload(shadow)
        if base_payload != shadow_payload:
            identical = False
        regions = contract.regions_for(base_name)
        if not regions:
            if base_payload != shadow_payload:
                violations.append(
                    f"{base_name}: lanes differ outside private_in")
            continue
        if base is None or shadow is None:
            violations.append(f"{base_name}: private_in input lane missing")
            continue
        if any(region.kind == "scalar" for region in regions):
            if not (
                base_payload[0] == "value" and shadow_payload[0] == "value"
                and len(regions) == 1
            ):
                violations.append(
                    f"{base_name}: private_in scalar is not a single value")
            elif base.value == shadow.value:
                violations.append(
                    f"{base_name}: private_in scalar equal across lanes")
            else:
                for lane, value in (("base", base.value),
                                    ("shadow", shadow.value)):
                    if not _scalar_in_domain(value, regions[0].bits):
                        violations.append(
                            f"{base_name}: {lane} private_in scalar {value} "
                            f"is outside its declared {regions[0].bits}-bit "
                            "type")
            continue
        if not (
            base_payload[0] == "buffers" and shadow_payload[0] == "buffers"
            and len(base_payload[1]) == 1 and len(shadow_payload[1]) == 1
            and isinstance(base_payload[1][0], bytes)
            and isinstance(shadow_payload[1][0], bytes)
        ):
            violations.append(
                f"{base_name}: private_in input is not one buffer")
            continue
        base_bytes, shadow_bytes = base_payload[1][0], shadow_payload[1][0]
        if len(base_bytes) != len(shadow_bytes):
            violations.append(f"{base_name}: lane buffer sizes differ")
            continue
        private: set[int] = set()
        for region in regions:
            end = region.offset + region.byte_size
            if end > len(base_bytes):
                violations.append(
                    f"{base_name}: private_in range [{region.offset}, {end}) "
                    f"exceeds the {len(base_bytes)}-byte input")
                break
            private.update(range(region.offset, end))
        else:
            equal_private = sorted(
                index for index in private
                if base_bytes[index] == shadow_bytes[index])
            differing_public = sorted(
                index for index in range(len(base_bytes))
                if index not in private
                and base_bytes[index] != shadow_bytes[index])
            if equal_private:
                violations.append(
                    f"{base_name}: {len(equal_private)} private_in byte(s) "
                    f"equal across lanes (first at {equal_private[0]})")
            if differing_public:
                violations.append(
                    f"{base_name}: {len(differing_public)} byte(s) outside "
                    f"private_in differ (first at {differing_public[0]})")
    if (contract.private_regions or contract.unresolved) and identical:
        return EntryLaneRelation(
            ENTRY_LANE_PRIVATE_COPY,
            "every input lane is a copy of the base lane")
    if contract.unresolved:
        return EntryLaneRelation(
            ENTRY_LANE_UNRESOLVED,
            "unresolved private_in: " + "; ".join(contract.unresolved))
    if violations:
        return EntryLaneRelation(
            ENTRY_LANE_OUTSIDE_PRECONDITION, "; ".join(violations))
    if not contract.private_regions:
        return EntryLaneRelation(
            ENTRY_LANE_PUBLIC_COPY,
            "no private_in input; every input lane is a copy of the base lane")
    return EntryLaneRelation(
        ENTRY_LANE_PRECONDITION,
        f"{len(contract.private_regions)} private_in range(s) differ in "
        "every element; every other input is equal across the lanes")


def draw_distinct_bytes(base: bytes, private: Iterable[int], rng) -> bytes:
    """A shadow buffer: each private byte drawn independently, unequal to base.

    Every byte index in ``private`` gets a value drawn uniformly from the 255
    values other than the base byte, independently of every other draw; every
    other byte is a copy of the base lane.  ``rng`` is a seeded
    ``random.Random`` so generated inputs are deterministic.
    """
    shadow = bytearray(base)
    for index in sorted(set(private)):
        shadow[index] = (base[index] + 1 + rng.randrange(255)) % 256
    return bytes(shadow)


def draw_distinct_scalar(
        base: int, rng, *, upper: int = 256, bits: int | None = None) -> int:
    """A private scalar's shadow, unequal to base, within its declared width.

    Drawn uniformly from ``[0, upper]`` capped at the largest value of a
    ``bits``-wide type, so a one-bit secret's shadow is the other bit.
    """
    if bits is not None:
        upper = min(upper, (1 << bits) - 1)
    if upper < 1:
        raise ValueError(f"no {bits}-bit value range to draw a shadow from")
    while True:
        value = rng.randrange(upper + 1)
        if value != base:
            return value


def _scalar_in_domain(value, bits: int | None) -> bool:
    """``scalar_in_declared_domain`` of a scalar input payload."""
    try:
        number = int(value) if isinstance(value, int) else int(
            str(value).strip(), 0)
    except (TypeError, ValueError):
        return False
    return scalar_in_declared_domain(number, bits)


def input_contract_from_requires(proc_decl, input_names=None) -> tuple[set[str], set[str]]:
    """Extract annotation privacy metadata for input-template rendering.

    This is not execution/precondition semantics.  Runtime input validity is
    driven only by ordinary ``requires`` expressions; the compiler materializes
    CT annotation specs such as ``public_in`` into those expressions in the
    final cross-product BPL.
    """
    public: set[str] = set()
    private: set[str] = set()
    if proc_decl is None:
        return public, private

    known = None
    if input_names is not None:
        known = {
            str(name) for name in input_names
            if str(name) and not str(name).endswith(".shadow")
        }

    for spec in getattr(proc_decl, "specifications", []) or []:
        if not isinstance(spec, RequiresClause):
            continue
        for attr in getattr(spec, "attributes", []) or []:
            key = getattr(attr, "key", None)
            if key not in {"public_in", "private_in"}:
                continue
            target = public if key == "public_in" else private
            target.update(_input_names_from_attr_values(
                getattr(attr, "values", []) or [], known))
    return public, private


def input_equalities_from_requires(
    proc_decl, input_names=None
) -> list[tuple[str, str]]:
    """Return direct, typed input equalities from ordinary preconditions.

    Only equality between two declared entry parameters is input metadata.
    Equalities involving globals, locals, or results remain semantic
    preconditions but do not constrain seed-field construction here.
    """
    if proc_decl is None:
        return []

    parameter_types: dict[str, str] = {}
    parameter_order: dict[str, int] = {}
    for declaration in getattr(proc_decl, "parameters", ()) or ():
        for raw_name in getattr(declaration, "names", ()) or ():
            name = str(raw_name)
            parameter_order[name] = len(parameter_order)
            parameter_types[name] = str(getattr(declaration, "type", ""))

    known = set(parameter_types)
    if input_names is not None:
        known &= {str(name) for name in input_names}

    pairs: list[tuple[str, str]] = []
    seen: set[frozenset[str]] = set()
    for spec in getattr(proc_decl, "specifications", ()) or ():
        if not isinstance(spec, RequiresClause):
            continue
        expression = getattr(spec, "expression", None)
        if not (
            isinstance(expression, BinaryExpression)
            and expression.op == "=="
            and isinstance(expression.lhs, StorageIdentifier)
            and isinstance(expression.rhs, StorageIdentifier)
        ):
            continue
        left = str(expression.lhs.name)
        right = str(expression.rhs.name)
        if left == right or left not in known or right not in known:
            continue
        if parameter_types[left] != parameter_types[right]:
            raise ValueError(
                "input equality requires matching parameter types: "
                f"{left}: {parameter_types[left]} != "
                f"{right}: {parameter_types[right]}"
            )
        key = frozenset((left, right))
        if key in seen:
            continue
        seen.add(key)
        if parameter_order[left] <= parameter_order[right]:
            pairs.append((left, right))
        else:
            pairs.append((right, left))
    return pairs


def _input_names_from_attr_values(values, known: set[str] | None) -> set[str]:
    if known is not None:
        text = " ".join(str(v) for v in values)
        return {
            name for name in known
            if re.search(rf"(?<![\w.$]){re.escape(name)}(?![\w.$])", text)
        }

    names = set()
    for value in values:
        name = getattr(value, "name", None)
        if not name or str(name).endswith(".shadow"):
            continue
        if str(name).startswith("$M."):
            continue
        names.add(str(name))
    return names


# ── Array / field metadata ───────────────────────────────────────────────

class ArrayInfo:
    def __init__(self, mem_map, base_ptr, offset, elem_size, num_elements):
        self.mem_map = mem_map
        self.base_ptr = base_ptr
        self.offset = offset
        self.elem_size = elem_size
        self.num_elements = num_elements

    def __str__(self):
        return f"ArrayInfo(mem_map={self.mem_map}, base_ptr={self.base_ptr}, elem_size={self.elem_size}, offset={self.offset}, num_elements={self.num_elements})"

    def __repr__(self):
        return self.__str__()


class FieldInfo:
    def __init__(self, var_name, mem_map, base_ptr, size, kind):
        self.var_name = var_name
        self.mem_map = mem_map
        self.base_ptr = base_ptr
        self.size = size
        self.kind = kind

    def __str__(self):
        return f"FieldInfo(var_name={self.var_name}, mem_map={self.mem_map}, base_ptr={self.base_ptr}, size={self.size})"

    def __repr__(self):
        return self.__str__()


def process_field_stmt(stmt, is_shadow):
    var_name = stmt.get_attribute("name")[0].name
    field_info = stmt.get_attribute("field")
    base_ptr = field_info[2]
    if is_shadow:
        mem_map = f"{field_info[1].name}.shadow"
        var_name = f"{var_name}.shadow"
    else:
        mem_map = field_info[1].name
    size = int(field_info[3].value)
    kind = "buffer" if stmt.has_attribute("array") else "value"
    return FieldInfo(var_name, mem_map, base_ptr, size, kind)


def process_array_stmt(stmt, is_shadow):
    array_info = stmt.get_attribute("array")
    offset = array_info[2]
    base_ptr_vars = extract_boogie_variables(offset)
    assert len(base_ptr_vars) == 1, f"Expected 1 base pointer variable, got {base_ptr_vars}"
    base_ptr = base_ptr_vars.pop()

    if is_shadow:
        mem_map = f"{array_info[1].name}.shadow"
        base_ptr = f"{base_ptr.name}.shadow"
    else:
        mem_map = array_info[1].name
        base_ptr = base_ptr.name
    elem_size = int(array_info[3].value)
    num_elements = int(array_info[4].value)
    return ArrayInfo(mem_map, base_ptr, offset, elem_size, num_elements)


def gather_field_info_stmts(proc):
    assert isinstance(proc, ProcedureDeclaration) and proc.body is not None, (
        f"expected a procedure with a body, got {type(proc)}"
    )
    field_info_stmts = []
    seen_offsets = set()
    for block in proc.body.blocks:
        for stmt in block.statements:
            if isinstance(stmt, CallStatement):
                if RE_SMACK.match(stmt.procedure.name):
                    if stmt.has_attribute("field"):
                        name_attr = stmt.get_attribute("name")
                        field_attr = stmt.get_attribute("field")
                        key = (name_attr[0].name, str(field_attr[2]))
                        if key not in seen_offsets:
                            seen_offsets.add(key)
                            field_info_stmts.append(stmt)
    return field_info_stmts


def gather_array_info_stmts(proc):
    assert isinstance(proc, ProcedureDeclaration) and proc.body is not None, (
        f"expected a procedure with a body, got {type(proc)}"
    )
    array_info_stmts = []
    for block in proc.body.blocks:
        for stmt in block.statements:
            if isinstance(stmt, CallStatement):
                if RE_SMACK.match(stmt.procedure.name):
                    if not stmt.has_attribute("array"):
                        continue
                    array_info_stmts.append(stmt)
    return array_info_stmts


def preprocess_external_inputs(proc):
    """Extract array and field metadata from BPL annotations.

    Returns:
        arr_map:   dict[name, list[ArrayInfo]]  — keyed by {:name} attribute
        field_map: dict[name, list[FieldInfo]]  — keyed by {:name} attribute
    """
    arr_map = defaultdict(list)
    field_map = defaultdict(list)
    array_stmts = gather_array_info_stmts(proc)
    field_stmts = gather_field_info_stmts(proc)
    for stmt in array_stmts:
        name_attr = stmt.get_attribute("name")
        name = name_attr[0].name if name_attr else None

        arr_info = process_array_stmt(stmt, False)
        key = name if name else arr_info.base_ptr
        arr_map[key].append(arr_info)

        arr_info_shadow = process_array_stmt(stmt, True)
        shadow_key = f"{key}.shadow" if name else arr_info_shadow.base_ptr
        arr_map[shadow_key].append(arr_info_shadow)

    for stmt in field_stmts:
        field_info = process_field_stmt(stmt, False)
        field_map[field_info.var_name].append(field_info)
        field_info_shadow = process_field_stmt(stmt, True)
        field_map[field_info_shadow.var_name].append(field_info_shadow)
    return arr_map, field_map


def gather_ptr_aliases(proc):
    """Collect {:ptr_alias first, this} equivalences from BPL annotations.

    Returns a dict {this_ptr: first_ptr} — both for base and .shadow variants.
    """
    aliases = {}
    for block in proc.body.blocks:
        for stmt in block.statements:
            if not isinstance(stmt, CallStatement):
                continue
            if not RE_SMACK.match(stmt.procedure.name):
                continue
            alias_attr_list = stmt.attributes if hasattr(stmt, "attributes") else []
            alias_attr = next((a for a in alias_attr_list if a.key == "ptr_alias"), None)
            if alias_attr is None or len(alias_attr.values) < 2:
                continue
            first = alias_attr.values[0].name
            this = alias_attr.values[1].name
            if first != this:
                aliases[this] = first
                aliases[f"{this}.shadow"] = f"{first}.shadow"
    return aliases
