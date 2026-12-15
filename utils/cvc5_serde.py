"""Versioned cvc5 term serialization.

The cvc5 Python bindings wrap native objects, so Terms, Sorts and Ops are
not pickleable.  This module stores the inspectable term DAG in a small,
immutable Python representation that can be pickled, hashed locally, and
rehydrated into another solver instance.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import MutableMapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cvc5
import msgpack
from cachetools import LRUCache
from cvc5 import Kind, SortKind, Term


class Cvc5SerdeError(RuntimeError):
    """Raised when a serialized cvc5 term cannot be rebuilt."""


_SERDE_STATS = {
    "serialize_calls": 0,
    "serialize_hits": 0,
    "serialize_misses": 0,
    "serialize_nodes": 0,
    "serialize_ms": 0.0,
    "deserialize_calls": 0,
    "deserialize_cache_hits": 0,
    "deserialize_cache_misses": 0,
    "deserialize_root_cache_hits": 0,
    "deserialize_subterm_cache_hits": 0,
    "deserialize_nodes_rebuilt": 0,
    "deserialize_nodes_skipped": 0,
    "deserialize_nodes": 0,
    "deserialize_ms": 0.0,
    "deserialize_cache_writes": 0,
    "sort_cache_hits": 0,
    "sort_cache_misses": 0,
    "canonical_calls": 0,
    "canonical_hits": 0,
    "canonical_misses": 0,
    "canonical_nodes": 0,
    "canonical_ms": 0.0,
}

_MSGPACK_MIN_INT = -(1 << 63)
_MSGPACK_MAX_UINT = (1 << 64) - 1
_MSGPACK_BIGINT_EXT_CODE = 42


def _msgpack_bigint_ext_hook(code: int, data: bytes):
    if code != _MSGPACK_BIGINT_EXT_CODE:
        return msgpack.ExtType(code, data)
    try:
        return int(data.decode("ascii"))
    except Exception as exc:
        raise Cvc5SerdeError("invalid cvc5 serde bigint extension") from exc


def _msgpack_safe_obj(value):
    """Convert Python ints outside msgpack's native range into ext payloads."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        if _MSGPACK_MIN_INT <= value <= _MSGPACK_MAX_UINT:
            return value
        return msgpack.ExtType(_MSGPACK_BIGINT_EXT_CODE,
                               str(value).encode("ascii"))
    if isinstance(value, tuple):
        return tuple(_msgpack_safe_obj(item) for item in value)
    if isinstance(value, list):
        return [_msgpack_safe_obj(item) for item in value]
    if isinstance(value, dict):
        return {
            _msgpack_safe_obj(key): _msgpack_safe_obj(item)
            for key, item in value.items()
        }
    return value


def _pack_msgpack_obj(value, *, context: str) -> bytes:
    try:
        return msgpack.packb(_msgpack_safe_obj(value), use_bin_type=True)
    except Cvc5SerdeError:
        raise
    except Exception as exc:
        raise Cvc5SerdeError(
            f"failed to msgpack-encode cvc5 serde payload: {context}"
        ) from exc


def _unpack_msgpack_obj(data: bytes, *, context: str):
    try:
        return msgpack.unpackb(data, raw=False, ext_hook=_msgpack_bigint_ext_hook)
    except Cvc5SerdeError:
        raise
    except Exception as exc:
        raise Cvc5SerdeError(
            f"failed to msgpack-decode cvc5 serde payload: {context}"
        ) from exc


def reset_serde_stats() -> None:
    """Reset process-local cvc5 serialization counters."""
    for key in _SERDE_STATS:
        _SERDE_STATS[key] = 0.0 if key.endswith("_ms") else 0


def get_serde_stats(*, reset: bool = False) -> dict[str, int | float | dict]:
    """Return process-local cvc5 serialization counters.

    The cache info is included as a snapshot so perf reports can tell the
    difference between high serde volume and low cache effectiveness.
    """
    stats = dict(_SERDE_STATS)
    info = _serialize_cvc5_term_cached.cache_info()
    stats["serialize_cache"] = {
        "hits": info.hits,
        "misses": info.misses,
        "maxsize": info.maxsize,
        "currsize": info.currsize,
    }
    canonical_info = _canonical_term_bytes_cached.cache_info()
    stats["canonical_cache"] = {
        "hits": canonical_info.hits,
        "misses": canonical_info.misses,
        "maxsize": canonical_info.maxsize,
        "currsize": canonical_info.currsize,
    }
    if reset:
        reset_serde_stats()
    return stats


_COMMUTATIVE_KINDS = frozenset(
    {
        "EQUAL",
        "DISTINCT",
        "ADD",
        "MULT",
        "AND",
        "OR",
        "XOR",
        "BITVECTOR_ADD",
        "BITVECTOR_MULT",
        "BITVECTOR_AND",
        "BITVECTOR_OR",
        "BITVECTOR_XOR",
    }
)


@dataclass(frozen=True, slots=True)
class SerializedSort:
    kind: str
    args: tuple[Any, ...] = ()

    def to_obj(self):
        return _sort_to_obj(self)


@dataclass(frozen=True, slots=True)
class SerializedNode:
    kind: str
    sort: SerializedSort
    op_indices: tuple[int, ...] = ()
    value: int | bool | str | None = None
    symbol: str = ""
    children: tuple[int, ...] = ()

    def to_obj(self):
        return (
            self.kind,
            _sort_to_obj(self.sort),
            self.op_indices,
            self.value,
            self.symbol,
            self.children,
        )


def _sort_to_obj(sort: SerializedSort):
    return (sort.kind, tuple(_sort_arg_to_obj(a) for a in sort.args))


def _sort_arg_to_obj(arg):
    if isinstance(arg, SerializedSort):
        return _sort_to_obj(arg)
    return arg


def _sort_from_obj(obj) -> SerializedSort:
    kind, args = obj
    converted = []
    for arg in args:
        if isinstance(arg, (list, tuple)) and len(arg) == 2 and isinstance(arg[0], str):
            converted.append(_sort_from_obj(arg))
        else:
            converted.append(arg)
    return SerializedSort(kind, tuple(converted))


def term_from_obj(value) -> "SerializedCvc5TermV2":
    """Decode the canonical object emitted by ``SerializedCvc5TermV2.to_obj``.

    Proof receipts store this JSON-safe object form directly.  Keeping its
    decoder beside the byte codec gives every consumer one structural parser
    and the same validation rules.
    """
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or type(value[0]) is not int
        or type(value[1]) is not int
        or not isinstance(value[2], (list, tuple))
    ):
        raise Cvc5SerdeError("malformed serialized cvc5 term object")
    nodes = []
    for row in value[2]:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 6
            or not isinstance(row[0], str)
            or not isinstance(row[2], (list, tuple))
            or not isinstance(row[4], str)
            or not isinstance(row[5], (list, tuple))
            or any(type(child) is not int for child in row[5])
        ):
            raise Cvc5SerdeError("malformed serialized cvc5 node object")
        try:
            nodes.append(
                SerializedNode(
                    kind=row[0],
                    sort=_sort_from_obj(row[1]),
                    op_indices=tuple(row[2]),
                    value=row[3],
                    symbol=row[4],
                    children=tuple(row[5]),
                )
            )
        except Exception as exc:
            raise Cvc5SerdeError(
                "invalid serialized cvc5 node object"
            ) from exc
    try:
        return SerializedCvc5TermV2(value[0], value[1], tuple(nodes))
    except Exception as exc:
        raise Cvc5SerdeError("invalid serialized cvc5 term object") from exc


@dataclass(frozen=True, slots=True)
class SerializedCvc5TermV2:
    version: int
    root: int
    nodes: tuple[SerializedNode, ...]

    def __post_init__(self):
        if self.version != 2:
            raise Cvc5SerdeError(f"unsupported cvc5 term serialization version: {self.version}")
        if self.root < 0 or self.root >= len(self.nodes):
            raise Cvc5SerdeError(f"root node out of range: {self.root}")

    @property
    def node(self) -> SerializedNode:
        return self.nodes[self.root]

    @property
    def bitwidth(self) -> int:
        sort = self.node.sort
        if sort.kind == "BITVECTOR_SORT":
            return int(sort.args[0])
        if sort.kind == "SET_SORT" and sort.args and sort.args[0].kind == "BITVECTOR_SORT":
            return int(sort.args[0].args[0])
        return 0

    @property
    def value(self) -> int | bool | str | None:
        return self.node.value

    @property
    def bv_extract_start(self) -> int:
        return int(self.node.op_indices[1]) if self.node.kind == "BITVECTOR_EXTRACT" else 0

    @property
    def bv_extract_end(self) -> int:
        return int(self.node.op_indices[0]) if self.node.kind == "BITVECTOR_EXTRACT" else 0

    @property
    def bv_sign_extend_bitwidth(self) -> int:
        return int(self.node.op_indices[0]) if self.node.kind == "BITVECTOR_SIGN_EXTEND" else 0

    @property
    def bv_zero_extend_bitwidth(self) -> int:
        return int(self.node.op_indices[0]) if self.node.kind == "BITVECTOR_ZERO_EXTEND" else 0

    @property
    def array_element_width(self) -> int:
        sort = self.node.sort
        if sort.kind == "ARRAY_SORT" and sort.args[1].kind == "BITVECTOR_SORT":
            return int(sort.args[1].args[0])
        return 0

    @property
    def array_index_width(self) -> int:
        sort = self.node.sort
        if sort.kind == "ARRAY_SORT" and sort.args[0].kind == "BITVECTOR_SORT":
            return int(sort.args[0].args[0])
        return 0

    @property
    def children(self) -> tuple["SerializedCvc5TermV2", ...]:
        return tuple(SerializedCvc5TermV2(self.version, child, self.nodes) for child in self.node.children)

    def with_root(self, root: int) -> "SerializedCvc5TermV2":
        return SerializedCvc5TermV2(self.version, root, self.nodes)

    def to_obj(self):
        return (self.version, self.root, tuple(node.to_obj() for node in self.nodes))

    def to_bytes(self) -> bytes:
        return _pack_msgpack_obj(
            self.to_obj(),
            context=f"term bytes root={self.root} nodes={len(self.nodes)}",
        )

    def exact_fingerprint(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def canonical_bytes(self) -> bytes:
        return _pack_msgpack_obj(
            _canonical_node_obj(self, self.root),
            context=f"canonical term bytes root={self.root} nodes={len(self.nodes)}",
        )

    def canonical_fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def __repr__(self) -> str:
        return (
            f"SerializedCvc5TermV2(root={self.root}, kind={self.node.kind!r}, "
            f"children={list(self.node.children)}, symbol={self.node.symbol!r})"
        )


def _sort_signature(sort) -> SerializedSort:
    if sort.isBoolean():
        return SerializedSort("BOOLEAN_SORT")
    if sort.isInteger():
        return SerializedSort("INTEGER_SORT")
    if sort.isReal():
        return SerializedSort("REAL_SORT")
    if sort.isString():
        return SerializedSort("STRING_SORT")
    if sort.isBitVector():
        return SerializedSort("BITVECTOR_SORT", (int(sort.getBitVectorSize()),))
    if sort.isArray():
        return SerializedSort(
            "ARRAY_SORT",
            (_sort_signature(sort.getArrayIndexSort()), _sort_signature(sort.getArrayElementSort())),
        )
    if sort.isSet():
        return SerializedSort("SET_SORT", (_sort_signature(sort.getSetElementSort()),))
    if sort.isFunction():
        return SerializedSort(
            "FUNCTION_SORT",
            tuple(_sort_signature(s) for s in sort.getFunctionDomainSorts())
            + (_sort_signature(sort.getFunctionCodomainSort()),),
        )
    if sort.isUninterpretedSort():
        symbol = sort.getSymbol() if sort.hasSymbol() else str(sort)
        return SerializedSort("UNINTERPRETED_SORT", (symbol,))
    if sort.getKind() == SortKind.INTERNAL_SORT_KIND:
        return SerializedSort("INTERNAL_SORT_KIND")
    raise Cvc5SerdeError(f"unsupported cvc5 sort: {sort} ({sort.getKind()})")


def _sort_from_signature(solver, sig: SerializedSort):
    if sig.kind == "BOOLEAN_SORT":
        return solver.getBooleanSort()
    if sig.kind == "INTEGER_SORT":
        return solver.getIntegerSort()
    if sig.kind == "REAL_SORT":
        return solver.getRealSort()
    if sig.kind == "STRING_SORT":
        return solver.getStringSort()
    if sig.kind == "BITVECTOR_SORT":
        return solver.mkBitVectorSort(int(sig.args[0]))
    if sig.kind == "ARRAY_SORT":
        return solver.mkArraySort(
            _sort_from_signature(solver, sig.args[0]),
            _sort_from_signature(solver, sig.args[1]),
        )
    if sig.kind == "SET_SORT":
        return solver.mkSetSort(_sort_from_signature(solver, sig.args[0]))
    if sig.kind == "FUNCTION_SORT":
        domain = [_sort_from_signature(solver, s) for s in sig.args[:-1]]
        codomain = _sort_from_signature(solver, sig.args[-1])
        return solver.mkFunctionSort(domain, codomain)
    if sig.kind == "UNINTERPRETED_SORT":
        return solver.mkUninterpretedSort(str(sig.args[0]))
    if sig.kind == "INTERNAL_SORT_KIND":
        raise Cvc5SerdeError("internal cvc5 sort cannot be materialized directly")
    raise Cvc5SerdeError(f"unsupported serialized sort: {sig}")


def term_op_indices(term: Term) -> tuple[int, ...]:
    """Return the integer parameters carried by an indexed cvc5 operator.

    Operator indices are semantic identity, not presentation metadata.  For
    example ``extract[7:0](x)`` and ``extract[15:8](x)`` share a Kind, arity,
    and result sort but are different terms.
    """
    if not term.hasOp():
        return ()
    op = term.getOp()
    if not op.isIndexed():
        return ()
    indices = []
    for i in range(op.getNumIndices()):
        indices.append(int(op[i].getIntegerValue()))
    return tuple(indices)


def _term_payload(term: Term, kind_name: str):
    if kind_name in {"CONSTANT", "VARIABLE"}:
        try:
            return None, term.getSymbol()
        except RuntimeError:
            return None, str(term)
    if kind_name == "CONST_BITVECTOR":
        return int(term.getBitVectorValue(10)), ""
    if kind_name == "CONST_INTEGER":
        return int(term.getIntegerValue()), ""
    if kind_name == "CONST_BOOLEAN":
        return bool(term.getBooleanValue()), ""
    if kind_name == "CONST_RATIONAL":
        return str(term.getRealValue()), ""
    if kind_name == "CONST_STRING":
        return term.getStringValue(), ""
    return None, ""


def _serialize_uncached(term: Term) -> SerializedCvc5TermV2:
    stack = [(term, 0)]
    done: dict[Term, int] = {}
    nodes: list[SerializedNode] = []

    while stack:
        parent, idx = stack[-1]
        if parent in done:
            stack.pop()
            continue

        n = parent.getNumChildren()
        while idx < n and parent[idx] in done:
            idx += 1
        if idx < n:
            stack[-1] = (parent, idx + 1)
            stack.append((parent[idx], 0))
            continue

        stack.pop()
        kind_name = parent.getKind().name
        if kind_name not in cvc5.Kind.__members__:
            raise Cvc5SerdeError(f"unsupported cvc5 kind: {parent.getKind()}")
        value, symbol = _term_payload(parent, kind_name)
        node = SerializedNode(
            kind=kind_name,
            sort=_sort_signature(parent.getSort()),
            op_indices=term_op_indices(parent),
            value=value,
            symbol=symbol,
            children=tuple(done[parent[i]] for i in range(n)),
        )
        done[parent] = len(nodes)
        nodes.append(node)

    return SerializedCvc5TermV2(2, done[term], tuple(nodes))


@lru_cache(maxsize=20000)
def _serialize_cvc5_term_cached(term: Term) -> SerializedCvc5TermV2:
    return _serialize_uncached(term)


def serialize_cvc5_term(term: Term | SerializedCvc5TermV2) -> SerializedCvc5TermV2:
    if isinstance(term, SerializedCvc5TermV2):
        return term
    if not isinstance(term, Term):
        raise TypeError(f"expected cvc5.Term, got {type(term).__name__}")
    _SERDE_STATS["serialize_calls"] += 1
    before = _serialize_cvc5_term_cached.cache_info()
    t0 = time.perf_counter()
    serialized = _serialize_cvc5_term_cached(term)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    after = _serialize_cvc5_term_cached.cache_info()
    if after.hits > before.hits:
        _SERDE_STATS["serialize_hits"] += 1
    elif after.misses > before.misses:
        _SERDE_STATS["serialize_misses"] += 1
    _SERDE_STATS["serialize_nodes"] += len(serialized.nodes)
    _SERDE_STATS["serialize_ms"] += elapsed_ms
    return serialized


serialize_cvc5_term.cache_clear = _serialize_cvc5_term_cached.cache_clear  # type: ignore[attr-defined]
serialize_cvc5_term.cache_info = _serialize_cvc5_term_cached.cache_info  # type: ignore[attr-defined]


# A cachetools LRU hit updates recency. A concurrent eviction between its
# lookup and update can leave a key in the ordering with no backing value,
# breaking a later insertion. Protect both reads and writes. Keep locks out
# of checkpointed state and leave solver work and callbacks outside the lock.
_TERM_CACHE_LOCK = threading.RLock()


def _reset_term_cache_lock():
    global _TERM_CACHE_LOCK
    _TERM_CACHE_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_term_cache_lock)


def _ensure_term_cache(state_cache):
    # Solver-identity guard: cached Terms belong to the solver (term manager)
    # that built them. Handing a stale-manager Term to a new solver is the
    # documented cvc5 footgun (wrong results / native crash), so the cache
    # dies with the solver instead of relying on manual clears.
    solver = getattr(state_cache, "solver", None)
    cache = getattr(state_cache, "cvc5_term_cache", None)
    bound = getattr(state_cache, "_cvc5_term_cache_solver", None)
    if cache is None or bound is not solver:
        cache = LRUCache(maxsize=50000)
        state_cache.cvc5_term_cache = cache
        state_cache._cvc5_term_cache_solver = solver
    return cache


def _subterm_cache_keys(root_term: SerializedCvc5TermV2):
    keys = {}
    digests = {}
    for idx, node in enumerate(root_term.nodes):
        payload = (
            node.kind,
            _sort_to_obj(node.sort),
            node.op_indices,
            node.value,
            node.symbol,
            tuple(digests[child] for child in node.children),
        )
        packed = _pack_msgpack_obj(
            payload,
            context=(
                f"subterm cache key idx={idx} kind={node.kind} "
                f"sort={node.sort} value={node.value!r}"
            ),
        )
        digest = hashlib.sha256(packed).hexdigest()
        digests[idx] = digest
        keys[idx] = ("hollow-v2-subterm", digest)
    return keys


def _ensure_sort_cache(state_cache):
    # Same solver-identity guard as the term cache: Sorts are also bound to
    # their term manager.
    solver = getattr(state_cache, "solver", None)
    cache = getattr(state_cache, "cvc5_sort_cache", None)
    bound = getattr(state_cache, "_cvc5_sort_cache_solver", None)
    if cache is None or bound is not solver:
        cache = {}
        state_cache.cvc5_sort_cache = cache
        state_cache._cvc5_sort_cache_solver = solver
    return cache


def _sort_from_signature_cached(state_cache, sig: SerializedSort):
    cache = _ensure_sort_cache(state_cache)
    cached = cache.get(sig)
    if cached is not None:
        _SERDE_STATS["sort_cache_hits"] += 1
        return cached
    _SERDE_STATS["sort_cache_misses"] += 1
    sort = _sort_from_signature(state_cache.solver, sig)
    cache[sig] = sort
    return sort


def _lookup_free_const(state_cache, node: SerializedNode):
    """The program constant a serialized CONSTANT node names, or None.

    A CONSTANT node is rebuilt only as a CONSTANT of the node's own sort.  A
    same-named entry that is a bound VARIABLE, or a constant of another sort,
    is a different symbol: decoding it as this node would change the term's
    meaning, so it fails closed (``Cvc5SerdeError``) instead.
    """
    cvc5_var = getattr(state_cache, "cvc5_var", None)
    if cvc5_var is None:
        return None
    term = cvc5_var(node.symbol)
    if term is None or not _free_const_matches_node(term, node):
        return None
    if term.getKind() != Kind.CONSTANT:
        raise Cvc5SerdeError(
            f"serialized constant {node.symbol!r} names a {term.getKind().name} "
            "in this state cache, not a constant")
    sort = _sort_from_signature_cached(state_cache, node.sort)
    if term.getSort() != sort:
        raise Cvc5SerdeError(
            f"serialized constant {node.symbol!r} has sort {sort}; this state "
            f"cache's {node.symbol!r} has sort {term.getSort()}")
    return term


def _free_const_matches_node(term: Term, node: SerializedNode) -> bool:
    """Return whether a cached free-constant term still has node's symbol.

    Serialized CONSTANT nodes preserve program symbols such as ``$0``.  A cache
    entry keyed by that symbol must not be allowed to point at a BV literal
    value ``0``; otherwise decode collapses a program variable/constant into a
    literal and the agent sees a different proof obligation vocabulary.
    """
    try:
        return term.getSymbol() == node.symbol
    except Exception:
        return False


def _remember_free_const(state_cache, name: str, term: Term):
    put_runtime = getattr(state_cache, "put_runtime_cvc5_var", None)
    if callable(put_runtime):
        put_runtime(name, term)
        return
    cache = getattr(state_cache, "cached_id_to_cvc5", None)
    if isinstance(cache, MutableMapping):
        cache[name] = term


def bound_variable(state_cache, solver, name: str, sort) -> Term:
    """The one bound ``VARIABLE`` named ``name`` of sort ``sort``.

    Bound variables live in their own registry, keyed by ``(name, sort)``,
    never in ``state_cache.cached_id_to_cvc5`` (the program-symbol cache that
    ``StateCache.cvc5_var`` reads first): a binder can never stand in for a
    program symbol of the same name.  Every quantifier that binds the same
    name at the same sort gets the same cvc5 term -- whether it is lowered
    from Boogie (``utils_cvc5.convert_expr_cvc5``) or rebuilt from a wire
    (``deserialize_cvc5_term``) -- so a binder and its body leaves agree
    across separate calls, as cvc5 requires.  A different sort is a different
    variable.  The registry belongs to ``solver``; a new solver starts a new
    one.
    """
    held = getattr(state_cache, "_bound_variable_registry", None)
    if (not isinstance(held, tuple) or len(held) != 2
            or held[0] is not solver):
        held = (solver, {})
        try:
            state_cache._bound_variable_registry = held
        except Exception:
            # a state cache that takes no attribute: this call's binder and
            # body still share one term (the caller's scope), later calls
            # mint their own
            pass
    registry = held[1]
    key = (str(name), sort)
    variable = registry.get(key)
    if variable is None:
        variable = solver.mkVar(sort, str(name))
        registry[key] = variable
    if variable.getSort() != sort or variable.getKind() != Kind.VARIABLE:
        raise Cvc5SerdeError(
            f"bound variable registry entry for {name!r} is not a {sort} variable")
    return variable


def deserialize_cvc5_term(
    state_cache,
    root_term: SerializedCvc5TermV2 | Term,
    *,
    free_const_lookup_exclusions: frozenset[str] = frozenset(),
) -> Term:
    """Rebuild ``root_term`` in ``state_cache``'s solver.

    ``free_const_lookup_exclusions`` is used when the lookup itself is the
    source of the serialized term. In particular, a cold worker reading a
    runtime-overlay constant must rebuild that constant instead of recursively
    looking up the same overlay key.
    """
    if isinstance(root_term, Term):
        return root_term
    if not isinstance(root_term, SerializedCvc5TermV2):
        raise TypeError(f"expected serialized cvc5 term, got {type(root_term).__name__}")

    _SERDE_STATS["deserialize_calls"] += 1
    _SERDE_STATS["deserialize_nodes"] += len(root_term.nodes)
    t0 = time.perf_counter()
    try:
        cache_keys = _subterm_cache_keys(root_term)
    except Cvc5SerdeError as exc:
        raise Cvc5SerdeError(
            "failed to compute cvc5 deserialize cache keys "
            f"root={root_term.root} nodes={len(root_term.nodes)}"
        ) from exc
    root_cache_key = cache_keys[root_term.root]
    with _TERM_CACHE_LOCK:
        global_cache = _ensure_term_cache(state_cache)
        root_hit = global_cache.get(root_cache_key)
    if root_hit is not None:
        _SERDE_STATS["deserialize_cache_hits"] += 1
        _SERDE_STATS["deserialize_root_cache_hits"] += 1
        _SERDE_STATS["deserialize_ms"] += (time.perf_counter() - t0) * 1000
        return root_hit
    _SERDE_STATS["deserialize_cache_misses"] += 1

    solver = state_cache.solver
    memo: dict[int, Term] = {}
    rebuilt: dict[int, Term] = {}
    for idx, node in enumerate(root_term.nodes):
        subterm = root_term.with_root(idx)
        cache_key = cache_keys[idx]
        with _TERM_CACHE_LOCK:
            cached = global_cache.get(cache_key)
        if cached is not None:
            if node.kind == "CONSTANT" and not _free_const_matches_node(
                    cached, node):
                cached = None
            else:
                memo[idx] = cached
                _SERDE_STATS["deserialize_cache_hits"] += 1
                _SERDE_STATS["deserialize_subterm_cache_hits"] += 1
                _SERDE_STATS["deserialize_nodes_skipped"] += 1
                continue
        try:
            child_terms = [memo[child] for child in node.children]
            kind = Kind[node.kind]

            if node.kind == "CONSTANT":
                res = None
                if node.symbol not in free_const_lookup_exclusions:
                    res = _lookup_free_const(state_cache, node)
                if res is None:
                    res = solver.mkConst(_sort_from_signature_cached(state_cache, node.sort), node.symbol)
                    _remember_free_const(state_cache, node.symbol, res)
            elif node.kind == "VARIABLE":
                # Bound variables are rebuilt through the same registry as
                # source conversion (``bound_variable``, keyed by name and
                # sort): if a forall's VARIABLE_LIST and body are
                # deserialized from separate nodes/calls, fresh mkVar() calls
                # with the same symbol are not interchangeable to cvc5 (the
                # body leaf would be a free variable).  The registry is not
                # the program-symbol cache, so a binder never replaces a
                # program constant of the same name.
                res = bound_variable(
                    state_cache, solver, node.symbol,
                    _sort_from_signature_cached(state_cache, node.sort))
            elif node.kind == "CONST_BITVECTOR":
                res = solver.mkBitVector(subterm.bitwidth, int(node.value))
            elif node.kind == "CONST_BOOLEAN":
                res = solver.mkBoolean(bool(node.value))
            elif node.kind == "CONST_INTEGER":
                res = solver.mkInteger(str(int(node.value)))
            elif node.kind == "CONST_RATIONAL":
                res = solver.mkReal(str(node.value))
            elif node.kind == "CONST_STRING":
                res = solver.mkString(str(node.value))
            elif node.kind == "SET_EMPTY":
                res = solver.mkEmptySet(_sort_from_signature_cached(state_cache, node.sort))
            elif node.kind in {"BITVECTOR_EXTRACT", "BITVECTOR_SIGN_EXTEND", "BITVECTOR_ZERO_EXTEND", "INT_TO_BITVECTOR"}:
                res = solver.mkTerm(solver.mkOp(kind, *node.op_indices), *child_terms)
            else:
                res = solver.mkTerm(kind, *child_terms)
            memo[idx] = res
            rebuilt[idx] = res
            _SERDE_STATS["deserialize_nodes_rebuilt"] += 1
        except Exception as exc:
            raise Cvc5SerdeError(
                "failed to deserialize cvc5 node "
                f"{idx}: kind={node.kind} sort={node.sort} children={node.children}"
            ) from exc

    with _TERM_CACHE_LOCK:
        for idx, term in rebuilt.items():
            global_cache[cache_keys[idx]] = term
            _SERDE_STATS["deserialize_cache_writes"] += 1
    _SERDE_STATS["deserialize_ms"] += (time.perf_counter() - t0) * 1000
    return memo[root_term.root]


def _const_node_obj(node: SerializedNode):
    if node.kind == "CONST_BITVECTOR":
        return ("bv", node.value, node.sort.args[0])
    if node.kind == "CONST_INTEGER":
        return ("int", node.value)
    if node.kind == "CONST_BOOLEAN":
        return ("bool", bool(node.value))
    if node.kind == "CONST_RATIONAL":
        return ("real", str(node.value))
    if node.kind == "CONST_STRING":
        return ("string", str(node.value))
    if node.kind in {"CONSTANT", "VARIABLE"}:
        return (node.kind.lower(), node.symbol, _sort_to_obj(node.sort))
    return None


def _canonical_node_obj(term: SerializedCvc5TermV2, idx: int):
    node = term.nodes[idx]
    const_obj = _const_node_obj(node)
    if const_obj is not None:
        return const_obj

    children = tuple(_canonical_node_obj(term, child) for child in node.children)

    # cvc5 commonly simplifies x * 2 into concat(extract(x), #b0).  Treat
    # that artifact as multiplication by a power of two for fingerprints.
    if node.kind == "BITVECTOR_CONCAT" and len(node.children) == 2:
        hi = term.nodes[node.children[0]]
        lo = term.nodes[node.children[1]]
        if hi.kind == "BITVECTOR_EXTRACT" and lo.kind == "CONST_BITVECTOR" and lo.value == 0:
            shift = lo.sort.args[0] if lo.sort.kind == "BITVECTOR_SORT" else 0
            inner_idx = hi.children[0] if hi.children else None
            if inner_idx is not None:
                inner = _canonical_node_obj(term, inner_idx)
                width = node.sort.args[0] if node.sort.kind == "BITVECTOR_SORT" else shift
                children = tuple(sorted((inner, ("bv", 1 << int(shift), width)), key=repr))
                return ("BITVECTOR_MULT", _sort_to_obj(node.sort), (), children)

    if node.kind in _COMMUTATIVE_KINDS:
        children = tuple(sorted(children, key=repr))
    return (node.kind, _sort_to_obj(node.sort), node.op_indices, children)


def canonical_wire(term) -> SerializedCvc5TermV2:
    """Return deterministic wire bytes for an *already canonicalized* term.

    This is the final representation step of the predicate canonicalizer
    (``src.solver.predicate.canonicalize_predicate``), not another semantic
    canonicalizer.  It does not simplify, rewrite, or decide equivalence.  It
    only removes cvc5's process-local DAG numbering and commutative-child-
    order nondeterminism from the canonicalizer's result.

    Lives HERE (beside ``_canonical_node_obj``) so both canonical projections
    — the fingerprint object and the wire — share the ONE
    ``_COMMUTATIVE_KINDS`` set; a second independently-maintained set was the
    identity-drift footgun this fold removes.
    """
    serialized = serialize_cvc5_term(term)
    records: dict = {}

    def visit(idx):
        hit = records.get(idx)
        if hit is not None:
            return hit
        node = serialized.nodes[idx]
        children = [visit(child) for child in node.children]
        if node.kind in _COMMUTATIVE_KINDS:
            children.sort(key=lambda child: repr(child[0]))

        if node.kind == "CONST_BITVECTOR":
            identity = ("bv", node.value, node.sort.args[0])
        elif node.kind == "CONST_INTEGER":
            identity = ("int", node.value)
        elif node.kind == "CONST_BOOLEAN":
            identity = ("bool", bool(node.value))
        elif node.kind in {"CONSTANT", "VARIABLE"}:
            identity = (node.kind.lower(), node.symbol,
                        _sort_to_obj(node.sort))
        else:
            identity = (
                node.kind,
                _sort_to_obj(node.sort),
                node.op_indices,
                node.value,
                node.symbol,
                tuple(child[0] for child in children),
            )
        record = (identity, node, tuple(children))
        records[idx] = record
        return record

    root_record = visit(serialized.root)
    emitted: dict = {}
    nodes: list = []

    def emit(record):
        identity, node, children = record
        hit = emitted.get(identity)
        if hit is not None:
            return hit
        child_indices = tuple(emit(child) for child in children)
        out = SerializedNode(
            kind=node.kind,
            sort=node.sort,
            op_indices=node.op_indices,
            value=node.value,
            symbol=node.symbol,
            children=child_indices,
        )
        index = len(nodes)
        nodes.append(out)
        emitted[identity] = index
        return index

    root = emit(root_record)
    return SerializedCvc5TermV2(2, root, tuple(nodes))


@lru_cache(maxsize=200000)
def _canonical_term_bytes_cached(term: SerializedCvc5TermV2) -> bytes:
    return term.canonical_bytes()


def canonical_term_bytes(term: Term | SerializedCvc5TermV2) -> bytes:
    serialized = serialize_cvc5_term(term)
    _SERDE_STATS["canonical_calls"] += 1
    before = _canonical_term_bytes_cached.cache_info()
    t0 = time.perf_counter()
    out = _canonical_term_bytes_cached(serialized)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    after = _canonical_term_bytes_cached.cache_info()
    if after.hits > before.hits:
        _SERDE_STATS["canonical_hits"] += 1
    elif after.misses > before.misses:
        _SERDE_STATS["canonical_misses"] += 1
    _SERDE_STATS["canonical_nodes"] += len(serialized.nodes)
    _SERDE_STATS["canonical_ms"] += elapsed_ms
    return out


def canonical_term_fingerprint(term: Term | SerializedCvc5TermV2) -> str:
    return hashlib.sha256(canonical_term_bytes(term)).hexdigest()


def hollow_to_str(term: SerializedCvc5TermV2 | None, max_depth: int = 8) -> str:
    if term is None:
        return "<None>"
    if max_depth <= 0:
        return "..."
    # Accept a LIVE cvc5.Term as well as the serialized form: callers render
    # ``predicate.predicate``, which may not have round-tripped through pickle
    # (an in-process Predicate holds a live Term). ``serialize_cvc5_term`` is an
    # identity no-op on an already-serialized term, so the hollow path is
    # unchanged; only a live term is normalized before the ``.node`` walk.
    if isinstance(term, Term):
        term = serialize_cvc5_term(term)
    node = term.node
    if node.kind in {"CONSTANT", "VARIABLE"}:
        return node.symbol or f"<{node.kind}>"
    if node.kind == "CONST_BITVECTOR":
        return f"{node.value}bv{term.bitwidth}"
    if node.kind == "CONST_INTEGER":
        return str(node.value)
    if node.kind == "CONST_BOOLEAN":
        return "true" if node.value else "false"
    if node.kind == "CONST_RATIONAL":
        return str(node.value)
    if node.kind == "CONST_STRING":
        return repr(str(node.value))
    if node.kind == "SET_EMPTY":
        return "{}"

    kids = [hollow_to_str(child, max_depth - 1) for child in term.children]
    if node.kind == "SELECT" and len(kids) == 2:
        return f"{kids[0]}[{kids[1]}]"
    if node.kind == "STORE" and len(kids) == 3:
        return f"store({kids[0]}, {kids[1]}, {kids[2]})"
    if node.kind == "ITE" and len(kids) == 3:
        return f"ite({kids[0]}, {kids[1]}, {kids[2]})"
    if node.kind == "BITVECTOR_EXTRACT" and len(kids) == 1:
        return f"({kids[0]})[{term.bv_extract_end}:{term.bv_extract_start}]"
    if node.kind == "BITVECTOR_SIGN_EXTEND" and len(kids) == 1:
        return f"sext{term.bv_sign_extend_bitwidth}({kids[0]})"
    if node.kind == "BITVECTOR_ZERO_EXTEND" and len(kids) == 1:
        return f"zext{term.bv_zero_extend_bitwidth}({kids[0]})"
    if node.kind == "BITVECTOR_CONCAT":
        return "concat(" + ", ".join(kids) + ")"
    infix = {
        "EQUAL": "==",
        "DISTINCT": "!=",
        "ADD": "+",
        "MULT": "*",
        "SUB": "-",
        "BITVECTOR_ADD": "+",
        "BITVECTOR_MULT": "*",
        "BITVECTOR_SUB": "-",
        "BITVECTOR_AND": "&",
        "BITVECTOR_OR": "|",
        "BITVECTOR_XOR": "^",
        "AND": "&&",
        "OR": "||",
        "IMPLIES": "=>",
    }
    if node.kind in infix and len(kids) >= 2:
        return "(" + f" {infix[node.kind]} ".join(kids) + ")"
    if len(kids) == 1 and node.kind in {"NOT", "BITVECTOR_NOT", "NEG", "BITVECTOR_NEG"}:
        return f"{node.kind.lower()}({kids[0]})"
    return f"{node.kind.lower()}(" + ", ".join(kids) + ")"


def classify_hollow(predicate) -> str:
    origin = getattr(predicate, "origin", None)
    if origin in ("reach", "custom"):
        return origin
    hollow = getattr(predicate, "predicate", None)
    if hollow is None:
        return "non-mem"
    # ``predicate.predicate`` may be either the serialized form (a pickle-loaded
    # Predicate) OR a LIVE ``cvc5.Term`` (an in-process Predicate that never
    # round-tripped — e.g. a metrics hotspot key held live in the driver). This
    # classifier walks ``.node`` (serialized-only), so normalize a live term to
    # the serialized form first. ``serialize_cvc5_term`` is an identity no-op on
    # an already-serialized term, so the pickle-loaded path is unchanged.
    if isinstance(hollow, Term):
        try:
            hollow = serialize_cvc5_term(hollow)
        except Exception:
            return "non-mem"

    def has_kind(t: SerializedCvc5TermV2, kinds: set[str], depth: int = 12) -> bool:
        if depth <= 0:
            return False
        if t.node.kind in kinds:
            return True
        return any(has_kind(child, kinds, depth - 1) for child in t.children)

    if hollow.node.kind == "EQUAL" and len(hollow.children) == 2:
        l, r = hollow.children
        if l.node.kind == "SELECT" and r.node.kind == "SELECT":
            return "mem-partial"
        if l.node.sort.kind == "ARRAY_SORT" and r.node.sort.kind == "ARRAY_SORT":
            return "mem-full"
    if getattr(predicate, "eq_const_predicate", False):
        if has_kind(hollow, {"SELECT"}):
            return "mem-partial"
    if has_kind(hollow, {"SELECT", "STORE"}):
        return "mem-partial"
    return "non-mem"


def term_from_bytes(data: bytes) -> SerializedCvc5TermV2:
    value = _unpack_msgpack_obj(
        data,
        context="serialized cvc5 term bytes",
    )
    return term_from_obj(value)
