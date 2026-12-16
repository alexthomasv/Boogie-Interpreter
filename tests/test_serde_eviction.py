"""Force the read/eviction interleaving without concurrent use of the native solver."""
from collections import OrderedDict
from threading import Event, Thread, current_thread
from types import SimpleNamespace
from cachetools import LRUCache
import cvc5
from interpreter.utils import cvc5_serde as serde


def test_hit_racing_eviction_keeps_term_cache_consistent():
    solver = cvc5.Solver()
    state = SimpleNamespace(solver=solver)
    state._cvc5_term_cache_solver = solver
    cache = state.cvc5_term_cache = LRUCache(maxsize=1)
    a, b = [serde.serialize_cvc5_term(solver.mkBoolean(v)) for v in (True, False)]
    c, d = [serde.serialize_cvc5_term(solver.mkBitVector(8, i)) for i in range(2)]
    reached, written = Event(), Event()

    class PausedHit(OrderedDict):
        def move_to_end(self, key, *args, **kwargs):
            if current_thread() is reader and not reached.is_set():
                reached.set()
                # Let eviction finish first whenever the implementation allows it.
                # A synchronized implementation will exclude the writer here.
                written.wait(timeout=0.5)
            return super().move_to_end(key, *args, **kwargs)

    # Model the scheduling window in cachetools 5.x between a hit and
    # updating the recency queue. The sole reader uses the preloaded object.
    seen = []
    reader = Thread(target=lambda: seen.append(serde.deserialize_cvc5_term(state, a)))
    cache._LRUCache__order = PausedHit()
    first = serde.deserialize_cvc5_term(state, a)
    reader.start()
    try:
        assert reached.wait(timeout=3)
        serde.deserialize_cvc5_term(state, b)
    finally:
        written.set()
        reader.join(timeout=3)
    assert seen == [first]
    # The stale entry is now behind B. The next two insertions expose it.
    serde.deserialize_cvc5_term(state, c)
    term = serde.deserialize_cvc5_term(state, d)
    assert term == solver.mkBitVector(8, 1)
    assert len(cache) == cache.currsize == 1
    assert list(cache) == list(cache._LRUCache__order)


def test_hit_cannot_move_the_lru_cursor_during_eviction():
    """Pause after iter(order), before next(), while a different entry is hit."""
    solver = cvc5.Solver()
    cache = LRUCache(maxsize=3)
    state = SimpleNamespace(solver=solver, cvc5_term_cache=cache,
                            _cvc5_term_cache_solver=solver)
    terms = [serde.serialize_cvc5_term(solver.mkBitVector(8, i)) for i in range(4)]
    opened, finished = Event(), Event()
    seen = []

    class PausedOrder(OrderedDict):
        def __iter__(self):
            cursor = super().__iter__()
            if not opened.is_set():
                opened.set()
                # An unprotected cache hit changes the order under the
                # outstanding iterator. A protected reader waits for the eviction.
                finished.wait(timeout=0.5)
            return cursor

    def touch_middle():
        if opened.wait(timeout=3):
            seen.append(serde.deserialize_cvc5_term(state, terms[1]))
            finished.set()

    cache._LRUCache__order = PausedOrder()
    before = [serde.deserialize_cvc5_term(state, term) for term in terms[:3]]
    reader = Thread(target=touch_middle)
    reader.start()
    try:
        last = serde.deserialize_cvc5_term(state, terms[3])
    finally:
        reader.join(timeout=4)
    assert opened.is_set() and finished.is_set()
    assert seen == [before[1]]
    assert last == solver.mkBitVector(8, 3)
    assert len(cache) == cache.currsize == 3
    assert set(cache) == set(cache._LRUCache__order)
    assert set(cache.values()) == {before[1], before[2], last}


if __name__ == "__main__":
    test_hit_racing_eviction_keeps_term_cache_consistent()
    test_hit_cannot_move_the_lru_cursor_during_eviction()
    print("OK")
