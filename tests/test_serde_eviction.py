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


if __name__ == "__main__":
    test_hit_racing_eviction_keeps_term_cache_consistent()
    print("OK")
