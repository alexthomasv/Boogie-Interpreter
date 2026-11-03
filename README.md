# Boogie Interpreter

Rust concrete execution engine for Boogie IVL programs. This package is part of
the Swoosh verification pipeline.

## Structure

```
├── boogie.lark              # Boogie grammar (Lark LALR)
├── parser/                  # Boogie parser and AST nodes
├── utils/                   # Shared input, bitvector, trace, and metadata helpers
├── native/                  # Rust interpreter (PyO3 module: swoosh_interp)
│   ├── Cargo.toml
│   ├── pyproject.toml
│   └── src/
│       ├── lib.rs           # PyO3 entry points
│       ├── lowering.rs      # Boogie AST to bytecode
│       ├── input_state.rs   # Rust ProgramInputs concretization
│       ├── vm.rs            # Bytecode VM execution
│       ├── opcodes.rs       # Bytecode format definitions (SemanticsMode)
│       ├── trace.rs         # Trace accumulator
│       ├── builtins.rs      # Built-in dispatch (num_args / bool output)
│       ├── builtins/bv.rs   # BV-mode (wrapping/masked) intrinsic semantics
│       ├── builtins/int.rs  # Int-mode exact-ℤ intrinsic semantics
│       └── memory_map.rs
├── runner.py                # Rust-only CLI/runtime facade
├── coverage_gen/            # Rust-backed coverage and symbolic input generation
├── tests/                   # Active Rust-runtime tests
└── archive/legacy_python/   # Deprecated Python runtime reference archive
```

The Python interpreter runtime is deprecated and archived under
`archive/legacy_python/runtime/python`. Active code should use the Rust native
engine through `interpreter.runner`.

## Semantics modes

Programs carry a content-derived `SemanticsMode` (`interpreter/utils/
integer_encoding.py`; never a flag):

* **`bv`** — SMACK bit-vector encoding: the wrapping/masked i64 algebra
  (`builtins/bv.rs`) is the correct model. Historical default.
* **`int`** — SMACK unbounded-integer encoding (`type i32 = int`): the
  exact-ℤ core evaluates (`builtins/int.rs` + checked/BigInt arithmetic in
  `vm.rs`), matching the verifier's cvc5 model (`utils_cvc5` under
  `set_integer_encoding(True)`). Values outside i64 are carried exactly
  (`Value::Big`); the raw trace emits a `U` (unknown-value invalidation) and
  increments `trace_big_skips` because its fixed i64 value field cannot encode
  the integer and a wrapped stand-in could manufacture false refutations.
  At the MEMORY interface (load/store addresses+values, memcpy/memset/read
  handlers) out-of-i64 values fold mod 2^64 (counted as `mem_big_folds`) —
  SMACK spells negative pointer offsets as u64 two's-complement literals, and
  the fold is ring-congruent with the historical per-op wrap for +,-,*
  address chains. Division/modulus by zero panics loudly (SMT-LIB leaves it
  uninterpreted — no concrete value would be faithful).

**Concolic/symbolic input generation is BV-only**: `concolic_suggest` /
`symbolic_explore` return no candidates for Int-mode programs (the engine's
path algebra is the wrapping i64 mirror). This only affects input finding —
never verdicts. The stats dict carries `disabled_reason`.

The anti-drift tripwire between the interpreter and the cvc5 model is
`tests/differential/test_smt_kernel_diff.py` (both lanes must be 100% green;
future divergences get pinned in its `INT_LANE_DRIFT` as strict xfails).

## Never-written memory cells

In the Boogie model a memory map's entry contents are unconstrained: a cell no
input, static or store initialized holds an arbitrary value that every read
before the first write observes.  By default the VM reads such a cell as 0
(unchanged behaviour; the corpus and its traces are identical).  An input may
give them initial values (`ProgramInputs.uninitialized_memory`,
`utils/inputs.py::UninitializedMemory`; in an `.input` file):

```
// @uninitialized_policy random 12345          (or: zero)
// @uninitialized $M.0.shadow[1300] = 2200
```

A never-written cell then reads its overlay value, else (policy `random`) the
seeded random element value of `(seed, map, cell)`, else 0, and is fixed at
that value from its first read (copies of the map read the same values).  In
byte-level interpreter memory an overlay value must fit the element width; in
model memory (`model_semantics`, integer encoding) an overlay cell is the
model's entry cell `M[p]`, any integer.  An overlay cell the inputs already
initialize is an error.  The result carries `uninitialized_memory` (the
configuration) and `uninitialized_reads` (`map`, `address`, `value`,
first-read `pc`, `source`).  In a traced run the overlay cells are entry cells
of the recorded entry state (`N`); a nonzero random-policy value is recorded
`X` at its first read (re-running with the reported reads as an overlay makes
them entry cells).

## Usage

```bash
python -m interpreter.runner test_packages/<name>_pkg/
```

`--engine=python` and `--engine=both` intentionally fail with a deprecation
message.

## Building

```bash
cd interpreter/native
maturin develop --release
```

## Tests

```bash
python -m pytest tests/differential tests/interpreter -q
python -m pytest tests/symbolic -q
python -m pytest tests/benchmark -q --run-benchmark
python -m pytest tests/benchmark/test_rust_realworld_golden.py --run-benchmark --run-exhaustive
```
