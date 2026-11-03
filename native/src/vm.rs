use crate::builtins;
use crate::builtins::int::{ZResult, Z};
use crate::memory_map::{InitialContents, InitialSource, MemoryMap};
use crate::opcodes::*;
use crate::trace::{
    MemCellKind, TraceAccumulator, OP_READ, OP_WRITE, UNKNOWN_REASON_BIG_INT,
    UNKNOWN_REASON_VERIFIER_ASSUME,
};
use num_bigint::BigInt;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

const MASK_64: i64 = -1i64; // all bits set = u64::MAX as i64

/// At most this many folded memory accesses are logged per audit run; the
/// rest only set `mem_folds_truncated`.
pub const MEM_FOLD_LOG_CAP: usize = 65_536;

/// One out-of-i64 exact value folded mod 2^64 at the memory interface,
/// logged in an audit run (`VM::set_audit`).  `role` is `address`, `value`,
/// `length` or `argument`; `access` is `read`, `write` or `none`; `map` is
/// the memory map the folded address or value belongs to, when there is one.
#[derive(Debug, Clone)]
pub struct MemFold {
    pub pc: u32,
    pub map: Option<String>,
    pub role: &'static str,
    pub access: &'static str,
    pub exact: String,
    pub folded: i64,
}

/// Where a memory-interface value is used (for the fold log).
#[derive(Debug, Clone, Copy)]
pub struct FoldCtx {
    pub role: &'static str,
    pub access: &'static str,
    pub map: Option<usize>,
    /// Cells from the folded address an `address` access reaches.
    pub cells: i64,
}

impl FoldCtx {
    /// A store index or value whose map is resolved after its operands.
    pub const STORE_ADDRESS: FoldCtx = FoldCtx {
        role: "address",
        access: "write",
        map: None,
        cells: 1,
    };
    pub const STORE_VALUE: FoldCtx = FoldCtx {
        role: "value",
        access: "write",
        map: None,
        cells: 1,
    };
    pub const ARGUMENT: FoldCtx = FoldCtx {
        role: "argument",
        access: "none",
        map: None,
        cells: 1,
    };
    pub fn read_address(map: usize) -> Self {
        FoldCtx {
            role: "address",
            access: "read",
            map: Some(map),
            cells: 1,
        }
    }
    pub fn write_address(map: usize) -> Self {
        FoldCtx {
            role: "address",
            access: "write",
            map: Some(map),
            cells: 1,
        }
    }
    pub fn write_value(map: usize) -> Self {
        FoldCtx {
            role: "value",
            access: "write",
            map: Some(map),
            cells: 1,
        }
    }
    pub fn copy_source(map: usize) -> Self {
        FoldCtx {
            role: "address",
            access: "copy",
            map: Some(map),
            cells: 1,
        }
    }
    pub fn bound(map: usize) -> Self {
        FoldCtx {
            role: "address",
            access: "none",
            map: Some(map),
            cells: 1,
        }
    }
    pub fn length() -> Self {
        FoldCtx {
            role: "length",
            access: "none",
            map: None,
            cells: 1,
        }
    }
}

/// Indices of `VM::effect_calls`: executed calls whose concrete effect is not
/// the verifier's transfer (it havocs only their results).
pub const EFFECT_CALL_KINDS: [&str; 4] = ["read", "write", "time", "memmove"];

/// Indices of `VM::unmodelled_evals`.
pub const UNMODELLED_EVAL_KINDS: [&str; 1] = ["is_external"];

/// One never-written memory cell a run read (`VM::configure_uninitialized_memory`):
/// the entry map whose initial contents it belongs to, the cell, the value
/// it read, the pc of the first read and where the value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UninitRead {
    pub map: Arc<str>,
    pub address: i64,
    pub value: i64,
    pub pc: u32,
    pub source: InitialSource,
}

/// Model memory: one map's lazy entry cells.  A cell of the map is a model
/// cell when `model` holds it (the run stored it, fixed it, or copied it
/// from a model cell); any other cell is the entry cell `(origin, cell)`,
/// fixed at its first load from the origin's entry image.
#[derive(Debug, Clone)]
pub struct LazyMap {
    pub origin: usize,
    /// Model cells (a set: initialized slots of a bitset map).
    pub model: MemoryMap,
}

impl LazyMap {
    fn new(origin: usize, index_bw: u8) -> Self {
        LazyMap {
            origin,
            model: MemoryMap::new(String::new(), index_bw, 64),
        }
    }

    #[inline]
    fn is_model(&self, cell: i64) -> bool {
        self.model.get(cell) != 0
    }
}

/// Surface symbol for a Boogie binary operator (for failing-assume messages).
fn binop_symbol(op: &BinOp) -> &'static str {
    match op {
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Gt => ">",
        BinOp::Le => "<=",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
        BinOp::Implies => "==>",
        BinOp::Iff => "<==>",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Add => "+",
        BinOp::Div => "/",
        BinOp::Mod => "%",
    }
}

/// Runtime value — a scalar, an out-of-i64 exact integer (Int mode only),
/// or a memory map index.
#[derive(Debug, Clone)]
pub enum Value {
    Scalar(i64),
    /// Exact-ℤ value strictly outside i64 range. Only `SemanticsMode::Int`
    /// evaluation produces these (BV mode is a closed i64 algebra).
    Big(Box<BigInt>),
    Map(usize), // index into VM.memory_maps
}

/// Structured VM stop reason for expected Boogie-level concrete execution
/// outcomes. Internal VM errors still use panic/assert so callers can tell
/// them apart from useful failing inputs.
#[derive(Debug, Clone)]
pub enum ExecutionStatus {
    Completed,
    AssertViolation {
        pc: u32,
        block: String,
    },
    AssumeViolation {
        pc: u32,
        block: String,
        reason: &'static str,
        /// Human-readable description of WHICH assume failed and why — the
        /// rendered condition plus the concrete values of the scalar variables
        /// it references (e.g. `($i3 >= 0)  [where $i3=-1]`). Empty when no
        /// expression is available (e.g. an infeasible goto with no candidate
        /// guard). Surfaced to Python as `invalid_detail` so an agent fixing a
        /// stale input knows exactly which precondition the input violates.
        detail: String,
    },
    StepLimit {
        pc: u32,
        block: String,
    },
}

/// The virtual machine that executes compiled Boogie programs.
#[derive(Clone)]
pub struct VM {
    /// Variable store: VarId → Value
    pub vars: Vec<Value>,
    /// Variable names for trace output
    pub var_names: Arc<NameTable>,
    /// Memory maps, indexed by map_index in Value::Map
    pub memory_maps: Vec<MemoryMap>,
    /// Which VarId is a memory map? VarId → Some(map_index)
    pub var_to_map: FxHashMap<VarId, usize>,
    /// Inverse of `var_to_map`: the variable that owns each memory map
    /// (parallel to `memory_maps`; the memory-state trace names maps by it).
    pub map_owner: Vec<VarId>,
    /// Entry-state cells whose program value is not the interpreter's cell
    /// (see `note_entry_cells`), keyed by (map index, cell address).
    entry_cells: FxHashMap<(usize, i64), EntryCell>,
    /// Current PC
    pub pc: u32,
    /// Current block ID (names are materialized only on error paths and at
    /// the Python boundary — see `block_name`)
    pub curr_block_id: u32,
    /// Explored-block bitset, indexed by BlockId (parallel to program.blocks).
    pub explored_blocks: Vec<bool>,
    /// Number of distinct blocks explored (popcount of `explored_blocks`).
    pub explored_count: usize,
    /// Distinct dynamic CFG transitions observed during this execution.
    /// This stays bounded by the compiled CFG even when loops execute for
    /// millions of iterations.
    pub explored_edges: FxHashSet<(BlockId, BlockId)>,
    /// Whether to retain the explored-block bitset/count and edge set. Result
    /// consumers that need only concrete outputs can disable this before
    /// execution and avoid a potentially large edge-set allocation.
    pub record_coverage: bool,
    /// Ordered block entries for lightweight path/edge coverage. Only
    /// recorded when `record_block_trace` is set; `block_entries` keeps the
    /// total count either way.
    pub block_trace: Vec<BlockId>,
    /// Whether to record the ordered `block_trace` (returned to Python as
    /// `block_sequence`). Long runs enter millions of blocks — callers that
    /// don't need the sequence turn this off.
    pub record_block_trace: bool,
    /// Total number of block entries (what `block_trace.len()` would be).
    pub block_entries: u64,
    /// Compact trace accumulator
    pub trace: TraceAccumulator,
    /// Whether the authoritative scalar entry state has already been emitted.
    /// A VM may be executed only after all concrete input initialization, so
    /// the first `execute_with_limit` call owns this one-time snapshot.
    initial_trace_seeded: bool,
    /// Whether to log reads
    pub log_read: bool,
    /// Whether to skip all tracing (for benchmarking)
    pub no_trace: bool,
    /// Allocation addresses
    pub alloc_addr: i64,
    pub alloc_addr_shadow: i64,
    /// VarId for $CurrAddr / $CurrAddr.shadow
    pub curr_addr_id: Option<VarId>,
    pub curr_addr_shadow_id: Option<VarId>,
    /// wlen_buf for write.cross_product
    pub wlen_buf: [i64; 6],
    pub wlen_buf_idx: usize,
    /// External read buffer
    pub external_buffer: Vec<u8>,
    pub external_buffer_pos: usize,
    /// VarId for $M.0 and $M.0.shadow (for read.cross_product)
    pub m0_id: Option<VarId>,
    pub m0_shadow_id: Option<VarId>,
    /// Per-variable nondet schedules loaded from .input int_seq entries.
    pub havoc_sequences: FxHashMap<VarId, Vec<i64>>,
    pub havoc_counts: FxHashMap<VarId, usize>,
    /// Reusable RHS-evaluation buffer for AssignN (avoids a per-statement Vec).
    scratch_evals: Vec<EvalResult>,
    /// Trace records SKIPPED because the value was an out-of-i64 exact
    /// integer (Int mode). The raw-log value field is i64; recording a
    /// wrapped/clamped stand-in could manufacture false trace-refutations
    /// downstream, so the escape is to drop the record and count it.
    pub big_trace_skips: u64,
    /// Out-of-i64 exact values folded mod 2^64 at the MEMORY interface
    /// (Int mode). SMACK emits negative pointer offsets as u64
    /// two's-complement literals (`p + 18446744073709551615` ≡ `p - 1`),
    /// so exact-ℤ address chains can leave i64; the memory map is a
    /// 64-bit-address store, and folding once at the boundary is
    /// congruent (mod 2^64) with the historical per-op wrap for +,-,*.
    pub mem_big_folds: u64,
    /// Whether this run evaluates each `Stmt::VerifierAssume` and ends where
    /// it leaves the verifier's model (`check_verifier_assume`).  Off by
    /// default: such an assume is then a no-op, as it always was.
    check_verifier_assumes: bool,
    /// Under `check_verifier_assumes`, per variable: its value is the VM's
    /// stand-in for a value the model leaves arbitrary, i.e. the variable
    /// was neither an input nor assigned since entry, or was havocked since
    /// its last assignment.  Empty otherwise.
    free: Vec<bool>,
    /// A free variable whose stand-in a statement has read since it became
    /// free (so the stand-in has shaped this run).
    free_read: Vec<bool>,
    /// A free variable a false verifier assumption constrains: its recorded
    /// value is unknown (`U`) until its next assignment.
    constrained: Vec<bool>,
    /// The first constrained variable a statement read (the run then ends).
    constrained_read: Option<VarId>,
    /// Set while a verifier assumption itself is evaluated: its reads are
    /// neither traced nor counted as the run's reads.
    evaluating_verifier_assume: bool,
    /// Audit run (`set_audit`): log folded memory accesses (`mem_folds`),
    /// the memory cells reached without a fold (for the fold conflicts) and
    /// the variables whose entry value the run read (`entry_reads`).
    audit: bool,
    /// Audit: folded memory accesses, at most `MEM_FOLD_LOG_CAP`.
    pub mem_folds: Vec<MemFold>,
    /// Audit: more folded accesses happened than `mem_folds` holds.
    pub mem_folds_truncated: bool,
    /// Audit: the most folds `mem_folds` holds (`MEM_FOLD_LOG_CAP`).
    mem_fold_cap: usize,
    /// Audit: per memory map index, the cells folded accesses reached, each
    /// with the exact addresses that reached it.
    fold_cells: FxHashMap<(usize, i64), FxHashSet<String>>,
    /// Audit: memory cells the run wrote (single cells).
    written_cells: FxHashSet<(usize, i64)>,
    /// Audit: memory ranges the run wrote (map, low, high exclusive).
    written_ranges: Vec<(usize, i128, i128)>,
    /// Executed effect calls (`EFFECT_CALL_KINDS` order).
    pub effect_calls: [u64; 4],
    /// Audit: per variable since execution start: 0 untouched, 1 its entry
    /// value was read, 2 written (or havocked) before any read.
    entry_touch: Vec<u8>,
    /// Audit: (variable, entry value) of each variable whose entry value
    /// the run read, in first-read order.
    pub entry_reads: Vec<(VarId, i64)>,
    /// Audit: variables whose entry value the run read while it was outside
    /// i64 (`Value::Big`): `entry_reads` cannot state it.
    pub entry_reads_unrepresentable: Vec<VarId>,
    /// Audit: (variable, pc) of each variable a false verifier assumption
    /// gave an unknown value (`check_verifier_assume`): the model's run has
    /// another entry value for it than this run's stand-in.
    pub verifier_assume_unknowns: Vec<(VarId, u32)>,
    /// Model semantics (`set_model_semantics`): a root-refutation
    /// confirmation run.  A verifier assumption that holds pins the free
    /// variables it read (`check_verifier_assume`), and in the integer
    /// encoding memory is the model's (`model_memory`).
    model_semantics: bool,
    /// Model memory (model semantics, integer encoding only): a store is the
    /// model's `M[p := v]` (one cell, the value unmasked, whatever the access
    /// width) and a load is `M[p]` (one cell, unmasked); an entry cell is
    /// typed at its first load (`begin_model_semantics`).  Off: the
    /// interpreter's byte-level semantics (element masking, little-endian
    /// splitting of a store wider than the element, reassembly on load).
    model_memory: bool,
    /// Model memory, per memory map (parallel to `memory_maps`): `Some`
    /// while the map's cells that are not model cells read the entry image
    /// of its origin map (lazy entry cells); `None` when every cell is a
    /// model cell (a map created or cleared during the run).
    lazy: Vec<Option<LazyMap>>,
    /// Model memory: the entry image of each origin map (the cells the
    /// inputs installed, read-only), by origin map index.
    entry_images: FxHashMap<usize, MemoryMap>,
    /// Model memory: the value each entry cell `(origin map, cell)` was
    /// fixed at (its first load, a memcpy source, or the entry overlay).
    entry_fixed: FxHashMap<(usize, i64), i64>,
    /// Model memory: (origin map owner, cell, access width, value) of each
    /// entry cell this run fixed at a load, in fixing order (the entry
    /// overlay of a traced re-run; empty when the run fixed none).
    pub entry_cells_fixed: Vec<(VarId, i64, u8, i64)>,
    /// Evaluations of expressions the verifier's encoding does not model
    /// as the interpreter evaluates them, outside verifier-assumption
    /// evaluation (`UNMODELLED_EVAL_KINDS` order): `$isExternal(p)` is 0 in
    /// the interpreter, `true` in the verifier's encoding and
    /// `p < $EXTERNS_BOTTOM` in Boogie.  Counted in every run.
    pub unmodelled_evals: [u64; 1],
    /// Memory-state records whose cell does not hold the program value
    /// (`X`): masked, split, folded or out-of-context stores and entry
    /// cells the input does not determine.  Counted only while memory
    /// records are written.
    pub mem_undetermined: u64,
    /// Never-written cells have initial contents
    /// (`configure_uninitialized_memory`): each entry map's never-written
    /// cell reads its overlay value, else its seeded random value, else 0,
    /// and is fixed at that value at its first read.  Off (the default):
    /// such a cell reads 0, exactly the historical behaviour.
    uninit_active: bool,
    /// The random policy's seed (`None`: the zero policy).
    pub uninit_seed: Option<u64>,
    /// Cells the input's overlay names (over all maps).
    pub uninit_overlay_cells: usize,
    /// Never-written cells the run read, in first-read order, one row per
    /// `(entry map, cell)`.
    pub uninit_reads: Vec<UninitRead>,
    uninit_seen: FxHashSet<(Arc<str>, i64)>,
    /// Values of the bound variables of the `Expr::ForallRange`s being
    /// evaluated, indexed by level (`Expr::BoundVar`).
    pub(crate) bound_vals: Vec<i64>,
    /// The last `Expr::ForallRange` evaluated to false: its `(lo, hi)` and the
    /// first bound-variable value at which its body was false
    /// (`describe_assume_expr`).  `None` after one that held.
    forall_failure: Option<(i64, i64, i64)>,
}

/// The most instances one `Expr::ForallRange` evaluation may have.  A larger
/// range stops the run (panic) instead of executing for an unbounded time.
pub(crate) const FORALL_RANGE_MAX_INSTANCES: i128 = 1 << 24;

/// Two's-complement fold of an exact integer into the 64-bit address/value
/// space of the memory map: `v mod 2^64`, read back as i64.
#[inline]
fn fold_big_to_i64(b: &BigInt) -> i64 {
    // Allocation-free: v mod 2^64 == low 64 bits of the magnitude, negated
    // (wrapping) for negative values.
    let low = b.iter_u64_digits().next().unwrap_or(0) as i64;
    match b.sign() {
        num_bigint::Sign::Minus => low.wrapping_neg(),
        _ => low,
    }
}

/// How entry-state input cells relate to the program's array elements
/// (memory-state trace; `VM::note_entry_cells`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryShape {
    /// Each cell is one element holding its input value.
    Plain,
    /// The cells form one element (the first cell is its base).
    Element,
    /// The cells belong to no complete element.
    Pieces,
    /// The input values did not fit the cells.
    Masked,
}

/// The recorded shape of one entry-state cell (`VM::note_entry_cells`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryCell {
    /// First cell of an input element `count` cells wide.
    Base { count: u32 },
    /// A later cell of a multi-cell input element.
    Piece,
    /// The input value did not fit the cell (it was masked).
    Masked,
}

/// Whether the interpreter holds `value` exactly in `width` bits, i.e. a
/// little-endian load of that width returns `value` (64 bits: any i64; the
/// interpreter's values are i64, so no wider access holds a value exactly).
#[inline]
fn fits_access_width(value: i64, width: u32) -> bool {
    match width {
        64 => true,
        w if w < 64 => value >= 0 && value < (1i64 << w),
        _ => false,
    }
}

impl VM {
    pub fn new(program: &CompiledProgram) -> Self {
        Self::new_with_trace(program, true)
    }

    pub fn new_no_trace(program: &CompiledProgram) -> Self {
        Self::new_with_trace(program, false)
    }

    fn new_with_trace(program: &CompiledProgram, trace_enabled: bool) -> Self {
        let n = program.num_vars as usize;
        let vars = vec![Value::Scalar(0); n];
        let var_to_map = FxHashMap::default();
        let mut trace = TraceAccumulator::new();
        if trace_enabled {
            // Install loop metadata so packed iter_id emission works.  The
            // vectors are parallel to `program.blocks` and already include
            // the non-loop defaults (all false / None) when the compile
            // pipeline didn't pass metadata.
            trace.set_loop_metadata(
                program.is_loop_header.clone(),
                program.block_innermost_header.clone(),
                program.loop_parent_header.clone(),
            );
        }
        Self {
            vars,
            var_names: Arc::clone(&program.var_names),
            memory_maps: Vec::new(),
            var_to_map,
            map_owner: Vec::new(),
            entry_cells: FxHashMap::default(),
            pc: 0,
            curr_block_id: 0,
            explored_blocks: vec![false; program.blocks.len()],
            explored_count: 0,
            explored_edges: FxHashSet::default(),
            record_coverage: true,
            block_trace: Vec::new(),
            record_block_trace: true,
            block_entries: 0,
            trace,
            initial_trace_seeded: false,
            log_read: true,
            alloc_addr: 0,
            alloc_addr_shadow: 0,
            curr_addr_id: program.curr_addr_id,
            curr_addr_shadow_id: program.curr_addr_shadow_id,
            wlen_buf: [209, 42, 6, 37, 51, 23],
            wlen_buf_idx: 0,
            external_buffer: Vec::new(),
            external_buffer_pos: 0,
            m0_id: program.m0_id,
            m0_shadow_id: program.m0_shadow_id,
            no_trace: !trace_enabled,
            havoc_sequences: FxHashMap::default(),
            havoc_counts: FxHashMap::default(),
            scratch_evals: Vec::new(),
            big_trace_skips: 0,
            mem_big_folds: 0,
            check_verifier_assumes: false,
            free: Vec::new(),
            free_read: Vec::new(),
            constrained: Vec::new(),
            constrained_read: None,
            evaluating_verifier_assume: false,
            audit: false,
            mem_folds: Vec::new(),
            mem_folds_truncated: false,
            mem_fold_cap: MEM_FOLD_LOG_CAP,
            fold_cells: FxHashMap::default(),
            written_cells: FxHashSet::default(),
            written_ranges: Vec::new(),
            effect_calls: [0; 4],
            entry_touch: Vec::new(),
            entry_reads: Vec::new(),
            entry_reads_unrepresentable: Vec::new(),
            verifier_assume_unknowns: Vec::new(),
            model_semantics: false,
            model_memory: false,
            lazy: Vec::new(),
            entry_images: FxHashMap::default(),
            entry_fixed: FxHashMap::default(),
            entry_cells_fixed: Vec::new(),
            unmodelled_evals: [0; 1],
            mem_undetermined: 0,
            uninit_active: false,
            uninit_seed: None,
            uninit_overlay_cells: 0,
            uninit_reads: Vec::new(),
            uninit_seen: FxHashSet::default(),
            bound_vals: Vec::new(),
            forall_failure: None,
        }
    }

    /// Whether this is an audit run (`set_audit`).
    pub fn is_audit(&self) -> bool {
        self.audit
    }

    /// Make this a model-semantics run (a root-refutation confirmation run,
    /// `model_semantics`): a verifier assumption that holds pins the free
    /// variables it read, and in the integer encoding memory is the model's
    /// (`model_memory`; in the bit-vector encoding the interpreter's masking
    /// and splitting are the prelude's own semantics).  Call before any
    /// memory map exists (before the inputs are installed), then
    /// `begin_model_semantics` after them.
    pub fn set_model_semantics(&mut self, enabled: bool, mode: SemanticsMode) {
        self.model_semantics = enabled;
        self.model_memory = enabled && mode == SemanticsMode::Int;
        if self.model_memory {
            for map in self.memory_maps.iter_mut() {
                map.unmask_elements();
            }
        }
    }

    /// Give never-written memory cells initial contents (call after the
    /// inputs are installed and before `begin_model_semantics`, so the
    /// entry images carry them).  In the Boogie model a map's entry
    /// contents are unconstrained, so a cell no input, static or store
    /// initialized holds an arbitrary value: every map that exists now
    /// reads such a cell as its `overlay` value (map owner, address, value;
    /// a value of the map's element width), else, with `random_seed`, the
    /// seeded random value of (map, cell), else 0.  A cell is fixed at its
    /// first read (`uninit_reads`), so later reads see the same value.  In
    /// interpreter memory an overlay value is the cell's element value (it
    /// must fit the element width); in model memory (`set_model_semantics`,
    /// integer encoding: call that first) an overlay cell is the model's
    /// entry cell `M[p]` itself, any integer, read whole by a load of any
    /// width (`fix_entry_cell`), while the random and zero policies give the
    /// entry image's bytes, typed at the first load like an input's.  An
    /// overlay cell of a variable without a map, a cell the inputs already
    /// initialize, a value outside the element width (interpreter memory) or
    /// one cell named with two values is an error.
    pub fn configure_uninitialized_memory(
        &mut self,
        random_seed: Option<u64>,
        overlay: &[(VarId, i64, i64)],
    ) -> Result<(), String> {
        let mut per_map: FxHashMap<usize, FxHashMap<i64, i64>> = FxHashMap::default();
        for &(var_id, address, value) in overlay {
            let name = self.var_names.get(var_id as usize).unwrap_or("?").to_string();
            let Some(&map_idx) = self.var_to_map.get(&var_id) else {
                return Err(format!(
                    "uninitialized-memory overlay names {name}, which has no memory map at entry"
                ));
            };
            let map = &self.memory_maps[map_idx];
            let cell = map.cell_address(address);
            let ew = map.element_bit_width;
            if !self.model_memory && ew < 64 && !(0..(1i64 << ew)).contains(&value) {
                return Err(format!(
                    "uninitialized-memory overlay value {value} of {name}[{address}] is not a \
                     {ew}-bit cell value (0..{}); only model memory (model semantics, \
                     integer encoding) holds any integer in a cell",
                    (1i64 << ew) - 1
                ));
            }
            if map.is_initialized(cell) {
                return Err(format!(
                    "uninitialized-memory overlay names {name}[{address}], which the inputs \
                     initialize (it holds {})",
                    map.get(cell)
                ));
            }
            if let Some(previous) = per_map.entry(map_idx).or_default().insert(cell, value) {
                if previous != value {
                    return Err(format!(
                        "uninitialized-memory overlay names {name}[{address}] twice, with \
                         {previous} and {value}"
                    ));
                }
            }
        }
        self.uninit_overlay_cells = per_map.values().map(|cells| cells.len()).sum();
        for map_idx in 0..self.memory_maps.len() {
            let map = &self.memory_maps[map_idx];
            let initial = InitialContents::new(
                &map.name,
                per_map.remove(&map_idx).unwrap_or_default(),
                random_seed,
                map.element_bit_width,
            );
            self.memory_maps[map_idx].set_initial(Some(Arc::new(initial)));
        }
        self.uninit_active = true;
        self.uninit_seed = random_seed;
        self.uninit_reads.clear();
        self.uninit_seen.clear();
        Ok(())
    }

    /// Whether never-written cells have initial contents
    /// (`configure_uninitialized_memory`).
    pub fn is_uninitialized_memory_configured(&self) -> bool {
        self.uninit_active
    }

    /// Record the first read of never-written cell `cell` of `initial`'s
    /// entry map (one row per entry map and cell).
    fn note_uninit_read(
        &mut self,
        initial: &Arc<InitialContents>,
        cell: i64,
        value: i64,
        source: InitialSource,
    ) {
        if self.uninit_seen.insert((Arc::clone(&initial.origin), cell)) {
            self.uninit_reads.push(UninitRead {
                map: Arc::clone(&initial.origin),
                address: cell,
                value,
                pc: self.pc,
                source,
            });
        }
    }

    /// Interpreter memory: fix every never-written cell of
    /// `start..start + count` of map `map_idx` at its initial value before
    /// the run reads it (a load, or a memcpy/memmove source).  The cell is
    /// written from then on, so later reads (and copies) see the same value.
    /// A traced run records a nonzero random-policy value `X`: it is not part
    /// of the recorded entry state (a re-run with the reads as an overlay
    /// makes it one).  An overlay cell is an entry cell of the recorded entry
    /// state (`seed_initial_trace`), so its fix records nothing.
    fn fix_uninit_cells(&mut self, map_idx: usize, start: i64, count: i64) {
        let Some(initial) = self.memory_maps[map_idx].initial().cloned() else {
            return;
        };
        for i in 0..count.max(0) {
            let map = &self.memory_maps[map_idx];
            let cell = map.cell_address(start.wrapping_add(i));
            if map.is_initialized(cell) {
                continue;
            }
            let (raw, source) = initial.value(cell);
            let value = raw & map.element_mask();
            self.memory_maps[map_idx].set(cell, value);
            self.note_uninit_read(&initial, cell, value, source);
            if value != 0 && source != InitialSource::Overlay && self.mem_tracing() {
                self.mem_undetermined += 1;
                let owner = self.map_owner[map_idx];
                self.trace
                    .record_mem_cell(MemCellKind::Undetermined, owner, self.pc, cell, value);
            }
        }
    }

    /// A preserve-merge from `src_idx` makes map `dst_idx` (a havocked
    /// contract result) equal to the source outside the written region, so
    /// its never-written cells read the source's initial contents.
    fn adopt_initial_contents(&mut self, dst_idx: usize, src_idx: usize) {
        if self.uninit_active && dst_idx != src_idx {
            let initial = self.memory_maps[src_idx].initial().cloned();
            self.memory_maps[dst_idx].set_initial(initial);
        }
    }

    /// Whether this is a model-semantics run (`set_model_semantics`).
    pub fn is_model_semantics(&self) -> bool {
        self.model_semantics
    }

    /// Whether this run executes the model's memory (`set_model_semantics`
    /// in the integer encoding).
    pub fn is_model_memory(&self) -> bool {
        self.model_memory
    }

    /// Model memory, after the inputs are installed and before execution:
    /// each map's installed cells become its read-only entry image, every
    /// cell of an entry map is an entry cell until the run stores, fixes or
    /// copies it, and the `overlay` cells (map owner, address, value) are
    /// installed as fixed entry cells (model cells of the entry state).
    /// The images are taken before the overlay, so a traced re-run with the
    /// overlay of a verdict run's `entry_cells_fixed` reads the same entry
    /// image.  An overlay cell of a map variable without a map is an error.
    pub fn begin_model_semantics(&mut self, overlay: &[(VarId, i64, i64)]) -> Result<(), String> {
        if !self.model_memory {
            if overlay.is_empty() {
                return Ok(());
            }
            return Err("an entry-cell overlay needs model memory (integer encoding)".into());
        }
        self.lazy.clear();
        self.entry_images.clear();
        self.entry_fixed.clear();
        self.entry_cells_fixed.clear();
        for idx in 0..self.memory_maps.len() {
            let map = &self.memory_maps[idx];
            self.lazy.push(Some(LazyMap::new(idx, map.index_bit_width)));
            self.entry_images.insert(idx, map.copy_with_name(map.name.clone()));
        }
        for &(var_id, address, value) in overlay {
            let Some(&map_idx) = self.var_to_map.get(&var_id) else {
                return Err(format!(
                    "entry-cell overlay names {}, which has no memory map",
                    self.var_names.get(var_id as usize).unwrap_or("?")
                ));
            };
            let cell = self.memory_maps[map_idx].cell_address(address);
            self.memory_maps[map_idx].set(cell, value);
            self.entry_fixed.insert((map_idx, cell), value);
            if let Some(lazy) = self.lazy[map_idx].as_mut() {
                lazy.model.set(cell, 1);
            }
            self.note_entry_cells(map_idx, cell, 1, EntryShape::Plain);
        }
        Ok(())
    }

    /// Model memory: the value of cell `cell` of map `map_idx` read at access
    /// width `bit_width` (0: the element width).  A model cell reads its one
    /// cell.  An entry cell is fixed at its first load: its value is what
    /// the interpreter's byte-level load of that width reads from the
    /// origin's entry image (or the value the cell was already fixed at),
    /// and it is a model cell from then on (`entry_cells_fixed`).
    fn model_load(&mut self, map_idx: usize, cell: i64, bit_width: u8) -> i64 {
        let origin = match self.lazy.get(map_idx) {
            Some(Some(lazy)) if !lazy.is_model(cell) => lazy.origin,
            _ => return self.memory_maps[map_idx].get(cell),
        };
        // A never-written cell the input's overlay names is an entry cell of
        // the recorded entry state (`seed_initial_trace`): fixing it at its
        // overlay value determines nothing new.
        let overlay_entry_cell = self.uninit_active
            && self.entry_images.get(&origin).is_some_and(|image| {
                !image.is_initialized(cell)
                    && image.initial().is_some_and(|i| i.overlay.contains_key(&cell))
            });
        let value = self.fix_entry_cell(origin, cell, bit_width);
        self.memory_maps[map_idx].set(cell, value);
        if let Some(lazy) = self.lazy[map_idx].as_mut() {
            lazy.model.set(cell, 1);
        }
        if self.mem_tracing() && !overlay_entry_cell {
            // A traced run that fixes an entry cell is not a run from its
            // recorded entry state: the cell's value is recorded undetermined.
            self.mem_undetermined += 1;
            let owner = self.map_owner[map_idx];
            self.trace
                .record_mem_cell(MemCellKind::Undetermined, owner, self.pc, cell, value);
        }
        value
    }

    /// The value entry cell `(origin, cell)` is fixed at: the value it was
    /// fixed at before, else (a never-written cell the input's
    /// uninitialized-memory overlay names) that overlay value whole, else
    /// the interpreter's byte-level load of `bit_width` from the origin's
    /// entry image, whose never-written cells read their initial contents
    /// (recorded in `entry_cells_fixed`).
    fn fix_entry_cell(&mut self, origin: usize, cell: i64, bit_width: u8) -> i64 {
        if let Some(&value) = self.entry_fixed.get(&(origin, cell)) {
            return value;
        }
        if self.uninit_active {
            // The image cells this fix reads that no input initialized
            // read their initial contents (`configure_uninitialized_memory`).
            let image = &self.entry_images[&origin];
            if let Some(initial) = image.initial().cloned() {
                let ew = image.element_bit_width;
                let bw = if bit_width == 0 { ew } else { bit_width };
                if !image.is_initialized(cell) {
                    if let Some(&value) = initial.overlay.get(&cell) {
                        // An overlay cell is the model's entry cell M[cell]
                        // itself (any integer), read whole at any width.
                        self.note_uninit_read(&initial, cell, value, InitialSource::Overlay);
                        self.entry_fixed.insert((origin, cell), value);
                        self.entry_cells_fixed
                            .push((self.map_owner[origin], cell, bw, value));
                        return value;
                    }
                }
                let cells = if bw <= ew { 1 } else { (bw / ew) as i64 };
                let mut read = Vec::new();
                for i in 0..cells {
                    let c = image.cell_address(cell.wrapping_add(i));
                    if !image.is_initialized(c) {
                        read.push((c, image.get(c), initial.value(c).1));
                    }
                }
                for (c, value, source) in read {
                    self.note_uninit_read(&initial, c, value, source);
                }
            }
        }
        let image = &self.entry_images[&origin];
        let ew = image.element_bit_width;
        let bw = if bit_width == 0 { ew } else { bit_width };
        let value = if bw <= ew {
            let raw = image.get(cell);
            if bw < ew {
                raw & ((1i64 << bw) - 1)
            } else {
                raw
            }
        } else {
            image.load_wide(cell, (bw / ew) as u32, ew as u32)
        };
        self.entry_fixed.insert((origin, cell), value);
        self.entry_cells_fixed
            .push((self.map_owner[origin], cell, bw, value));
        value
    }

    /// Model memory: cells `start..start + len` of map `map_idx` are model
    /// cells (the run wrote them).
    fn model_mark(&mut self, map_idx: usize, start: i64, len: i64) {
        if let Some(Some(lazy)) = self.lazy.get_mut(map_idx) {
            if len == 1 {
                lazy.model.set(start, 1);
            } else if len > 0 {
                lazy.model.fill_range(start, len, 1);
            }
        }
    }

    /// Model memory: fix every entry cell of `start..start + len` of map
    /// `map_idx` at the element width (a memcpy source: the copy reads each
    /// cell as one element).
    fn model_fix_range(&mut self, map_idx: usize, start: i64, len: i64) {
        let origin = match self.lazy.get(map_idx) {
            Some(Some(lazy)) => lazy.origin,
            _ => return,
        };
        for i in 0..len.max(0) {
            let cell = self.memory_maps[map_idx].cell_address(start.wrapping_add(i));
            let is_model = self.lazy[map_idx]
                .as_ref()
                .map(|lazy| lazy.is_model(cell))
                .unwrap_or(true);
            if is_model {
                continue;
            }
            let value = self.fix_entry_cell(origin, cell, 0);
            self.memory_maps[map_idx].set(cell, value);
            if let Some(lazy) = self.lazy[map_idx].as_mut() {
                lazy.model.set(cell, 1);
            }
        }
    }

    /// Model memory: a preserve-merge copies the cells of map `src_idx` the
    /// predicate `keep` selects into map `dst_idx`.  The copied cells take
    /// the source's cell kinds: with one origin, a source entry cell stays
    /// that entry cell; a cleared destination adopts the source's origin
    /// (its own cells so far are model cells); across two origins, every
    /// copied entry cell is first fixed at the element width.
    fn model_preserve(&mut self, dst_idx: usize, src_idx: usize, keep: impl Fn(i64) -> bool) {
        if !self.model_memory || dst_idx == src_idx {
            return;
        }
        let src = self.lazy.get(src_idx).cloned().flatten();
        let dst_origin = self.lazy.get(dst_idx).cloned().flatten().map(|l| l.origin);
        match (src, dst_origin) {
            (None, None) => {}
            (None, Some(_)) => {
                // every source cell is a model cell
                let cells: Vec<i64> = self.memory_maps[src_idx]
                    .iter_init()
                    .map(|(a, _)| a)
                    .filter(|a| keep(*a))
                    .collect();
                for cell in cells {
                    self.model_mark(dst_idx, cell, 1);
                }
            }
            (Some(src_lazy), None) => {
                let mut adopted = LazyMap::new(
                    src_lazy.origin,
                    self.memory_maps[dst_idx].index_bit_width,
                );
                let own: Vec<i64> = self.memory_maps[dst_idx]
                    .iter_init()
                    .map(|(a, _)| a)
                    .collect();
                adopted.model = src_lazy.model.copy_with_name(String::new());
                for cell in own {
                    if !keep(cell) {
                        adopted.model.set(cell, 1);
                    }
                }
                self.lazy[dst_idx] = Some(adopted);
            }
            (Some(src_lazy), Some(origin)) if origin == src_lazy.origin => {
                let dst_model: Vec<i64> = self.lazy[dst_idx]
                    .as_ref()
                    .map(|l| l.model.iter_init().map(|(a, _)| a).filter(|a| keep(*a)).collect())
                    .unwrap_or_default();
                let src_model: Vec<i64> = src_lazy
                    .model
                    .iter_init()
                    .map(|(a, _)| a)
                    .filter(|a| keep(*a))
                    .collect();
                if let Some(lazy) = self.lazy[dst_idx].as_mut() {
                    for cell in dst_model {
                        lazy.model.remove(cell);
                    }
                    for cell in src_model {
                        lazy.model.set(cell, 1);
                    }
                }
            }
            (Some(_), Some(_)) => {
                let cells: Vec<i64> = self.memory_maps[src_idx]
                    .iter_init()
                    .map(|(a, _)| a)
                    .filter(|a| keep(*a))
                    .collect();
                for &cell in &cells {
                    self.model_fix_range(src_idx, cell, 1);
                }
                for cell in cells {
                    self.model_mark(dst_idx, cell, 1);
                }
            }
        }
    }

    /// The element width the memory-state trace declares for `map`: a
    /// model-memory cell holds any i64 (64), so a reader's replay of the
    /// records masks nothing.
    #[inline]
    fn traced_element_bits(&self, map: &MemoryMap) -> u8 {
        if self.model_memory {
            64
        } else {
            map.element_bit_width
        }
    }

    /// Make this an audit run (call after the inputs are installed, before
    /// execution): fold log, fold conflicts and entry reads are recorded.
    pub fn set_audit(&mut self, enabled: bool) {
        self.audit = enabled;
        self.entry_touch = if enabled {
            vec![0; self.vars.len()]
        } else {
            Vec::new()
        };
        self.entry_reads.clear();
        self.entry_reads_unrepresentable.clear();
        self.verifier_assume_unknowns.clear();
        self.mem_folds.clear();
        self.mem_folds_truncated = false;
        self.fold_cells.clear();
        self.written_cells.clear();
        self.written_ranges.clear();
    }

    /// Audit: a write or havoc of the variable since execution start.
    #[inline]
    fn audit_note_write(&mut self, vid: usize) {
        if self.audit {
            if let Some(touch) = self.entry_touch.get_mut(vid) {
                if *touch == 0 {
                    *touch = 2;
                }
            }
        }
    }

    /// Audit: a statement (or a verifier assumption being evaluated) read the
    /// variable.  An assumption's read counts: the model blocks a state whose
    /// value falsifies it, so the run depends on the value it read.
    #[inline]
    fn audit_note_read(&mut self, vid: usize) {
        if self.audit {
            if let Some(touch) = self.entry_touch.get_mut(vid) {
                if *touch == 0 {
                    *touch = 1;
                    match &self.vars[vid] {
                        Value::Scalar(v) => {
                            let v = *v;
                            self.entry_reads.push((vid as VarId, v));
                        }
                        Value::Big(_) => self.entry_reads_unrepresentable.push(vid as VarId),
                        Value::Map(_) => {}
                    }
                }
            }
        }
    }

    /// Audit: log one fold of an out-of-i64 exact value.
    fn audit_fold(&mut self, ctx: FoldCtx, exact: &BigInt, folded: i64) {
        if !self.audit {
            return;
        }
        if ctx.role == "address" {
            if let Some(map) = ctx.map {
                for offset in 0..ctx.cells.max(1) {
                    let cell = self.memory_maps[map].cell_address(folded.wrapping_add(offset));
                    self.fold_cells
                        .entry((map, cell))
                        .or_default()
                        .insert((exact + BigInt::from(offset)).to_string());
                }
            }
        }
        if self.mem_folds.len() >= self.mem_fold_cap {
            self.mem_folds_truncated = true;
            return;
        }
        let map = ctx.map.map(|idx| self.memory_maps[idx].name.clone());
        self.mem_folds.push(MemFold {
            pc: self.pc,
            map,
            role: ctx.role,
            access: ctx.access,
            exact: exact.to_string(),
            folded,
        });
    }

    /// Audit: the run wrote `count` cells of `map` from `start`.
    #[inline]
    fn audit_written_cells(&mut self, map: usize, start: i64, count: i64) {
        if !self.audit || count <= 0 {
            return;
        }
        if count <= 8 {
            for offset in 0..count {
                let cell = self.memory_maps[map].cell_address(start.wrapping_add(offset));
                self.written_cells.insert((map, cell));
            }
        } else {
            self.written_ranges
                .push((map, start as i128, start as i128 + count as i128));
        }
    }

    /// Audit: the cells folded reads reached that the run also wrote, as
    /// (map name, cell, the exact addresses that reached it).
    ///
    /// A fold renames model cells: the model reads the cell at the exact
    /// address, the interpreter the cell at that address mod 2^64, which
    /// other accesses (another exact address, the folded address itself)
    /// may also reach.  While the run writes no such cell, every model cell
    /// it stands for keeps one value -- the interpreter's -- for the whole
    /// run, so the model state that gives each of them that value reproduces
    /// the run.  A cell the run writes is a conflict.  (Whole-map copies,
    /// clears and the preserve halves of memset/memcpy move every cell alike
    /// and keep the renaming.)
    pub fn fold_conflicts(&self) -> Vec<(String, i64, Vec<String>)> {
        let mut out = Vec::new();
        let mut cells: Vec<_> = self.fold_cells.iter().collect();
        cells.sort_by_key(|((map, cell), _)| (*map, *cell));
        for ((map, cell), exacts) in cells {
            let at = *cell as i128;
            let written = self.written_cells.contains(&(*map, *cell))
                || self
                    .written_ranges
                    .iter()
                    .any(|(m, low, high)| *m == *map && at >= *low && at < *high);
            if written {
                let mut exacts: Vec<String> = exacts.iter().cloned().collect();
                exacts.sort();
                exacts.push("written".to_string());
                out.push((self.memory_maps[*map].name.clone(), *cell, exacts));
            }
        }
        out
    }

    /// Evaluate verifier assumptions in this run (`check_verifier_assume`).
    /// Call before installing inputs, so inputs are known not to be free.
    pub fn set_check_verifier_assumes(&mut self, enabled: bool) {
        self.check_verifier_assumes = enabled;
        let n = if enabled { self.vars.len() } else { 0 };
        self.free = vec![enabled; n];
        self.free_read = vec![false; n];
        self.constrained = vec![false; n];
        self.constrained_read = None;
    }

    /// A program write or input install: the variable has a value of the run.
    #[inline]
    fn note_assigned(&mut self, vid: usize) {
        self.audit_note_write(vid);
        if self.check_verifier_assumes {
            self.free[vid] = false;
            self.free_read[vid] = false;
            self.constrained[vid] = false;
        }
    }

    /// A statement read the variable (not an assumption being checked).
    #[inline]
    fn note_read(&mut self, vid: usize) {
        self.audit_note_read(vid);
        if self.check_verifier_assumes && !self.evaluating_verifier_assume {
            if self.constrained[vid] {
                if self.constrained_read.is_none() {
                    self.constrained_read = Some(vid as VarId);
                }
            } else if self.free[vid] {
                self.free_read[vid] = true;
            }
        }
    }

    /// The status ending a run whose statement read a constrained variable.
    fn take_constrained_read(&mut self, program: &CompiledProgram) -> Option<ExecutionStatus> {
        let vid = self.constrained_read.take()?;
        let name = program
            .var_names
            .get(vid as usize)
            .unwrap_or("?")
            .to_string();
        Some(ExecutionStatus::AssumeViolation {
            pc: self.pc,
            block: self.block_name(program),
            reason: "verifier_assume_value",
            detail: format!(
                "{} is read while a verifier assumption leaves its value unknown",
                name
            ),
        })
    }

    /// Evaluate one verifier assumption in a `check_verifier_assumes` run.
    ///
    /// The verifier's model admits only states where the assumption holds,
    /// while the VM does not enforce it.  This run's records so far are
    /// states of the model.  When the condition holds, nothing changes.
    /// When it is false:
    /// * if at least one variable it reads is free, no free variable it reads
    ///   has been read by the run, it reads no memory, and other values of
    ///   those free variables provably satisfy it
    ///   (`verifier_assumption_solvable`), the model contains this same run
    ///   with such values: each free variable it reads is recorded unknown
    ///   (`U`, `UNKNOWN_REASON_VERIFIER_ASSUME`) until its next assignment,
    ///   and a statement that reads one first ends the run
    ///   (`verifier_assume_value`);
    /// * if only the satisfying values cannot be shown, the run ends here
    ///   (`verifier_assume_unsolved`);
    /// * otherwise the run has left the model and ends here
    ///   (`verifier_assume`).  So does an assumption the VM cannot evaluate
    ///   (`verifier_assume_unevaluated`).
    fn check_verifier_assume(
        &mut self,
        expr: Option<&Expr>,
        program: &CompiledProgram,
    ) -> Result<(), ExecutionStatus> {
        let leave = |vm: &Self, reason: &'static str, detail: String| {
            Err(ExecutionStatus::AssumeViolation {
                pc: vm.pc,
                block: vm.block_name(program),
                reason,
                detail,
            })
        };
        let Some(expr) = expr else {
            return leave(
                self,
                "verifier_assume_unevaluated",
                "a verifier assumption the interpreter cannot evaluate".to_string(),
            );
        };
        let mut vars: Vec<VarId> = Vec::new();
        let mut reads_memory = false;
        collect_expr_vars(expr, &mut vars, &mut reads_memory);
        for &vid in &vars {
            match self.vars.get(vid as usize) {
                Some(Value::Map(_)) => reads_memory = true,
                Some(_) if self.constrained[vid as usize] => {
                    // Its value is already unknown: the condition cannot be
                    // evaluated on this run.
                    let detail = self.describe_assume_expr(expr, program);
                    return leave(self, "verifier_assume_unevaluated", detail);
                }
                _ => {}
            }
        }
        let holds = match self.eval_verifier_condition(expr, program) {
            Some(holds) => holds,
            None => {
                let detail = self.describe_assume_expr(expr, program);
                return leave(self, "verifier_assume_unevaluated", detail);
            }
        };
        if holds {
            if self.model_semantics {
                // The run relies on these stand-ins satisfying the
                // assumption: a later false verifier assumption cannot give
                // them other values (G5b).  An assignment or havoc frees
                // them again (`note_assigned`).
                for &vid in &vars {
                    if self.free.get(vid as usize).copied().unwrap_or(false) {
                        self.free_read[vid as usize] = true;
                    }
                }
            }
            return Ok(());
        }
        let free: Vec<VarId> = vars
            .iter()
            .copied()
            .filter(|&vid| self.free[vid as usize])
            .collect();
        if reads_memory || free.is_empty() || free.iter().any(|&vid| self.free_read[vid as usize]) {
            let detail = self.describe_assume_expr(expr, program);
            return leave(self, "verifier_assume", detail);
        }
        if !self.verifier_assumption_solvable(expr, &free, program) {
            let detail = self.describe_assume_expr(expr, program);
            return leave(self, "verifier_assume_unsolved", detail);
        }
        for vid in free {
            self.constrained[vid as usize] = true;
            if self.audit {
                self.verifier_assume_unknowns.push((vid, self.pc));
            }
            if !self.no_trace {
                self.trace.record_unknown_write(
                    vid,
                    self.pc,
                    self.curr_block_id,
                    UNKNOWN_REASON_VERIFIER_ASSUME,
                );
            }
        }
        Ok(())
    }

    /// Evaluate a verifier assumption's condition without tracing or counting
    /// its reads as the run's; `None` when the VM cannot evaluate it.
    fn eval_verifier_condition(&mut self, expr: &Expr, program: &CompiledProgram) -> Option<bool> {
        let saved_log_read = self.log_read;
        self.log_read = false;
        self.evaluating_verifier_assume = true;
        let holds = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.eval_bool(expr, program)
        }));
        self.evaluating_verifier_assume = false;
        self.log_read = saved_log_read;
        holds.ok()
    }

    /// Whether a false verifier assumption holds for other values of the free
    /// variables `free`, every other variable keeping this run's value.
    ///
    /// Decided by form only.  The condition is split into conjuncts (`&&`,
    /// and the lowering's `(if C then 1 else 0) == 1` is read as `C`).  Each
    /// conjunct false on this run must be an equality one side of which is a
    /// variable of `free` occurring nowhere else in the assumption.  Giving
    /// each such variable the value of its equality's other side makes that
    /// conjunct true and changes no other conjunct (none reads it), so the
    /// whole assumption holds.  Any other form is not decided here: `false`.
    fn verifier_assumption_solvable(
        &mut self,
        expr: &Expr,
        free: &[VarId],
        program: &CompiledProgram,
    ) -> bool {
        let mut conjuncts: Vec<&Expr> = Vec::new();
        collect_conjuncts(expr, &mut conjuncts);
        let mut occurrences: FxHashMap<VarId, usize> = FxHashMap::default();
        count_var_occurrences(expr, &mut occurrences);
        let solvable_side = |side: &Expr| match side {
            Expr::Var(vid) => free.contains(vid) && occurrences.get(vid) == Some(&1),
            _ => false,
        };
        let mut solved_any = false;
        for conjunct in conjuncts {
            match self.eval_verifier_condition(conjunct, program) {
                Some(true) => continue,
                Some(false) => {}
                None => return false,
            }
            match conjunct {
                Expr::BinOp {
                    op: BinOp::Eq,
                    lhs,
                    rhs,
                } if solvable_side(lhs) || solvable_side(rhs) => solved_any = true,
                _ => return false,
            }
        }
        solved_any
    }

    /// Materialize the current block's name. Only used on error paths and at
    /// the Python boundary — the hot loop tracks `curr_block_id` only.
    #[inline]
    pub fn block_name(&self, program: &CompiledProgram) -> String {
        program
            .blocks
            .get(self.curr_block_id as usize)
            .map(|b| b.name.clone())
            .unwrap_or_default()
    }

    /// Mark a block as explored (bitset + distinct count).
    #[inline]
    pub fn mark_explored(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        if idx >= self.explored_blocks.len() {
            self.explored_blocks.resize(idx + 1, false);
        }
        if !self.explored_blocks[idx] {
            self.explored_blocks[idx] = true;
            self.explored_count += 1;
        }
    }

    pub fn set_havoc_sequence(&mut self, var_id: VarId, seq: Vec<i64>) {
        self.havoc_sequences.insert(var_id, seq);
        self.havoc_counts.insert(var_id, 0);
    }

    #[inline]
    pub fn havoc_count(&self, var_id: VarId) -> usize {
        self.havoc_counts.get(&var_id).copied().unwrap_or(0)
    }

    pub fn set_havoc_value_at(&mut self, var_id: VarId, idx: usize, value: i64) {
        let seq = self.havoc_sequences.entry(var_id).or_default();
        if seq.len() <= idx {
            seq.resize(idx + 1, 0);
        }
        seq[idx] = value;
        self.havoc_counts.insert(var_id, 0);
    }

    #[inline]
    pub fn next_havoc_value(&mut self, var_id: VarId) -> i64 {
        let count = self.havoc_counts.entry(var_id).or_insert(0);
        let value = self
            .havoc_sequences
            .get(&var_id)
            .and_then(|seq| seq.get(*count).copied())
            .unwrap_or(0);
        *count += 1;
        value
    }

    /// Initialize a memory map variable.
    pub fn init_memory_map(&mut self, var_id: VarId, name: String, index_bw: u8, element_bw: u8) {
        let map = MemoryMap::new(name, index_bw, element_bw);
        self.push_memory_map(var_id, map);
    }

    /// The one place a variable acquires a memory map: records the owner
    /// relation (`var_to_map`, `map_owner`, `vars`).  A map created after the
    /// entry snapshot is declared (`D`) in the memory-state trace here; maps
    /// existing at the snapshot are declared by `seed_initial_trace`.
    pub fn push_memory_map(&mut self, var_id: VarId, mut map: MemoryMap) -> usize {
        if self.model_memory {
            map.unmask_elements();
        }
        let idx = self.memory_maps.len();
        let (index_bw, element_bw) = (map.index_bit_width, self.traced_element_bits(&map));
        self.memory_maps.push(map);
        if self.model_memory {
            // A map created during the run: every cell is a model cell
            // (a copy takes its source's kinds, `set_eval_result`).
            self.lazy.resize(idx, None);
            self.lazy.push(None);
        }
        self.map_owner.push(var_id);
        self.var_to_map.insert(var_id, idx);
        self.vars[var_id as usize] = Value::Map(idx);
        if self.initial_trace_seeded && self.mem_tracing() {
            self.trace.record_mem_declare(
                var_id,
                self.pc,
                self.curr_block_id,
                index_bw,
                element_bw,
            );
        }
        idx
    }

    /// Whether memory-state records are written for this execution.
    #[inline]
    fn mem_tracing(&self) -> bool {
        !self.no_trace && self.trace.records_memory()
    }

    /// Element writes: cell `start + i` of map `map_idx` was written with
    /// the program value `written(i)` for `i` in `0..len`.  Each cell is an
    /// `M` record when the interpreter's cell holds that value exactly, and
    /// an `X` record (with the cell) when it was masked or `exact` is false
    /// (the value was folded from an out-of-i64 integer).
    fn trace_mem_element_writes(
        &mut self,
        map_idx: usize,
        start: i64,
        len: i64,
        exact: bool,
        written: impl Fn(i64) -> i64,
    ) {
        if len <= 0 || !self.mem_tracing() {
            return;
        }
        let owner = self.map_owner[map_idx];
        for i in 0..len {
            let map = &self.memory_maps[map_idx];
            let address = map.cell_address(start.wrapping_add(i));
            let cell = map.get(address);
            let value = written(i);
            let (kind, recorded) = if exact && cell == value {
                (MemCellKind::Write, value)
            } else {
                self.mem_undetermined += 1;
                (MemCellKind::Undetermined, cell)
            };
            self.trace
                .record_mem_cell(kind, owner, self.pc, address, recorded);
        }
    }

    /// Records for one store of `value` at `index` with access width `bw`
    /// into map `map_idx`, after the interpreter applied it.  `exact` is
    /// false when the stored value was folded from an out-of-i64 integer or
    /// the store was evaluated outside a single-target assignment; every
    /// touched cell is then `X`.
    ///
    /// * Single cell (`bw` at most the element width): `M` with the program
    ///   value when the cell holds it, else `X`.
    /// * Split store (`bw` wider than the element): in the bit-vector
    ///   encoding the program splits the value into these elements, so each
    ///   cell is an `M` of its element.  In the integer encoding the program
    ///   writes `value` at `index` only: the base cell is an `M` of `value`
    ///   when the interpreter holds it at the split's width, and every other
    ///   cell is an `X`.
    fn trace_mem_store(
        &mut self,
        map_idx: usize,
        index: i64,
        bw: u8,
        value: i64,
        exact: bool,
        mode: SemanticsMode,
    ) {
        if !self.mem_tracing() {
            return;
        }
        let owner = self.map_owner[map_idx];
        let ew = self.memory_maps[map_idx].element_bit_width;
        let count: i64 = if bw <= ew || self.model_memory {
            1
        } else {
            (bw / ew) as i64
        };
        for i in 0..count {
            let map = &self.memory_maps[map_idx];
            let address = map.cell_address(index.wrapping_add(i));
            let cell = map.get(address);
            let program_value = if !exact {
                None
            } else if count == 1 {
                (cell == value).then_some(value)
            } else if mode == SemanticsMode::Bv {
                (count as u32 * ew as u32 <= 64).then_some(cell)
            } else if i == 0 && fits_access_width(value, count as u32 * ew as u32) {
                Some(value)
            } else {
                None
            };
            match program_value {
                Some(v) => {
                    self.trace
                        .record_mem_cell(MemCellKind::Write, owner, self.pc, address, v)
                }
                None => {
                    self.mem_undetermined += 1;
                    self.trace.record_mem_cell(
                        MemCellKind::Undetermined,
                        owner,
                        self.pc,
                        address,
                        cell,
                    )
                }
            }
        }
    }

    /// `G` + `Y` records: cell `dst_start + i` of map `dst_idx` now holds a
    /// copy of cell `src_start + i` of map `src_idx`, for `i` in `0..len`.
    fn trace_mem_copy_range(
        &mut self,
        dst_idx: usize,
        src_idx: usize,
        dst_start: i64,
        src_start: i64,
        len: i64,
    ) {
        if len <= 0 || !self.mem_tracing() {
            return;
        }
        let dst_owner = self.map_owner[dst_idx];
        self.trace
            .record_mem_copy_source(dst_owner, self.map_owner[src_idx], self.pc);
        for i in 0..len {
            let dst = self.memory_maps[dst_idx].cell_address(dst_start.wrapping_add(i));
            let src = self.memory_maps[src_idx].cell_address(src_start.wrapping_add(i));
            self.trace
                .record_mem_cell(MemCellKind::Copy, dst_owner, self.pc, dst, src);
        }
    }

    /// `G` + `Y` records for an explicit (already reduced) cell set copied
    /// from the same addresses of map `src_idx` (preserve-merges).
    fn trace_mem_copy_cells(&mut self, dst_idx: usize, src_idx: usize, addresses: &[i64]) {
        if addresses.is_empty() || !self.mem_tracing() {
            return;
        }
        let dst_owner = self.map_owner[dst_idx];
        self.trace
            .record_mem_copy_source(dst_owner, self.map_owner[src_idx], self.pc);
        for &address in addresses {
            self.trace
                .record_mem_cell(MemCellKind::Copy, dst_owner, self.pc, address, address);
        }
    }

    /// Records how entry-state input cells `start..start + cells` of map
    /// `map_idx` relate to the program's elements (input writers call this
    /// after writing them).  `seed_initial_trace` uses it: in the integer
    /// encoding the program value of a multi-cell element is the base
    /// cell's little-endian load of the whole element and its other cells
    /// are not determined; in the bit-vector encoding every cell is its own
    /// element.  A masked input value is not determined in either encoding.
    pub fn note_entry_cells(&mut self, map_idx: usize, start: i64, cells: i64, shape: EntryShape) {
        let map = &self.memory_maps[map_idx];
        let mut keys: Vec<(i64, Option<EntryCell>)> = Vec::with_capacity(cells.max(0) as usize);
        for i in 0..cells.max(0) {
            let address = map.cell_address(start.wrapping_add(i));
            let cell = match shape {
                EntryShape::Plain => None,
                EntryShape::Masked => Some(EntryCell::Masked),
                EntryShape::Pieces => Some(EntryCell::Piece),
                EntryShape::Element if i == 0 => Some(EntryCell::Base {
                    count: u32::try_from(cells).unwrap_or(u32::MAX),
                }),
                EntryShape::Element => Some(EntryCell::Piece),
            };
            keys.push((address, cell));
        }
        for (address, cell) in keys {
            match cell {
                Some(cell) => {
                    self.entry_cells.insert((map_idx, address), cell);
                }
                None => {
                    self.entry_cells.remove(&(map_idx, address));
                }
            }
        }
    }

    /// The initialized cells of `map_idx` selected by `keep`, and its
    /// never-written cells the input's overlay names (entry cells of the
    /// recorded entry state, which the destination's adopted initial
    /// contents read), sorted (the cell set a preserve-merge from that map
    /// may change).
    fn initialized_cells_where(&self, map_idx: usize, keep: impl Fn(i64) -> bool) -> Vec<i64> {
        if !self.mem_tracing() {
            return Vec::new();
        }
        let map = &self.memory_maps[map_idx];
        let mut cells: Vec<i64> = map
            .iter_init()
            .map(|(address, _)| address)
            .filter(|address| keep(*address))
            .collect();
        if let Some(initial) = map.initial() {
            cells.extend(
                initial
                    .overlay
                    .keys()
                    .copied()
                    .filter(|cell| keep(*cell) && !map.is_initialized(*cell)),
            );
        }
        cells.sort_unstable();
        cells
    }

    /// `C` record: every cell of `map_idx` now reads 0.
    fn trace_mem_clear(&mut self, map_idx: usize) {
        if !self.mem_tracing() {
            return;
        }
        let owner = self.map_owner[map_idx];
        self.trace
            .record_mem_clear(owner, self.pc, self.curr_block_id);
    }

    /// `K` record: variable `var_id`'s map now holds a copy of map `source_idx`.
    fn trace_mem_copy(&mut self, var_id: VarId, source_idx: usize) {
        if !self.mem_tracing() {
            return;
        }
        let source = self.map_owner[source_idx];
        self.trace
            .record_mem_copy(var_id, source, self.pc, self.curr_block_id);
    }

    /// Emit the complete concrete scalar entry state exactly once, after all
    /// input/static initialization and before the first statement PRE event.
    /// Maps have no scalar value.  An out-of-i64 initial integer is represented
    /// by `U`, so consumers never revive a stale or wrapped stand-in.
    fn seed_initial_trace(&mut self, entry_block_id: BlockId, mode: SemanticsMode) {
        if self.no_trace || self.initial_trace_seeded {
            return;
        }
        self.initial_trace_seeded = true;
        for (vid, value) in self.vars.iter().enumerate() {
            match value {
                Value::Scalar(value) => {
                    self.trace
                        .record_initial_scalar(vid as VarId, *value, entry_block_id)
                }
                Value::Big(_) => self.trace.record_unknown_write(
                    vid as VarId,
                    0,
                    entry_block_id,
                    UNKNOWN_REASON_BIG_INT,
                ),
                Value::Map(_) => {}
            }
        }
        // Entry memory state: every map is declared, then its initialized
        // cells are recorded in address order (`N` with the program value,
        // `X` where the input does not determine it; `note_entry_cells`).
        if self.trace.records_memory() {
            for map_idx in 0..self.memory_maps.len() {
                let owner = self.map_owner[map_idx];
                let map = &self.memory_maps[map_idx];
                let (index_bw, element_bw) = (map.index_bit_width, map.element_bit_width);
                let traced_bw = self.traced_element_bits(map);
                let mut cells: Vec<(i64, i64)> = map.iter_init().collect();
                // A never-written cell the input's overlay names is an entry
                // cell holding its overlay value (`configure_uninitialized_memory`).
                if let Some(initial) = map.initial() {
                    cells.extend(
                        initial
                            .overlay
                            .iter()
                            .filter(|(cell, _)| !map.is_initialized(**cell))
                            .map(|(cell, value)| (*cell, *value & map.element_mask())),
                    );
                }
                cells.sort_unstable();
                self.trace
                    .record_mem_declare(owner, 0, entry_block_id, index_bw, traced_bw);
                for (address, cell) in cells {
                    let shape = self.entry_cells.get(&(map_idx, address)).copied();
                    let program_value = match (shape, mode) {
                        (None, _) => Some(cell),
                        // Model memory: an entry cell holds exactly this
                        // (unmasked) value, a load reads this one cell.
                        (Some(_), SemanticsMode::Int) if self.model_memory => Some(cell),
                        (Some(EntryCell::Masked), _) => None,
                        (Some(_), SemanticsMode::Bv) => Some(cell),
                        (Some(EntryCell::Piece), SemanticsMode::Int) => None,
                        (Some(EntryCell::Base { count }), SemanticsMode::Int) => {
                            let width = count.saturating_mul(element_bw as u32);
                            (width <= 64).then(|| {
                                self.memory_maps[map_idx].load_wide(
                                    address,
                                    count,
                                    element_bw as u32,
                                )
                            })
                        }
                    };
                    match program_value {
                        Some(value) => {
                            self.trace
                                .record_mem_cell(MemCellKind::Entry, owner, 0, address, value)
                        }
                        None => {
                            self.mem_undetermined += 1;
                            self.trace.record_mem_cell(
                                MemCellKind::Undetermined,
                                owner,
                                0,
                                address,
                                cell,
                            )
                        }
                    }
                }
            }
        }
    }

    /// Set a scalar variable.
    #[inline]
    pub fn set_scalar(&mut self, var_id: VarId, value: i64, silent: bool) {
        let vid = var_id as usize;
        // Track $CurrAddr
        if Some(var_id) == self.curr_addr_id {
            self.alloc_addr = value;
        } else if Some(var_id) == self.curr_addr_shadow_id {
            self.alloc_addr_shadow = value;
        }
        // `silent` is an initialization-only escape hatch. Once the entry
        // snapshot has been emitted, every scalar mutation must remain visible
        // even if a caller accidentally retains the initialization flag.
        if !self.no_trace && (!silent || self.initial_trace_seeded) {
            self.trace
                .record(var_id, value, self.pc, self.curr_block_id, OP_WRITE);
        }
        self.note_assigned(vid);
        self.vars[vid] = Value::Scalar(value);
    }

    /// Store an out-of-i64 exact integer (Int mode). The fixed-width trace
    /// cannot carry its value, so emit an explicit `U` invalidation and count
    /// the escape in `big_trace_skips`.
    #[inline]
    pub fn set_big(&mut self, var_id: VarId, value: Box<BigInt>) {
        if Some(var_id) == self.curr_addr_id || Some(var_id) == self.curr_addr_shadow_id {
            panic!(
                "exact-int overflow escape: allocation cursor {} left i64 range ({})",
                &self.var_names[var_id as usize], value
            );
        }
        if !self.no_trace {
            self.big_trace_skips += 1;
            self.trace.record_unknown_write(
                var_id,
                self.pc,
                self.curr_block_id,
                UNKNOWN_REASON_BIG_INT,
            );
        }
        self.note_assigned(var_id as usize);
        self.vars[var_id as usize] = Value::Big(value);
    }

    /// Memory-interface read of a variable: like `get_scalar`, but an
    /// out-of-i64 exact value folds mod 2^64 (counted) instead of panicking
    /// — used by the memcpy/memset/read handlers whose operands are
    /// 64-bit addresses/lengths by construction.
    #[inline]
    fn get_scalar_mem(&mut self, var_id: VarId, ctx: FoldCtx) -> i64 {
        if let Value::Big(b) = &self.vars[var_id as usize] {
            let folded = fold_big_to_i64(b);
            let exact = if self.audit {
                Some((**b).clone())
            } else {
                None
            };
            self.note_read(var_id as usize);
            self.mem_big_folds += 1;
            if let Some(exact) = exact {
                self.audit_fold(ctx, &exact, folded);
            }
            return folded;
        }
        self.get_scalar(var_id)
    }

    /// Get a scalar variable value, with optional read tracing.
    #[inline]
    pub fn get_scalar(&mut self, var_id: VarId) -> i64 {
        let vid = var_id as usize;
        self.note_read(vid);
        match &self.vars[vid] {
            Value::Scalar(v) => {
                let v = *v;
                if !self.no_trace && self.log_read {
                    self.trace
                        .record(var_id, v, self.pc, self.curr_block_id, OP_READ);
                }
                v
            }
            Value::Big(b) => panic!(
                "exact-int overflow escape: {} = {} is outside i64 in an \
                 i64-only context (memory/handoff)",
                &self.var_names[vid], b
            ),
            Value::Map(_) => panic!(
                "get_scalar called on memory map variable: {}",
                &self.var_names[vid]
            ),
        }
    }

    /// Get a scalar variable value without tracing.
    #[inline]
    pub fn get_scalar_silent(&self, var_id: VarId) -> i64 {
        match &self.vars[var_id as usize] {
            Value::Scalar(v) => *v,
            Value::Big(b) => panic!(
                "exact-int overflow escape: {} = {} is outside i64 in an \
                 i64-only context (memory/handoff)",
                &self.var_names[var_id as usize], b
            ),
            Value::Map(_) => panic!(
                "get_scalar_silent called on memory map variable: {}",
                &self.var_names[var_id as usize]
            ),
        }
    }

    /// Get the map index for a variable.
    #[inline]
    fn get_map_idx(&self, var_id: VarId) -> usize {
        match &self.vars[var_id as usize] {
            Value::Map(idx) => *idx,
            _ => panic!(
                "get_map_idx called on non-map variable: {}",
                &self.var_names[var_id as usize]
            ),
        }
    }

    /// Clear a variable (remove from store or clear its map).
    pub fn clear_var(&mut self, var_id: VarId) {
        let vid = var_id as usize;
        if let Some(&map_idx) = self.var_to_map.get(&var_id) {
            self.memory_maps[map_idx].clear();
            self.trace_mem_clear(map_idx);
            // Model memory: a havocked map's cells are the run's choice (0).
            if let Some(lazy) = self.lazy.get_mut(map_idx) {
                *lazy = None;
            }
        } else {
            // Do not route this through set_scalar: clearing $CurrAddr's
            // materialized slot must not reset the separate allocation cursor.
            // It is nevertheless a real scalar mutation and therefore a known
            // W in the ordered witness stream.
            if !self.no_trace {
                self.trace
                    .record(var_id, 0, self.pc, self.curr_block_id, OP_WRITE);
            }
            self.vars[vid] = Value::Scalar(0);
            self.audit_note_write(vid);
            // A havocked variable is arbitrary in the model; 0 is the VM's
            // stand-in for it.
            if self.check_verifier_assumes {
                self.note_assigned(vid);
                self.free[vid] = true;
            }
        }
    }

    /// Read n bytes from the external buffer.
    fn read_external(&mut self, n: usize) -> Vec<u8> {
        let end = (self.external_buffer_pos + n).min(self.external_buffer.len());
        let start = self.external_buffer_pos;
        self.external_buffer_pos = end;
        self.external_buffer[start..end].to_vec()
    }

    fn memmove_i8_maps(&mut self, dst: i64, dst_shadow: i64, src: i64, src_shadow: i64, len: i64) {
        if len <= 0 {
            return;
        }
        for map_idx in 0..self.memory_maps.len() {
            if self.memory_maps[map_idx].element_bit_width != 8 {
                continue;
            }
            let (dst_base, src_base) = if self.memory_maps[map_idx].is_shadow {
                (dst_shadow, src_shadow)
            } else {
                (dst, src)
            };
            if self.model_memory {
                self.model_fix_range(map_idx, src_base, len);
                let start = self.memory_maps[map_idx].cell_address(dst_base);
                self.model_mark(map_idx, start, len);
            } else if self.uninit_active {
                self.fix_uninit_cells(map_idx, src_base, len);
            }
            self.memory_maps[map_idx].move_range(src_base, dst_base, len);
            // `move_range` is a no-op when either range end overflows.
            if src_base.checked_add(len).is_some() && dst_base.checked_add(len).is_some() {
                self.trace_mem_copy_range(map_idx, map_idx, dst_base, src_base, len);
            }
        }
    }

    /// Execute with an optional instruction/block-entry budget.
    ///
    /// ``max_steps == 0`` keeps the historical unbounded behavior.  Corpus and
    /// benchmark harnesses pass a finite budget so intentionally nonterminating
    /// inputs become a structured result instead of hanging the process.
    pub fn execute_with_limit(
        &mut self,
        program: &CompiledProgram,
        max_steps: usize,
    ) -> ExecutionStatus {
        let mut block_id = program.entry_block;
        let mut previous_block_id = None;
        let mut steps = 0usize;
        // Concrete inputs/static state are fully installed before execution
        // enters here.  Seed them before preconditions and, critically, before
        // the first statement PRE marker.
        self.seed_initial_trace(program.entry_block, program.mode);
        if let Some(status) = self.check_entry_preconditions(program) {
            return status;
        }

        loop {
            let block = &program.blocks[block_id as usize];
            if self.record_coverage {
                if let Some(source_id) = previous_block_id {
                    self.explored_edges.insert((source_id, block_id));
                }
                previous_block_id = Some(block_id);
                self.mark_explored(block_id);
            }
            self.block_entries += 1;
            if self.record_block_trace {
                self.block_trace.push(block_id);
            }
            self.curr_block_id = block_id;
            self.pc = block.start_pc;
            // Let the trace accumulator update its loop stack for this
            // block entry — drives the packed iter_id semantics.
            if !self.no_trace {
                self.trace.on_block_enter(block_id);
            }
            if let Some(status) = self.consume_step(&mut steps, max_steps, program) {
                return status;
            }

            // Execute verifier-addressable (top-level) body statements. Nested
            // structured If/While bodies are part of their enclosing statement
            // and do not own PCs in static metadata, so there is exactly one P
            // per top-level dispatch. Re-establishing pc from the top-level
            // index also prevents nested execution from shifting a later real
            // statement onto a fake verifier PC.
            let mut stmt_pc = block.start_pc;
            for stmt in &block.body {
                if stmt.is_internal_maintenance() {
                    if let Err(status) = self.execute_stmt(stmt, program) {
                        return status;
                    }
                    continue;
                }
                self.pc = stmt_pc;
                if let Some(status) = self.consume_step(&mut steps, max_steps, program) {
                    return status;
                }
                if !self.no_trace {
                    self.trace.record_pre_pc(self.pc, self.curr_block_id);
                }
                if let Err(status) = self.execute_stmt(stmt, program) {
                    return status;
                }
                if self.constrained_read.is_some() {
                    if let Some(status) = self.take_constrained_read(program) {
                        return status;
                    }
                }
                stmt_pc += 1;
            }
            self.pc = stmt_pc;

            // The terminator is also a verifier-addressable statement. Its P
            // must precede branch-resolution reads, and a def-free Return still
            // needs exact visit authority.
            if !self.no_trace {
                self.trace.record_pre_pc(self.pc, self.curr_block_id);
            }

            // Handle terminator.
            match &block.terminator {
                Stmt::Return => return ExecutionStatus::Completed,
                Stmt::Goto { targets } => {
                    if targets.len() == 1 {
                        block_id = targets[0];
                    } else {
                        match self.resolve_branch(targets, program) {
                            Ok(next) => block_id = next,
                            Err(status) => return status,
                        }
                        if self.constrained_read.is_some() {
                            if let Some(status) = self.take_constrained_read(program) {
                                return status;
                            }
                        }
                    }
                }
                _ => panic!("Block terminator must be Goto or Return"),
            }
        }
    }

    #[inline(always)]
    fn consume_step(
        &self,
        steps: &mut usize,
        max_steps: usize,
        program: &CompiledProgram,
    ) -> Option<ExecutionStatus> {
        if max_steps == 0 {
            return None;
        }
        if *steps >= max_steps {
            return Some(ExecutionStatus::StepLimit {
                pc: self.pc,
                block: self.block_name(program),
            });
        }
        *steps += 1;
        None
    }

    fn check_entry_preconditions(&mut self, program: &CompiledProgram) -> Option<ExecutionStatus> {
        if program.entry_preconditions.is_empty() {
            return None;
        }
        let entry = &program.blocks[program.entry_block as usize];
        self.curr_block_id = program.entry_block;
        self.pc = entry.start_pc;
        for expr in &program.entry_preconditions {
            if !self.eval_bool(expr, program) {
                let detail = self.describe_assume_expr(expr, program);
                return Some(ExecutionStatus::AssumeViolation {
                    pc: self.pc,
                    block: self.block_name(program),
                    reason: "requires",
                    detail,
                });
            }
        }
        None
    }

    /// Resolve a multi-target goto by evaluating assume conditions.
    fn resolve_branch(
        &mut self,
        targets: &[BlockId],
        program: &CompiledProgram,
    ) -> Result<BlockId, ExecutionStatus> {
        let mut taken = None;
        for &target_id in targets {
            let block = &program.blocks[target_id as usize];
            let feasible = block
                .assume_cond
                .as_ref()
                .map(|cond| self.eval_bool(cond, program))
                .unwrap_or(true);
            if feasible {
                assert!(
                    taken.is_none(),
                    "Multiple goto conditions are true for targets: {:?}",
                    targets
                        .iter()
                        .map(|t| &program.blocks[*t as usize].name)
                        .collect::<Vec<_>>()
                );
                taken = Some(target_id);
            }
        }
        taken.ok_or_else(|| {
            // No branch guard held for the current state: render each candidate
            // target's guard (and the live values) so the caller sees which
            // partition the input fell outside of.
            let mut detail = String::from("no goto target feasible; guards: ");
            for (i, &target_id) in targets.iter().enumerate() {
                if i > 0 {
                    detail.push_str(" | ");
                }
                let block = &program.blocks[target_id as usize];
                match &block.assume_cond {
                    Some(cond) => detail.push_str(&self.describe_assume_expr(cond, program)),
                    None => detail.push_str(&format!("{}=<unconditional>", block.name)),
                }
                if detail.len() > 400 {
                    detail.push('…');
                    break;
                }
            }
            ExecutionStatus::AssumeViolation {
                pc: self.pc,
                block: self.block_name(program),
                reason: "infeasible_goto",
                detail,
            }
        })
    }

    /// Execute a single statement.
    fn execute_stmt(
        &mut self,
        stmt: &Stmt,
        program: &CompiledProgram,
    ) -> Result<(), ExecutionStatus> {
        match stmt {
            Stmt::Assign1 { lhs, rhs } => {
                if let Expr::Store { .. } = rhs {
                    self.assign_store(*lhs, rhs, program);
                } else {
                    let val = self.eval(rhs, program);
                    self.set_eval_result(*lhs, val);
                }
            }
            Stmt::AssignN { lhs, rhs } => {
                let mut vals = std::mem::take(&mut self.scratch_evals);
                vals.clear();
                vals.extend(rhs.iter().map(|r| self.eval(r, program)));
                for (var_id, val) in lhs.iter().zip(vals.drain(..)) {
                    self.set_eval_result(*var_id, val);
                }
                self.scratch_evals = vals;
            }
            Stmt::Assert { expr } => {
                let holds = self.eval_bool(expr, program);
                // A condition that read a value a false verifier assumption
                // left unknown is not evaluated on a model state: the run
                // ends `verifier_assume_value` (as after any other statement),
                // never as a violation of this assertion.
                if self.constrained_read.is_some() {
                    if let Some(status) = self.take_constrained_read(program) {
                        return Err(status);
                    }
                }
                if !holds {
                    return Err(ExecutionStatus::AssertViolation {
                        pc: self.pc,
                        block: self.block_name(program),
                    });
                }
            }
            Stmt::Assume { expr } => {
                // Concrete execution: assume is treated as assert — if the
                // expression is false, the inputs violate a precondition
                // the verifier is allowed to rely on, so fail loudly.
                // (`$isExternal` assumes are rewritten to AssumeTrue at
                // lowering — see lowering::normalize_is_external_assumes.)
                if !self.eval_bool(expr, program) {
                    let detail = self.describe_assume_expr(expr, program);
                    return Err(ExecutionStatus::AssumeViolation {
                        pc: self.pc,
                        block: self.block_name(program),
                        reason: "assume",
                        detail,
                    });
                }
            }
            Stmt::AssumeTrue => {}
            Stmt::VerifierAssume { expr } => {
                if self.check_verifier_assumes {
                    self.check_verifier_assume(expr.as_ref(), program)?;
                }
            }
            Stmt::ReleaseMaps { vars } => {
                for var_id in vars {
                    let map_idx = self.var_to_map.get(var_id).copied().unwrap_or_else(|| {
                        panic!(
                            "ReleaseMaps references non-map variable: {}",
                            &self.var_names[*var_id as usize]
                        )
                    });
                    self.memory_maps[map_idx].clear();
                    self.trace_mem_clear(map_idx);
                    if let Some(lazy) = self.lazy.get_mut(map_idx) {
                        *lazy = None;
                    }
                }
            }
            Stmt::LoopHeaderSnap { live_vars } => {
                if !self.no_trace {
                    for &vid in live_vars {
                        match &self.vars[vid as usize] {
                            // A constrained variable's recorded value stays
                            // unknown: re-recording the stand-in would revive it.
                            Value::Scalar(_)
                                if self.check_verifier_assumes
                                    && self.constrained[vid as usize] =>
                            {
                                self.trace.record_unknown_write(
                                    vid,
                                    self.pc,
                                    self.curr_block_id,
                                    UNKNOWN_REASON_VERIFIER_ASSUME,
                                );
                            }
                            Value::Scalar(val) => {
                                let val = *val;
                                self.trace
                                    .record(vid, val, self.pc, self.curr_block_id, OP_WRITE);
                            }
                            // The snapshot is a logical write in the trace. An
                            // out-of-i64 value must invalidate older exact
                            // values instead of silently leaving one live.
                            Value::Big(_) => {
                                self.big_trace_skips += 1;
                                self.trace.record_unknown_write(
                                    vid,
                                    self.pc,
                                    self.curr_block_id,
                                    UNKNOWN_REASON_BIG_INT,
                                );
                            }
                            Value::Map(_) => {}
                        }
                    }
                }
            }
            Stmt::Havoc { vars } => {
                for &var_id in vars {
                    self.clear_var(var_id);
                }
            }
            Stmt::HavocCurrAddr {
                var_id,
                alloc_size_var,
            } => {
                // Replicate Python's handle_curr_addr + get_var fallback:
                // Python: handle_curr_addr sets alloc_addr, then clear_var removes from var_store.
                // But get_var has a $CurrAddr fallback: if not in var_store, returns alloc_addr.
                // So the net effect is: $CurrAddr always equals alloc_addr.
                // We just compute the new address and set it (no clear needed).
                assert!(
                    *alloc_size_var != u32::MAX,
                    "HavocCurrAddr alloc_size_var not resolved for {}",
                    &self.var_names[*var_id as usize]
                );
                self.note_read(*alloc_size_var as usize);
                let alloc_size = self.get_scalar_silent(*alloc_size_var);
                let is_shadow = Some(*var_id) == self.curr_addr_shadow_id;
                let old_addr = if is_shadow {
                    self.alloc_addr_shadow
                } else {
                    self.alloc_addr
                };
                let new_addr = (old_addr + alloc_size + 255) & !255;

                if is_shadow {
                    self.alloc_addr_shadow = new_addr;
                } else {
                    self.alloc_addr = new_addr;
                }

                // Set the scalar — this traces the write and updates alloc_addr
                // Don't clear: Python's get_var falls back to alloc_addr when var is missing
                self.set_scalar(*var_id, new_addr, false);
                // Read for trace (matching Python's _get_var call in _handle_havoc)
                self.get_scalar(*var_id);
            }
            Stmt::CallIgnored => {}
            Stmt::CallNondet { assignments } => {
                for &var_id in assignments {
                    let value = self.next_havoc_value(var_id);
                    self.set_scalar(var_id, value, false);
                }
            }
            Stmt::CallPrintf { args } => {
                self.execute_printf(args, program);
            }
            Stmt::CallTime { assignments, args } => {
                self.effect_calls[2] += 1;
                // Evaluate args for side effects
                for arg in args {
                    self.eval(arg, program);
                }
                let t = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs() as i64;
                for &var_id in assignments {
                    self.set_scalar(var_id, t, false);
                }
            }
            Stmt::CallWrite { assignments, args } => {
                self.effect_calls[1] += 1;
                for arg in args {
                    self.eval(arg, program);
                }
                let val = self.wlen_buf[self.wlen_buf_idx % self.wlen_buf.len()];
                self.wlen_buf_idx += 1;
                for &var_id in assignments {
                    self.set_scalar(var_id, val, false);
                }
            }
            Stmt::CallRead { args } => {
                self.effect_calls[0] += 1;
                let vals: Vec<EvalResult> = args.iter().map(|a| self.eval(a, program)).collect();
                // args: [fd, fd_shadow, buf_ptr, buf_ptr_shadow, read_len, read_len_shadow]
                let buf_ptr = match &vals[2] {
                    EvalResult::Scalar(v) => *v,
                    _ => panic!("read.cross_product: buf_ptr is not scalar"),
                };
                let buf_ptr_shadow = match &vals[3] {
                    EvalResult::Scalar(v) => *v,
                    _ => panic!("read.cross_product: buf_ptr_shadow is not scalar"),
                };
                let read_len = match &vals[4] {
                    EvalResult::Scalar(v) => *v,
                    _ => panic!("read.cross_product: read_len is not scalar"),
                };
                let read_len_shadow = match &vals[5] {
                    EvalResult::Scalar(v) => *v,
                    _ => panic!("read.cross_product: read_len_shadow is not scalar"),
                };
                assert_eq!(
                    read_len, read_len_shadow,
                    "read.cross_product: mismatched lengths"
                );
                let data = self.read_external(read_len as usize);
                if let (Some(m0_id), Some(m0s_id)) = (self.m0_id, self.m0_shadow_id) {
                    let m0_idx = self.get_map_idx(m0_id);
                    let m0s_idx = self.get_map_idx(m0s_id);
                    for i in 0..data.len() {
                        self.memory_maps[m0_idx].set(buf_ptr + i as i64, data[i] as i64);
                        self.memory_maps[m0s_idx].set(buf_ptr_shadow + i as i64, data[i] as i64);
                    }
                    let n = data.len() as i64;
                    self.audit_written_cells(m0_idx, buf_ptr, n);
                    self.audit_written_cells(m0s_idx, buf_ptr_shadow, n);
                    if self.model_memory {
                        for i in 0..n {
                            let a = self.memory_maps[m0_idx].cell_address(buf_ptr + i);
                            let b = self.memory_maps[m0s_idx].cell_address(buf_ptr_shadow + i);
                            self.model_mark(m0_idx, a, 1);
                            self.model_mark(m0s_idx, b, 1);
                        }
                    }
                    self.trace_mem_element_writes(m0_idx, buf_ptr, n, true, |i| {
                        data[i as usize] as i64
                    });
                    self.trace_mem_element_writes(m0s_idx, buf_ptr_shadow, n, true, |i| {
                        data[i as usize] as i64
                    });
                }
            }
            Stmt::CallMemmove { args } => {
                self.effect_calls[3] += 1;
                let vals: Vec<i64> = args
                    .iter()
                    .map(|a| self.eval_mem_i64(a, program, FoldCtx::ARGUMENT))
                    .collect();
                match vals.as_slice() {
                    // Unshadowed LLVM ABI: (dst, src, len, is_volatile).
                    // Every byte map represents the same address space here,
                    // so use the concrete bases for both map families.
                    [dst, src, len, _is_volatile] => {
                        if *len < 0 {
                            return Err(ExecutionStatus::AssumeViolation {
                                pc: self.pc,
                                block: self.block_name(program),
                                reason: "invalid_memmove",
                                detail: format!(
                                    "memmove length check failed: len={} (requires len >= 0)",
                                    len
                                ),
                            });
                        }
                        self.memmove_i8_maps(*dst, *dst, *src, *src, *len);
                    }
                    // Shadow ABI: (dst, dst.shadow, src, src.shadow,
                    // len, len.shadow, ...). Volatility operands, when
                    // present, have no effect on concrete memory contents.
                    [dst, dst_shadow, src, src_shadow, len, len_shadow, ..] => {
                        if len != len_shadow || *len < 0 {
                            return Err(ExecutionStatus::AssumeViolation {
                                pc: self.pc,
                                block: self.block_name(program),
                                reason: "invalid_memmove",
                                detail: format!(
                                    "memmove length check failed: len={} len_shadow={} \
                                     (requires len == len_shadow && len >= 0)",
                                    len, len_shadow
                                ),
                            });
                        }
                        self.memmove_i8_maps(*dst, *dst_shadow, *src, *src_shadow, *len);
                    }
                    _ => {
                        return Err(ExecutionStatus::AssumeViolation {
                            pc: self.pc,
                            block: self.block_name(program),
                            reason: "invalid_memmove",
                            detail: format!(
                                "memmove arity check failed: got {} arguments \
                                 (requires 4 unshadowed or at least 6 shadow arguments)",
                                vals.len()
                            ),
                        });
                    }
                }
            }
            // Quantified assumes for memset/memcpy
            Stmt::QuantMemsetWrite {
                m_ret,
                dst,
                len,
                val,
            } => {
                let map_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::write_address(map_idx));
                let len_val = self.get_scalar_mem(*len, FoldCtx::length());
                let folds = self.mem_big_folds;
                let val_val = self.get_scalar_mem(*val, FoldCtx::write_value(map_idx));
                let exact = self.mem_big_folds == folds;
                self.audit_written_cells(map_idx, dst_val, len_val);
                self.memory_maps[map_idx].fill_range(dst_val, len_val, val_val);
                if self.model_memory && len_val > 0 {
                    let start = self.memory_maps[map_idx].cell_address(dst_val);
                    self.model_mark(map_idx, start, len_val);
                }
                self.trace_mem_element_writes(map_idx, dst_val, len_val, exact, |_| val_val);
            }
            Stmt::QuantMemsetPreserveLt { m_ret, m_src, dst } => {
                let src_idx = self.get_map_idx(*m_src);
                let dst_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::bound(dst_idx));
                // The preserve halves copy every cell outside the written
                // region from the source map, as the model's quantifiers do
                // for every exact address outside it: a fold's renaming of
                // cells is carried along (not a write of a renamed cell).
                if src_idx != dst_idx {
                    self.model_preserve(dst_idx, src_idx, |a| a < dst_val);
                    let changed = self.initialized_cells_where(src_idx, |a| a < dst_val);
                    let (dst_map, src_map) = two_maps(&mut self.memory_maps, dst_idx, src_idx);
                    dst_map.merge_below(src_map, dst_val);
                    self.adopt_initial_contents(dst_idx, src_idx);
                    self.trace_mem_copy_cells(dst_idx, src_idx, &changed);
                }
            }
            Stmt::QuantMemsetPreserveGe {
                m_ret,
                m_src,
                dst,
                len,
            } => {
                let src_idx = self.get_map_idx(*m_src);
                let dst_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::bound(dst_idx));
                let len_val = self.get_scalar_mem(*len, FoldCtx::length());
                let boundary = preserve_ge_boundary(dst_val, len_val);
                // See the `< dst` half: the copy carries a fold's renaming.
                if src_idx != dst_idx {
                    self.model_preserve(dst_idx, src_idx, |a| a >= boundary);
                    let changed = self.initialized_cells_where(src_idx, |a| a >= boundary);
                    let (dst_map, src_map) = two_maps(&mut self.memory_maps, dst_idx, src_idx);
                    dst_map.merge_from(src_map, boundary);
                    self.adopt_initial_contents(dst_idx, src_idx);
                    self.trace_mem_copy_cells(dst_idx, src_idx, &changed);
                }
            }
            Stmt::QuantMemcpyWrite {
                m_ret,
                m_src,
                dst,
                src,
                len,
            } => {
                let src_idx = self.get_map_idx(*m_src);
                let dst_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::write_address(dst_idx));
                let src_val = self.get_scalar_mem(*src, FoldCtx::copy_source(src_idx));
                let len_val = self.get_scalar_mem(*len, FoldCtx::length());
                self.audit_written_cells(dst_idx, dst_val, len_val);
                if self.model_memory && len_val > 0 {
                    // the copy reads each source cell as one element
                    self.model_fix_range(src_idx, src_val, len_val);
                    let start = self.memory_maps[dst_idx].cell_address(dst_val);
                    self.model_mark(dst_idx, start, len_val);
                } else if self.uninit_active {
                    self.fix_uninit_cells(src_idx, src_val, len_val);
                }
                if src_idx == dst_idx {
                    self.memory_maps[dst_idx].move_range_all_init(src_val, dst_val, len_val);
                } else {
                    let (dst_map, src_map) = two_maps(&mut self.memory_maps, dst_idx, src_idx);
                    dst_map.copy_range_values(src_map, src_val, dst_val, len_val);
                }
                self.trace_mem_copy_range(dst_idx, src_idx, dst_val, src_val, len_val);
            }
            Stmt::QuantMemcpyPreserveLt { m_ret, m_src, dst } => {
                let src_idx = self.get_map_idx(*m_src);
                let dst_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::bound(dst_idx));
                // The preserve halves copy every cell outside the written
                // region from the source map, as the model's quantifiers do
                // for every exact address outside it: a fold's renaming of
                // cells is carried along (not a write of a renamed cell).
                if src_idx != dst_idx {
                    self.model_preserve(dst_idx, src_idx, |a| a < dst_val);
                    let changed = self.initialized_cells_where(src_idx, |a| a < dst_val);
                    let (dst_map, src_map) = two_maps(&mut self.memory_maps, dst_idx, src_idx);
                    dst_map.merge_below(src_map, dst_val);
                    self.adopt_initial_contents(dst_idx, src_idx);
                    self.trace_mem_copy_cells(dst_idx, src_idx, &changed);
                }
            }
            Stmt::QuantMemcpyPreserveGe {
                m_ret,
                m_src,
                dst,
                len,
            } => {
                let src_idx = self.get_map_idx(*m_src);
                let dst_idx = self.get_map_idx(*m_ret);
                let dst_val = self.get_scalar_mem(*dst, FoldCtx::bound(dst_idx));
                let len_val = self.get_scalar_mem(*len, FoldCtx::length());
                let boundary = preserve_ge_boundary(dst_val, len_val);
                // See the `< dst` half: the copy carries a fold's renaming.
                if src_idx != dst_idx {
                    self.model_preserve(dst_idx, src_idx, |a| a >= boundary);
                    let changed = self.initialized_cells_where(src_idx, |a| a >= boundary);
                    let (dst_map, src_map) = two_maps(&mut self.memory_maps, dst_idx, src_idx);
                    dst_map.merge_from(src_map, boundary);
                    self.adopt_initial_contents(dst_idx, src_idx);
                    self.trace_mem_copy_cells(dst_idx, src_idx, &changed);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                // Evaluate condition; pick branch; recursively execute its body.
                // Both bodies are guaranteed (by lowering) to contain no
                // terminator stmts, so recursion stays inside this block.
                let take_then = self.eval_bool(cond, program);
                let body: &Vec<Stmt> = if take_then { then_body } else { else_body };
                for inner in body {
                    self.execute_stmt(inner, program)?;
                }
            }
            Stmt::While { cond, body } => {
                // Structured loop emitted by diffprod reify when a corerel
                // body contained a nested PWhile. Concrete execution loops
                // until the guard is false.
                while self.eval_bool(cond, program) {
                    for inner in body {
                        self.execute_stmt(inner, program)?;
                    }
                }
            }
            Stmt::Goto { .. } | Stmt::Return => {
                panic!("Terminator should not be in body statements")
            }
        }
        Ok(())
    }

    /// Apply one store to map `map_idx` (interpreter semantics: a store
    /// wider than the element writes little-endian element cells) and
    /// record it in the memory-state trace (`trace_mem_store`).
    #[inline]
    fn apply_store(
        &mut self,
        map_idx: usize,
        bit_width: u8,
        index: i64,
        value: i64,
        exact: bool,
        mode: SemanticsMode,
    ) {
        let ew = self.memory_maps[map_idx].element_bit_width;
        let bw = if bit_width == 0 { ew } else { bit_width };
        if self.model_memory {
            // The model's `M[p := v]`: one cell, the value as is.
            self.audit_written_cells(map_idx, index, 1);
            self.memory_maps[map_idx].set(index, value);
            let cell = self.memory_maps[map_idx].cell_address(index);
            self.model_mark(map_idx, cell, 1);
            self.trace_mem_store(map_idx, index, ew, value, exact, mode);
            return;
        }
        self.audit_written_cells(map_idx, index, if bw <= ew { 1 } else { (bw / ew) as i64 });
        if bw <= ew {
            // Single cell. bw == ew is the common byte store; bw < ew is a
            // sub-element store (e.g. $store.i1 of a bool into a byte-addressed
            // map) — keep it one cell, masking the value to bw bits.
            let v = if bw < ew {
                value & ((1i64 << bw) - 1)
            } else {
                value
            };
            self.memory_maps[map_idx].set(index, v);
        } else {
            let count = (bw / ew) as u32;
            self.memory_maps[map_idx].store_wide(index, count, ew as u32, value);
        }
        self.trace_mem_store(map_idx, index, bw, value, exact, mode);
    }

    /// `lhs := store(...store(root, i1, v1)..., in, vn)`: Boogie evaluates
    /// every index and value in the pre-state and leaves `root` unchanged
    /// when `lhs` is another variable.  The operands are evaluated first;
    /// then `lhs` receives a copy of `root`'s map (when it is not `root`) and
    /// the stores are applied to `lhs`'s map in order.
    fn assign_store(&mut self, lhs: VarId, rhs: &Expr, program: &CompiledProgram) {
        let Expr::Store {
            bit_width,
            map,
            index,
            value,
        } = rhs
        else {
            unreachable!("assign_store: right-hand side is a store")
        };
        if !matches!(**map, Expr::Store { .. }) {
            // One store (the shape SMACK emits): no allocation.
            let index = self.eval_mem_i64(index, program, FoldCtx::STORE_ADDRESS);
            let folds = self.mem_big_folds;
            let value = self.eval_mem_i64(value, program, FoldCtx::STORE_VALUE);
            let exact = self.mem_big_folds == folds;
            let target = self.store_target(lhs, map, program);
            self.apply_store(target, *bit_width, index, value, exact, program.mode);
            return;
        }
        let mut chain: Vec<(u8, &Expr, &Expr)> = Vec::new();
        let mut node = rhs;
        while let Expr::Store {
            bit_width,
            map,
            index,
            value,
        } = node
        {
            chain.push((*bit_width, index, value));
            node = map;
        }
        chain.reverse();
        let mut stores: Vec<(u8, i64, i64, bool)> = Vec::with_capacity(chain.len());
        for (bit_width, index, value) in chain {
            let index = self.eval_mem_i64(index, program, FoldCtx::STORE_ADDRESS);
            let folds = self.mem_big_folds;
            let value = self.eval_mem_i64(value, program, FoldCtx::STORE_VALUE);
            stores.push((bit_width, index, value, self.mem_big_folds == folds));
        }
        let target = self.store_target(lhs, node, program);
        for (bit_width, index, value, exact) in stores {
            self.apply_store(target, bit_width, index, value, exact, program.mode);
        }
    }

    /// The map a store chain rooted at `root` applies to when its result is
    /// assigned to `lhs`: `root`'s own map when `lhs` already owns it, else
    /// `lhs`'s map after `lhs` receives a copy of `root`'s map.
    fn store_target(&mut self, lhs: VarId, root: &Expr, program: &CompiledProgram) -> usize {
        let root_idx = match self.eval(root, program) {
            EvalResult::MapRef(idx) => idx,
            _ => panic!("store: expected map"),
        };
        if self.var_to_map.get(&lhs).copied() == Some(root_idx) {
            return root_idx;
        }
        self.set_eval_result(lhs, EvalResult::MapRef(root_idx));
        self.get_map_idx(lhs)
    }

    /// Set a variable from an eval result.
    #[inline]
    fn set_eval_result(&mut self, var_id: VarId, result: EvalResult) {
        match result {
            EvalResult::Scalar(v) => self.set_scalar(var_id, v, false),
            EvalResult::Big(b) => self.set_big(var_id, b),
            EvalResult::Bool(b) => self.set_scalar(var_id, b as i64, false),
            EvalResult::MapRef(map_idx) => {
                // Assignment of a map — the store.iN returns the modified map
                let vid = var_id as usize;
                let existing_map = self.var_to_map.get(&var_id).copied();
                if let Some(existing_idx) = existing_map {
                    if existing_idx != map_idx {
                        // Copy map contents
                        let new_name = self.var_names[vid].to_string();
                        let src = &self.memory_maps[map_idx];
                        let copied = src.copy_with_name(new_name);
                        self.memory_maps[existing_idx] = copied;
                        if self.model_memory {
                            // the copy's cells are the source's cells
                            let kinds = self.lazy.get(map_idx).cloned().flatten();
                            self.lazy[existing_idx] = kinds;
                        }
                        self.trace_mem_copy(var_id, map_idx);
                    }
                    // If same index, the map was modified in-place
                } else {
                    // New map variable — copy
                    let new_name = self.var_names[vid].to_string();
                    let src = &self.memory_maps[map_idx];
                    let copied = src.copy_with_name(new_name);
                    let new_idx = self.push_memory_map(var_id, copied);
                    if self.model_memory {
                        let kinds = self.lazy.get(map_idx).cloned().flatten();
                        self.lazy[new_idx] = kinds;
                    }
                    self.trace_mem_copy(var_id, map_idx);
                }
            }
        }
    }

    /// Describe a failing assume for a human/agent: render the condition and
    /// append the concrete values of the scalar variables it references, so the
    /// caller knows EXACTLY which precondition the input violated and with what
    /// values. Read-only; safe to call on the error path after `eval_bool`.
    fn describe_assume_expr(&self, expr: &Expr, program: &CompiledProgram) -> String {
        let mut cond = String::new();
        let mut vars: Vec<VarId> = Vec::new();
        self.render_expr(expr, program, &mut cond, &mut vars);
        // A false bounded quantifier: the instance that was false.
        if let (Some((lo, hi, k)), Some((name, level))) =
            (self.forall_failure, first_forall_range(expr))
        {
            cond.push_str(&format!(
                "  [false at #{}:{}={} of [{}, {})]",
                level, name, k, lo, hi
            ));
        }
        let mut vals = String::new();
        for vid in vars.iter().take(12) {
            if !vals.is_empty() {
                vals.push_str(", ");
            }
            let name = program
                .var_names
                .get(*vid as usize)
                .map(|s| s)
                .unwrap_or("?");
            match self.vars.get(*vid as usize) {
                Some(Value::Scalar(v)) => vals.push_str(&format!("{}={}", name, v)),
                Some(Value::Big(b)) => vals.push_str(&format!("{}={}", name, b)),
                Some(Value::Map(_)) => vals.push_str(&format!("{}=<map>", name)),
                None => vals.push_str(&format!("{}=?", name)),
            }
        }
        if vals.is_empty() {
            cond
        } else {
            format!("{}  [where {}]", cond, vals)
        }
    }

    /// Compact recursive render of an `Expr` into Boogie-ish surface syntax,
    /// collecting referenced variable ids (deduped) into `vars`. Bounded length
    /// so a pathological expression cannot produce an unbounded message.
    fn render_expr(
        &self,
        expr: &Expr,
        program: &CompiledProgram,
        out: &mut String,
        vars: &mut Vec<VarId>,
    ) {
        if out.len() > 300 {
            if !out.ends_with('…') {
                out.push('…');
            }
            return;
        }
        match expr {
            Expr::Var(id) => {
                let name = program
                    .var_names
                    .get(*id as usize)
                    .map(|s| s)
                    .unwrap_or("?");
                out.push_str(name);
                if !vars.contains(id) {
                    vars.push(*id);
                }
            }
            Expr::Const(v) => out.push_str(&v.to_string()),
            Expr::ConstBig(b) => out.push_str(&b.to_string()),
            Expr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Expr::BinOp { op, lhs, rhs } => {
                out.push('(');
                self.render_expr(lhs, program, out, vars);
                out.push(' ');
                out.push_str(binop_symbol(op));
                out.push(' ');
                self.render_expr(rhs, program, out, vars);
                out.push(')');
            }
            Expr::Not(inner) => {
                out.push_str("!(");
                self.render_expr(inner, program, out, vars);
                out.push(')');
            }
            Expr::Builtin { fn_id, args } => {
                out.push_str(&format!("{:?}", fn_id));
                out.push('(');
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.render_expr(a, program, out, vars);
                }
                out.push(')');
            }
            Expr::Load {
                bit_width,
                map,
                index,
            } => {
                out.push_str(&format!("load.i{}(", bit_width));
                self.render_expr(map, program, out, vars);
                out.push_str(", ");
                self.render_expr(index, program, out, vars);
                out.push(')');
            }
            Expr::Store {
                bit_width,
                map,
                index,
                value,
            } => {
                out.push_str(&format!("store.i{}(", bit_width));
                self.render_expr(map, program, out, vars);
                out.push_str(", ");
                self.render_expr(index, program, out, vars);
                out.push_str(", ");
                self.render_expr(value, program, out, vars);
                out.push(')');
            }
            Expr::IfThenElse { cond, then_, else_ } => {
                out.push('(');
                self.render_expr(cond, program, out, vars);
                out.push_str(" ? ");
                self.render_expr(then_, program, out, vars);
                out.push_str(" : ");
                self.render_expr(else_, program, out, vars);
                out.push(')');
            }
            Expr::IsExternal => out.push_str("$isExternal"),
            Expr::BoundVar(level) => out.push_str(&format!("#{}", level)),
            Expr::ForallRange {
                name,
                level,
                lo,
                hi,
                body,
            } => {
                out.push_str(&format!("(forall #{}:{} in [", level, name));
                self.render_expr(lo, program, out, vars);
                out.push_str(", ");
                self.render_expr(hi, program, out, vars);
                out.push_str(") :: ");
                self.render_expr(body, program, out, vars);
                out.push(')');
            }
        }
    }

    /// Result type for expression evaluation.
    #[inline]
    fn eval_bool(&mut self, expr: &Expr, program: &CompiledProgram) -> bool {
        match self.eval(expr, program) {
            EvalResult::Scalar(v) => v != 0,
            // Big is strictly outside i64, hence never zero.
            EvalResult::Big(_) => true,
            EvalResult::Bool(b) => b,
            EvalResult::MapRef(_) => panic!("Expected bool, got map"),
        }
    }

    /// Evaluate an expression.
    #[inline]
    fn eval(&mut self, expr: &Expr, program: &CompiledProgram) -> EvalResult {
        match expr {
            Expr::Var(var_id) => {
                let vid = *var_id as usize;
                if self.check_verifier_assumes || self.audit {
                    if let Value::Scalar(_) | Value::Big(_) = &self.vars[vid] {
                        self.note_read(vid);
                    }
                }
                match &self.vars[vid] {
                    Value::Scalar(v) => {
                        let v = *v;
                        if !self.no_trace && self.log_read {
                            self.trace
                                .record(*var_id, v, self.pc, self.curr_block_id, OP_READ);
                        }
                        EvalResult::Scalar(v)
                    }
                    Value::Big(b) => {
                        // Out-of-i64 exact value: the read is NOT trace-
                        // recorded (i64 value field) — counted skip.
                        let b = b.clone();
                        if !self.no_trace && self.log_read {
                            self.big_trace_skips += 1;
                        }
                        EvalResult::Big(b)
                    }
                    Value::Map(idx) => EvalResult::MapRef(*idx),
                }
            }
            Expr::Const(v) => EvalResult::Scalar(*v),
            Expr::ConstBig(b) => EvalResult::Big(b.clone()),
            Expr::Bool(b) => EvalResult::Bool(*b),
            Expr::BinOp { op, lhs, rhs } => {
                let le = self.eval(lhs, program);
                let re = self.eval(rhs, program);
                match (&le, &re) {
                    (EvalResult::MapRef(l), EvalResult::MapRef(r)) => {
                        let equal = self.memory_maps[*l].extensional_eq(&self.memory_maps[*r]);
                        return match op {
                            BinOp::Eq => EvalResult::Bool(equal),
                            BinOp::Ne => EvalResult::Bool(!equal),
                            _ => panic!("maps support only equality and inequality"),
                        };
                    }
                    (EvalResult::MapRef(_), _) | (_, EvalResult::MapRef(_)) => {
                        panic!("map equality operands must have matching map types")
                    }
                    _ => {}
                }
                if program.mode == SemanticsMode::Bv {
                    // BV mode: the historical wrapping i64 algebra, unchanged.
                    let l = eval_result_to_i64(le);
                    let r = eval_result_to_i64(re);
                    match op {
                        BinOp::Eq => EvalResult::Bool(l == r),
                        BinOp::Ne => EvalResult::Bool(l != r),
                        BinOp::Lt => EvalResult::Bool(l < r),
                        BinOp::Gt => EvalResult::Bool(l > r),
                        BinOp::Le => EvalResult::Bool(l <= r),
                        BinOp::Ge => EvalResult::Bool(l >= r),
                        BinOp::And => EvalResult::Bool(l != 0 && r != 0),
                        BinOp::Or => EvalResult::Bool(l != 0 || r != 0),
                        BinOp::Implies => EvalResult::Bool(l == 0 || r != 0),
                        BinOp::Iff => EvalResult::Bool((l != 0) == (r != 0)),
                        BinOp::Sub => EvalResult::Scalar((l.wrapping_sub(r)) & MASK_64),
                        BinOp::Mul => EvalResult::Scalar((l.wrapping_mul(r)) & MASK_64),
                        BinOp::Add => EvalResult::Scalar((l.wrapping_add(r)) & MASK_64),
                        // Generic Boogie `/` over BV-mode scalar operands is
                        // translated to bvudiv by the verifier model. Match
                        // SMT-LIB's total zero-divisor values exactly.
                        BinOp::Div => EvalResult::Scalar(if r == 0 {
                            -1
                        } else {
                            ((l as u64) / (r as u64)) as i64
                        }),
                        BinOp::Mod => EvalResult::Scalar(if r == 0 {
                            l
                        } else {
                            ((l as u64) % (r as u64)) as i64
                        }),
                    }
                } else {
                    // Int mode: exact-ℤ core. Arithmetic uses checked ops with
                    // BigInt promotion; comparisons compare exact values.
                    // Hot path: both operands are in-i64 (the overwhelmingly
                    // common case) — direct i64 comparisons, checked arith.
                    if let (Some(l), Some(r)) = (as_small(&le), as_small(&re)) {
                        return match op {
                            BinOp::Eq => EvalResult::Bool(l == r),
                            BinOp::Ne => EvalResult::Bool(l != r),
                            BinOp::Lt => EvalResult::Bool(l < r),
                            BinOp::Gt => EvalResult::Bool(l > r),
                            BinOp::Le => EvalResult::Bool(l <= r),
                            BinOp::Ge => EvalResult::Bool(l >= r),
                            BinOp::And => EvalResult::Bool(l != 0 && r != 0),
                            BinOp::Or => EvalResult::Bool(l != 0 || r != 0),
                            BinOp::Implies => EvalResult::Bool(l == 0 || r != 0),
                            BinOp::Iff => EvalResult::Bool((l != 0) == (r != 0)),
                            BinOp::Sub => match l.checked_sub(r) {
                                Some(v) => EvalResult::Scalar(v),
                                None => z_to_eval(crate::builtins::int::sub(&Z::S(l), &Z::S(r))),
                            },
                            BinOp::Mul => match l.checked_mul(r) {
                                Some(v) => EvalResult::Scalar(v),
                                None => z_to_eval(crate::builtins::int::mul(&Z::S(l), &Z::S(r))),
                            },
                            BinOp::Add => match l.checked_add(r) {
                                Some(v) => EvalResult::Scalar(v),
                                None => z_to_eval(crate::builtins::int::add(&Z::S(l), &Z::S(r))),
                            },
                            BinOp::Div => {
                                z_to_eval(crate::builtins::int::euclid_div(&Z::S(l), &Z::S(r)))
                            }
                            BinOp::Mod => {
                                z_to_eval(crate::builtins::int::euclid_mod(&Z::S(l), &Z::S(r)))
                            }
                        };
                    }
                    let l = eval_result_to_z(le);
                    let r = eval_result_to_z(re);
                    use std::cmp::Ordering::*;
                    let ord = || crate::builtins::int::cmp(&l, &r);
                    match op {
                        BinOp::Eq => EvalResult::Bool(ord() == Equal),
                        BinOp::Ne => EvalResult::Bool(ord() != Equal),
                        BinOp::Lt => EvalResult::Bool(ord() == Less),
                        BinOp::Gt => EvalResult::Bool(ord() == Greater),
                        BinOp::Le => EvalResult::Bool(ord() != Greater),
                        BinOp::Ge => EvalResult::Bool(ord() != Less),
                        BinOp::And => EvalResult::Bool(!l.is_zero() && !r.is_zero()),
                        BinOp::Or => EvalResult::Bool(!l.is_zero() || !r.is_zero()),
                        BinOp::Implies => EvalResult::Bool(l.is_zero() || !r.is_zero()),
                        BinOp::Iff => EvalResult::Bool(l.is_zero() == r.is_zero()),
                        BinOp::Sub => z_to_eval(crate::builtins::int::sub(&l, &r)),
                        BinOp::Mul => z_to_eval(crate::builtins::int::mul(&l, &r)),
                        BinOp::Add => z_to_eval(crate::builtins::int::add(&l, &r)),
                        BinOp::Div => z_to_eval(crate::builtins::int::euclid_div(&l, &r)),
                        BinOp::Mod => z_to_eval(crate::builtins::int::euclid_mod(&l, &r)),
                    }
                }
            }
            Expr::Builtin { fn_id, args } => {
                if program.mode == SemanticsMode::Bv {
                    if builtins::num_args(*fn_id) == 1 {
                        let x = self.eval_i64(&args[0], program);
                        EvalResult::Scalar(builtins::bv::exec_unary(*fn_id, x))
                    } else {
                        let a = self.eval_i64(&args[0], program);
                        let b = self.eval_i64(&args[1], program);
                        let (result, is_bool) = builtins::bv::exec_binary(*fn_id, a, b);
                        if is_bool {
                            EvalResult::Bool(result != 0)
                        } else {
                            EvalResult::Scalar(result & MASK_64)
                        }
                    }
                } else if builtins::num_args(*fn_id) == 1 {
                    // Identity casts dominate: pass in-i64 values straight through.
                    let xe = self.eval(&args[0], program);
                    if !matches!(*fn_id, BuiltinFn::Not { .. }) {
                        if let EvalResult::Scalar(_) | EvalResult::Big(_) = xe {
                            return xe;
                        }
                    }
                    let x = eval_result_to_z(xe);
                    z_to_eval(builtins::int::exec_unary(*fn_id, &x))
                } else {
                    let ae = self.eval(&args[0], program);
                    let be = self.eval(&args[1], program);
                    // Hot path: both operands in-i64 — direct machine ops for
                    // the arithmetic/comparison family (semantically identical
                    // to the exec_binary Z path; see builtins::int).
                    if let (Some(a), Some(b)) = (as_small(&ae), as_small(&be)) {
                        match *fn_id {
                            BuiltinFn::Add { .. } => {
                                if let Some(v) = a.checked_add(b) {
                                    return EvalResult::Scalar(v);
                                }
                            }
                            BuiltinFn::Sub { .. } => {
                                if let Some(v) = a.checked_sub(b) {
                                    return EvalResult::Scalar(v);
                                }
                            }
                            BuiltinFn::Mul { .. } => {
                                if let Some(v) = a.checked_mul(b) {
                                    return EvalResult::Scalar(v);
                                }
                            }
                            BuiltinFn::Slt { .. } | BuiltinFn::Ult { .. } => {
                                return EvalResult::Scalar((a < b) as i64)
                            }
                            BuiltinFn::Sle { .. } | BuiltinFn::Ule { .. } => {
                                return EvalResult::Scalar((a <= b) as i64)
                            }
                            BuiltinFn::Sgt { .. } | BuiltinFn::Ugt { .. } => {
                                return EvalResult::Scalar((a > b) as i64)
                            }
                            BuiltinFn::Sge { .. } | BuiltinFn::Uge { .. } => {
                                return EvalResult::Scalar((a >= b) as i64)
                            }
                            BuiltinFn::BvEq { .. } => return EvalResult::Scalar((a == b) as i64),
                            BuiltinFn::BvNe { .. } => return EvalResult::Scalar((a != b) as i64),
                            BuiltinFn::SltBool { .. } => return EvalResult::Bool(a < b),
                            BuiltinFn::SleBool { .. } => return EvalResult::Bool(a <= b),
                            BuiltinFn::SgtBool { .. } => return EvalResult::Bool(a > b),
                            BuiltinFn::SgeBool { .. } => return EvalResult::Bool(a >= b),
                            _ => {}
                        }
                    }
                    let a = eval_result_to_z(ae);
                    let b = eval_result_to_z(be);
                    match builtins::int::exec_binary(*fn_id, &a, &b) {
                        ZResult::Num(z) => z_to_eval(z),
                        ZResult::Bool(b) => EvalResult::Bool(b),
                    }
                }
            }
            Expr::Store {
                bit_width,
                map,
                index,
                value,
            } => {
                // A store reached outside `assign_store` (not the whole right-hand
                // side of a single assignment) updates the evaluated map in
                // place; whether that is the program's array value depends on
                // the context, so the memory-state trace records its cells as
                // `X` (not determined).
                let map_idx = match self.eval(map, program) {
                    EvalResult::MapRef(idx) => idx,
                    _ => panic!("store: expected map"),
                };
                let idx_val = self.eval_mem_i64(index, program, FoldCtx::write_address(map_idx));
                let val = self.eval_mem_i64(value, program, FoldCtx::write_value(map_idx));
                self.apply_store(map_idx, *bit_width, idx_val, val, false, program.mode);
                EvalResult::MapRef(map_idx)
            }
            Expr::Load {
                bit_width,
                map,
                index,
            } => {
                let map_idx = match self.eval(map, program) {
                    EvalResult::MapRef(idx) => idx,
                    _ => panic!("load: expected map"),
                };
                let ew = self.memory_maps[map_idx].element_bit_width;
                let bw = if *bit_width == 0 || self.model_memory {
                    // Model memory: the model's `M[p]` is one cell, unmasked.
                    ew
                } else {
                    *bit_width
                };
                let cells = if bw <= ew { 1 } else { (bw / ew) as i64 };
                let idx_val = self.eval_mem_i64(
                    index,
                    program,
                    FoldCtx {
                        cells,
                        ..FoldCtx::read_address(map_idx)
                    },
                );
                if self.model_memory {
                    // The model's `M[p]`: one cell (an entry cell is fixed
                    // at its first load, `model_load`).
                    let cell = self.memory_maps[map_idx].cell_address(idx_val);
                    return EvalResult::Scalar(self.model_load(map_idx, cell, *bit_width));
                }
                if bw <= ew {
                    if self.uninit_active {
                        self.fix_uninit_cells(map_idx, idx_val, 1);
                    }
                    // Single cell; mask to bw bits for a sub-element load ($load.i1).
                    let raw = self.memory_maps[map_idx].get(idx_val);
                    let v = if bw < ew {
                        raw & ((1i64 << bw) - 1)
                    } else {
                        raw
                    };
                    EvalResult::Scalar(v)
                } else {
                    let count = (bw / ew) as u32;
                    if self.uninit_active {
                        self.fix_uninit_cells(map_idx, idx_val, count as i64);
                    }
                    EvalResult::Scalar(
                        self.memory_maps[map_idx].load_wide(idx_val, count, ew as u32),
                    )
                }
            }
            Expr::IfThenElse { cond, then_, else_ } => {
                if self.eval_bool(cond, program) {
                    self.eval(then_, program)
                } else {
                    self.eval(else_, program)
                }
            }
            Expr::Not(inner) => {
                let v = self.eval_bool(inner, program);
                EvalResult::Bool(!v)
            }
            Expr::IsExternal => {
                // `$isExternal(p)`: 0 here, `true` in the verifier's encoding,
                // `p < $EXTERNS_BOTTOM` in Boogie.  Counted (outside a
                // verifier assumption's own evaluation, which never reaches
                // it: such an assume is unevaluated, `normalize_is_external_assumes`).
                if !self.evaluating_verifier_assume {
                    self.unmodelled_evals[0] += 1;
                }
                EvalResult::Scalar(0)
            }
            Expr::BoundVar(level) => EvalResult::Scalar(self.bound_value(*level)),
            Expr::ForallRange {
                level,
                lo,
                hi,
                body,
                ..
            } => EvalResult::Bool(self.eval_forall_range(*level, lo, hi, body, program)),
        }
    }

    /// The value of the bound variable of `level` (`Expr::BoundVar`).
    #[inline]
    pub(crate) fn bound_value(&self, level: u32) -> i64 {
        match self.bound_vals.get(level as usize) {
            Some(v) => *v,
            None => panic!(
                "bounded forall: bound variable of level {} read outside its quantifier",
                level
            ),
        }
    }

    /// Evaluate a bounded universal quantifier (`Expr::ForallRange`): its
    /// range bounds once, in the current state, then its body with the bound
    /// variable at each integer of `[lo, hi)` in increasing order, stopping at
    /// the first instance that is false.  True iff every instance holds (so
    /// true for an empty range).  Records the first false instance for
    /// `describe_assume_expr`.  Each instance is an ordinary evaluation: its
    /// reads are traced and counted as those of the statement, exactly as the
    /// same condition written once per instance would be.
    fn eval_forall_range(
        &mut self,
        level: u32,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        program: &CompiledProgram,
    ) -> bool {
        let lo_value = self.eval(lo, program);
        let lo = forall_range_bound(lo_value, "lower");
        let hi_value = self.eval(hi, program);
        let hi = forall_range_bound(hi_value, "upper");
        check_forall_range(lo, hi);
        let level = level as usize;
        self.bound_vals.truncate(level);
        self.bound_vals.push(lo);
        let mut failed = None;
        let mut k = lo;
        while k < hi {
            self.bound_vals[level] = k;
            if !self.eval_bool(body, program) {
                failed = Some(k);
                break;
            }
            k += 1;
        }
        self.bound_vals.truncate(level);
        self.forall_failure = failed.map(|k| (lo, hi, k));
        failed.is_none()
    }

    /// Evaluate an expression and extract the i64 value.
    #[inline]
    fn eval_i64(&mut self, expr: &Expr, program: &CompiledProgram) -> i64 {
        match self.eval(expr, program) {
            EvalResult::Scalar(v) => v,
            EvalResult::Bool(b) => b as i64,
            EvalResult::Big(b) => panic!(
                "exact-int overflow escape: value {} is outside i64 in an \
                 i64-only context (memory index/value or call argument)",
                b
            ),
            EvalResult::MapRef(_) => panic!("Expected scalar, got map"),
        }
    }

    /// Memory-interface evaluation: like `eval_i64`, but an out-of-i64
    /// exact value folds mod 2^64 (counted). Used for load/store
    /// indices/values and external-call arguments — 64-bit address-space
    /// quantities by construction.
    #[inline]
    fn eval_mem_i64(&mut self, expr: &Expr, program: &CompiledProgram, ctx: FoldCtx) -> i64 {
        match self.eval(expr, program) {
            EvalResult::Scalar(v) => v,
            EvalResult::Bool(b) => b as i64,
            EvalResult::Big(b) => {
                self.mem_big_folds += 1;
                let folded = fold_big_to_i64(&b);
                self.audit_fold(ctx, &b, folded);
                folded
            }
            EvalResult::MapRef(_) => panic!("Expected scalar, got map"),
        }
    }

    /// Read a null-terminated C string from a memory map.
    fn read_cstring(&self, map_idx: usize, mut ptr: i64) -> String {
        let mut bytes = Vec::new();
        loop {
            let byte = self.memory_maps[map_idx].get(ptr) & 0xFF;
            if byte == 0 {
                break;
            }
            bytes.push(byte as u8);
            ptr += 1;
            if bytes.len() > 4096 {
                break;
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Execute a printf call: read format string from $M.0, format args, print.
    ///
    /// printf is in the shadowing pass's EXEMPTION_LIST (see
    /// passes/transform/shadowing.py:139), so its args are NOT doubled
    /// — what we receive here is the original [fmt, args...] tuple.
    /// Older revisions of this VM divided len()/2 assuming shadowing;
    /// that crashed on single-arg ``printf.ref(.str.6)`` calls
    /// (n==0 → vals[0] panic).
    fn execute_printf(&mut self, args: &[Expr], program: &CompiledProgram) {
        if args.is_empty() {
            return; // malformed printf without format string — skip silently
        }
        let vals: Vec<i64> = args
            .iter()
            .map(|a| self.eval_mem_i64(a, program, FoldCtx::ARGUMENT))
            .collect();

        let m0_id = match self.m0_id {
            Some(id) => id,
            None => return, // no $M.0 — can't read format string
        };
        let m0_idx = self.get_map_idx(m0_id);

        let fmt_ptr = vals[0];
        let fmt = self.read_cstring(m0_idx, fmt_ptr);
        let printf_args = &vals[1..];

        let output = format_printf(&fmt, printf_args, &self.memory_maps[m0_idx]);
        print!("{}", output);
    }
}

/// Read a null-terminated C string from a memory map (standalone helper).
fn read_cstring_from_map(map: &crate::memory_map::MemoryMap, mut ptr: i64) -> String {
    let mut bytes = Vec::new();
    loop {
        let byte = map.get(ptr) & 0xFF;
        if byte == 0 {
            break;
        }
        bytes.push(byte as u8);
        ptr += 1;
        if bytes.len() > 4096 {
            break;
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Format a C-style printf string with the given arguments.
fn format_printf(fmt: &str, args: &[i64], m0: &crate::memory_map::MemoryMap) -> String {
    use std::fmt::Write;
    let mut result = String::new();
    let bytes = fmt.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut arg_idx = 0;

    while i < len {
        if bytes[i] == b'%' {
            i += 1;
            if i >= len {
                break;
            }
            if bytes[i] == b'%' {
                result.push('%');
                i += 1;
                continue;
            }
            // Parse flags
            let mut flag_minus = false;
            let mut flag_zero = false;
            let mut flag_hash = false;
            while i < len {
                match bytes[i] {
                    b'-' => flag_minus = true,
                    b'0' => flag_zero = true,
                    b'+' | b' ' => {}
                    b'#' => flag_hash = true,
                    _ => break,
                }
                i += 1;
            }
            // Parse width
            let mut width: usize = 0;
            while i < len && bytes[i].is_ascii_digit() {
                width = width * 10 + (bytes[i] - b'0') as usize;
                i += 1;
            }
            // Parse precision
            let mut precision: Option<usize> = None;
            if i < len && bytes[i] == b'.' {
                i += 1;
                let mut p = 0usize;
                while i < len && bytes[i].is_ascii_digit() {
                    p = p * 10 + (bytes[i] - b'0') as usize;
                    i += 1;
                }
                precision = Some(p);
            }
            // Skip length modifiers
            while i < len && matches!(bytes[i], b'h' | b'l' | b'L' | b'z' | b'j' | b't') {
                i += 1;
            }
            if i >= len {
                break;
            }
            let spec = bytes[i] as char;
            i += 1;

            if arg_idx >= args.len() {
                result.push_str("<?>");
                continue;
            }
            let val = args[arg_idx];
            arg_idx += 1;

            match spec {
                'd' | 'i' => {
                    // signed
                    let signed_val = val;
                    let formatted = if width > 0 {
                        if flag_minus {
                            format!("{:<width$}", signed_val, width = width)
                        } else if flag_zero {
                            format!("{:0>width$}", signed_val, width = width)
                        } else {
                            format!("{:>width$}", signed_val, width = width)
                        }
                    } else {
                        format!("{}", signed_val)
                    };
                    result.push_str(&formatted);
                }
                'u' => {
                    let uval = val as u64;
                    let formatted = if width > 0 {
                        if flag_minus {
                            format!("{:<width$}", uval, width = width)
                        } else if flag_zero {
                            format!("{:0>width$}", uval, width = width)
                        } else {
                            format!("{:>width$}", uval, width = width)
                        }
                    } else {
                        format!("{}", uval)
                    };
                    result.push_str(&formatted);
                }
                'x' => {
                    let uval = val as u64;
                    let prefix = if flag_hash { "0x" } else { "" };
                    let hex = format!("{:x}", uval);
                    if width > 0 {
                        let pad_width = width.saturating_sub(prefix.len());
                        if flag_minus {
                            let _ = write!(result, "{}{:<width$}", prefix, hex, width = pad_width);
                        } else if flag_zero {
                            let _ = write!(result, "{}{:0>width$}", prefix, hex, width = pad_width);
                        } else {
                            let _ = write!(result, "{}{:>width$}", prefix, hex, width = pad_width);
                        }
                    } else {
                        let _ = write!(result, "{}{}", prefix, hex);
                    }
                }
                'X' => {
                    let uval = val as u64;
                    let prefix = if flag_hash { "0X" } else { "" };
                    let hex = format!("{:X}", uval);
                    if width > 0 {
                        let pad_width = width.saturating_sub(prefix.len());
                        if flag_zero {
                            let _ = write!(result, "{}{:0>width$}", prefix, hex, width = pad_width);
                        } else {
                            let _ = write!(result, "{}{:>width$}", prefix, hex, width = pad_width);
                        }
                    } else {
                        let _ = write!(result, "{}{}", prefix, hex);
                    }
                }
                'o' => {
                    let uval = val as u64;
                    if width > 0 {
                        if flag_zero {
                            let _ = write!(result, "{:0>width$o}", uval, width = width);
                        } else {
                            let _ = write!(result, "{:>width$o}", uval, width = width);
                        }
                    } else {
                        let _ = write!(result, "{:o}", uval);
                    }
                }
                'c' => {
                    result.push((val & 0xFF) as u8 as char);
                }
                's' => {
                    let mut s = read_cstring_from_map(m0, val);
                    if let Some(p) = precision {
                        s.truncate(p);
                    }
                    result.push_str(&s);
                }
                'p' => {
                    let _ = write!(result, "0x{:x}", val as u64);
                }
                _ => {
                    let _ = write!(result, "<{}?>", spec);
                }
            }
        } else if bytes[i] == b'\\' && i + 1 < len {
            match bytes[i + 1] {
                b'n' => {
                    result.push('\n');
                    i += 2;
                }
                b't' => {
                    result.push('\t');
                    i += 2;
                }
                b'0' => {
                    result.push('\0');
                    i += 2;
                }
                b'\\' => {
                    result.push('\\');
                    i += 2;
                }
                _ => {
                    result.push(bytes[i] as char);
                    i += 1;
                }
            }
        } else {
            result.push(bytes[i] as char);
            i += 1;
        }
    }
    result
}

/// Disjoint `(&mut dst, &src)` borrows of two distinct memory maps.
#[inline]
fn two_maps(maps: &mut [MemoryMap], dst: usize, src: usize) -> (&mut MemoryMap, &MemoryMap) {
    debug_assert_ne!(dst, src);
    if dst < src {
        let (lo, hi) = maps.split_at_mut(src);
        (&mut lo[dst], &hi[0])
    } else {
        let (lo, hi) = maps.split_at_mut(dst);
        (&mut hi[0], &lo[src])
    }
}

/// The first address the `dst + len <= x` preserve half of SMACK's
/// memset/memcpy contract copies from the destination memory.
///
/// The contract is three assumptions over the result map `M.ret`: in
/// `[dst, dst + len)` the written cells, and `M.ret[x] == M.dst[x]` both for
/// `x < dst` and for `dst + len <= x`.  For `len <= 0` the written range is
/// empty and the two preserve ranges overlap on `[dst + len, dst)`, so the
/// model's result is exactly the destination memory: nothing is written.
/// The `< dst` half has already copied the overlap, so this half starts at
/// `dst` and every cell is copied once (copying it again would record a
/// second write of a cell the model only constrains).  For `len > 0` this is
/// `dst + len`, unchanged.
#[inline]
pub(crate) fn preserve_ge_boundary(dst: i64, len: i64) -> i64 {
    dst + len.max(0)
}

/// The bound variable (name, level) of the first `Expr::ForallRange` in
/// `expr`, outermost first.
fn first_forall_range(expr: &Expr) -> Option<(&str, u32)> {
    match expr {
        Expr::ForallRange { name, level, .. } => Some((name.as_str(), *level)),
        Expr::Var(_)
        | Expr::Const(_)
        | Expr::ConstBig(_)
        | Expr::Bool(_)
        | Expr::IsExternal
        | Expr::BoundVar(_) => None,
        Expr::Not(inner) => first_forall_range(inner),
        Expr::BinOp { lhs, rhs, .. } => {
            first_forall_range(lhs).or_else(|| first_forall_range(rhs))
        }
        Expr::Builtin { args, .. } => args.iter().find_map(first_forall_range),
        Expr::Store {
            map, index, value, ..
        } => first_forall_range(map)
            .or_else(|| first_forall_range(index))
            .or_else(|| first_forall_range(value)),
        Expr::Load { map, index, .. } => {
            first_forall_range(map).or_else(|| first_forall_range(index))
        }
        Expr::IfThenElse { cond, then_, else_ } => first_forall_range(cond)
            .or_else(|| first_forall_range(then_))
            .or_else(|| first_forall_range(else_)),
    }
}

/// A bounded quantifier's range bound as an i64 (`Expr::ForallRange`).
pub(crate) fn forall_range_bound(value: EvalResult, which: &str) -> i64 {
    match value {
        EvalResult::Scalar(v) => v,
        EvalResult::Bool(b) => b as i64,
        EvalResult::Big(b) => panic!(
            "bounded forall: the {} bound {} is outside i64",
            which, b
        ),
        EvalResult::MapRef(_) => panic!("bounded forall: the {} bound is a map", which),
    }
}

/// Stop (panic) on a bounded quantifier range of more than
/// `FORALL_RANGE_MAX_INSTANCES` instances.
pub(crate) fn check_forall_range(lo: i64, hi: i64) {
    let instances = (hi as i128) - (lo as i128);
    if instances > FORALL_RANGE_MAX_INSTANCES {
        panic!(
            "bounded forall: the range [{}, {}) has {} instances, more than the {} \
             one evaluation may execute",
            lo, hi, instances, FORALL_RANGE_MAX_INSTANCES
        );
    }
}

/// Result of evaluating an expression.
#[derive(Debug, Clone)]
pub enum EvalResult {
    Scalar(i64),
    /// Exact-ℤ value strictly outside i64 range (Int mode only).
    Big(Box<BigInt>),
    Bool(bool),
    MapRef(usize),
}

/// The variables an expression reads, deduplicated, and whether it reads
/// memory (a load or store).
fn collect_expr_vars(expr: &Expr, vars: &mut Vec<VarId>, reads_memory: &mut bool) {
    match expr {
        Expr::Var(vid) => {
            if !vars.contains(vid) {
                vars.push(*vid);
            }
        }
        Expr::Const(_) | Expr::ConstBig(_) | Expr::Bool(_) | Expr::IsExternal => {}
        Expr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, vars, reads_memory);
            collect_expr_vars(rhs, vars, reads_memory);
        }
        Expr::Builtin { args, .. } => {
            for arg in args {
                collect_expr_vars(arg, vars, reads_memory);
            }
        }
        Expr::Store {
            map, index, value, ..
        } => {
            *reads_memory = true;
            collect_expr_vars(map, vars, reads_memory);
            collect_expr_vars(index, vars, reads_memory);
            collect_expr_vars(value, vars, reads_memory);
        }
        Expr::Load { map, index, .. } => {
            *reads_memory = true;
            collect_expr_vars(map, vars, reads_memory);
            collect_expr_vars(index, vars, reads_memory);
        }
        Expr::IfThenElse { cond, then_, else_ } => {
            collect_expr_vars(cond, vars, reads_memory);
            collect_expr_vars(then_, vars, reads_memory);
            collect_expr_vars(else_, vars, reads_memory);
        }
        Expr::Not(inner) => collect_expr_vars(inner, vars, reads_memory),
        Expr::BoundVar(_) => {}
        Expr::ForallRange { lo, hi, body, .. } => {
            collect_expr_vars(lo, vars, reads_memory);
            collect_expr_vars(hi, vars, reads_memory);
            collect_expr_vars(body, vars, reads_memory);
        }
    }
}

/// `C` when `expr` is the lowering's integer form of a condition,
/// `(if C then 1 else 0) == 1` (either side), applied repeatedly; `expr`
/// itself otherwise.
fn unwrap_int_condition(expr: &Expr) -> &Expr {
    if let Expr::BinOp {
        op: BinOp::Eq,
        lhs,
        rhs,
    } = expr
    {
        for (ite, one) in [(lhs, rhs), (rhs, lhs)] {
            if let (Expr::IfThenElse { cond, then_, else_ }, Expr::Const(1)) =
                (ite.as_ref(), one.as_ref())
            {
                if matches!(then_.as_ref(), Expr::Const(1))
                    && matches!(else_.as_ref(), Expr::Const(0))
                {
                    return unwrap_int_condition(cond);
                }
            }
        }
    }
    expr
}

/// The conjuncts of a condition: `&&` flattened, each read through
/// `unwrap_int_condition`.
fn collect_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    let expr = unwrap_int_condition(expr);
    if let Expr::BinOp {
        op: BinOp::And,
        lhs,
        rhs,
    } = expr
    {
        collect_conjuncts(lhs, out);
        collect_conjuncts(rhs, out);
    } else {
        out.push(expr);
    }
}

/// How many times each variable occurs in an expression.
fn count_var_occurrences(expr: &Expr, counts: &mut FxHashMap<VarId, usize>) {
    match expr {
        Expr::Var(vid) => *counts.entry(*vid).or_insert(0) += 1,
        Expr::Const(_) | Expr::ConstBig(_) | Expr::Bool(_) | Expr::IsExternal => {}
        Expr::BinOp { lhs, rhs, .. } => {
            count_var_occurrences(lhs, counts);
            count_var_occurrences(rhs, counts);
        }
        Expr::Builtin { args, .. } => {
            for arg in args {
                count_var_occurrences(arg, counts);
            }
        }
        Expr::Store {
            map, index, value, ..
        } => {
            count_var_occurrences(map, counts);
            count_var_occurrences(index, counts);
            count_var_occurrences(value, counts);
        }
        Expr::Load { map, index, .. } => {
            count_var_occurrences(map, counts);
            count_var_occurrences(index, counts);
        }
        Expr::IfThenElse { cond, then_, else_ } => {
            count_var_occurrences(cond, counts);
            count_var_occurrences(then_, counts);
            count_var_occurrences(else_, counts);
        }
        Expr::Not(inner) => count_var_occurrences(inner, counts),
        Expr::BoundVar(_) => {}
        Expr::ForallRange { lo, hi, body, .. } => {
            count_var_occurrences(lo, counts);
            count_var_occurrences(hi, counts);
            count_var_occurrences(body, counts);
        }
    }
}

/// Fold an exact integer back into an `EvalResult`, preserving the
/// "Big only when outside i64" invariant maintained by `builtins::int`.
#[inline]
fn z_to_eval(z: Z) -> EvalResult {
    match z {
        Z::S(v) => EvalResult::Scalar(v),
        Z::B(b) => EvalResult::Big(b),
    }
}

/// In-i64 numeric view of an eval result (Bool → 0/1); None for Big/Map.
#[inline]
fn as_small(e: &EvalResult) -> Option<i64> {
    match e {
        EvalResult::Scalar(v) => Some(*v),
        EvalResult::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

/// Exact-integer view of an eval result (Int mode).
#[inline]
fn eval_result_to_z(e: EvalResult) -> Z {
    match e {
        EvalResult::Scalar(v) => Z::S(v),
        EvalResult::Bool(b) => Z::S(b as i64),
        EvalResult::Big(b) => Z::B(b),
        EvalResult::MapRef(_) => panic!("Expected scalar, got map"),
    }
}

/// In-i64 scalar view of an eval result (BV mode).
#[inline]
fn eval_result_to_i64(e: EvalResult) -> i64 {
    match e {
        EvalResult::Scalar(v) => v,
        EvalResult::Bool(b) => b as i64,
        EvalResult::Big(_) => panic!("Expected i64 scalar, got unbounded integer"),
        EvalResult::MapRef(_) => panic!("Expected scalar, got map"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_log::RawLogWriter;
    use crate::raw_log::{
        NO_VAR_ID, OP_INITIAL_SCALAR, OP_PRE_PC, OP_UNKNOWN_WRITE, RECORD_SIZE,
        UNKNOWN_REASON_BIG_INT, UNKNOWN_REASON_VERIFIER_ASSUME, VERSION,
    };
    use rustc_hash::FxHashMap;
    use std::fs::File;
    use std::io::Read;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct RawRecord {
        kind: u8,
        var_id: u32,
        pc: u32,
        block_id: u32,
        value: i64,
        iter_id: u32,
    }

    fn test_program() -> CompiledProgram {
        let mut program = CompiledProgram {
            blocks: vec![Block {
                name: "entry".to_string(),
                id: 0,
                body: vec![
                    Stmt::Assign1 {
                        lhs: 0,
                        rhs: Expr::Const(7),
                    },
                    Stmt::If {
                        cond: Expr::Bool(true),
                        then_body: vec![Stmt::Assign1 {
                            lhs: 1,
                            rhs: Expr::Var(0),
                        }],
                        else_body: vec![],
                    },
                    Stmt::Assign1 {
                        lhs: 0,
                        rhs: Expr::ConstBig(Box::new(BigInt::from(i64::MAX) + BigInt::from(1u8))),
                    },
                    Stmt::Havoc { vars: vec![0] },
                ],
                terminator: Stmt::Return,
                start_pc: 10,
                assume_cond: None,
            }],
            label_to_block: FxHashMap::default(),
            var_names: Arc::new(NameTable::from(vec!["$x".to_string(), "$y".to_string()])),
            name_index: NameIndex::default(),
            entry_block: 0,
            entry_preconditions: vec![],
            mem_maps: vec![],
            num_vars: 2,
            curr_addr_id: None,
            curr_addr_shadow_id: None,
            m0_id: None,
            m0_shadow_id: None,
            loop_header_live_vars: FxHashMap::default(),
            is_loop_header: vec![false],
            block_innermost_header: vec![None],
            loop_parent_header: vec![None],
            static_scalars: vec![],
            mode: SemanticsMode::Int,
        };
        program.rebuild_runtime_name_index();
        program
    }

    fn read_raw_records(path: &std::path::Path) -> (u8, Vec<RawRecord>) {
        let file = File::open(path).unwrap();
        let mut decoder = zstd::stream::read::Decoder::new(file).unwrap();
        let mut data = Vec::new();
        decoder.read_to_end(&mut data).unwrap();
        assert_eq!(&data[..4], b"SWRL");
        let version = data[4];
        let mut offset = 5usize;
        for _ in 0..2 {
            let count = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            offset += 4;
            for _ in 0..count {
                let size =
                    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap()) as usize;
                offset += 2 + size;
            }
        }
        assert_eq!((data.len() - offset) % RECORD_SIZE, 0);
        let records = data[offset..]
            .chunks_exact(RECORD_SIZE)
            .map(|record| RawRecord {
                kind: record[0],
                var_id: u32::from_le_bytes(record[1..5].try_into().unwrap()),
                pc: u32::from_le_bytes(record[5..9].try_into().unwrap()),
                block_id: u32::from_le_bytes(record[9..13].try_into().unwrap()),
                value: i64::from_le_bytes(record[13..21].try_into().unwrap()),
                iter_id: u32::from_le_bytes(record[21..25].try_into().unwrap()),
            })
            .collect();
        (version, records)
    }

    #[test]
    fn execution_can_skip_coverage_bookkeeping() {
        let mut program = test_program();
        program.blocks[0].terminator = Stmt::Goto { targets: vec![1] };
        program.blocks.push(Block {
            name: "exit".to_string(),
            id: 1,
            body: vec![],
            terminator: Stmt::Return,
            start_pc: 15,
            assume_cond: None,
        });
        program.is_loop_header.push(false);
        program.block_innermost_header.push(None);
        program.loop_parent_header.push(None);

        let mut vm = VM::new_no_trace(&program);
        vm.record_coverage = false;
        vm.record_block_trace = false;
        let status = vm.execute_with_limit(&program, 100);

        assert!(matches!(status, ExecutionStatus::Completed));
        assert_eq!(vm.block_entries, 2);
        assert_eq!(vm.explored_count, 0);
        assert!(vm.explored_blocks.iter().all(|explored| !explored));
        assert!(vm.explored_edges.is_empty());
    }

    #[test]
    fn ordered_trace_has_entry_state_real_pre_pcs_and_unknown_invalidation() {
        let program = test_program();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "swoosh_vm_trace_v3_{}_{}.raw.zst",
            std::process::id(),
            unique,
        ));
        let mut writer = RawLogWriter::create(&path).unwrap();
        writer
            .write_header(&program.var_names, &["entry".to_string()])
            .unwrap();

        let mut vm = VM::new(&program);
        vm.trace.raw_log = Some(writer);
        let status = vm.execute_with_limit(&program, 100);
        assert!(matches!(status, ExecutionStatus::Completed));
        let record_count = vm.trace.raw_log.take().unwrap().finish().unwrap();

        let (version, records) = read_raw_records(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(version, VERSION);
        assert_eq!(record_count as usize, records.len());

        // Both scalar entry values precede every statement visit.
        assert_eq!(records[0].kind, OP_INITIAL_SCALAR);
        assert_eq!(records[0].var_id, 0);
        assert_eq!(records[0].value, 0);
        assert_eq!(records[1].kind, OP_INITIAL_SCALAR);
        assert_eq!(records[1].var_id, 1);
        assert_eq!(records[1].value, 0);

        // Structured bodies are not verifier-addressable PCs. The enclosing
        // If owns exactly one P at 11, its nested R/W stay at 11, and the next
        // real top-level statement gets P at 12 rather than a shifted fake PC.
        let pre_pcs: Vec<u32> = records
            .iter()
            .filter(|record| record.kind == OP_PRE_PC)
            .map(|record| {
                assert_eq!(record.var_id, NO_VAR_ID);
                record.pc
            })
            .collect();
        assert_eq!(pre_pcs, vec![10, 11, 12, 13, 14]);

        let if_events: Vec<(u8, u32)> = records
            .iter()
            .filter(|record| record.pc == 11)
            .map(|record| (record.kind, record.var_id))
            .collect();
        assert_eq!(
            if_events,
            vec![(OP_PRE_PC, NO_VAR_ID), (OP_READ, 0), (OP_WRITE, 1)]
        );

        let unknown = records
            .iter()
            .find(|record| record.kind == OP_UNKNOWN_WRITE)
            .expect("BigInt assignment must invalidate the prior scalar value");
        assert_eq!(unknown.var_id, 0);
        assert_eq!(unknown.pc, 12);
        assert_eq!(unknown.value, UNKNOWN_REASON_BIG_INT);

        let clear = records
            .iter()
            .find(|record| record.kind == OP_WRITE && record.pc == 13 && record.var_id == 0)
            .expect("havoc clear must restore an exact scalar write");
        assert_eq!(clear.value, 0);
    }

    /// One cell as the memory-state records define it: the program value
    /// (`None` when the records say it is not determined) and the
    /// interpreter's cell.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ReplayedCell {
        program: Option<i64>,
        cell: i64,
    }

    /// Replays the memory-state records (raw_log.rs D/N/M/X/G/Y/C/K) into
    /// per-variable cell maps, exactly as the trace index consumer resolves
    /// them: N/M give the program value (the interpreter's cell is its low
    /// element), X an undetermined program value with the cell, Y the source
    /// cell named by the latest G as that map was at the G, C clears and K
    /// copies the whole source map.
    fn replay_memory_records(
        records: &[RawRecord],
    ) -> FxHashMap<u32, FxHashMap<i64, ReplayedCell>> {
        use crate::raw_log::{
            join_mem_address, OP_MEM_CELL_COPY, OP_MEM_CLEAR, OP_MEM_COPY, OP_MEM_COPY_SOURCE,
            OP_MEM_DECLARE, OP_MEM_INITIAL, OP_MEM_UNDETERMINED, OP_MEM_WRITE,
        };
        let mut maps: FxHashMap<u32, FxHashMap<i64, ReplayedCell>> = FxHashMap::default();
        let mut masks: FxHashMap<u32, i64> = FxHashMap::default();
        // per destination map: the source map's state at its latest G
        let mut copy_source: FxHashMap<u32, FxHashMap<i64, ReplayedCell>> = FxHashMap::default();
        for record in records {
            match record.kind {
                OP_MEM_DECLARE => {
                    assert!(maps.insert(record.var_id, FxHashMap::default()).is_none());
                    let element_bits = (record.value >> 8) & 0xff;
                    let mask = if element_bits >= 64 {
                        -1
                    } else {
                        (1i64 << element_bits) - 1
                    };
                    masks.insert(record.var_id, mask);
                }
                OP_MEM_INITIAL | OP_MEM_WRITE | OP_MEM_UNDETERMINED | OP_MEM_CELL_COPY => {
                    let address = join_mem_address(record.block_id, record.iter_id);
                    let mask = masks[&record.var_id];
                    let cell = match record.kind {
                        OP_MEM_UNDETERMINED => ReplayedCell {
                            program: None,
                            cell: record.value,
                        },
                        OP_MEM_CELL_COPY => {
                            let source = copy_source
                                .get(&record.var_id)
                                .expect("Y after G")
                                .get(&record.value)
                                .copied()
                                .unwrap_or(ReplayedCell {
                                    program: Some(0),
                                    cell: 0,
                                });
                            ReplayedCell {
                                program: source.program,
                                cell: source.cell & mask,
                            }
                        }
                        _ => ReplayedCell {
                            program: Some(record.value),
                            cell: record.value & mask,
                        },
                    };
                    maps.get_mut(&record.var_id)
                        .expect("cell record after D")
                        .insert(address, cell);
                }
                OP_MEM_COPY_SOURCE => {
                    let source = maps
                        .get(&record.block_id)
                        .expect("G source declared")
                        .clone();
                    copy_source.insert(record.var_id, source);
                }
                OP_MEM_CLEAR => {
                    maps.get_mut(&record.var_id).expect("C after D").clear();
                }
                OP_MEM_COPY => {
                    let source = maps
                        .get(&(record.value as u32))
                        .expect("K source declared")
                        .clone();
                    *maps.get_mut(&record.var_id).expect("K after D") = source;
                }
                _ => {}
            }
        }
        maps
    }

    /// Run `body` (vars: 0 $M, 1 $N, 2 $d, 3 $l, 4 $v, 5 $R, all maps i8)
    /// with entry memory set by `entry`, and return the VM and its records.
    fn run_memory_program(
        body: Vec<Stmt>,
        mode: SemanticsMode,
        entry: impl FnOnce(&mut VM),
    ) -> (VM, Vec<RawRecord>) {
        let mut program = CompiledProgram {
            blocks: vec![Block {
                name: "entry".to_string(),
                id: 0,
                body,
                terminator: Stmt::Return,
                start_pc: 10,
                assume_cond: None,
            }],
            label_to_block: FxHashMap::default(),
            var_names: Arc::new(NameTable::from(vec![
                "$M".to_string(),
                "$N".to_string(),
                "$d".to_string(),
                "$l".to_string(),
                "$v".to_string(),
                "$R".to_string(),
            ])),
            name_index: NameIndex::default(),
            entry_block: 0,
            entry_preconditions: vec![],
            mem_maps: vec![],
            num_vars: 6,
            curr_addr_id: None,
            curr_addr_shadow_id: None,
            m0_id: None,
            m0_shadow_id: None,
            loop_header_live_vars: FxHashMap::default(),
            is_loop_header: vec![false],
            block_innermost_header: vec![None],
            loop_parent_header: vec![None],
            static_scalars: vec![],
            mode,
        };
        program.rebuild_runtime_name_index();
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "swoosh_vm_memory_trace_{}_{}.raw.zst",
            std::process::id(),
            unique,
        ));
        let mut writer = RawLogWriter::create(&path).unwrap();
        writer
            .write_header(&program.var_names, &["entry".to_string()])
            .unwrap();
        let mut vm = VM::new(&program);
        vm.init_memory_map(0, "$M".to_string(), 64, 8);
        vm.init_memory_map(1, "$N".to_string(), 64, 8);
        entry(&mut vm);
        vm.trace.raw_log = Some(writer);
        let status = vm.execute_with_limit(&program, 100);
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        vm.trace.raw_log.take().unwrap().finish().unwrap();
        let (_version, records) = read_raw_records(&path);
        let _ = std::fs::remove_file(&path);
        (vm, records)
    }

    fn store(map: VarId, index: i64, value: i64, bit_width: u8) -> Expr {
        Expr::Store {
            bit_width,
            map: Box::new(Expr::Var(map)),
            index: Box::new(Expr::Const(index)),
            value: Box::new(Expr::Const(value)),
        }
    }

    fn cell_records(records: &[RawRecord], pc: u32) -> Vec<(u8, u32, i64, i64)> {
        use crate::raw_log::join_mem_address;
        records
            .iter()
            .filter(|r| r.pc == pc && b"DNMXGYCK".contains(&r.kind))
            .map(|r| {
                let address = if matches!(r.kind, b'N' | b'M' | b'X' | b'Y') {
                    join_mem_address(r.block_id, r.iter_id)
                } else {
                    r.block_id as i64
                };
                (r.kind, r.var_id, address, r.value)
            })
            .collect()
    }

    /// Every map's interpreter cells equal the replayed cells (an
    /// uninitialized cell reads 0, so zero-valued cells equal absent ones).
    fn assert_replay_matches_vm(vm: &VM, replayed: &FxHashMap<u32, FxHashMap<i64, ReplayedCell>>) {
        for (map_idx, map) in vm.memory_maps.iter().enumerate() {
            let owner = vm.map_owner[map_idx];
            let cells = replayed.get(&owner).expect("every map is declared");
            let mut actual: Vec<(i64, i64)> = map.iter_init().filter(|(_, v)| *v != 0).collect();
            let mut expected: Vec<(i64, i64)> = cells
                .iter()
                .map(|(a, c)| (*a, c.cell))
                .filter(|(_, v)| *v != 0)
                .collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected, "map {}", map.name);
        }
    }

    #[test]
    fn memory_state_records_reconstruct_every_map_exactly() {
        let body = vec![
            // 10: single-cell store
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 5, 9, 8),
            },
            // 11: map-to-map copy of an existing map
            Stmt::Assign1 {
                lhs: 1,
                rhs: Expr::Var(0),
            },
            // 12: store masked by the element width (300 & 0xff)
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 5, 300, 8),
            },
            // 13: wide store: 4 byte cells from one 32-bit value
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 20, 0x0403_0201, 32),
            },
            // 14..16: memset of [d, d + l) to v in $N
            Stmt::Assign1 {
                lhs: 2,
                rhs: Expr::Const(3),
            },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Const(4),
            },
            Stmt::Assign1 {
                lhs: 4,
                rhs: Expr::Const(77),
            },
            // 17
            Stmt::QuantMemsetWrite {
                m_ret: 1,
                dst: 2,
                len: 3,
                val: 4,
            },
            // 18: preserve-merge of $M's cells below d into $N
            Stmt::QuantMemsetPreserveLt {
                m_ret: 1,
                m_src: 0,
                dst: 2,
            },
            // 19: new map variable created by assignment
            Stmt::Assign1 {
                lhs: 5,
                rhs: Expr::Var(1),
            },
            // 20: havoc of a map clears it
            Stmt::Havoc { vars: vec![0] },
            // 21: store after the clear
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 6, 1, 8),
            },
        ];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |vm| {
            vm.memory_maps[0].set(1, 7);
            vm.memory_maps[0].set(-3, 2);
        });

        // Entry state: both maps declared (index 64, element 8), then $M's
        // initialized cells in address order, all before the first P.
        let first_pre = records.iter().position(|r| r.kind == OP_PRE_PC).unwrap();
        let entry = cell_records(&records[..first_pre], 0);
        assert_eq!(
            entry,
            vec![
                (b'D', 0, 0, 64 | (8 << 8)),
                (b'N', 0, -3, 2),
                (b'N', 0, 1, 7),
                (b'D', 1, 0, 64 | (8 << 8)),
            ]
        );
        assert_eq!(cell_records(&records, 10), vec![(b'M', 0, 5, 9)]);
        // fail-before (0c643bd): an M of the masked cell 44 claimed the
        // program value; the program stored 300.
        assert_eq!(cell_records(&records, 12), vec![(b'X', 0, 5, 44)]);
        // fail-before: four M records of the byte cells.  In the integer
        // encoding the program value of $M[20] is the stored 32-bit value and
        // cells 21..23 are not elements the store wrote.
        assert_eq!(
            cell_records(&records, 13),
            vec![
                (b'M', 0, 20, 0x0403_0201),
                (b'X', 0, 21, 2),
                (b'X', 0, 22, 3),
                (b'X', 0, 23, 4),
            ]
        );
        assert_eq!(
            cell_records(&records, 17),
            vec![
                (b'M', 1, 3, 77),
                (b'M', 1, 4, 77),
                (b'M', 1, 5, 77),
                (b'M', 1, 6, 77)
            ]
        );
        // fail-before: the preserve-merge recorded M (statement writes) for
        // the copied cells, so a copied entry value read as a write.
        assert_eq!(
            cell_records(&records, 18),
            vec![(b'G', 1, 0, 0), (b'Y', 1, -3, -3), (b'Y', 1, 1, 1)]
        );
        // Map copies name their source; the new map is declared first.
        assert_eq!(
            cell_records(&records, 19),
            vec![(b'D', 5, 0, 64 | (8 << 8)), (b'K', 5, 0, 1)]
        );
        assert!(records
            .iter()
            .any(|r| r.kind == b'C' && r.pc == 20 && r.var_id == 0));

        let replayed = replay_memory_records(&records);
        assert_replay_matches_vm(&vm, &replayed);
        // Program values: $N copied $M at 11 (cell 5 = 9), the memset wrote
        // 3..7 := 77 (overwriting 5), the merge copied $M's entry cells below
        // 3 (-3 -> 2, 1 -> 7); $R = $N.
        let n = &replayed[&1];
        assert_eq!(n.get(&20), None); // the wide store follows the copy
        assert_eq!(
            (3..7).map(|a| n[&a].program).collect::<Vec<_>>(),
            vec![Some(77); 4]
        );
        assert_eq!((n[&-3].program, n[&1].program), (Some(2), Some(7)));
        assert_eq!(replayed[&5], *n);
        assert_eq!(replayed[&0].len(), 1);
        assert_eq!(replayed[&0][&6].program, Some(1));
    }

    #[test]
    fn bit_vector_split_store_cells_are_program_elements() {
        // In the bit-vector encoding `$store.bytes.bv32` writes four byte
        // elements: every cell is an M of its byte.
        let body = vec![Stmt::Assign1 {
            lhs: 0,
            rhs: store(0, 20, 0x0403_0201, 32),
        }];
        let (vm, records) = run_memory_program(body, SemanticsMode::Bv, |_| {});
        assert_eq!(
            cell_records(&records, 10),
            vec![
                (b'M', 0, 20, 1),
                (b'M', 0, 21, 2),
                (b'M', 0, 22, 3),
                (b'M', 0, 23, 4),
            ]
        );
        assert_replay_matches_vm(&vm, &replay_memory_records(&records));
    }

    #[test]
    fn integer_split_store_values_beyond_the_access_width_are_undetermined() {
        let body = vec![
            // a negative 32-bit value: the interpreter holds 0xffffffff
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 0, -1, 32),
            },
            // a 64-bit store holds any i64 exactly
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 8, -2, 64),
            },
            // the store's value does not fit 16 bits
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 16, 1 << 20, 16),
            },
        ];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |_| {});
        assert_eq!(cell_records(&records, 10)[0], (b'X', 0, 0, 0xff));
        assert_eq!(cell_records(&records, 11)[0], (b'M', 0, 8, -2));
        assert!(cell_records(&records, 11)[1..].iter().all(|r| r.0 == b'X'));
        assert_eq!(cell_records(&records, 12)[0], (b'X', 0, 16, 0));
        assert_replay_matches_vm(&vm, &replay_memory_records(&records));
    }

    #[test]
    fn store_into_another_map_variable_leaves_the_source_unchanged() {
        // fail-before: `$N := store($M, 5, 9)` stored into $M's map in place
        // and then copied it, so $M[5] became 9 (Boogie leaves $M unchanged).
        let body = vec![
            Stmt::Assign1 {
                lhs: 1,
                rhs: store(0, 5, 9, 8),
            },
            // a nested store reads its operands in the pre-state
            Stmt::Assign1 {
                lhs: 5,
                rhs: Expr::Store {
                    bit_width: 8,
                    map: Box::new(store(0, 6, 1, 8)),
                    index: Box::new(Expr::Const(7)),
                    value: Box::new(Expr::Load {
                        bit_width: 8,
                        map: Box::new(Expr::Var(0)),
                        index: Box::new(Expr::Const(6)),
                    }),
                },
            },
        ];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |vm| {
            vm.memory_maps[0].set(5, 4);
            vm.memory_maps[0].set(6, 3);
        });
        assert_eq!(vm.memory_maps[vm.var_to_map[&0]].get(5), 4);
        assert_eq!(vm.memory_maps[vm.var_to_map[&0]].get(6), 3);
        assert_eq!(vm.memory_maps[vm.var_to_map[&1]].get(5), 9);
        let r = &vm.memory_maps[vm.var_to_map[&5]];
        assert_eq!((r.get(6), r.get(7)), (1, 3));
        assert_eq!(
            cell_records(&records, 10),
            vec![(b'K', 1, 0, 0), (b'M', 1, 5, 9)]
        );
        assert_replay_matches_vm(&vm, &replay_memory_records(&records));
    }

    #[test]
    fn entry_elements_wider_than_a_cell_record_their_program_value() {
        let (vm, records) = run_memory_program(vec![], SemanticsMode::Int, |vm| {
            for (i, byte) in [0x01, 0x02, 0x03, 0x04, 0x05, 0x06].iter().enumerate() {
                vm.memory_maps[0].set(100 + i as i64, *byte);
            }
            vm.note_entry_cells(0, 100, 4, EntryShape::Element);
            vm.note_entry_cells(0, 104, 2, EntryShape::Pieces);
        });
        let entry = cell_records(&records, 0);
        assert_eq!(
            entry[1..7],
            vec![
                (b'N', 0, 100, 0x0403_0201),
                (b'X', 0, 101, 2),
                (b'X', 0, 102, 3),
                (b'X', 0, 103, 4),
                (b'X', 0, 104, 5),
                (b'X', 0, 105, 6),
            ][..]
        );
        assert_replay_matches_vm(&vm, &replay_memory_records(&records));
    }

    // ---- verifier assumptions (`Stmt::VerifierAssume`) -------------------
    //
    // Variables: 0 `$n` (input), 1 `$i`, 2 `$p.pre`, 3 `$y`, 4 `$q`.

    fn var(id: VarId) -> Box<Expr> {
        Box::new(Expr::Var(id))
    }

    fn eq(lhs: Box<Expr>, rhs: Box<Expr>) -> Expr {
        Expr::BinOp {
            op: BinOp::Eq,
            lhs,
            rhs,
        }
    }

    /// pc 10 `$i := $n + 1`, then `body` from pc 11, then return.
    fn verifier_assume_program(body: Vec<Stmt>) -> CompiledProgram {
        let mut stmts = vec![Stmt::Assign1 {
            lhs: 1,
            rhs: Expr::BinOp {
                op: BinOp::Add,
                lhs: var(0),
                rhs: Box::new(Expr::Const(1)),
            },
        }];
        stmts.extend(body);
        let mut program = test_program();
        program.blocks[0].body = stmts;
        program.var_names = Arc::new(NameTable::from(
            ["$n", "$i", "$p.pre", "$y", "$q"]
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>(),
        ));
        program.num_vars = 5;
        program.rebuild_runtime_name_index();
        program
    }

    /// Run with `$n = 4` installed as an input; returns status and records.
    fn run_verifier_assume_program(
        program: &CompiledProgram,
        check: bool,
    ) -> (ExecutionStatus, Vec<RawRecord>) {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "swoosh_vm_verifier_assume_{}_{}.raw.zst",
            std::process::id(),
            unique,
        ));
        let mut writer = RawLogWriter::create(&path).unwrap();
        writer
            .write_header(&program.var_names, &["entry".to_string()])
            .unwrap();
        let mut vm = VM::new(program);
        vm.trace.raw_log = Some(writer);
        vm.set_check_verifier_assumes(check);
        vm.set_scalar(0, 4, true);
        let status = vm.execute_with_limit(program, 100);
        vm.trace.raw_log.take().unwrap().finish().unwrap();
        let (_, records) = read_raw_records(&path);
        let _ = std::fs::remove_file(&path);
        (status, records)
    }

    fn reason(status: &ExecutionStatus) -> Option<(&'static str, u32)> {
        match status {
            ExecutionStatus::AssumeViolation { reason, pc, .. } => Some((*reason, *pc)),
            _ => None,
        }
    }

    fn verifier_unknowns(records: &[RawRecord]) -> Vec<(u32, u32)> {
        records
            .iter()
            .filter(|record| {
                record.kind == OP_UNKNOWN_WRITE && record.value == UNKNOWN_REASON_VERIFIER_ASSUME
            })
            .map(|record| (record.var_id, record.pc))
            .collect()
    }

    #[test]
    fn unchecked_verifier_assumption_is_a_no_op() {
        // `assume {:loop_invariant} $p.pre == $i` is false on the stand-in 0.
        let program = verifier_assume_program(vec![
            Stmt::VerifierAssume {
                expr: Some(eq(var(2), var(1))),
            },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Var(2),
            },
        ]);
        let (status, records) = run_verifier_assume_program(&program, false);
        assert!(matches!(status, ExecutionStatus::Completed));
        assert!(verifier_unknowns(&records).is_empty());
        // Byte-identical to the `AssumeTrue` it used to lower to.
        let old = verifier_assume_program(vec![
            Stmt::AssumeTrue,
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Var(2),
            },
        ]);
        let (_, old_records) = run_verifier_assume_program(&old, false);
        assert_eq!(records, old_records);
    }

    #[test]
    fn a_false_verifier_assumption_on_a_free_variable_makes_it_unknown_until_assigned() {
        let program = verifier_assume_program(vec![
            Stmt::VerifierAssume {
                expr: Some(eq(var(2), var(1))),
            },
            Stmt::Assign1 {
                lhs: 2,
                rhs: Expr::Var(1),
            },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Var(2),
            },
        ]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert!(matches!(status, ExecutionStatus::Completed));
        assert_eq!(verifier_unknowns(&records), vec![(2, 11)]);
        // The assumption's own reads are not the run's reads.
        assert!(records
            .iter()
            .all(|record| !(record.pc == 11 && record.kind == OP_READ)));
        // Reassigned at 12, read at 13 with its new value.
        assert!(records.iter().any(|record| {
            record.pc == 13 && record.kind == OP_READ && record.var_id == 2 && record.value == 5
        }));
    }

    #[test]
    fn a_true_verifier_assumption_changes_nothing() {
        let program = verifier_assume_program(vec![Stmt::VerifierAssume {
            expr: Some(eq(
                var(1),
                Box::new(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: var(0),
                    rhs: Box::new(Expr::Const(1)),
                }),
            )),
        }]);
        let (checked_status, checked) = run_verifier_assume_program(&program, true);
        let (_, unchecked) = run_verifier_assume_program(&program, false);
        assert!(matches!(checked_status, ExecutionStatus::Completed));
        assert_eq!(checked, unchecked);
    }

    #[test]
    fn a_false_verifier_assumption_on_assigned_values_ends_the_run() {
        let program = verifier_assume_program(vec![
            Stmt::VerifierAssume {
                expr: Some(eq(var(1), Box::new(Expr::Const(0)))),
            },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Const(1),
            },
        ]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert_eq!(reason(&status), Some(("verifier_assume", 11)));
        // Its PRE visit is recorded; nothing after it.
        assert!(records.iter().any(|r| r.kind == OP_PRE_PC && r.pc == 11));
        assert!(records.iter().all(|r| r.pc < 12));
    }

    #[test]
    fn a_free_variable_the_run_already_read_cannot_be_reconstrained() {
        let program = verifier_assume_program(vec![
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Var(4),
            },
            Stmt::VerifierAssume {
                expr: Some(eq(var(4), Box::new(Expr::Const(5)))),
            },
        ]);
        let (status, _) = run_verifier_assume_program(&program, true);
        assert_eq!(reason(&status), Some(("verifier_assume", 12)));
    }

    #[test]
    fn reading_a_constrained_variable_ends_the_run() {
        let program = verifier_assume_program(vec![
            Stmt::VerifierAssume {
                expr: Some(eq(var(2), var(1))),
            },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Var(2),
            },
        ]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert_eq!(reason(&status), Some(("verifier_assume_value", 12)));
        assert_eq!(verifier_unknowns(&records), vec![(2, 11)]);
    }

    #[test]
    fn a_havocked_variable_is_free() {
        let program = verifier_assume_program(vec![
            Stmt::Havoc { vars: vec![1] },
            Stmt::VerifierAssume {
                expr: Some(eq(var(1), Box::new(Expr::Const(3)))),
            },
        ]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert!(matches!(status, ExecutionStatus::Completed));
        assert_eq!(verifier_unknowns(&records), vec![(1, 12)]);
    }

    #[test]
    fn an_unevaluable_verifier_assumption_ends_a_checked_run_only() {
        let program = verifier_assume_program(vec![
            Stmt::VerifierAssume { expr: None },
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Const(1),
            },
        ]);
        let (status, _) = run_verifier_assume_program(&program, true);
        assert_eq!(reason(&status), Some(("verifier_assume_unevaluated", 11)));
        let (status, _) = run_verifier_assume_program(&program, false);
        assert!(matches!(status, ExecutionStatus::Completed));
    }

    fn int_condition(cond: Expr) -> Expr {
        // The lowering's integer form of a condition: `(if C then 1 else 0) == 1`.
        eq(
            Box::new(Expr::IfThenElse {
                cond: Box::new(cond),
                then_: Box::new(Expr::Const(1)),
                else_: Box::new(Expr::Const(0)),
            }),
            Box::new(Expr::Const(1)),
        )
    }

    fn binop(op: BinOp, lhs: Box<Expr>, rhs: Box<Expr>) -> Box<Expr> {
        Box::new(Expr::BinOp { op, lhs, rhs })
    }

    #[test]
    fn a_loop_invariant_over_two_unassigned_snapshots_makes_both_unknown() {
        // aead's shape: `(if ($p.pre == ($i + ($n - $q))) then 1 else 0) == 1`
        // with `$p.pre` and `$q` never assigned: `$p.pre := $i + ($n - $q)`
        // satisfies it for the stand-in `$q`.
        let program = verifier_assume_program(vec![Stmt::VerifierAssume {
            expr: Some(int_condition(eq(
                var(2),
                binop(BinOp::Add, var(1), binop(BinOp::Sub, var(0), var(4))),
            ))),
        }]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert!(matches!(status, ExecutionStatus::Completed));
        assert_eq!(verifier_unknowns(&records), vec![(2, 11), (4, 11)]);
    }

    #[test]
    fn a_false_assumption_its_free_variables_cannot_be_shown_to_satisfy_ends_the_run() {
        // `$p.pre == $p.pre + 1` has no solution; `$p.pre > $i` is not an
        // equality; `$p.pre == $i && $p.pre == $n` reads `$p.pre` twice.
        for cond in [
            eq(var(2), binop(BinOp::Add, var(2), Box::new(Expr::Const(1)))),
            Expr::BinOp {
                op: BinOp::Gt,
                lhs: var(2),
                rhs: var(1),
            },
            Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(eq(var(2), var(1))),
                rhs: Box::new(eq(var(2), var(0))),
            },
        ] {
            let program = verifier_assume_program(vec![
                Stmt::VerifierAssume {
                    expr: Some(int_condition(cond)),
                },
                Stmt::Assign1 {
                    lhs: 3,
                    rhs: Expr::Const(1),
                },
            ]);
            let (status, records) = run_verifier_assume_program(&program, true);
            assert_eq!(reason(&status), Some(("verifier_assume_unsolved", 11)));
            assert!(verifier_unknowns(&records).is_empty());
            assert!(records.iter().all(|r| r.pc < 12));
        }
    }

    #[test]
    fn each_false_conjunct_is_solved_by_its_own_free_variable() {
        // `$p.pre == $i && $q == $n`: both false on the stand-ins 0, each
        // solved by its own variable; a true conjunct needs no solution.
        let program = verifier_assume_program(vec![Stmt::VerifierAssume {
            expr: Some(Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(int_condition(eq(var(2), var(1)))),
                rhs: Box::new(Expr::BinOp {
                    op: BinOp::And,
                    lhs: Box::new(eq(var(4), var(0))),
                    rhs: Box::new(eq(var(0), Box::new(Expr::Const(4)))),
                }),
            }),
        }]);
        let (status, records) = run_verifier_assume_program(&program, true);
        assert!(matches!(status, ExecutionStatus::Completed));
        assert_eq!(verifier_unknowns(&records), vec![(2, 11), (4, 11)]);
    }

    // ---- audit runs (root-refutation confirmation) ----------------------

    fn run_audit_program(body: Vec<Stmt>, entry: impl FnOnce(&mut VM)) -> (VM, ExecutionStatus) {
        let mut program = CompiledProgram {
            blocks: vec![Block {
                name: "entry".to_string(),
                id: 0,
                body,
                terminator: Stmt::Return,
                start_pc: 10,
                assume_cond: None,
            }],
            label_to_block: FxHashMap::default(),
            var_names: Arc::new(NameTable::from(vec![
                "$M".to_string(),
                "$N".to_string(),
                "$d".to_string(),
                "$l".to_string(),
                "$v".to_string(),
                "$R".to_string(),
            ])),
            name_index: NameIndex::default(),
            entry_block: 0,
            entry_preconditions: vec![],
            mem_maps: vec![],
            num_vars: 6,
            curr_addr_id: None,
            curr_addr_shadow_id: None,
            m0_id: None,
            m0_shadow_id: None,
            loop_header_live_vars: FxHashMap::default(),
            is_loop_header: vec![false],
            block_innermost_header: vec![None],
            loop_parent_header: vec![None],
            static_scalars: vec![],
            mode: SemanticsMode::Int,
        };
        program.rebuild_runtime_name_index();
        let mut vm = VM::new_no_trace(&program);
        vm.init_memory_map(0, "$M".to_string(), 64, 8);
        vm.init_memory_map(1, "$N".to_string(), 64, 8);
        entry(&mut vm);
        vm.set_audit(true);
        let status = vm.execute_with_limit(&program, 100);
        (vm, status)
    }

    fn big(value: &str) -> Expr {
        Expr::ConstBig(Box::new(value.parse::<BigInt>().unwrap()))
    }

    fn folded_load(lhs: VarId, map: VarId, k: i64) -> Stmt {
        // map[2^64 + k]: an Int-mode address outside i64 that folds to k
        Stmt::Assign1 {
            lhs,
            rhs: Expr::Load {
                bit_width: 8,
                map: Box::new(Expr::Var(map)),
                index: Box::new(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(big("18446744073709551616")),
                    rhs: Box::new(Expr::Const(k)),
                }),
            },
        }
    }

    #[test]
    fn audit_logs_a_folded_read_with_its_exact_address() {
        let (vm, status) = run_audit_program(vec![folded_load(4, 0, 3)], |vm| {
            vm.memory_maps[0].set(3, 9);
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert!(matches!(vm.vars[4], Value::Scalar(9)));
        assert_eq!(vm.mem_big_folds, 1);
        assert_eq!(vm.mem_folds.len(), 1);
        let fold = &vm.mem_folds[0];
        assert_eq!(
            (fold.pc, fold.map.as_deref(), fold.role, fold.access),
            (10, Some("$M"), "address", "read")
        );
        assert_eq!(
            (fold.exact.as_str(), fold.folded),
            ("18446744073709551619", 3)
        );
        assert!(vm.fold_conflicts().is_empty());
        assert!(!vm.mem_folds_truncated);
    }

    #[test]
    fn audit_reports_a_folded_cell_the_run_writes() {
        // A plain read of the folded cell is not a conflict (the AEAD
        // `requires` read c[10..25], the MAC reads fold onto those cells):
        // neither model cell is written, so both keep the interpreter's value.
        let read = Stmt::Assign1 {
            lhs: 3,
            rhs: Expr::Load {
                bit_width: 8,
                map: Box::new(Expr::Var(0)),
                index: Box::new(Expr::Const(3)),
            },
        };
        let (vm, _status) = run_audit_program(vec![folded_load(4, 0, 3), read], |_| {});
        assert!(vm.fold_conflicts().is_empty());
        // A write of it is: the model's cell at the exact address keeps its value.
        let body = vec![
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 3, 5, 8),
            },
            folded_load(4, 0, 3),
        ];
        let (vm, _status) = run_audit_program(body, |_| {});
        assert_eq!(
            vm.fold_conflicts(),
            vec![(
                "$M".to_string(),
                3,
                vec!["18446744073709551619".to_string(), "written".to_string()]
            )]
        );
    }

    #[test]
    fn audit_logs_a_value_fold_and_flags_truncation() {
        let body = || {
            vec![
                Stmt::Assign1 {
                    lhs: 0,
                    rhs: Expr::Store {
                        bit_width: 8,
                        map: Box::new(Expr::Var(0)),
                        index: Box::new(Expr::Const(1)),
                        value: Box::new(big("18446744073709551621")),
                    },
                },
                folded_load(4, 0, 1),
            ]
        };
        let (vm, _status) = run_audit_program(body(), |_| {});
        assert_eq!(vm.mem_folds.len(), 2);
        assert_eq!(
            (vm.mem_folds[0].role, vm.mem_folds[0].access),
            ("value", "write")
        );
        assert_eq!(vm.mem_folds[0].exact, "18446744073709551621");
        assert_eq!(
            (vm.mem_folds[1].role, vm.mem_folds[1].access),
            ("address", "read")
        );
        assert!(!vm.mem_folds_truncated);
        let (vm, _status) = run_audit_program(body(), |vm| {
            vm.mem_fold_cap = 1;
        });
        assert_eq!(vm.mem_big_folds, 2);
        assert_eq!(vm.mem_folds.len(), 1);
        assert!(vm.mem_folds_truncated);
    }

    #[test]
    fn audit_records_only_entry_values_the_run_read() {
        let body = vec![
            // reads $d's entry value
            Stmt::Assign1 {
                lhs: 4,
                rhs: Expr::Var(2),
            },
            // writes $l before reading it
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::Const(1),
            },
            Stmt::Assign1 {
                lhs: 4,
                rhs: Expr::Var(3),
            },
            Stmt::CallTime {
                assignments: vec![5],
                args: vec![],
            },
        ];
        let (vm, status) = run_audit_program(body, |vm| {
            vm.set_scalar(2, 5, true);
            vm.set_scalar(3, 8, true);
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.entry_reads, vec![(2, 5)]);
        assert_eq!(vm.effect_calls, [0, 0, 1, 0]);
    }

    fn load_into(lhs: VarId, map: VarId, index: i64, bit_width: u8) -> Stmt {
        Stmt::Assign1 {
            lhs,
            rhs: Expr::Load {
                bit_width,
                map: Box::new(Expr::Var(map)),
                index: Box::new(Expr::Const(index)),
            },
        }
    }

    #[test]
    fn model_memory_stores_and_loads_one_unmasked_cell() {
        // fail-before (interpreter memory): `$store.i8(M, 0, 300)` held 44
        // and `$store.i32(M, 8, v)` split v over cells 8..11, so the loads
        // read 44 and the byte at 9 read 3; the integer model reads 300 at 0,
        // v at 8 and the old 0 at 9.
        let body = vec![
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 0, 300, 8),
            },
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 8, 0x0102_0304, 32),
            },
            load_into(4, 0, 0, 8),
            load_into(5, 0, 8, 32),
            load_into(3, 0, 9, 8),
        ];
        let (mut vm, status) = run_audit_program(body.clone(), |vm| {
            vm.set_model_semantics(true, SemanticsMode::Int)
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert!(vm.is_model_memory());
        assert_eq!(
            (vm.get_scalar(4), vm.get_scalar(5), vm.get_scalar(3)),
            (300, 0x0102_0304, 0)
        );
        // Interpreter memory, for contrast.
        let (mut vm, _) = run_audit_program(body, |_| {});
        assert!(!vm.is_model_memory());
        assert_eq!(
            (vm.get_scalar(4), vm.get_scalar(5), vm.get_scalar(3)),
            (44, 0x0102_0304, 3)
        );
    }

    #[test]
    fn model_memory_records_every_store_as_its_program_value() {
        let body = vec![
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 0, -1, 32),
            },
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 16, 1 << 20, 16),
            },
        ];
        let (vm, records) = run_memory_program(body.clone(), SemanticsMode::Int, |vm| {
            vm.set_model_semantics(true, SemanticsMode::Int)
        });
        assert_eq!(cell_records(&records, 10), vec![(b'M', 0, 0, -1)]);
        assert_eq!(cell_records(&records, 11), vec![(b'M', 0, 16, 1 << 20)]);
        assert_eq!(vm.mem_undetermined, 0);
        assert_replay_matches_vm(&vm, &replay_memory_records(&records));
        // The interpreter's byte-level memory records them undetermined.
        let (vm, _) = run_memory_program(body, SemanticsMode::Int, |_| {});
        assert!(vm.mem_undetermined > 0);
    }

    #[test]
    fn model_memory_is_the_bit_vector_prelude_in_the_bit_vector_encoding() {
        let body = vec![Stmt::Assign1 {
            lhs: 0,
            rhs: store(0, 20, 0x0403_0201, 32),
        }];
        let (vm, records) = run_memory_program(body, SemanticsMode::Bv, |vm| {
            vm.set_model_semantics(true, SemanticsMode::Bv)
        });
        assert!(!vm.is_model_memory());
        assert_eq!(cell_records(&records, 10).len(), 4);
    }

    // ---- model semantics (root-refutation confirmation runs) -----------

    /// C-layout entry bytes of `$M`: an 8-byte little-endian pointer
    /// 0x11223344 at 0..8 and the byte 0x99 at 8.
    fn install_pointer_bytes(vm: &mut VM) {
        for (i, byte) in [0x44, 0x33, 0x22, 0x11, 0, 0, 0, 0, 0x99].iter().enumerate() {
            vm.memory_maps[0].set(i as i64, *byte);
        }
    }

    fn model_entry(overlay: Vec<(VarId, i64, i64)>) -> impl FnOnce(&mut VM) {
        move |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            install_pointer_bytes(vm);
            vm.begin_model_semantics(&overlay).unwrap();
        }
    }

    #[test]
    fn model_semantics_lazy_entry_cell_reads_the_interpreter_value_at_load_width() {
        // fail-before (model memory with per-byte entry cells): the
        // `$load.ref` of the pointer field read one byte, 0x44 (N3).
        let body = vec![
            load_into(2, 0, 0, 64),
            load_into(3, 0, 1, 8),
            load_into(4, 0, 0, 8),
        ];
        let (mut vm, status) = run_audit_program(body, model_entry(vec![]));
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar(2), 0x1122_3344);
        assert_eq!(vm.get_scalar(3), 0x33);
        // cell 0 is a model cell now: a byte load reads the fixed cell
        assert_eq!(vm.get_scalar(4), 0x1122_3344);
        assert_eq!(
            vm.entry_cells_fixed,
            vec![(0, 0, 64, 0x1122_3344), (0, 1, 8, 0x33)]
        );
    }

    #[test]
    fn model_semantics_a_store_is_one_cell_and_a_load_reads_it_not_the_image() {
        let body = vec![
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 0, 0x7777_0000_1111, 64),
            },
            load_into(2, 0, 0, 8),
            load_into(3, 0, 1, 8),
        ];
        let (mut vm, status) = run_audit_program(body, model_entry(vec![]));
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar(2), 0x7777_0000_1111);
        // the wide store wrote one cell: cell 1 is still its entry byte
        assert_eq!(vm.get_scalar(3), 0x33);
        assert_eq!(vm.entry_cells_fixed, vec![(0, 1, 8, 0x33)]);
    }

    #[test]
    fn model_semantics_entry_overlay_fixes_nothing_and_reads_the_same_values() {
        let body = vec![load_into(2, 0, 0, 64), load_into(3, 0, 1, 8)];
        let (mut first, _) = run_audit_program(body.clone(), model_entry(vec![]));
        let overlay: Vec<(VarId, i64, i64)> = first
            .entry_cells_fixed
            .iter()
            .map(|(vid, cell, _width, value)| (*vid, *cell, *value))
            .collect();
        let (mut again, status) = run_audit_program(body, model_entry(overlay));
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert!(again.entry_cells_fixed.is_empty());
        assert_eq!(
            (again.get_scalar(2), again.get_scalar(3)),
            (first.get_scalar(2), first.get_scalar(3))
        );
    }

    #[test]
    fn model_semantics_a_memset_keeps_the_entry_cells_it_preserves() {
        // `havoc $N; $N := memset($M, $d, $v, $l); $M := $N` (the inlined
        // SMACK memset), then a pointer load outside the written region.
        let body = vec![
            Stmt::Havoc { vars: vec![1] },
            Stmt::QuantMemsetWrite {
                m_ret: 1,
                dst: 2,
                len: 3,
                val: 4,
            },
            Stmt::QuantMemsetPreserveLt {
                m_ret: 1,
                m_src: 0,
                dst: 2,
            },
            Stmt::QuantMemsetPreserveGe {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                len: 3,
            },
            Stmt::Assign1 {
                lhs: 0,
                rhs: Expr::Var(1),
            },
            load_into(5, 0, 0, 64),
            load_into(4, 0, 17, 8),
        ];
        let (mut vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            install_pointer_bytes(vm);
            vm.set_scalar(2, 16, true);
            vm.set_scalar(3, 4, true);
            vm.set_scalar(4, 9, true);
            vm.begin_model_semantics(&[]).unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar(5), 0x1122_3344);
        assert_eq!(vm.get_scalar(4), 9);
        assert_eq!(vm.entry_cells_fixed, vec![(0, 0, 64, 0x1122_3344)]);
    }

    #[test]
    fn model_semantics_a_memcpy_reads_its_source_cells_at_the_element_width() {
        let body = vec![
            Stmt::QuantMemcpyWrite {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                src: 3,
                len: 4,
            },
            load_into(5, 0, 0, 64),
        ];
        let (mut vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            install_pointer_bytes(vm);
            vm.set_scalar(2, 100, true);
            vm.set_scalar(3, 0, true);
            vm.set_scalar(4, 2, true);
            vm.begin_model_semantics(&[]).unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        // cell 0 was copied as one element: a later wide load reads that
        // same cell (one value per entry cell)
        assert_eq!(vm.get_scalar(5), 0x44);
        assert_eq!(vm.memory_maps[1].get(100), 0x44);
        assert_eq!(vm.memory_maps[1].get(101), 0x33);
        assert_eq!(vm.entry_cells_fixed, vec![(0, 0, 8, 0x44), (0, 1, 8, 0x33)]);
    }

    #[test]
    fn model_semantics_is_off_by_default_and_an_overlay_needs_it() {
        let (mut vm, _) = run_audit_program(vec![load_into(2, 0, 0, 64)], |vm: &mut VM| {
            install_pointer_bytes(vm);
        });
        assert!(!vm.is_model_semantics());
        assert_eq!(vm.get_scalar(2), 0x1122_3344);
        assert!(vm.entry_cells_fixed.is_empty());
        let mut plain = VM::new_no_trace(&test_program());
        assert!(plain.begin_model_semantics(&[(0, 0, 1)]).is_err());
    }

    /// `$p.pre` (var 2) is never assigned: a free variable.
    fn run_g5b(body: Vec<Stmt>, model: bool) -> ExecutionStatus {
        let program = verifier_assume_program(body);
        let mut vm = VM::new_no_trace(&program);
        vm.set_check_verifier_assumes(true);
        vm.set_model_semantics(model, SemanticsMode::Int);
        vm.set_scalar(0, 4, true);
        vm.execute_with_limit(&program, 100)
    }

    fn assume_eq_const(vid: VarId, value: i64) -> Stmt {
        Stmt::VerifierAssume {
            expr: Some(eq(var(vid), Box::new(Expr::Const(value)))),
        }
    }

    #[test]
    fn model_semantics_a_true_verifier_assumption_pins_its_free_variables() {
        // N1: `assume {:hhoudini} g == 0; assume {:hhoudini} g == 5` has no
        // model execution; the second assumption used to "solve" g.
        let body = vec![assume_eq_const(2, 0), assume_eq_const(2, 5)];
        let status = run_g5b(body.clone(), true);
        assert_eq!(reason(&status), Some(("verifier_assume", 12)));
        // policy A: without model semantics the run is unchanged
        let status = run_g5b(body, false);
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        // a havoc between the two frees g again
        let status = run_g5b(
            vec![
                assume_eq_const(2, 0),
                Stmt::Havoc { vars: vec![2] },
                assume_eq_const(2, 5),
            ],
            true,
        );
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
    }

    #[test]
    fn every_run_counts_is_external_evaluations_outside_verifier_assumptions() {
        let program = verifier_assume_program(vec![
            Stmt::Assign1 {
                lhs: 3,
                rhs: Expr::IfThenElse {
                    cond: Box::new(Expr::IsExternal),
                    then_: Box::new(Expr::Const(1)),
                    else_: Box::new(Expr::Const(0)),
                },
            },
            Stmt::VerifierAssume {
                expr: Some(eq(
                    Box::new(Expr::IsExternal),
                    Box::new(Expr::Const(0)),
                )),
            },
        ]);
        let mut vm = VM::new_no_trace(&program);
        vm.set_check_verifier_assumes(true);
        let status = vm.execute_with_limit(&program, 100);
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.unmodelled_evals, [1]);
        // an assume over `$isExternal` lowers to an unevaluated one
        let program = verifier_assume_program(vec![Stmt::VerifierAssume { expr: None }]);
        let mut vm = VM::new_no_trace(&program);
        vm.set_check_verifier_assumes(true);
        let status = vm.execute_with_limit(&program, 100);
        assert_eq!(reason(&status), Some(("verifier_assume_unevaluated", 11)));
        assert_eq!(vm.unmodelled_evals, [0]);
    }

    #[test]
    fn audit_lists_the_variables_a_false_verifier_assumption_made_unknown() {
        let program = verifier_assume_program(vec![Stmt::VerifierAssume {
            expr: Some(eq(var(2), var(1))),
        }]);
        let mut vm = VM::new_no_trace(&program);
        vm.set_check_verifier_assumes(true);
        vm.set_scalar(0, 4, true);
        vm.set_audit(true);
        let status = vm.execute_with_limit(&program, 100);
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.verifier_assume_unknowns, vec![(2, 11)]);
    }

    fn memset_into_n(dst: i64, len: i64) -> (Vec<Stmt>, impl FnOnce(&mut VM)) {
        let body = vec![
            Stmt::QuantMemsetWrite {
                m_ret: 1,
                dst: 2,
                len: 3,
                val: 4,
            },
            Stmt::QuantMemsetPreserveLt {
                m_ret: 1,
                m_src: 0,
                dst: 2,
            },
            Stmt::QuantMemsetPreserveGe {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                len: 3,
            },
            folded_load(5, 1, 3),
        ];
        let entry = move |vm: &mut VM| {
            vm.memory_maps[0].set(3, 9);
            vm.set_scalar(2, dst, true);
            vm.set_scalar(3, len, true);
            vm.set_scalar(4, 7, true);
        };
        (body, entry)
    }

    #[test]
    fn audit_a_memset_s_preserved_cells_keep_a_fold_s_renaming() {
        // fail-before: the preserve halves marked every cell below dst and
        // from dst + len on as reached without a fold, so any fold after a
        // memset anywhere else was a conflict (the AEAD tag-root witness)
        let (body, entry) = memset_into_n(100, 4);
        let (vm, status) = run_audit_program(body, entry);
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert!(matches!(vm.vars[5], Value::Scalar(9)));
        assert!(vm.fold_conflicts().is_empty());
        // the written region does reach the folded cell
        let (body, entry) = memset_into_n(0, 8);
        let (vm, _status) = run_audit_program(body, entry);
        assert_eq!(vm.fold_conflicts().len(), 1);
    }

    // ---- bounded quantified assumes (`Expr::ForallRange`) ----------------
    //
    // `run_audit_program` variables: 0 `$M`, 1 `$N` (maps), 2 `$d`, 3 `$l`,
    // 4 `$v`, 5 `$R`.  The body starts at pc 10.

    fn bin(op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
        Expr::BinOp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    fn load_m(index: Expr) -> Expr {
        Expr::Load {
            bit_width: 8,
            map: Box::new(Expr::Var(0)),
            index: Box::new(index),
        }
    }

    /// `assume (forall k :: lo <= k && k < hi ==> body)`.
    fn forall_assume(lo: Expr, hi: Expr, body: Expr) -> Stmt {
        Stmt::Assume {
            expr: Expr::ForallRange {
                name: "k".to_string(),
                level: 0,
                lo: Box::new(lo),
                hi: Box::new(hi),
                body: Box::new(body),
            },
        }
    }

    /// `$M[$d + k] <= 200`.
    fn cell_at_most_200() -> Expr {
        bin(
            BinOp::Le,
            load_m(bin(BinOp::Add, Expr::Var(2), Expr::BoundVar(0))),
            Expr::Const(200),
        )
    }

    /// Cells `$d .. $d + values.len()` of `$M` hold `values`; `$l` is their count.
    fn cells_from_d(d: i64, values: Vec<i64>) -> impl FnOnce(&mut VM) {
        move |vm: &mut VM| {
            for (offset, value) in values.iter().enumerate() {
                vm.memory_maps[0].set(d + offset as i64, *value);
            }
            vm.set_scalar(2, d, true);
            vm.set_scalar(3, values.len() as i64, true);
        }
    }

    #[test]
    fn a_bounded_forall_assume_holds_when_every_instance_holds() {
        let body = vec![
            forall_assume(Expr::Const(0), Expr::Var(3), cell_at_most_200()),
            Stmt::Assign1 {
                lhs: 4,
                rhs: Expr::Const(1),
            },
        ];
        let (vm, status) = run_audit_program(body, cells_from_d(40, vec![0, 200, 7, 199]));
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert!(matches!(vm.vars[4], Value::Scalar(1)));
        assert!(vm.bound_vals.is_empty());
    }

    #[test]
    fn a_bounded_forall_assume_false_at_one_instance_is_an_assume_violation() {
        let body = vec![forall_assume(Expr::Const(0), Expr::Var(3), cell_at_most_200())];
        let (_vm, status) = run_audit_program(body, cells_from_d(40, vec![0, 200, 201, 7]));
        match status {
            ExecutionStatus::AssumeViolation {
                pc, reason, detail, ..
            } => {
                assert_eq!((pc, reason), (10, "assume"));
                assert!(detail.contains("[false at #0:k=2 of [0, 4)]"), "{}", detail);
                assert!(detail.contains("$d=40"), "{}", detail);
            }
            other => panic!("expected an assume violation, got {:?}", other),
        }
    }

    #[test]
    fn a_bounded_forall_over_an_empty_range_holds() {
        // every cell violates the body, but no instance is in range
        for (lo, hi) in [(Expr::Var(3), Expr::Var(3)), (Expr::Const(5), Expr::Const(2))] {
            let body = vec![forall_assume(lo, hi, cell_at_most_200())];
            let (_vm, status) = run_audit_program(body, cells_from_d(40, vec![250; 4]));
            assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        }
    }

    #[test]
    fn a_bounded_forall_evaluates_nested_arithmetic_in_its_index_and_bounds() {
        // forall k in [$l - 3, 2 * $l - 4) :: $M[($d + 2 * k) - 1] <= 200
        // with $l = 4: k in [1, 4), cells $d+1, $d+3, $d+5 (`$l` is set
        // explicitly: `cells_from_d` would make it the cell count)
        let index = bin(
            BinOp::Sub,
            bin(
                BinOp::Add,
                Expr::Var(2),
                bin(BinOp::Mul, Expr::Const(2), Expr::BoundVar(0)),
            ),
            Expr::Const(1),
        );
        let lo = bin(BinOp::Sub, Expr::Var(3), Expr::Const(3));
        let hi = bin(
            BinOp::Sub,
            bin(BinOp::Mul, Expr::Const(2), Expr::Var(3)),
            Expr::Const(4),
        );
        let body = |index: Expr| bin(BinOp::Le, load_m(index), Expr::Const(200));
        // even offsets (never read) may exceed 200
        let entry = |values: Vec<i64>| {
            move |vm: &mut VM| {
                for (offset, value) in values.iter().enumerate() {
                    vm.memory_maps[0].set(40 + offset as i64, *value);
                }
                vm.set_scalar(2, 40, true);
                vm.set_scalar(3, 4, true);
            }
        };
        let values = vec![255, 1, 255, 2, 255, 3];
        let assume = vec![forall_assume(lo.clone(), hi.clone(), body(index.clone()))];
        let (_vm, status) = run_audit_program(assume, entry(values.clone()));
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        // an odd offset read at k = 3 exceeds 200
        let mut bad = values;
        bad[5] = 201;
        let assume = vec![forall_assume(lo, hi, body(index))];
        let (_vm, status) = run_audit_program(assume, entry(bad));
        match status {
            ExecutionStatus::AssumeViolation { reason, detail, .. } => {
                assert_eq!(reason, "assume");
                assert!(detail.contains("[false at #0:k=3 of [1, 4)]"), "{}", detail);
            }
            other => panic!("expected an assume violation, got {:?}", other),
        }
    }

    #[test]
    #[should_panic(expected = "bounded forall: the range [0, 16777217) has 16777217 instances")]
    fn a_bounded_forall_over_too_large_a_range_stops_the_run() {
        let body = vec![forall_assume(
            Expr::Const(0),
            Expr::Const(FORALL_RANGE_MAX_INSTANCES as i64 + 1),
            Expr::Bool(true),
        )];
        let _ = run_audit_program(body, cells_from_d(40, vec![]));
    }

    // ---- memset/memcpy contracts with a nonpositive length ---------------
    //
    // `run_memory_program` variables: 0 `$M` (the destination memory and the
    // copy source), 1 `$N` (the result map), 2 `$d`, 3 `$l`, 4 `$v` (memcpy:
    // the source address; memset: the value).  pcs 10..12 assign `$d`, `$l`,
    // `$v`; 13 is the written half, 14 `x < dst`, 15 `dst + len <= x`.

    fn contract_body(memcpy: bool, dst: i64, len: i64, v: i64) -> Vec<Stmt> {
        let mut body = vec![
            Stmt::Assign1 { lhs: 2, rhs: Expr::Const(dst) },
            Stmt::Assign1 { lhs: 3, rhs: Expr::Const(len) },
            Stmt::Assign1 { lhs: 4, rhs: Expr::Const(v) },
        ];
        if memcpy {
            body.push(Stmt::QuantMemcpyWrite { m_ret: 1, m_src: 0, dst: 2, src: 4, len: 3 });
            body.push(Stmt::QuantMemcpyPreserveLt { m_ret: 1, m_src: 0, dst: 2 });
            body.push(Stmt::QuantMemcpyPreserveGe { m_ret: 1, m_src: 0, dst: 2, len: 3 });
        } else {
            body.push(Stmt::QuantMemsetWrite { m_ret: 1, dst: 2, len: 3, val: 4 });
            body.push(Stmt::QuantMemsetPreserveLt { m_ret: 1, m_src: 0, dst: 2 });
            body.push(Stmt::QuantMemsetPreserveGe { m_ret: 1, m_src: 0, dst: 2, len: 3 });
        }
        body
    }

    /// `$M[a] = 10 + a` for every a in 0..16.
    fn fill_m(vm: &mut VM) {
        for a in 0..16 {
            vm.memory_maps[0].set(a, 10 + a);
        }
    }

    /// The cells of `$N` (var 1) the contract's three visits set, with how many
    /// times each was set.
    fn result_cell_sets(records: &[RawRecord]) -> FxHashMap<i64, usize> {
        let mut counts: FxHashMap<i64, usize> = FxHashMap::default();
        for pc in 13..=15 {
            for (kind, var, address, _value) in cell_records(records, pc) {
                if var == 1 && matches!(kind, b'M' | b'X' | b'Y') {
                    *counts.entry(address).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    fn n_cells(vm: &VM) -> Vec<(i64, i64)> {
        let mut cells: Vec<(i64, i64)> = vm.memory_maps[1].iter_init().collect();
        cells.sort_unstable();
        cells
    }

    #[test]
    fn a_contract_with_a_nonpositive_length_leaves_the_destination_memory() {
        // fail-before: for len < 0 the `dst + len <= x` half copied
        // [dst + len, dst) a second time (cells 6 and 7 set twice), a second
        // write of cells the model only constrains
        for memcpy in [true, false] {
            for len in [0, -2, -5] {
                let (vm, records) =
                    run_memory_program(contract_body(memcpy, 8, len, 3), SemanticsMode::Int, fill_m);
                let expected: Vec<(i64, i64)> = (0..16).map(|a| (a, 10 + a)).collect();
                assert_eq!(n_cells(&vm), expected, "memcpy={} len={}", memcpy, len);
                let counts = result_cell_sets(&records);
                assert!(counts.values().all(|&n| n == 1), "memcpy={} len={} {:?}", memcpy, len, counts);
                let mut set: Vec<i64> = counts.keys().copied().collect();
                set.sort_unstable();
                assert_eq!(set, (0..16).collect::<Vec<_>>(), "memcpy={} len={}", memcpy, len);
                // nothing at the written half's visit
                assert!(cell_records(&records, 13).iter().all(|r| r.1 != 1 || !matches!(r.0, b'M' | b'X' | b'Y')));
                assert_replay_matches_vm(&vm, &replay_memory_records(&records));
            }
        }
    }

    #[test]
    fn a_contract_with_a_positive_length_is_unchanged() {
        // memcpy [8, 11) <- [6, 9) (overlapping source and destination
        // addresses); memset [8, 11) := 3; every other cell from $M
        for memcpy in [true, false] {
            let (vm, records) =
                run_memory_program(contract_body(memcpy, 8, 3, if memcpy { 6 } else { 3 }),
                                   SemanticsMode::Int, fill_m);
            let expected: Vec<(i64, i64)> = (0..16)
                .map(|a| {
                    let value = if (8..11).contains(&a) {
                        if memcpy { 10 + (a - 2) } else { 3 }
                    } else {
                        10 + a
                    };
                    (a, value)
                })
                .collect();
            assert_eq!(n_cells(&vm), expected, "memcpy={}", memcpy);
            let counts = result_cell_sets(&records);
            assert!(counts.values().all(|&n| n == 1), "memcpy={} {:?}", memcpy, counts);
            assert_eq!(counts.len(), 16, "memcpy={}", memcpy);
            assert_replay_matches_vm(&vm, &replay_memory_records(&records));
        }
    }

    #[test]
    fn the_preserve_boundary_is_dst_plus_a_positive_length_only() {
        assert_eq!(preserve_ge_boundary(100, 4), 104);
        assert_eq!(preserve_ge_boundary(100, 0), 100);
        assert_eq!(preserve_ge_boundary(100, -2), 100);
        assert_eq!(preserve_ge_boundary(-7, -1), -7);
    }

    // ---- never-written cells' initial contents (configure_uninitialized_memory)

    #[test]
    fn uninitialized_zero_default_reads_zero_and_records_nothing() {
        let body = vec![load_into(2, 0, 1_300, 8), load_into(3, 0, 1_300, 16)];
        let (vm, status) = run_audit_program(body, |_vm: &mut VM| {});
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar_silent(2), 0);
        assert_eq!(vm.get_scalar_silent(3), 0);
        assert!(!vm.is_uninitialized_memory_configured());
        assert!(vm.uninit_reads.is_empty());
        assert!(vm.memory_maps.iter().all(|m| m.initial().is_none()));
        // the load did not initialize the cell (historical init set)
        assert!(!vm.memory_maps[0].is_initialized(1_300));
    }

    #[test]
    fn uninitialized_overlay_is_read_and_recorded_at_the_first_load() {
        let body = vec![
            load_into(2, 0, 1_300, 16),
            load_into(3, 0, 1_300, 8),
            load_into(4, 0, 1_302, 8),
        ];
        let (vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.configure_uninitialized_memory(None, &[(0, 1_300, 0x98), (0, 1_301, 0x08)])
                .unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar_silent(2), 2_200);
        assert_eq!(vm.get_scalar_silent(3), 0x98);
        assert_eq!(vm.get_scalar_silent(4), 0);
        let rows: Vec<(&str, i64, i64, u32, InitialSource)> = vm
            .uninit_reads
            .iter()
            .map(|r| (&*r.map, r.address, r.value, r.pc, r.source))
            .collect();
        assert_eq!(
            rows,
            vec![
                ("$M", 1_300, 0x98, 10, InitialSource::Overlay),
                ("$M", 1_301, 0x08, 10, InitialSource::Overlay),
                ("$M", 1_302, 0, 12, InitialSource::Zero),
            ]
        );
        assert_eq!(vm.uninit_overlay_cells, 2);
        // fixed at the first read: the cell is written from then on
        assert!(vm.memory_maps[0].is_initialized(1_300));
    }

    #[test]
    fn uninitialized_write_then_read_ignores_the_overlay() {
        let body = vec![
            Stmt::Assign1 {
                lhs: 0,
                rhs: store(0, 1_300, 0x11, 8),
            },
            load_into(2, 0, 1_300, 8),
        ];
        let (vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.configure_uninitialized_memory(Some(7), &[(0, 1_300, 0x98)]).unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar_silent(2), 0x11);
        assert!(vm.uninit_reads.is_empty());
    }

    #[test]
    fn uninitialized_random_is_memoized_per_cell_and_deterministic_by_seed() {
        let run = |seed: u64| {
            let body = vec![
                load_into(2, 0, 1_300, 8),
                // a copy of the map reads the same never-written cells
                Stmt::Assign1 {
                    lhs: 1,
                    rhs: Expr::Var(0),
                },
                load_into(3, 1, 1_300, 8),
                load_into(4, 1, 1_301, 8),
                load_into(5, 0, 1_301, 8),
            ];
            let (vm, status) = run_audit_program(body, |vm: &mut VM| {
                vm.configure_uninitialized_memory(Some(seed), &[]).unwrap();
            });
            assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
            vm
        };
        let a = run(42);
        let b = run(42);
        assert_eq!(a.get_scalar_silent(2), a.get_scalar_silent(3));
        assert_eq!(a.get_scalar_silent(4), a.get_scalar_silent(5));
        for vid in 2..6 {
            assert_eq!(a.get_scalar_silent(vid), b.get_scalar_silent(vid));
        }
        assert_eq!(a.uninit_reads, b.uninit_reads);
        // one row per (entry map, cell): the copy's reads are the same cells
        assert_eq!(
            a.uninit_reads.iter().map(|r| (&*r.map, r.address)).collect::<Vec<_>>(),
            vec![("$M", 1_300), ("$M", 1_301)]
        );
        assert!(a.uninit_reads.iter().all(|r| r.source == InitialSource::Random));
        let values: Vec<i64> = (0..64).map(|s| run(s).get_scalar_silent(2)).collect();
        assert!(values.iter().any(|v| *v != values[0]), "the seed matters");
    }

    #[test]
    fn uninitialized_memcpy_source_and_preserve_merge_carry_initial_values() {
        let body = vec![
            // $N := havoc; memcpy($N <- $M[1300..1302) at 100); preserve the rest of $M
            Stmt::Havoc { vars: vec![1] },
            Stmt::QuantMemcpyWrite {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                src: 3,
                len: 4,
            },
            Stmt::QuantMemcpyPreserveLt {
                m_ret: 1,
                m_src: 0,
                dst: 2,
            },
            Stmt::QuantMemcpyPreserveGe {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                len: 4,
            },
            load_into(5, 1, 50, 8),
        ];
        let (vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.set_scalar(2, 100, true);
            vm.set_scalar(3, 1_300, true);
            vm.set_scalar(4, 2, true);
            vm.configure_uninitialized_memory(None, &[(0, 1_300, 0x98), (0, 50, 0x77)])
                .unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.memory_maps[1].get(100), 0x98);
        assert_eq!(vm.memory_maps[1].get(101), 0);
        // $N below the written region equals $M: its never-written cell 50
        // reads $M's initial value
        assert_eq!(vm.get_scalar_silent(5), 0x77);
    }

    #[test]
    fn uninitialized_overlay_errors_are_exact() {
        let program_vm = |entry: &dyn Fn(&mut VM) -> Result<(), String>| {
            let mut program = test_program();
            program.var_names = Arc::new(NameTable::from(vec!["$M".to_string(), "$y".to_string()]));
            program.rebuild_runtime_name_index();
            let mut vm = VM::new_no_trace(&program);
            vm.init_memory_map(0, "$M".to_string(), 64, 8);
            vm.memory_maps[0].set(5, 1);
            entry(&mut vm)
        };
        let err = program_vm(&|vm| vm.configure_uninitialized_memory(None, &[(0, 5, 2)]))
            .unwrap_err();
        assert!(err.contains("$M[5], which the inputs initialize (it holds 1)"), "{err}");
        let err = program_vm(&|vm| vm.configure_uninitialized_memory(None, &[(0, 6, 256)]))
            .unwrap_err();
        assert!(err.contains("is not a 8-bit cell value"), "{err}");
        let err = program_vm(&|vm| {
            vm.configure_uninitialized_memory(None, &[(0, 6, 1), (0, 6, 2)])
        })
        .unwrap_err();
        assert!(err.contains("twice, with 1 and 2"), "{err}");
        let err = program_vm(&|vm| vm.configure_uninitialized_memory(None, &[(1, 6, 1)]))
            .unwrap_err();
        assert!(err.contains("$y, which has no memory map at entry"), "{err}");
    }

    /// With initial contents a map's view is wider than its initialized
    /// cells: every replayed cell reads the VM's value (`get`, initial
    /// contents included) and every nonzero initialized VM cell is replayed.
    fn assert_replay_matches_vm_view(
        vm: &VM,
        replayed: &FxHashMap<u32, FxHashMap<i64, ReplayedCell>>,
    ) {
        for (map_idx, map) in vm.memory_maps.iter().enumerate() {
            let cells = replayed.get(&vm.map_owner[map_idx]).expect("every map is declared");
            for (address, cell) in cells {
                assert_eq!(map.get(*address), cell.cell, "map {} cell {}", map.name, address);
            }
            for (address, value) in map.iter_init().filter(|(_, v)| *v != 0) {
                assert_eq!(
                    cells.get(&address).map(|c| c.cell),
                    Some(value),
                    "map {} cell {}",
                    map.name,
                    address
                );
            }
        }
    }

    #[test]
    fn uninitialized_traced_run_records_overlay_cells_in_the_entry_state() {
        let body = vec![load_into(2, 0, 1_300, 8), load_into(3, 0, 1_301, 8)];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |vm: &mut VM| {
            vm.configure_uninitialized_memory(None, &[(0, 1_300, 0x98)]).unwrap();
        });
        assert_eq!(vm.get_scalar_silent(2), 0x98);
        // the overlay cell is an entry cell (N at the entry snapshot); its
        // first read records nothing, nor does the zero-policy cell's
        assert!(cell_records(&records, 0).contains(&(b'N', 0, 1_300, 0x98)));
        assert!(cell_records(&records, 10).is_empty());
        assert!(cell_records(&records, 11).is_empty());
        assert_eq!(vm.mem_undetermined, 0);
        let replayed = replay_memory_records(&records);
        assert_replay_matches_vm_view(&vm, &replayed);
    }

    #[test]
    fn uninitialized_traced_model_memory_overlay_cell_is_determined() {
        let body = vec![load_into(2, 0, 1_300, 16)];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            vm.configure_uninitialized_memory(None, &[(0, 1_300, 2_200)]).unwrap();
            vm.begin_model_semantics(&[]).unwrap();
        });
        assert_eq!(vm.get_scalar_silent(2), 2_200);
        assert!(cell_records(&records, 0).contains(&(b'N', 0, 1_300, 2_200)));
        assert!(cell_records(&records, 10).is_empty());
        assert_eq!(vm.mem_undetermined, 0);
        assert_eq!(vm.entry_cells_fixed, vec![(0, 1_300, 16, 2_200)]);
    }

    #[test]
    fn uninitialized_traced_run_records_a_random_fixed_cell_undetermined() {
        let body = vec![load_into(2, 0, 1_300, 8)];
        let (vm, records) = run_memory_program(body, SemanticsMode::Int, |vm: &mut VM| {
            vm.configure_uninitialized_memory(Some(3), &[]).unwrap();
        });
        let value = vm.get_scalar_silent(2);
        assert_eq!(vm.uninit_reads[0].value, value);
        if value != 0 {
            // not part of the recorded entry state: X
            assert_eq!(cell_records(&records, 10), vec![(b'X', 0, 1_300, value)]);
            assert_eq!(vm.mem_undetermined, 1);
        }
        let replayed = replay_memory_records(&records);
        assert_replay_matches_vm_view(&vm, &replayed);
    }

    #[test]
    fn uninitialized_traced_preserve_merge_carries_overlay_entry_cells() {
        let body = vec![
            Stmt::Havoc { vars: vec![1] },
            Stmt::QuantMemsetWrite {
                m_ret: 1,
                dst: 2,
                len: 3,
                val: 4,
            },
            Stmt::QuantMemsetPreserveLt {
                m_ret: 1,
                m_src: 0,
                dst: 2,
            },
            Stmt::QuantMemsetPreserveGe {
                m_ret: 1,
                m_src: 0,
                dst: 2,
                len: 3,
            },
            load_into(5, 1, 50, 8),
        ];
        let (vm, records) = run_memory_program(body, SemanticsMode::Bv, |vm: &mut VM| {
            vm.set_scalar(2, 100, true);
            vm.set_scalar(3, 4, true);
            vm.set_scalar(4, 0x11, true);
            vm.configure_uninitialized_memory(None, &[(0, 50, 0x77), (0, 1_300, 0x98)])
                .unwrap();
        });
        // $N below the memset region equals $M: its cell 50 reads $M's
        // overlay value, and the trace says so (Y from $M's entry cell)
        assert_eq!(vm.get_scalar_silent(5), 0x77);
        assert_eq!(vm.mem_undetermined, 0);
        let replayed = replay_memory_records(&records);
        assert_eq!(replayed[&1][&50].cell, 0x77);
        assert_eq!(replayed[&1][&1_300].cell, 0x98);
        assert_replay_matches_vm_view(&vm, &replayed);
    }

    #[test]
    fn uninitialized_model_memory_overlay_is_the_models_entry_cell() {
        // X1D's shape: a byte load of the never-written shadow cell reads the
        // model's M[1300] = 2200 (an integer-encoding cell holds any integer)
        let body = vec![load_into(2, 0, 1_300, 8), load_into(3, 0, 1_300, 16)];
        let (vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            install_pointer_bytes(vm);
            vm.configure_uninitialized_memory(None, &[(0, 1_300, 2_200)]).unwrap();
            vm.begin_model_semantics(&[]).unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        assert_eq!(vm.get_scalar_silent(2), 2_200);
        assert_eq!(vm.get_scalar_silent(3), 2_200);
        // the traced re-run's entry_cells overlay carries it
        assert_eq!(vm.entry_cells_fixed, vec![(0, 1_300, 8, 2_200)]);
        assert_eq!(
            vm.uninit_reads
                .iter()
                .map(|r| (r.address, r.value, r.source))
                .collect::<Vec<_>>(),
            vec![(1_300, 2_200, InitialSource::Overlay)]
        );
    }

    #[test]
    fn uninitialized_model_memory_random_bytes_are_typed_at_the_first_load() {
        let body = vec![load_into(2, 0, 1_300, 16), load_into(3, 0, 1_300, 8)];
        let (vm, status) = run_audit_program(body, |vm: &mut VM| {
            vm.set_model_semantics(true, SemanticsMode::Int);
            install_pointer_bytes(vm);
            vm.configure_uninitialized_memory(Some(11), &[]).unwrap();
            vm.begin_model_semantics(&[]).unwrap();
        });
        assert!(matches!(status, ExecutionStatus::Completed), "{:?}", status);
        let bytes: Vec<i64> = vm.uninit_reads.iter().map(|r| r.value).collect();
        assert_eq!(
            vm.uninit_reads.iter().map(|r| r.address).collect::<Vec<_>>(),
            vec![1_300, 1_301]
        );
        assert_eq!(vm.get_scalar_silent(2), bytes[0] | (bytes[1] << 8));
        assert_eq!(vm.get_scalar_silent(3), vm.get_scalar_silent(2));
    }

    #[test]
    fn uninitialized_interpreter_memory_overlay_must_fit_the_element() {
        let mut program = test_program();
        program.var_names = Arc::new(NameTable::from(vec!["$M".to_string(), "$y".to_string()]));
        program.rebuild_runtime_name_index();
        let mut vm = VM::new_no_trace(&program);
        vm.init_memory_map(0, "$M".to_string(), 64, 8);
        let err = vm
            .configure_uninitialized_memory(None, &[(0, 1_300, 2_200)])
            .unwrap_err();
        assert!(err.contains("only model memory"), "{err}");
    }
}
