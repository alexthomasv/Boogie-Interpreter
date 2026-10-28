use crate::opcodes::*;
use num_bigint::{BigInt, Sign};
use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rustc_hash::FxHashMap;
use std::borrow::Cow;

pub(crate) mod fold;
pub(crate) mod inline;

/// An active inlining frame. While lowering an inlined callee's body, its
/// local/param/return names are renamed with `prefix` (e.g. `inline$Q$3$`) so
/// each inline instance gets fresh, collision-free variables. Globals (names
/// not in `locals`) pass through untouched, keeping observable state shared.
pub struct Frame {
    pub prefix: String,
    pub locals: rustc_hash::FxHashSet<String>,
}

/// Intern table: variable name → VarId. Also carries the lowering context's
/// `SemanticsMode` — it is threaded through every `lower_expr`/`lower_stmt`
/// call, so mode-sensitive lowering (big literals, `$idiv`/`$smod`
/// resolution, const-fold semantics) reads it from here.
pub struct InternTable {
    index: NameIndex,
    names: NameTable,
    /// Active inlining frame (None at top level / the non-inlining lowering path).
    frame: Option<Frame>,
    /// Semantics mode the program is being lowered under.
    pub mode: SemanticsMode,
    /// Bound variables of the enclosing bounded quantifiers being lowered,
    /// outermost first (`lower_bounded_forall`).  An identifier naming one
    /// lowers to `Expr::BoundVar(level)`, never to a program variable.
    bound: Vec<String>,
}

impl InternTable {
    pub fn new_with_mode(mode: SemanticsMode) -> Self {
        Self {
            index: NameIndex::default(),
            names: NameTable::new(),
            frame: None,
            mode,
            bound: Vec::new(),
        }
    }

    /// The level of the innermost enclosing bound variable named `name`.
    fn bound_level(&self, name: &str) -> Option<u32> {
        self.bound
            .iter()
            .rposition(|bound| bound == name)
            .map(|level| level as u32)
    }

    /// Intern a variable name, applying the active inlining frame: a name that
    /// is a callee-local under the current frame is renamed with the instance
    /// prefix before interning. Globals (and the top-level path) pass through.
    pub fn intern(&mut self, name: &str) -> VarId {
        let renamed: Option<String> = match &self.frame {
            Some(f) if f.locals.contains(name) => Some(format!("{}{}", f.prefix, name)),
            _ => None,
        };
        match renamed {
            Some(r) => self.intern_raw(&r),
            None => self.intern_raw(name),
        }
    }

    /// Intern a name verbatim, bypassing the active frame (used by the inliner
    /// when it already holds a fully-resolved, prefixed name).
    pub fn intern_raw(&mut self, name: &str) -> VarId {
        if let Some(id) = self.index.lookup(&self.names, name) {
            return id;
        }
        let id = self
            .names
            .try_push(name.into())
            .unwrap_or_else(|error| panic!("cannot intern variable {name:?}: {error}"));
        self.index.insert(&self.names, id);
        id
    }

    /// Apply the active frame's prefix to a block label (a callee's own labels
    /// are renamed per instance). Identity at the top level.
    pub fn apply_label(&self, name: &str) -> String {
        match &self.frame {
            Some(f) => format!("{}{}", f.prefix, name),
            None => name.to_string(),
        }
    }

    /// Install `frame` as the active inlining frame, returning the previous one
    /// so the caller can restore it after lowering the callee body.
    pub fn set_frame(&mut self, frame: Option<Frame>) -> Option<Frame> {
        std::mem::replace(&mut self.frame, frame)
    }

    /// The active frame's prefix (e.g. `inline$$memcpy.i8.cross_product$3$`), or
    /// None at top level. Used to classify a callee's quantified assumes whose
    /// own variable names (M.ret/dst/len) don't carry the proc name pre-inline.
    pub fn frame_prefix(&self) -> Option<&str> {
        self.frame.as_ref().map(|f| f.prefix.as_str())
    }

    pub fn get(&self, name: &str) -> Option<VarId> {
        self.index.lookup(&self.names, name)
    }

    pub fn names(&self) -> &NameTable {
        &self.names
    }

    pub fn len(&self) -> u32 {
        u32::try_from(self.names.len()).expect("NameTable enforces the u32 variable-count limit")
    }

    /// Release the lowering-only hash index before final block assembly.
    pub fn clear_lookup(&mut self) {
        self.index = NameIndex::default();
    }

    pub fn take_lookup(&mut self) -> NameIndex {
        std::mem::take(&mut self.index)
    }

    /// Forget a lowering-only name lookup while retaining its stable name and
    /// `VarId`. Completed inline frames use this in package builds after every
    /// reference has already been lowered to numeric bytecode.
    pub fn remove_lookup(&mut self, id: VarId) -> bool {
        self.index.remove(&self.names, id)
    }

    pub fn take_names(&mut self) -> NameTable {
        std::mem::take(&mut self.names)
    }
}

/// Lower a Python AST program with explicit loop metadata and semantics.
///
/// `loop_metadata`, when provided, maps block names to the loop structure
/// produced by the compile pipeline (see
/// `interpreter/runner.py::_build_loop_metadata`).
/// The mode must be known DURING lowering (not stamped after): big-literal
/// handling, `$idiv`/`$smod` resolution and const-folding are mode-sensitive.
pub fn lower_program_full(
    py: Python<'_>,
    program: &Bound<'_, PyAny>,
    loop_header_live: Option<&Bound<'_, PyDict>>,
    loop_metadata: Option<&Bound<'_, PyDict>>,
    mode: SemanticsMode,
) -> PyResult<CompiledProgram> {
    let mut intern = InternTable::new_with_mode(mode);
    let mut blocks = Vec::new();
    let mut label_to_block: FxHashMap<String, BlockId> = FxHashMap::default();
    let mut mem_maps = Vec::new();

    // Find the implementation declaration with entrypoint
    let declarations = program.getattr("declarations")?;
    let decls: &Bound<'_, PyList> = declarations.downcast()?;

    let mut impl_decl: Option<Bound<'_, PyAny>> = None;

    for decl in decls.iter() {
        let type_name = decl.get_type().name()?.to_string();
        if type_name == "ImplementationDeclaration" {
            let body = decl.getattr("body")?;
            if !body.is_none() {
                impl_decl = Some(decl.clone());
            }
        }
    }

    let impl_d = impl_decl.expect("No ImplementationDeclaration with body found");
    let impl_name: String = impl_d.getattr("name")?.extract()?;
    let mut proc_decl: Option<Bound<'_, PyAny>> = None;
    for decl in decls.iter() {
        let type_name = decl.get_type().name()?.to_string();
        if type_name == "ProcedureDeclaration" {
            let name: String = decl.getattr("name")?.extract()?;
            if name == impl_name {
                proc_decl = Some(decl.clone());
                break;
            }
        }
    }

    // Process global declarations (initialize variables)
    for decl in decls.iter() {
        let type_name = decl.get_type().name()?.to_string();
        match type_name.as_str() {
            "StorageDeclaration" | "VariableDeclaration" => {
                let names = decl.getattr("names")?;
                let names_list: &Bound<'_, PyList> = names.downcast()?;
                let type_obj = decl.getattr("type")?;
                let type_name_inner = type_obj.get_type().name()?.to_string();

                if type_name_inner == "MapType" {
                    assert!(names_list.len() == 1);
                    let name: String = names_list.get_item(0)?.extract()?;
                    let var_id = intern.intern(&name);
                    // Get bit widths
                    let bw = convert_type_to_bitwidth(py, &type_obj)?;
                    mem_maps.push(MemMapInfo {
                        name: name.clone(),
                        var_id,
                        index_bit_width: bw.0,
                        element_bit_width: bw.1,
                    });
                } else {
                    for item in names_list.iter() {
                        let name: String = item.extract()?;
                        intern.intern(&name);
                    }
                }
            }
            "ConstantDeclaration" => {
                let names = decl.getattr("names")?;
                let names_list: &Bound<'_, PyList> = names.downcast()?;
                for item in names_list.iter() {
                    let name: String = item.extract()?;
                    intern.intern(&name);
                }
            }
            _ => {}
        }
    }

    // Process local declarations from implementation body
    let body = impl_d.getattr("body")?;
    let locals = body.getattr("locals")?;
    let locals_list: &Bound<'_, PyList> = locals.downcast()?;
    for local_decl in locals_list.iter() {
        let type_name = local_decl.get_type().name()?.to_string();
        if type_name == "StorageDeclaration" || type_name == "VariableDeclaration" {
            let names = local_decl.getattr("names")?;
            let names_list: &Bound<'_, PyList> = names.downcast()?;
            let type_obj = local_decl.getattr("type")?;
            let type_name_inner = type_obj.get_type().name()?.to_string();

            if type_name_inner == "MapType" {
                assert!(names_list.len() == 1);
                let name: String = names_list.get_item(0)?.extract()?;
                let var_id = intern.intern(&name);
                let bw = convert_type_to_bitwidth(py, &type_obj)?;
                mem_maps.push(MemMapInfo {
                    name: name.clone(),
                    var_id,
                    index_bit_width: bw.0,
                    element_bit_width: bw.1,
                });
            } else {
                for item in names_list.iter() {
                    let name: String = item.extract()?;
                    intern.intern(&name);
                }
            }
        }
    }

    // Process procedure parameters
    if let Some(ref pd) = proc_decl {
        let params = pd.getattr("parameters")?;
        let params_list: &Bound<'_, PyList> = params.downcast()?;
        for param in params_list.iter() {
            let names = param.getattr("names")?;
            let names_list: &Bound<'_, PyList> = names.downcast()?;
            for item in names_list.iter() {
                let name: String = item.extract()?;
                intern.intern(&name);
            }
        }
    }

    let entry_preconditions = if let Some(ref pd) = proc_decl {
        lower_entry_preconditions(py, pd, &mut intern)?
    } else {
        Vec::new()
    };

    // First pass: build label → BlockId mapping
    let body_blocks = body.getattr("blocks")?;
    let body_blocks_list: &Bound<'_, PyList> = body_blocks.downcast()?;
    for (i, block) in body_blocks_list.iter().enumerate() {
        let name: String = block.getattr("name")?.extract()?;
        label_to_block.insert(name, i as BlockId);
    }

    // Second pass: lower blocks
    // PC 0 is reserved as virtual entry (no statement), matching Python's
    // initialize_code_metadata() in interpreter/utils/program.py.
    let mut pc: u32 = 1;
    for block_obj in body_blocks_list.iter() {
        let name: String = block_obj.getattr("name")?.extract()?;
        let block_id = blocks.len() as BlockId;
        let start_pc = pc;

        let stmts = block_obj.getattr("statements")?;
        let stmts_list: &Bound<'_, PyList> = stmts.downcast()?;
        let n = stmts_list.len();

        let mut body_stmts = Vec::with_capacity(n.saturating_sub(1));
        let mut terminator = Stmt::Return;
        let mut assume_cond = None;

        for (i, stmt) in stmts_list.iter().enumerate() {
            let lowered = lower_stmt(py, &stmt, &mut intern, &label_to_block)?;
            if i < n - 1 {
                body_stmts.push(lowered);
                pc += 1;
            } else {
                terminator = lowered;
                // Terminator also occupies a PC slot (matching Python's initialize_code_metadata)
                pc += 1;
            }
        }

        // Extract assume condition (first non-trivial assume)
        // Look at the first body statements for the branch condition
        for stmt in &body_stmts {
            match stmt {
                Stmt::Assert { .. } => continue, // skip hhoudini asserts
                Stmt::Assume { expr } => {
                    assume_cond = Some(expr.clone());
                    break;
                }
                Stmt::AssumeTrue | Stmt::VerifierAssume { .. } => continue,
                _ => break,
            }
        }

        blocks.push(Block {
            name,
            id: block_id,
            body: body_stmts,
            terminator,
            start_pc,
            assume_cond,
        });
    }

    // Cross-check: verify our label_to_pc matches Python's initialize_code_metadata.
    // This ensures the Rust interpreter records traces at the same PCs the verifier expects.
    {
        let py_program_mod = py.import_bound("interpreter.utils.program")?;
        let py_result = py_program_mod.call_method1("initialize_code_metadata", (&impl_d,))?;
        let py_tuple: &Bound<'_, PyTuple> = py_result.downcast()?;
        let py_label_to_pc = py_tuple.get_item(1)?;
        for (idx, block) in blocks.iter().enumerate() {
            // Duplicate labels are legal in some generated SV-COMP/LEMUR
            // packages. Python's label maps keep the last block for a label,
            // so only validate the canonical block that branches can reach.
            if label_to_block.get(&block.name).copied() != Some(idx as BlockId) {
                continue;
            }
            let py_pc_obj = py_label_to_pc.call_method1("__getitem__", (&block.name,))?;
            let py_pc: u32 = py_pc_obj.extract()?;
            assert_eq!(
                block.start_pc, py_pc,
                "PC mismatch for block {}: Rust start_pc={} vs Python label_to_pc={}",
                block.name, block.start_pc, py_pc
            );
        }
    }

    // Post-pass: resolve $CurrAddr alloc_size_var by scanning Python AST
    // For each HavocCurrAddr, look at the block's statements at offset+3 and offset+5
    // to find the `$n` variable.
    for (block_index, block_obj) in body_blocks_list.iter().enumerate() {
        let name: String = block_obj.getattr("name")?.extract()?;
        let block_id = label_to_block[&name];
        if block_id as usize != block_index {
            continue;
        }
        let stmts = block_obj.getattr("statements")?;
        let stmts_list: &Bound<'_, PyList> = stmts.downcast()?;

        // Find HavocCurrAddr positions in our compiled block
        let block = &blocks[block_id as usize];
        let mut patches: Vec<(usize, VarId)> = Vec::new();

        // Map compiled stmt index -> Python stmt index.
        // HavocCurrAddr in compiled code corresponds to a HavocStatement in Python AST.
        // We need to find which Python stmt index each HavocCurrAddr came from.
        let mut py_havoc_indices: Vec<usize> = Vec::new();
        for py_idx in 0..stmts_list.len() {
            let py_stmt = stmts_list.get_item(py_idx)?;
            let stmt_type = py_stmt.get_type().name()?.to_string();
            if stmt_type == "HavocStatement" {
                let idents = py_stmt.getattr("identifiers")?;
                let idents_list: &Bound<'_, PyList> = idents.downcast()?;
                for ident in idents_list.iter() {
                    let ident_name: String = ident.getattr("name")?.extract()?;
                    if ident_name == "$CurrAddr" || ident_name == "$CurrAddr.shadow" {
                        py_havoc_indices.push(py_idx);
                        break;
                    }
                }
            }
        }

        let mut havoc_count = 0usize;
        for (i, stmt) in block.body.iter().enumerate() {
            if let Stmt::HavocCurrAddr {
                alloc_size_var,
                var_id,
            } = stmt
            {
                if *alloc_size_var == u32::MAX {
                    let havoc_var_name = intern.names[*var_id as usize].to_string();
                    // Find alloc size var by scanning forward from havoc in Python AST
                    let py_idx = if havoc_count < py_havoc_indices.len() {
                        py_havoc_indices[havoc_count]
                    } else {
                        0
                    };

                    let utils = py.import_bound("interpreter.utils.program")?;
                    let mut size_var_id: Option<VarId> = None;

                    // Scan forward for AssumeStatements referencing this havoc var
                    for j in (py_idx + 1)..stmts_list.len() {
                        let py_stmt = stmts_list.get_item(j)?;
                        let stmt_type = py_stmt.get_type().name()?.to_string();
                        if stmt_type == "AssumeStatement" {
                            let expr_str = py_stmt.getattr("expression")?.str()?.to_string();
                            if expr_str.contains(havoc_var_name.as_str()) {
                                let expr = py_stmt.getattr("expression")?;
                                let vars_set =
                                    utils.call_method1("extract_boogie_variables", (&expr,))?;
                                let vars: Vec<Bound<'_, PyAny>> =
                                    vars_set.iter()?.collect::<PyResult<Vec<_>>>()?;
                                for v in &vars {
                                    let vname: String = v.getattr("name")?.extract::<String>()?;
                                    if vname.contains("$n") {
                                        size_var_id = Some(intern.intern(&vname));
                                        break;
                                    }
                                }
                                if size_var_id.is_some() {
                                    break;
                                }
                            }
                        } else if stmt_type != "HavocStatement" && stmt_type != "AssumeStatement" {
                            break;
                        }
                    }

                    if let Some(svid) = size_var_id {
                        patches.push((i, svid));
                    }
                }
                havoc_count += 1;
            }
        }

        // Apply patches
        let block_mut = &mut blocks[block_id as usize];
        for (i, svid) in patches {
            if let Stmt::HavocCurrAddr { alloc_size_var, .. } = &mut block_mut.body[i] {
                *alloc_size_var = svid;
            }
        }
    }

    let curr_addr_id = intern.get("$CurrAddr");
    let curr_addr_shadow_id = intern.get("$CurrAddr.shadow");
    let m0_id = intern.get("$M.0");
    let m0_shadow_id = intern.get("$M.0.shadow");

    // Build loop_header_live_vars from Python dict and fill LoopHeaderSnap stmts
    let mut lh_live: FxHashMap<BlockId, Vec<VarId>> = FxHashMap::default();
    if let Some(lh_dict) = loop_header_live {
        for (key, val) in lh_dict.iter() {
            let block_name: String = key.extract()?;
            let var_names: Vec<String> = val.extract()?;
            if let Some(&bid) = label_to_block.get(&block_name) {
                let var_ids: Vec<VarId> = var_names.iter().filter_map(|n| intern.get(n)).collect();
                if !var_ids.is_empty() {
                    lh_live.insert(bid, var_ids);
                }
            }
        }
        // Patch LoopHeaderSnap statements with their live_vars
        for (bid, vars) in &lh_live {
            let block = &mut blocks[*bid as usize];
            for stmt in block.body.iter_mut() {
                if let Stmt::LoopHeaderSnap { live_vars } = stmt {
                    *live_vars = vars.clone();
                    break;
                }
            }
            // Also check terminator
            if let Stmt::LoopHeaderSnap { live_vars } = &mut block.terminator {
                *live_vars = vars.clone();
            }
        }
    }

    // Build parallel loop metadata arrays indexed by BlockId.  When
    // metadata isn't supplied (e.g. tests), leave everything "no loop"
    // — the tracer emits iter_id=0 for every write which is safe.
    let n_blocks = blocks.len();
    let mut is_loop_header = vec![false; n_blocks];
    let mut block_innermost_header: Vec<Option<BlockId>> = vec![None; n_blocks];
    let mut loop_parent_header: Vec<Option<BlockId>> = vec![None; n_blocks];

    if let Some(meta) = loop_metadata {
        // is_loop_header
        if let Some(hdrs) = meta.get_item("is_loop_header")? {
            let names: Vec<String> = hdrs.extract()?;
            for name in names {
                if let Some(&bid) = label_to_block.get(&name) {
                    is_loop_header[bid as usize] = true;
                }
            }
        }
        // block_innermost_header: block_name -> header_name
        if let Some(bh) = meta.get_item("block_innermost_header")? {
            let d: &Bound<'_, PyDict> = bh.downcast()?;
            for (k, v) in d.iter() {
                let block_name: String = k.extract()?;
                let header_name: String = v.extract()?;
                if let (Some(&bid), Some(&hid)) = (
                    label_to_block.get(&block_name),
                    label_to_block.get(&header_name),
                ) {
                    block_innermost_header[bid as usize] = Some(hid);
                }
            }
        }
        // loop_parent_header: inner_header -> outer_header
        if let Some(lp) = meta.get_item("loop_parent_header")? {
            let d: &Bound<'_, PyDict> = lp.downcast()?;
            for (k, v) in d.iter() {
                let inner_name: String = k.extract()?;
                let outer_name: String = v.extract()?;
                if let (Some(&inner_bid), Some(&outer_bid)) = (
                    label_to_block.get(&inner_name),
                    label_to_block.get(&outer_name),
                ) {
                    loop_parent_header[inner_bid as usize] = Some(outer_bid);
                }
            }
        }
    }

    // Post-inline ConstantFoldPass equivalent for the direct lowering path
    // (the inline path folds interleaved in flush_block). Fold semantics
    // match vm::eval exactly PER MODE, so results and traces are unchanged.
    for block in blocks.iter_mut() {
        for stmt in block.body.iter_mut() {
            fold::fold_stmt(stmt, mode);
        }
        if let Some(cond) = block.assume_cond.as_mut() {
            fold::fold_in_place(cond, mode);
        }
    }
    normalize_is_external_assumes(&mut blocks);

    let num_vars = intern.len();
    let name_index = intern.take_lookup();
    let var_names = std::sync::Arc::new(intern.take_names());

    Ok(CompiledProgram {
        blocks,
        label_to_block,
        var_names,
        name_index,
        entry_block: 0,
        entry_preconditions,
        mem_maps,
        num_vars,
        curr_addr_id,
        curr_addr_shadow_id,
        m0_id,
        m0_shadow_id,
        loop_header_live_vars: lh_live,
        is_loop_header,
        block_innermost_header,
        loop_parent_header,
        static_scalars: Vec::new(),
        mode,
    })
}

/// True if `expr` mentions `$isExternal` anywhere in its tree.
pub(crate) fn expr_contains_is_external(expr: &Expr) -> bool {
    match expr {
        Expr::IsExternal => true,
        Expr::Var(_) | Expr::Const(_) | Expr::ConstBig(_) | Expr::Bool(_) | Expr::BoundVar(_) => {
            false
        }
        Expr::ForallRange { lo, hi, body, .. } => {
            expr_contains_is_external(lo)
                || expr_contains_is_external(hi)
                || expr_contains_is_external(body)
        }
        Expr::BinOp { lhs, rhs, .. } => {
            expr_contains_is_external(lhs) || expr_contains_is_external(rhs)
        }
        Expr::Builtin { args, .. } => args.iter().any(expr_contains_is_external),
        Expr::Store {
            map, index, value, ..
        } => {
            expr_contains_is_external(map)
                || expr_contains_is_external(index)
                || expr_contains_is_external(value)
        }
        Expr::Load { map, index, .. } => {
            expr_contains_is_external(map) || expr_contains_is_external(index)
        }
        Expr::IfThenElse { cond, then_, else_ } => {
            expr_contains_is_external(cond)
                || expr_contains_is_external(then_)
                || expr_contains_is_external(else_)
        }
        Expr::Not(inner) => expr_contains_is_external(inner),
    }
}

/// Rewrite `assume e` to an unevaluated `VerifierAssume` when `e` mentions
/// `$isExternal`.
///
/// `$isExternal` is a verifier-only hint; concrete execution never enforces
/// such assumes (the VM used to detect them with a per-execution tree walk),
/// and cannot evaluate them, so a `check_verifier_assumes` run ends at one.
/// Normalizing once here keeps the exact skip semantics while removing the
/// walk from the hot path. Also applied in `load_compiled` so `.swcp`
/// packages serialized before this pass stay correct.
pub(crate) fn normalize_is_external_assumes(blocks: &mut [Block]) {
    fn normalize_stmts(stmts: &mut [Stmt]) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::Assume { expr } => {
                    if expr_contains_is_external(expr) {
                        *stmt = Stmt::VerifierAssume { expr: None };
                    }
                }
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    normalize_stmts(then_body);
                    normalize_stmts(else_body);
                }
                Stmt::While { body, .. } => normalize_stmts(body),
                _ => {}
            }
        }
    }
    for block in blocks.iter_mut() {
        normalize_stmts(&mut block.body);
    }
}

/// Assume attributes whose condition the verifier relies on but concrete
/// execution does not enforce (see `Stmt::VerifierAssume`).
pub(crate) const VERIFIER_ONLY_ASSUME_ATTRIBUTES: [&str; 3] =
    ["loop_invariant", "hhoudini", "external_in"];

/// Lower a verifier-only assume's condition, or `None` when the VM cannot
/// evaluate it.  Lowering panics on constructs it does not model (an unknown
/// function, say); such an assume was never lowered before, so its failure
/// must not fail the program's lowering: the condition is just unevaluated.
fn lower_verifier_condition(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> Option<Expr> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lower_expr(py, expr, intern)
    })) {
        Ok(Ok(lowered)) => Some(lowered),
        _ => None,
    }
}

/// Lower a Python statement to a Rust Stmt.
fn lower_stmt(
    py: Python<'_>,
    stmt: &Bound<'_, PyAny>,
    intern: &mut InternTable,
    label_map: &FxHashMap<String, BlockId>,
) -> PyResult<Stmt> {
    let type_name = stmt.get_type().name()?.to_string();

    match type_name.as_str() {
        "AssignStatement" => {
            let lhs_list = stmt.getattr("lhs")?;
            let rhs_list = stmt.getattr("rhs")?;
            let lhs_py: &Bound<'_, PyList> = lhs_list.downcast()?;
            let rhs_py: &Bound<'_, PyList> = rhs_list.downcast()?;

            if lhs_py.len() == 1 {
                let lhs_name: String = lhs_py.get_item(0)?.getattr("name")?.extract()?;
                let lhs_id = intern.intern(&lhs_name);
                let rhs_expr = lower_expr(py, &rhs_py.get_item(0)?, intern)?;
                Ok(Stmt::Assign1 {
                    lhs: lhs_id,
                    rhs: rhs_expr,
                })
            } else {
                let lhs: Vec<VarId> = lhs_py
                    .iter()
                    .map(|item| {
                        let name: String = item.getattr("name").unwrap().extract().unwrap();
                        intern.intern(&name)
                    })
                    .collect();
                let rhs: Vec<Expr> = rhs_py
                    .iter()
                    .map(|item| lower_expr(py, &item, intern).unwrap())
                    .collect();
                Ok(Stmt::AssignN { lhs, rhs })
            }
        }
        "AssertStatement" => {
            let expr = stmt.getattr("expression")?;
            let lowered = lower_expr(py, &expr, intern)?;
            Ok(Stmt::Assert { expr: lowered })
        }
        "AssumeStatement" => {
            let expr = stmt.getattr("expression")?;
            let expr_type = expr.get_type().name()?.to_string();

            // Check for assume true (may be loop_header)
            if expr_type == "BooleanLiteral" {
                let val: bool = expr.getattr("value")?.extract()?;
                if val {
                    // Check for loop_header attribute → LoopHeaderSnap
                    let has_lh: bool = stmt
                        .call_method1("has_attribute", ("loop_header",))?
                        .extract()?;
                    if has_lh {
                        return Ok(Stmt::LoopHeaderSnap {
                            live_vars: Vec::new(),
                        });
                    }
                    return Ok(Stmt::AssumeTrue);
                }
            }

            // These assumptions constrain symbolic verification, while
            // concrete execution supplies ordinary host addresses and loop
            // states, so the VM does not enforce them.  They lower to
            // `VerifierAssume` with the condition when it lowers (a
            // `check_verifier_assumes` run evaluates it), else without one.
            for attr in VERIFIER_ONLY_ASSUME_ATTRIBUTES.iter() {
                let has: bool = stmt.call_method1("has_attribute", (*attr,))?.extract()?;
                if has {
                    let lowered = if expr_type == "QuantifiedExpression" {
                        None
                    } else {
                        lower_verifier_condition(py, &expr, intern)
                    };
                    return Ok(Stmt::VerifierAssume { expr: lowered });
                }
            }

            // Check for quantified expression (memset/memcpy)
            if expr_type == "QuantifiedExpression" {
                return lower_quantified_assume(py, &expr, intern);
            }

            let lowered = lower_expr(py, &expr, intern)?;
            Ok(Stmt::Assume { expr: lowered })
        }
        "HavocStatement" => {
            let idents = stmt.getattr("identifiers")?;
            let idents_list: &Bound<'_, PyList> = idents.downcast()?;
            let mut vars = Vec::new();
            let mut curr_addr_var: Option<(String, VarId)> = None;
            for ident in idents_list.iter() {
                let name: String = ident.getattr("name")?.extract()?;
                let var_id = intern.intern(&name);
                if name == "$CurrAddr" || name == "$CurrAddr.shadow" {
                    curr_addr_var = Some((name, var_id));
                }
                vars.push(var_id);
            }
            if curr_addr_var.is_some() {
                // $CurrAddr havoc — store as placeholder; alloc_size_var filled in post-pass
                Ok(Stmt::HavocCurrAddr {
                    var_id: curr_addr_var.unwrap().1,
                    alloc_size_var: u32::MAX, // sentinel, filled in by post-pass
                })
            } else {
                Ok(Stmt::Havoc { vars })
            }
        }
        "GotoStatement" => {
            let idents = stmt.getattr("identifiers")?;
            let idents_list: &Bound<'_, PyList> = idents.downcast()?;
            let targets: Vec<BlockId> = idents_list
                .iter()
                .map(|ident| {
                    let name: String = ident.getattr("name").unwrap().extract().unwrap();
                    *label_map
                        .get(&name)
                        .unwrap_or_else(|| panic!("Unknown label: {}", name))
                })
                .collect();
            Ok(Stmt::Goto { targets })
        }
        "ReturnStatement" => Ok(Stmt::Return),
        "CallStatement" => lower_call(py, stmt, intern),
        "IfStatement" => lower_if(py, stmt, intern, label_map),
        "WhileStatement" => lower_while(py, stmt, intern, label_map),
        _ => panic!("Unknown statement type: {}", type_name),
    }
}

/// Lower a Python ``WhileStatement`` to ``Stmt::While``.
///
/// Used for nested while-statements that survive desugar (top-level
/// while-blocks are still goto-desugared by `desugar_while_statements`).
/// Body must contain only non-terminator stmts.
fn lower_while(
    py: Python<'_>,
    stmt: &Bound<'_, PyAny>,
    intern: &mut InternTable,
    label_map: &FxHashMap<String, BlockId>,
) -> PyResult<Stmt> {
    let cond_py = stmt.getattr("condition")?;
    let cond = lower_expr(py, &cond_py, intern)?;

    // ``WhileStatement.blocks`` is a Python list[Block]; each block has
    // a ``statements`` field. Concatenate all body stmts.
    let blocks_attr = stmt.getattr("blocks")?;
    let blocks_py: &Bound<'_, PyList> = blocks_attr.downcast()?;
    let mut body: Vec<Stmt> = Vec::new();
    for blk in blocks_py.iter() {
        let stmts_attr = blk.getattr("statements")?;
        let stmts_py: &Bound<'_, PyList> = stmts_attr.downcast()?;
        for s in stmts_py.iter() {
            body.push(lower_stmt(py, &s, intern, label_map)?);
        }
    }

    debug_assert!(
        body.iter()
            .all(|s| !matches!(s, Stmt::Goto { .. } | Stmt::Return)),
        "Stmt::While body must not contain Goto/Return"
    );

    Ok(Stmt::While { cond, body })
}

/// Lower one then/else body item. The diffprod-reified `IfStatement` shape has
/// `.blocks` = a flat list of Statements; the shadowing-constructed shape (e.g.
/// `$$alloc.cross_product`) wraps the body in a single `Block`. Handle both:
/// a `Block` item is unwrapped to its statements. (Boogie desugars the latter
/// during inlining, so the post-inline lowering path never hits it — but the
/// native inliner works on the un-inlined program, which still has it.)
fn lower_body_item(
    py: Python<'_>,
    item: &Bound<'_, PyAny>,
    intern: &mut InternTable,
    label_map: &FxHashMap<String, BlockId>,
    out: &mut Vec<Stmt>,
) -> PyResult<()> {
    if item.get_type().name()? == "Block" {
        let stmts = item.getattr("statements")?;
        let stmts: &Bound<'_, PyList> = stmts.downcast()?;
        for s in stmts.iter() {
            out.push(lower_stmt(py, &s, intern, label_map)?);
        }
    } else {
        out.push(lower_stmt(py, item, intern, label_map)?);
    }
    Ok(())
}

/// Lower a Python `IfStatement` to `Stmt::If`.
///
/// The Boogie parser produces:
///   - `condition`: Expression
///   - `blocks`: list[Statement]  (the THEN body — flat stmt list)
///   - `else_`: None | IfStatement (else-if chain) | list[Statement]
///
/// Body vectors must contain only non-terminator stmts (no Goto/Return);
/// `bpl_emit::_emit_structured_if` honors this. We assert it here so a
/// broken caller fails loudly instead of producing silently-wrong code.
fn lower_if(
    py: Python<'_>,
    stmt: &Bound<'_, PyAny>,
    intern: &mut InternTable,
    label_map: &FxHashMap<String, BlockId>,
) -> PyResult<Stmt> {
    let cond_py = stmt.getattr("condition")?;
    let cond = lower_expr(py, &cond_py, intern)?;

    let then_attr = stmt.getattr("blocks")?;
    let then_py: &Bound<'_, PyList> = then_attr.downcast()?;
    let mut then_body: Vec<Stmt> = Vec::with_capacity(then_py.len());
    for item in then_py.iter() {
        lower_body_item(py, &item, intern, label_map, &mut then_body)?;
    }

    let else_attr = stmt.getattr("else_")?;
    let else_body: Vec<Stmt> = if else_attr.is_none() {
        Vec::new()
    } else {
        let else_type = else_attr.get_type().name()?.to_string();
        if else_type == "IfStatement" {
            // else-if chain: lower the inner IfStatement as a single
            // nested Stmt::If — execute_stmt recurses.
            vec![lower_stmt(py, &else_attr, intern, label_map)?]
        } else {
            let else_py: &Bound<'_, PyList> = else_attr.downcast()?;
            let mut acc: Vec<Stmt> = Vec::with_capacity(else_py.len());
            for item in else_py.iter() {
                lower_body_item(py, &item, intern, label_map, &mut acc)?;
            }
            acc
        }
    };

    debug_assert!(
        then_body
            .iter()
            .all(|s| !matches!(s, Stmt::Goto { .. } | Stmt::Return)),
        "Stmt::If then_body must not contain Goto/Return"
    );
    debug_assert!(
        else_body
            .iter()
            .all(|s| !matches!(s, Stmt::Goto { .. } | Stmt::Return)),
        "Stmt::If else_body must not contain Goto/Return"
    );

    Ok(Stmt::If {
        cond,
        then_body,
        else_body,
    })
}

/// Lower a call statement.
fn lower_call(py: Python<'_>, stmt: &Bound<'_, PyAny>, intern: &mut InternTable) -> PyResult<Stmt> {
    let proc = stmt.getattr("procedure")?;
    let proc_name: String = proc.getattr("name")?.extract()?;

    // Printf calls get their own statement so the VM can execute them
    if is_printf_call(&proc_name) {
        let args = lower_call_args(py, stmt, intern)?;
        return Ok(Stmt::CallPrintf { args });
    }

    // __VERIFIER_nondet_* / __SMACK_nondet_* are ignored only when they do
    // not assign a result. Otherwise the VM must consume the input int_seq
    // schedule so generated havoc paths replay in native mode.
    if is_nondet_call(&proc_name) {
        let assignments = lower_call_assignments(stmt, intern)?;
        if assignments.is_empty() {
            return Ok(Stmt::CallIgnored);
        }
        return Ok(Stmt::CallNondet { assignments });
    }

    // Check ignore patterns (simplified — match the Python regex patterns)
    if is_ignored_call(&proc_name) {
        return Ok(Stmt::CallIgnored);
    }

    if proc_name == "putc.cross_product" {
        return Ok(Stmt::CallIgnored);
    }

    // HACL* memzero — safe to ignore in concrete execution
    if proc_name.contains("Lib_Memzero0_memzero") {
        return Ok(Stmt::CallIgnored);
    }

    // $free — safe to ignore in concrete execution
    if proc_name == "$free" {
        return Ok(Stmt::CallIgnored);
    }

    // External library calls that can't be interpreted concretely.
    // Treating as no-ops lets the scaffolding code around them execute.
    if proc_name == "memset.cross_product"
        || proc_name == "mbedtls_aesni_has_support.cross_product"
        || proc_name == "generic_chacha.cross_product"
        || proc_name == "SHA256_Transform.cross_product"
        || proc_name == "br_i31_decode_mod.cross_product"
        || proc_name.starts_with("CRYPTO_")
        || proc_name.starts_with("EVP_")
        || proc_name.starts_with("EC_KEY_")
        || proc_name.starts_with("ECDSA_")
        || proc_name.starts_with("RSA_")
        || proc_name.starts_with("BN_")
        || proc_name.starts_with("i2d_")
        || proc_name.starts_with("OSSL_")
        || proc_name.starts_with("mbedtls_")
        || proc_name.starts_with("br_i31_")
        || proc_name.starts_with("br_i15_")
        || proc_name.starts_with("br_ecdsa_")
        || proc_name.starts_with("br_hmac_")
        || proc_name.starts_with("br_sha")
        || proc_name.starts_with("llvm.bswap")
    {
        return Ok(Stmt::CallIgnored);
    }

    if proc_name == "time.cross_product" {
        let args = lower_call_args(py, stmt, intern)?;
        let assignments = lower_call_assignments(stmt, intern)?;
        return Ok(Stmt::CallTime { assignments, args });
    }

    if proc_name == "write.cross_product" {
        let args = lower_call_args(py, stmt, intern)?;
        let assignments = lower_call_assignments(stmt, intern)?;
        return Ok(Stmt::CallWrite { assignments, args });
    }

    if proc_name == "read.cross_product" {
        let args = lower_call_args(py, stmt, intern)?;
        return Ok(Stmt::CallRead { args });
    }

    if is_memtransfer_call(&proc_name) {
        let args = lower_call_args(py, stmt, intern)?;
        return Ok(Stmt::CallMemmove { args });
    }

    // Unknown procedure (e.g. user-defined helper from a multi-function
    // C source like Codeflaws). Treat as a non-deterministic call:
    // the assignments (if any) become havoc-equivalent. This matches
    // Boogie's stub-procedure semantics — calls to declarations
    // without bodies are non-deterministic. Previously this branch
    // panicked, which killed the Rust thread mid-benchmark.
    let assignments = lower_call_assignments(stmt, intern)?;
    if assignments.is_empty() {
        Ok(Stmt::CallIgnored)
    } else {
        Ok(Stmt::CallNondet { assignments })
    }
}

fn lower_call_args(
    py: Python<'_>,
    stmt: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Vec<Expr>> {
    let args = stmt.getattr("arguments")?;
    let args_list: &Bound<'_, PyList> = args.downcast()?;
    let mut result = Vec::new();
    for arg in args_list.iter() {
        result.push(lower_expr(py, &arg, intern)?);
    }
    Ok(result)
}

fn lower_call_assignments(
    stmt: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Vec<VarId>> {
    let assigns = stmt.getattr("assignments")?;
    let assigns_list: &Bound<'_, PyList> = assigns.downcast()?;
    let mut result = Vec::new();
    for a in assigns_list.iter() {
        let name: String = a.getattr("name")?.extract()?;
        result.push(intern.intern(&name));
    }
    Ok(result)
}

/// Check if a call is a printf call (matches Python's RE_PRINTF).
fn is_printf_call(name: &str) -> bool {
    name.starts_with("printf.ref") || name == "printf"
}

/// Check if a call should be ignored (matches Python's CALL_IGNORE_FN_PATTERNS).
fn is_ignored_call(name: &str) -> bool {
    // boogie_si_record_*
    if name.starts_with("boogie_si_record_") {
        return true;
    }
    // $initialize.cross_product
    if name == "$initialize.cross_product" {
        return true;
    }
    // $alloc
    if name == "$alloc" {
        return true;
    }
    // corral_atomic_begin/end
    if name.starts_with("corral_atomic_") {
        return true;
    }
    // printf.* — handled by is_printf_call / CallPrintf, not ignored
    // __SMACK_value*
    if name.starts_with("__SMACK_value") || name.starts_with("__SMACK_values") {
        return true;
    }
    // llvm.lifetime.*
    if name.contains("llvm.lifetime.") {
        return true;
    }
    // llvm.stacksave / llvm.stackrestore
    if name.contains("llvm.stacksave") || name.contains("llvm.stackrestore") {
        return true;
    }
    false
}

fn is_nondet_call(name: &str) -> bool {
    name.starts_with("__VERIFIER_nondet_")
        || name == "__SMACK_nondet"
        || name.starts_with("__SMACK_nondet_")
}

fn is_memtransfer_call(name: &str) -> bool {
    name.starts_with("llvm.memmove.") || name.starts_with("llvm.memcpy.")
}

/// Lower a quantified assume: a memset/memcpy contract by its pattern, any
/// other by `lower_bounded_forall`.  A quantified assume of neither shape
/// stops the lowering (panic), naming the part of the shape it lacks.
fn lower_quantified_assume(
    py: Python<'_>,
    q_expr: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Stmt> {
    let expression = q_expr.getattr("expression")?;

    // Get all boogie variables in the expression
    let utils = py.import_bound("interpreter.utils.program")?;
    let boogie_vars_set = utils.call_method1("extract_boogie_variables", (&expression,))?;
    let boogie_vars: Vec<Bound<'_, PyAny>> =
        boogie_vars_set.iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut names: Vec<String> = Vec::with_capacity(boogie_vars.len());
    for v in &boogie_vars {
        names.push(v.getattr("name")?.extract::<String>()?);
    }

    // Classify by the inlining frame prefix too: pre-inline, a callee's own
    // quantifier vars (M.ret/dst/len) don't carry "memset"/"memcpy" — only the
    // enclosing proc name does (e.g. inline$$memcpy.i8.cross_product$N$).
    let frame_pfx: String = intern.frame_prefix().unwrap_or("").to_string();
    let is_memset = frame_pfx.contains("memset") || names.iter().any(|n| n.contains("memset"));
    let is_memcpy = frame_pfx.contains("memcpy") || names.iter().any(|n| n.contains("memcpy"));

    if is_memset || is_memcpy {
        let op: String = expression.getattr("op")?.extract()?;
        // Classify by checking variable name suffixes (interned in the
        // extraction order, as always).
        let var_names: Vec<(String, VarId)> = names
            .into_iter()
            .map(|name| {
                let var_id = intern.intern(&name);
                (name, var_id)
            })
            .collect();
        if is_memset {
            lower_memset_assume(&expression, &op, &var_names, q_expr)
        } else {
            lower_memcpy_assume(&expression, &op, &var_names)
        }
    } else {
        match lower_bounded_forall(py, q_expr, intern)? {
            Ok(expr) => Ok(Stmt::Assume { expr }),
            Err(reason) => {
                let shown: String = q_expr
                    .str()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "?".to_string());
                let shown: String = shown.chars().take(400).collect();
                panic!(
                    "Unknown quantified assume pattern: {reason}. The native interpreter \
                     executes a quantified assume only as a memset/memcpy contract or as a \
                     bounded `forall k: int :: lo <= k && k < hi ==> body` (one int bound \
                     variable, a guard of one lower and one upper bound whose other sides \
                     do not mention it, a quantifier-free body). Condition: {shown}"
                )
            }
        }
    }
}

/// One side of a bounded quantifier's range, normalized to the half-open
/// `[lo, hi)`.
enum RangeBound {
    Lower(Expr),
    Upper(Expr),
}

/// Lower the condition of a bounded universal assume,
/// `forall k: int :: G ==> body`, to `Expr::ForallRange`.
///
/// `G` is the conjunction (`&&`, any nesting) of exactly one lower and one
/// upper bound on the bare bound variable: `lo <= k` / `k >= lo` (or strict,
/// `lo < k` / `k > lo`, lowered as `lo + 1 <= k`) and `k < hi` / `hi > k`
/// (or inclusive, `k <= hi` / `hi >= k`, lowered as `k < hi + 1`).  The other
/// side of each bound must not mention `k`; it is evaluated in the state at
/// the assume.  `body` is quantifier-free (`lower_expr_impl` stops at a
/// nested quantifier).  For every `k` outside `[lo, hi)` the guard is false,
/// so the implication holds there; inside it the guard is true, so the
/// condition holds iff `body` holds at every `k` in `[lo, hi)`.
///
/// `Ok(Err(reason))` when the condition does not have this shape.
fn lower_bounded_forall(
    py: Python<'_>,
    q_expr: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Result<Expr, String>> {
    let quantifier: String = q_expr.getattr("quantifier")?.str()?.to_string();
    if quantifier != "forall" {
        return Ok(Err(format!("the quantifier is `{quantifier}`, not `forall`")));
    }
    let type_arguments = q_expr.getattr("type_arguments")?;
    if !type_arguments.is_none() && type_arguments.len()? != 0 {
        return Ok(Err("the quantifier has type arguments".to_string()));
    }
    let variables = q_expr.getattr("variables")?;
    let variables: &Bound<'_, PyList> = variables.downcast()?;
    if variables.len() != 1 {
        return Ok(Err(format!(
            "it has {} bound-variable declarations, not one",
            variables.len()
        )));
    }
    let declaration = variables.get_item(0)?;
    let declared = declaration.getattr("names")?;
    let declared: &Bound<'_, PyList> = declared.downcast()?;
    if declared.len() != 1 {
        return Ok(Err(format!(
            "it binds {} variables, not one",
            declared.len()
        )));
    }
    let name: String = declared.get_item(0)?.extract()?;
    let var_type = declaration.getattr("type")?;
    if var_type.get_type().name()? != "IntegerType" {
        return Ok(Err(format!(
            "bound variable `{name}` has type `{}`, not `int`",
            var_type.str()?
        )));
    }
    let implication = q_expr.getattr("expression")?;
    let is_implication = implication.get_type().name()? == "BinaryExpression"
        && implication.getattr("op")?.extract::<String>()? == "==>";
    if !is_implication {
        return Ok(Err("its body is not an implication `guard ==> body`".to_string()));
    }
    let mut guard: Vec<Bound<'_, PyAny>> = Vec::new();
    collect_py_conjuncts(&implication.getattr("lhs")?, &mut guard)?;
    let body = implication.getattr("rhs")?;

    let level = intern.bound.len() as u32;
    intern.bound.push(name.clone());
    let lowered = (|| -> PyResult<Result<Expr, String>> {
        if guard.len() != 2 {
            return Ok(Err(format!(
                "its guard has {} conjuncts, not a lower and an upper bound on `{name}`",
                guard.len()
            )));
        }
        let mut lo: Option<Expr> = None;
        let mut hi: Option<Expr> = None;
        for conjunct in &guard {
            match lower_range_bound(py, conjunct, &name, level, intern)? {
                Err(reason) => return Ok(Err(reason)),
                Ok(RangeBound::Lower(e)) if lo.is_none() => lo = Some(e),
                Ok(RangeBound::Upper(e)) if hi.is_none() => hi = Some(e),
                Ok(_) => {
                    return Ok(Err(format!(
                        "its guard bounds `{name}` twice from the same side"
                    )))
                }
            }
        }
        let (Some(lo), Some(hi)) = (lo, hi) else {
            unreachable!("two conjuncts, neither side bounded twice");
        };
        let body = lower_expr_impl(py, &body, intern)?;
        Ok(Ok(Expr::ForallRange {
            name: name.clone(),
            level,
            lo: Box::new(fold::fold_expr(lo, intern.mode)),
            hi: Box::new(fold::fold_expr(hi, intern.mode)),
            body: Box::new(body),
        }))
    })();
    intern.bound.truncate(level as usize);
    lowered
}

/// The conjuncts of a Python AST condition: `&&` flattened.
fn collect_py_conjuncts<'py>(
    expr: &Bound<'py, PyAny>,
    out: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<()> {
    if expr.get_type().name()? == "BinaryExpression"
        && expr.getattr("op")?.extract::<String>()? == "&&"
    {
        collect_py_conjuncts(&expr.getattr("lhs")?, out)?;
        collect_py_conjuncts(&expr.getattr("rhs")?, out)?;
    } else {
        out.push(expr.clone());
    }
    Ok(())
}

/// Lower one guard conjunct of a bounded quantifier (`lower_bounded_forall`)
/// to a `RangeBound` of the half-open range; `Ok(Err(reason))` when it is not
/// a comparison of the bare bound variable with an expression free of it.
fn lower_range_bound(
    py: Python<'_>,
    conjunct: &Bound<'_, PyAny>,
    name: &str,
    level: u32,
    intern: &mut InternTable,
) -> PyResult<Result<RangeBound, String>> {
    let shown = || {
        conjunct
            .str()
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "?".to_string())
    };
    if conjunct.get_type().name()? != "BinaryExpression" {
        return Ok(Err(format!("guard conjunct `{}` is not a comparison", shown())));
    }
    let op: String = conjunct.getattr("op")?.extract()?;
    if !matches!(op.as_str(), "<" | "<=" | ">" | ">=") {
        return Ok(Err(format!(
            "guard conjunct `{}` is not a `<`, `<=`, `>` or `>=` comparison",
            shown()
        )));
    }
    let is_bound_var = |side: &Bound<'_, PyAny>| -> PyResult<bool> {
        Ok(side.get_type().name()? == "StorageIdentifier"
            && side.getattr("name")?.extract::<String>()? == name)
    };
    let lhs = conjunct.getattr("lhs")?;
    let rhs = conjunct.getattr("rhs")?;
    let (var_on_left, other) = match (is_bound_var(&lhs)?, is_bound_var(&rhs)?) {
        (true, false) => (true, rhs),
        (false, true) => (false, lhs),
        _ => {
            return Ok(Err(format!(
                "guard conjunct `{}` does not compare the bare `{name}` with another expression",
                shown()
            )))
        }
    };
    let other = lower_expr_impl(py, &other, intern)?;
    if expr_mentions_bound(&other, level) {
        return Ok(Err(format!(
            "guard conjunct `{}` bounds `{name}` by an expression that mentions it",
            shown()
        )));
    }
    let plus_one = |e: Expr| Expr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(e),
        rhs: Box::new(Expr::Const(1)),
    };
    // Normalize to `k OP other`.
    let op = if var_on_left {
        op
    } else {
        match op.as_str() {
            "<" => ">",
            "<=" => ">=",
            ">" => "<",
            _ => "<=",
        }
        .to_string()
    };
    Ok(Ok(match op.as_str() {
        "<" => RangeBound::Upper(other),
        "<=" => RangeBound::Upper(plus_one(other)),
        ">" => RangeBound::Lower(plus_one(other)),
        _ => RangeBound::Lower(other),
    }))
}

/// Whether `expr` reads the bound variable of `level`.
fn expr_mentions_bound(expr: &Expr, level: u32) -> bool {
    match expr {
        Expr::BoundVar(l) => *l == level,
        Expr::Var(_) | Expr::Const(_) | Expr::ConstBig(_) | Expr::Bool(_) | Expr::IsExternal => {
            false
        }
        Expr::Not(inner) => expr_mentions_bound(inner, level),
        Expr::BinOp { lhs, rhs, .. } => {
            expr_mentions_bound(lhs, level) || expr_mentions_bound(rhs, level)
        }
        Expr::Builtin { args, .. } => args.iter().any(|a| expr_mentions_bound(a, level)),
        Expr::Store {
            map, index, value, ..
        } => {
            expr_mentions_bound(map, level)
                || expr_mentions_bound(index, level)
                || expr_mentions_bound(value, level)
        }
        Expr::Load { map, index, .. } => {
            expr_mentions_bound(map, level) || expr_mentions_bound(index, level)
        }
        Expr::IfThenElse { cond, then_, else_ } => {
            expr_mentions_bound(cond, level)
                || expr_mentions_bound(then_, level)
                || expr_mentions_bound(else_, level)
        }
        Expr::ForallRange { lo, hi, body, .. } => {
            expr_mentions_bound(lo, level)
                || expr_mentions_bound(hi, level)
                || expr_mentions_bound(body, level)
        }
    }
}

fn lower_memset_assume(
    expression: &Bound<'_, PyAny>,
    op: &str,
    var_names: &[(String, VarId)],
    q_expr: &Bound<'_, PyAny>,
) -> PyResult<Stmt> {
    // Get free variables (not in quantifier variable list)
    let q_variables = q_expr.getattr("variables")?;
    let q_vars_list: &Bound<'_, PyList> = q_variables.downcast()?;
    let q_var_names: Vec<String> = q_vars_list
        .iter()
        .map(|v| {
            // Quantifier variables are StorageDeclaration objects with `names` list
            let names = v.getattr("names").unwrap();
            let names_list = names.downcast::<PyList>().unwrap();
            names_list.get_item(0).unwrap().extract::<String>().unwrap()
        })
        .collect();

    let free_vars: Vec<&(String, VarId)> = var_names
        .iter()
        .filter(|(n, _)| !q_var_names.contains(n))
        .collect();

    match op {
        "&&" => {
            let m_ret = find_var_by_suffix_ref(&free_vars, "M.ret");
            let dst = find_var_by_suffix_ref(&free_vars, "dst");
            let len = find_var_by_suffix_ref(&free_vars, "len");
            let val = find_var_by_suffix_ref(&free_vars, "val");
            Ok(Stmt::QuantMemsetWrite {
                m_ret,
                dst,
                len,
                val,
            })
        }
        "==>" => {
            let lhs = expression.getattr("lhs")?;
            if lhs
                .getattr("op")
                .ok()
                .and_then(|op| op.extract::<String>().ok())
                .as_deref()
                == Some("&&")
            {
                let m_ret = find_var_by_suffix_ref(&free_vars, "M.ret");
                let dst = find_var_by_suffix_ref(&free_vars, "dst");
                let len = find_var_by_suffix_ref(&free_vars, "len");
                let val = find_var_by_suffix_ref(&free_vars, "val");
                return Ok(Stmt::QuantMemsetWrite {
                    m_ret,
                    dst,
                    len,
                    val,
                });
            }
            let fn_name: String = if let Ok(fn_obj) = lhs.getattr("function") {
                fn_obj.getattr("name")?.extract()?
            } else if let Ok(op) = lhs.getattr("op") {
                let op_str: String = op.extract()?;
                match op_str.as_str() {
                    "<" => "$slt_binary".to_string(),
                    "<=" => "$sle_binary".to_string(),
                    _ => format!("__binary_{}", op_str),
                }
            } else {
                "__unknown".to_string()
            };

            if fn_name.starts_with("$slt") {
                let m_ret = find_var_by_suffix_ref(&free_vars, "M.ret");
                let m_src = find_var_by_suffix_either_ref(&free_vars, &["M"]);
                let dst = find_var_by_suffix_ref(&free_vars, "dst");
                Ok(Stmt::QuantMemsetPreserveLt { m_ret, m_src, dst })
            } else if fn_name.starts_with("$sle") {
                let m_ret = find_var_by_suffix_ref(&free_vars, "M.ret");
                let m_src = find_var_by_suffix_either_ref(&free_vars, &["M"]);
                let dst = find_var_by_suffix_ref(&free_vars, "dst");
                let len = find_var_by_suffix_ref(&free_vars, "len");
                Ok(Stmt::QuantMemsetPreserveGe {
                    m_ret,
                    m_src,
                    dst,
                    len,
                })
            } else {
                // Unknown quantified pattern (e.g. integer encoding binary ops):
                // not enforced until Rust lowering models it.
                Ok(Stmt::VerifierAssume { expr: None })
            }
        }
        _ => panic!("Unknown memset quantified expression op: {}", op),
    }
}

fn lower_memcpy_assume(
    expression: &Bound<'_, PyAny>,
    op: &str,
    var_names: &[(String, VarId)],
) -> PyResult<Stmt> {
    match op {
        "&&" => {
            let m_ret = find_var_by_suffix_slice(var_names, "$M.ret");
            let m_src = find_var_by_suffix_slice(var_names, "$M.src");
            let dst = find_var_by_suffix_slice(var_names, "$dst");
            let src = find_var_by_suffix_slice(var_names, "$src");
            let len = find_var_by_suffix_slice(var_names, "$len");
            Ok(Stmt::QuantMemcpyWrite {
                m_ret,
                m_src,
                dst,
                src,
                len,
            })
        }
        "==>" => {
            let lhs = expression.getattr("lhs")?;
            if lhs
                .getattr("op")
                .ok()
                .and_then(|op| op.extract::<String>().ok())
                .as_deref()
                == Some("&&")
            {
                let m_ret = find_var_by_suffix_slice(var_names, "$M.ret");
                let m_src = find_var_by_suffix_slice(var_names, "$M.src");
                let dst = find_var_by_suffix_slice(var_names, "$dst");
                let src = find_var_by_suffix_slice(var_names, "$src");
                let len = find_var_by_suffix_slice(var_names, "$len");
                return Ok(Stmt::QuantMemcpyWrite {
                    m_ret,
                    m_src,
                    dst,
                    src,
                    len,
                });
            }
            let fn_name: String = if let Ok(fn_obj) = lhs.getattr("function") {
                fn_obj.getattr("name")?.extract()?
            } else if let Ok(op) = lhs.getattr("op") {
                let op_str: String = op.extract()?;
                match op_str.as_str() {
                    "<" => "$slt_binary".to_string(),
                    "<=" => "$sle_binary".to_string(),
                    _ => format!("__binary_{}", op_str),
                }
            } else {
                "__unknown".to_string()
            };

            if fn_name.starts_with("$slt") {
                let m_ret = find_var_by_suffix_slice(var_names, "$M.ret");
                let m_src = find_var_by_suffix_slice(var_names, "$M.dst");
                let dst = find_var_by_suffix_slice(var_names, "$dst");
                Ok(Stmt::QuantMemcpyPreserveLt { m_ret, m_src, dst })
            } else if fn_name.starts_with("$sle") {
                let m_ret = find_var_by_suffix_slice(var_names, "$M.ret");
                let m_src = find_var_by_suffix_slice(var_names, "$M.dst");
                let dst = find_var_by_suffix_slice(var_names, "$dst");
                let len = find_var_by_suffix_slice(var_names, "$len");
                Ok(Stmt::QuantMemcpyPreserveGe {
                    m_ret,
                    m_src,
                    dst,
                    len,
                })
            } else {
                Ok(Stmt::VerifierAssume { expr: None })
            }
        }
        _ => panic!("Unknown memcpy quantified expression op: {}", op),
    }
}

/// Find a variable by suffix match in a slice of (name, var_id) tuples.
/// Match a variable name against a memset/memcpy operand suffix. Handles both
/// the post-inline shape (Boogie-renamed `inline$…$M.ret`, matched by the `$`-led
/// suffix `$M.ret`) and the pre-inline shape (bare `M.ret`, which the native
/// inliner sees). The `$`/bare distinction is what keeps `$dst` from matching
/// `M.dst`, so we match the bare *core* by EQUALITY, not a loose `ends_with`.
fn suffix_matches(name: &str, suffix: &str) -> bool {
    let core = suffix.strip_prefix('$').unwrap_or(suffix);
    let core_shadow = format!("{}.shadow", core);
    name.ends_with(suffix)
        || name.ends_with(&format!("{}.shadow", suffix))
        || name == core
        || name == core_shadow.as_str()
}

fn find_var_by_suffix_slice(vars: &[(String, VarId)], suffix: &str) -> VarId {
    for (name, var_id) in vars {
        if suffix_matches(name, suffix) {
            return *var_id;
        }
    }
    panic!("No variable found with suffix: {}", suffix);
}

/// Find a variable by suffix match in a Vec of references.
fn find_var_by_suffix_ref(vars: &[&(String, VarId)], suffix: &str) -> VarId {
    for (name, var_id) in vars {
        if suffix_matches(name, suffix) {
            return *var_id;
        }
    }
    panic!("No variable found with suffix: {}", suffix);
}

fn find_var_by_suffix_either_ref(vars: &[&(String, VarId)], suffixes: &[&str]) -> VarId {
    for (name, var_id) in vars {
        for suffix in suffixes {
            if suffix_matches(name, suffix) {
                return *var_id;
            }
        }
    }
    panic!("No variable found with suffixes: {:?}", suffixes);
}

fn lower_entry_preconditions(
    py: Python<'_>,
    proc_decl: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Vec<Expr>> {
    let mut out = Vec::new();
    let specs = proc_decl.getattr("specifications")?;
    let specs_list: &Bound<'_, PyList> = specs.downcast()?;
    for spec in specs_list.iter() {
        if spec.get_type().name()?.to_string() != "RequiresClause" {
            continue;
        }

        let expr = spec.getattr("expression")?;
        if !is_true_expr(&expr)? {
            out.push(lower_expr(py, &expr, intern)?);
        }
    }
    Ok(out)
}

fn is_true_expr(expr: &Bound<'_, PyAny>) -> PyResult<bool> {
    if expr.get_type().name()?.to_string() != "BooleanLiteral" {
        return Ok(false);
    }
    expr.getattr("value")?.extract()
}

/// Lower a Python expression to a Rust Expr.
fn lower_expr(py: Python<'_>, expr: &Bound<'_, PyAny>, intern: &mut InternTable) -> PyResult<Expr> {
    lower_expr_impl(py, expr, intern)
}

fn lower_expr_impl(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    intern: &mut InternTable,
) -> PyResult<Expr> {
    let type_name = expr.get_type().name()?.to_string();

    match type_name.as_str() {
        "StorageIdentifier" | "ProcedureIdentifier" => {
            let name: String = expr.getattr("name")?.extract()?;
            if let Some(level) = intern.bound_level(&name) {
                return Ok(Expr::BoundVar(level));
            }
            let var_id = intern.intern(&name);
            Ok(Expr::Var(var_id))
        }
        "IntegerLiteral" => {
            // Boogie integers can be arbitrarily large.
            //   Int mode  — keep the exact mathematical value: i64 fast path,
            //               else ConstBig (exact-ℤ core evaluates it exactly).
            //   BV mode   — a literal is a 64-bit pattern: i64 or the u64
            //               two's-complement fold (e.g. SMACK's
            //               18446744073709551615 mask constants). Beyond u64
            //               there is NO faithful pattern: loud error (the old
            //               silent 64-bit masking hid real data loss).
            let value_obj = expr.getattr("value")?;
            match value_obj.extract::<i64>() {
                Ok(v) => Ok(Expr::Const(v)),
                Err(_) => match intern.mode {
                    SemanticsMode::Int => {
                        let big: num_bigint::BigInt = value_obj.extract()?;
                        Ok(Expr::ConstBig(Box::new(big)))
                    }
                    SemanticsMode::Bv => match value_obj.extract::<u64>() {
                        Ok(v) => Ok(Expr::Const(v as i64)),
                        Err(_) => panic!(
                            "BV-mode literal beyond u64 has no 64-bit \
                             representation: {}",
                            value_obj
                        ),
                    },
                },
            }
        }
        "BitvectorLiteral" => {
            let value: BigInt = expr.getattr("value")?.extract()?;
            let width: u64 = expr.getattr("base")?.extract()?;
            Ok(Expr::Const(fold_native_bitvector_literal(value, width)?))
        }
        "BooleanLiteral" => {
            let value: bool = expr.getattr("value")?.extract()?;
            Ok(Expr::Bool(value))
        }
        "MapSelect" => {
            let map = expr.getattr("map")?;
            let indexes = expr.getattr("indexes")?;
            let indexes_list: &Bound<'_, PyList> = indexes.downcast()?;
            if indexes_list.len() != 1 {
                return Err(PyValueError::new_err(format!(
                    "native interpreter supports direct MapSelect with exactly one index, got {}",
                    indexes_list.len()
                )));
            }
            let map = lower_expr_impl(py, &map, intern)?;
            let index = lower_expr_impl(py, &indexes_list.get_item(0)?, intern)?;
            Ok(Expr::Load {
                // A direct Boogie map select has no $load.iN spelling from
                // which to recover a width. Zero means one element of the
                // selected map; execution resolves it from the map metadata.
                bit_width: 0,
                map: Box::new(map),
                index: Box::new(index),
            })
        }
        "MapUpdate" => {
            let map = expr.getattr("map")?;
            let indexes = expr.getattr("indexes")?;
            let indexes_list: &Bound<'_, PyList> = indexes.downcast()?;
            if indexes_list.len() != 1 {
                return Err(PyValueError::new_err(format!(
                    "native interpreter supports direct MapUpdate with exactly one index, got {}",
                    indexes_list.len()
                )));
            }
            let value = expr.getattr("value")?;
            let map = lower_expr_impl(py, &map, intern)?;
            let index = lower_expr_impl(py, &indexes_list.get_item(0)?, intern)?;
            let value = lower_expr_impl(py, &value, intern)?;
            Ok(Expr::Store {
                // See MapSelect above: zero is the direct-cell sentinel.
                bit_width: 0,
                map: Box::new(map),
                index: Box::new(index),
                value: Box::new(value),
            })
        }
        "FunctionApplication" => {
            let func = expr.getattr("function")?;
            let source_name: String = func.getattr("name")?.extract()?;
            let f_name = canonicalize_bv_intrinsic_name(&source_name, intern.mode);
            let f_name = f_name.as_ref();
            let args = expr.getattr("arguments")?;
            let args_list: &Bound<'_, PyList> = args.downcast()?;

            // Store functions
            if matches!(
                f_name,
                "$store.i1"
                    | "$store.i8"
                    | "$store.i16"
                    | "$store.i32"
                    | "$store.i64"
                    | "$store.i128"
                    | "$store.ref"
            ) {
                let bw = store_load_bitwidth(f_name);
                let map = lower_expr_impl(py, &args_list.get_item(0)?, intern)?;
                let index = lower_expr_impl(py, &args_list.get_item(1)?, intern)?;
                let value = lower_expr_impl(py, &args_list.get_item(2)?, intern)?;
                return Ok(Expr::Store {
                    bit_width: bw,
                    map: Box::new(map),
                    index: Box::new(index),
                    value: Box::new(value),
                });
            }

            // Load functions
            if matches!(
                f_name,
                "$load.i1"
                    | "$load.i8"
                    | "$load.i16"
                    | "$load.i32"
                    | "$load.i64"
                    | "$load.i128"
                    | "$load.ref"
            ) {
                let bw = store_load_bitwidth(f_name);
                let map = lower_expr_impl(py, &args_list.get_item(0)?, intern)?;
                let index = lower_expr_impl(py, &args_list.get_item(1)?, intern)?;
                return Ok(Expr::Load {
                    bit_width: bw,
                    map: Box::new(map),
                    index: Box::new(index),
                });
            }

            // $isExternal
            if f_name == "$isExternal" {
                return Ok(Expr::IsExternal);
            }

            // Resolve builtin function
            if let Some(fn_id) = resolve_builtin(f_name, intern.mode) {
                let lowered_args: Vec<Expr> = args_list
                    .iter()
                    .map(|a| lower_expr_impl(py, &a, intern))
                    .collect::<PyResult<_>>()?;
                return Ok(Expr::Builtin {
                    fn_id,
                    args: lowered_args,
                });
            }

            panic!("Unknown function: {}", source_name);
        }
        "BinaryExpression" => {
            let op_str: String = expr.getattr("op")?.extract()?;
            let lhs = expr.getattr("lhs")?;
            let rhs = expr.getattr("rhs")?;
            let op = match op_str.as_str() {
                "==" => BinOp::Eq,
                "!=" => BinOp::Ne,
                "<" => BinOp::Lt,
                ">" => BinOp::Gt,
                ">=" => BinOp::Ge,
                "<=" => BinOp::Le,
                "&&" => BinOp::And,
                "||" => BinOp::Or,
                "==>" => BinOp::Implies,
                "<==>" => BinOp::Iff,
                "-" => BinOp::Sub,
                "*" => BinOp::Mul,
                "+" => BinOp::Add,
                "/" => BinOp::Div,
                "%" => BinOp::Mod,
                _ => panic!("Unknown binary op: {}", op_str),
            };
            let lhs_expr = lower_expr_impl(py, &lhs, intern)?;
            let rhs_expr = lower_expr_impl(py, &rhs, intern)?;
            Ok(Expr::BinOp {
                op,
                lhs: Box::new(lhs_expr),
                rhs: Box::new(rhs_expr),
            })
        }
        "LogicalNegation" => {
            let inner = expr.getattr("expression")?;
            let lowered = lower_expr_impl(py, &inner, intern)?;
            Ok(Expr::Not(Box::new(lowered)))
        }
        "ArithmeticNegation" => {
            // Unary minus `-x` lowers to `0 - x` (Boogie integer negation).
            // Dispatch is by EXACT class name, so without this arm an
            // ArithmeticNegation node (a UnaryExpression subclass) falls
            // through to the panic default — which crashed try-violate on
            // every negated-arithmetic predicate (e.g. `-$i0 + 2*$i1`).
            let inner = expr.getattr("expression")?;
            let lowered = lower_expr_impl(py, &inner, intern)?;
            Ok(Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Const(0)),
                rhs: Box::new(lowered),
            })
        }
        "IfExpression" => {
            let cond = expr.getattr("condition")?;
            let then = expr.getattr("then")?;
            let else_ = expr.getattr("else_")?;
            let cond_expr = lower_expr_impl(py, &cond, intern)?;
            let then_expr = lower_expr_impl(py, &then, intern)?;
            let else_expr = lower_expr_impl(py, &else_, intern)?;
            Ok(Expr::IfThenElse {
                cond: Box::new(cond_expr),
                then_: Box::new(then_expr),
                else_: Box::new(else_expr),
            })
        }
        "UnaryExpression" => {
            // Unary minus — just evaluate the inner expression (same as Python)
            let inner = expr.getattr("expression")?;
            lower_expr_impl(py, &inner, intern)
        }
        "QuantifiedExpression" => panic!(
            "Unsupported quantified expression: the native interpreter evaluates a \
             quantifier only as the whole condition of an assume (a memset/memcpy \
             contract or a bounded forall with a quantifier-free body), not nested \
             inside an expression"
        ),
        _ => panic!("Unknown expression type: {}", type_name),
    }
}

/// Translate SMACK's native-BV intrinsic spelling to the canonical names the
/// opcode resolver already uses. This is a name-level compatibility boundary:
/// execution still selects `SemanticsMode::Bv`, so reusing `$add.i32`'s opcode
/// does not select integer semantics. Byte-memory helpers additionally drop
/// their `bytes` component because their canonical `$load.iN`/`$store.iN`
/// opcodes already implement the same little-endian byte-map operation.
fn canonicalize_bv_intrinsic_name<'a>(name: &'a str, mode: SemanticsMode) -> Cow<'a, str> {
    if mode != SemanticsMode::Bv {
        return Cow::Borrowed(name);
    }

    let parts: Vec<&str> = name.split('.').collect();
    let byte_memory = parts.len() == 3
        && matches!(parts[0], "$load" | "$store")
        && parts[1] == "bytes"
        && (parts[2] == "ref" || native_bv_token(parts[2]).is_some());

    let mut changed = byte_memory;
    let mut canonical = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        if byte_memory && index == 1 {
            continue;
        }
        if let Some(width) = native_bv_token(part) {
            canonical.push(format!("i{width}"));
            changed = true;
        } else {
            canonical.push((*part).to_string());
        }
    }

    if changed {
        Cow::Owned(canonical.join("."))
    } else {
        Cow::Borrowed(name)
    }
}

fn native_bv_token(token: &str) -> Option<&str> {
    let width = token.strip_prefix("bv")?;
    let width_value = width.parse::<u16>().ok()?;
    (1..=64).contains(&width_value).then_some(width)
}

fn fold_native_bitvector_literal(value: BigInt, width: u64) -> PyResult<i64> {
    if !(1..=64).contains(&width) {
        return Err(PyValueError::new_err(format!(
            "native interpreter supports bit-vector literals of width 1..=64, got bv{width}"
        )));
    }
    if value.sign() == Sign::Minus {
        return Err(PyValueError::new_err(
            "bit-vector literal payload must be non-negative",
        ));
    }
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let pattern = (value & BigInt::from(mask))
        .to_u64()
        .expect("masked bit-vector literal always fits u64");
    Ok(pattern as i64)
}

/// Get bit width from store/load function name.
fn store_load_bitwidth(name: &str) -> u8 {
    match name.rsplit('.').next().unwrap() {
        "i1" => 1,
        "i8" => 8,
        "i16" => 16,
        "i32" => 32,
        "i64" | "ref" => 64,
        "i128" => 128,
        s => panic!("Unknown store/load type: {}", s),
    }
}

/// Resolve a function name to a BuiltinFn.
///
/// Mode-sensitivity: `$idiv.iN` / `$smod.iN` are the SMACK integer-encoding
/// prelude's residual division intrinsics ({:builtin "div"/"mod"}) and only
/// resolve under `SemanticsMode::Int`. Every other name resolves in both
/// modes; `vm::eval` dispatches the SEMANTICS per mode (`builtins::bv` vs
/// `builtins::int`).
fn resolve_builtin(name: &str, mode: SemanticsMode) -> Option<BuiltinFn> {
    // SMACK's bv64 -> mathematical-int bridge is representation-preserving
    // in the BV VM: scalars already carry the signed two's-complement i64
    // interpretation used for pointer arithmetic.
    if mode == SemanticsMode::Bv && name == "$bv2int.64" {
        return Some(BuiltinFn::Bitcast);
    }
    if mode == SemanticsMode::Int {
        if let Some(bits) = parse_intrinsic_width(name, "$idiv.") {
            return Some(BuiltinFn::Idiv { bits });
        }
        if let Some(bits) = parse_intrinsic_width(name, "$smod.") {
            return Some(BuiltinFn::Smod { bits });
        }
    }
    if let Some((src, dst)) = parse_bitwidth_cast(name, "$sext.") {
        return Some(BuiltinFn::Sext { src, dst });
    }
    if let Some((src, dst)) = parse_bitwidth_cast(name, "$zext.") {
        return Some(BuiltinFn::Zext { src, dst });
    }
    if let Some((_src, dst)) = parse_bitwidth_cast(name, "$trunc.") {
        return Some(BuiltinFn::Trunc { dst });
    }

    // This maps all entries from fn_map_to_op and generate_function_map
    let result = match name {
        // Mul
        "$mul.ref" | "$mul.i64" => BuiltinFn::Mul { bits: 64 },
        "$mul.i32" => BuiltinFn::Mul { bits: 32 },
        "$mul.i8" => BuiltinFn::Mul { bits: 8 },
        "$mul.i128" => BuiltinFn::Mul { bits: 128 },

        // Add
        "$add.ref" | "$add.i64" => BuiltinFn::Add { bits: 64 },
        "$add.i32" => BuiltinFn::Add { bits: 32 },
        "$add.i8" => BuiltinFn::Add { bits: 8 },
        "$add.i128" => BuiltinFn::Add { bits: 128 },

        // Sub
        "$sub.ref" | "$sub.i64" => BuiltinFn::Sub { bits: 64 },
        "$sub.i32" => BuiltinFn::Sub { bits: 32 },
        "$sub.i16" => BuiltinFn::Sub { bits: 16 },
        "$sub.i8" => BuiltinFn::Sub { bits: 8 },
        "$sub.i128" => BuiltinFn::Sub { bits: 128 },

        // Not (unary)
        "$not.i1" => BuiltinFn::Not { bits: 1 },
        "$not.i8" => BuiltinFn::Not { bits: 8 },
        "$not.i16" => BuiltinFn::Not { bits: 16 },
        "$not.i32" => BuiltinFn::Not { bits: 32 },
        "$not.i64" | "$not.ref" => BuiltinFn::Not { bits: 64 },

        // And
        "$and.ref" | "$and.i64" => BuiltinFn::And { bits: 64 },
        "$and.i32" => BuiltinFn::And { bits: 32 },
        "$and.i8" => BuiltinFn::And { bits: 8 },
        "$and.i1" => BuiltinFn::And { bits: 1 },
        "$and.i128" => BuiltinFn::And { bits: 128 },

        // Or
        "$or.ref" | "$or.i64" => BuiltinFn::Or { bits: 64 },
        "$or.i32" => BuiltinFn::Or { bits: 32 },
        "$or.i8" => BuiltinFn::Or { bits: 8 },
        "$or.i1" => BuiltinFn::Or { bits: 1 },
        "$or.i128" => BuiltinFn::Or { bits: 128 },

        // Xor
        "$xor.ref" | "$xor.i64" => BuiltinFn::Xor { bits: 64 },
        "$xor.i32" => BuiltinFn::Xor { bits: 32 },
        "$xor.i8" => BuiltinFn::Xor { bits: 8 },
        "$xor.i1" => BuiltinFn::Xor { bits: 1 },
        "$xor.i128" => BuiltinFn::Xor { bits: 128 },

        // Equality
        "$ne.ref" | "$ne.i64" => BuiltinFn::BvNe { bits: 64 },
        "$ne.i32" => BuiltinFn::BvNe { bits: 32 },
        "$ne.i8" => BuiltinFn::BvNe { bits: 8 },

        "$eq.ref" | "$eq.i64" => BuiltinFn::BvEq { bits: 64 },
        "$eq.i32" => BuiltinFn::BvEq { bits: 32 },
        "$eq.i8" => BuiltinFn::BvEq { bits: 8 },
        "$eq.i1" => BuiltinFn::BvEq { bits: 1 },

        // Unsigned div/cmp
        "$udiv.ref" | "$udiv.i64" => BuiltinFn::Udiv { bits: 64 },
        "$udiv.i32" => BuiltinFn::Udiv { bits: 32 },
        "$udiv.i8" => BuiltinFn::Udiv { bits: 8 },

        "$sdiv.i64" => BuiltinFn::Sdiv { bits: 64 },
        "$sdiv.i32" => BuiltinFn::Sdiv { bits: 32 },
        "$sdiv.i8" => BuiltinFn::Sdiv { bits: 8 },

        "$ult.ref" | "$ult.i64" => BuiltinFn::Ult { bits: 64 },
        "$ult.i32" => BuiltinFn::Ult { bits: 32 },
        "$ult.i8" => BuiltinFn::Ult { bits: 8 },

        "$ugt.ref" | "$ugt.i64" => BuiltinFn::Ugt { bits: 64 },
        "$ugt.i32" => BuiltinFn::Ugt { bits: 32 },
        "$ugt.i8" => BuiltinFn::Ugt { bits: 8 },

        "$uge.ref" | "$uge.i64" => BuiltinFn::Uge { bits: 64 },
        "$uge.i32" => BuiltinFn::Uge { bits: 32 },
        "$uge.i8" => BuiltinFn::Uge { bits: 8 },

        // Signed comparisons
        "$sgt.ref.bool" => BuiltinFn::SgtBool { bits: 64 },
        "$sgt.i32" => BuiltinFn::Sgt { bits: 32 },
        "$sgt.i64" => BuiltinFn::Sgt { bits: 64 },
        "$sgt.i8" => BuiltinFn::Sgt { bits: 8 },

        "$sge.ref.bool" => BuiltinFn::SgeBool { bits: 64 },
        "$sge.i32" => BuiltinFn::Sge { bits: 32 },
        "$sge.i64" => BuiltinFn::Sge { bits: 64 },
        "$sge.i8" => BuiltinFn::Sge { bits: 8 },

        "$sle.i32" => BuiltinFn::Sle { bits: 32 },
        "$sle.i64" => BuiltinFn::Sle { bits: 64 },
        "$sle.i8" => BuiltinFn::Sle { bits: 8 },
        "$sle.ref.bool" => BuiltinFn::SleBool { bits: 64 },

        "$slt.ref.bool" => BuiltinFn::SltBool { bits: 64 },
        "$slt.i64" => BuiltinFn::Slt { bits: 64 },
        "$slt.i32" => BuiltinFn::Slt { bits: 32 },
        "$slt.i8" => BuiltinFn::Slt { bits: 8 },

        "$ule.ref" | "$ule.i64" => BuiltinFn::Ule { bits: 64 },
        "$ule.i32" => BuiltinFn::Ule { bits: 32 },
        "$ule.i8" => BuiltinFn::Ule { bits: 8 },

        // Remainder
        "$urem.i64" => BuiltinFn::Urem { bits: 64 },
        "$urem.i32" => BuiltinFn::Urem { bits: 32 },
        "$urem.i8" => BuiltinFn::Urem { bits: 8 },

        "$srem.i64" => BuiltinFn::Srem { bits: 64 },
        "$srem.i32" => BuiltinFn::Srem { bits: 32 },
        "$srem.i8" => BuiltinFn::Srem { bits: 8 },

        // Shifts
        "$shl.i64" => BuiltinFn::Shl { bits: 64 },
        "$shl.i32" => BuiltinFn::Shl { bits: 32 },
        "$shl.i8" => BuiltinFn::Shl { bits: 8 },
        "$shl.i128" => BuiltinFn::Shl { bits: 128 },

        "$lshr.i64" => BuiltinFn::Lshr { bits: 64 },
        "$lshr.i32" => BuiltinFn::Lshr { bits: 32 },
        "$lshr.i8" => BuiltinFn::Lshr { bits: 8 },
        "$lshr.i128" => BuiltinFn::Lshr { bits: 128 },

        "$ashr.i64" => BuiltinFn::Ashr { bits: 64 },
        "$ashr.i32" => BuiltinFn::Ashr { bits: 32 },
        "$ashr.i8" => BuiltinFn::Ashr { bits: 8 },
        "$ashr.i128" => BuiltinFn::Ashr { bits: 128 },

        // Casts
        "$bitcast.ref.ref" => BuiltinFn::Bitcast,
        "$p2i.ref.i64" => BuiltinFn::P2i,
        "$i2p.i64.ref" => BuiltinFn::I2p,

        // Sign extension
        "$sext.i32.i64" => BuiltinFn::Sext { src: 32, dst: 64 },
        "$sext.i8.i32" => BuiltinFn::Sext { src: 8, dst: 32 },
        "$sext.i16.i32" => BuiltinFn::Sext { src: 16, dst: 32 },

        // Zero extension
        "$zext.i32.i64" => BuiltinFn::Zext { src: 32, dst: 64 },
        "$zext.i8.i32" => BuiltinFn::Zext { src: 8, dst: 32 },
        "$zext.i8.i64" => BuiltinFn::Zext { src: 8, dst: 64 },
        "$zext.i1.i32" => BuiltinFn::Zext { src: 1, dst: 32 },
        "$zext.i1.i64" => BuiltinFn::Zext { src: 1, dst: 64 },
        "$zext.i16.i32" => BuiltinFn::Zext { src: 16, dst: 32 },
        "$zext.i16.i64" => BuiltinFn::Zext { src: 16, dst: 64 },
        "$zext.i32.i128" => BuiltinFn::Zext { src: 32, dst: 128 },
        "$zext.i64.i128" => BuiltinFn::Zext { src: 64, dst: 128 },

        // Sign extension (i128)
        "$sext.i64.i128" => BuiltinFn::Sext { src: 64, dst: 128 },

        // Truncation
        "$trunc.i32.i8" => BuiltinFn::Trunc { dst: 8 },
        "$trunc.i32.i16" => BuiltinFn::Trunc { dst: 16 },
        "$trunc.i64.i8" => BuiltinFn::Trunc { dst: 8 },
        "$trunc.i64.i16" => BuiltinFn::Trunc { dst: 16 },
        "$trunc.i64.i32" => BuiltinFn::Trunc { dst: 32 },
        "$trunc.i32.i1" => BuiltinFn::Trunc { dst: 1 },
        "$trunc.i64.i1" => BuiltinFn::Trunc { dst: 1 },
        "$trunc.i128.i64" => BuiltinFn::Trunc { dst: 64 },
        "$trunc.i128.i32" => BuiltinFn::Trunc { dst: 32 },

        _ => return None,
    };
    Some(result)
}

fn parse_bitwidth_cast(name: &str, prefix: &str) -> Option<(u8, u8)> {
    let rest = name.strip_prefix(prefix)?;
    let (src, dst) = rest.split_once('.')?;
    Some((parse_int_bitwidth(src)?, parse_int_bitwidth(dst)?))
}

/// Parse `$idiv.i32`-style residual intrinsic widths (`ref` counts as 64).
fn parse_intrinsic_width(name: &str, prefix: &str) -> Option<u8> {
    let rest = name.strip_prefix(prefix)?;
    if rest == "ref" {
        return Some(64);
    }
    parse_int_bitwidth(rest)
}

fn parse_int_bitwidth(token: &str) -> Option<u8> {
    let bits = token.strip_prefix('i')?.parse::<u8>().ok()?;
    matches!(bits, 1 | 8 | 16 | 32 | 64 | 128).then_some(bits)
}

/// Convert a Python MapType to (index_bw, element_bw).
fn convert_type_to_bitwidth(py: Python<'_>, type_obj: &Bound<'_, PyAny>) -> PyResult<(u8, u8)> {
    let domain = type_obj.getattr("domain")?;
    let range = type_obj.getattr("range")?;
    let domain_list: &Bound<'_, PyList> = domain.downcast()?;
    if domain_list.len() != 1 {
        return Err(PyValueError::new_err(format!(
            "native interpreter supports only single-index maps, got {} indexes",
            domain_list.len()
        )));
    }
    let domain_bw = scalar_type_bitwidth(py, &domain_list.get_item(0)?)?;
    let range_bw = scalar_type_bitwidth(py, &range)?;
    Ok((domain_bw, range_bw))
}

/// Get bit width for a scalar type.
fn scalar_type_bitwidth(_py: Python<'_>, type_obj: &Bound<'_, PyAny>) -> PyResult<u8> {
    let type_name = type_obj.get_type().name()?.to_string();
    match type_name.as_str() {
        "BooleanType" => Ok(1),
        "IntegerType" => Ok(32),
        "CustomType" => {
            let name: String = type_obj.getattr("name")?.extract()?;
            if let Some(width) = parse_native_bitvector_width(&name) {
                return Ok(width);
            }
            match name.as_str() {
                "i1" | "bool" => Ok(1),
                "i8" => Ok(8),
                "i16" => Ok(16),
                "i32" => Ok(32),
                "i64" | "ref" | "$mop" => Ok(64),
                _ => panic!("Unknown custom type: {}", name),
            }
        }
        _ => panic!("Unknown type: {}", type_name),
    }
}

/// Parse a Boogie-native scalar bit-vector type (`bvN`) that the VM can
/// represent exactly in its i64-backed memory maps.
fn parse_native_bitvector_width(name: &str) -> Option<u8> {
    let width = name.strip_prefix("bv")?.parse::<u8>().ok()?;
    (1..=64).contains(&width).then_some(width)
}

#[cfg(test)]
mod tests {
    use super::{
        canonicalize_bv_intrinsic_name, fold_native_bitvector_literal,
        parse_native_bitvector_width, resolve_builtin, InternTable,
    };
    use crate::opcodes::{BuiltinFn, SemanticsMode};
    use num_bigint::BigInt;

    #[test]
    fn compact_interner_preserves_exact_name_identity_and_ids() {
        let mut intern = InternTable::new_with_mode(SemanticsMode::Bv);
        assert_eq!(intern.intern_raw("$x"), 0);
        assert_eq!(intern.intern_raw("$y"), 1);
        assert_eq!(intern.intern_raw("$x"), 0);
        assert_eq!(intern.get("$x"), Some(0));
        assert_eq!(intern.get("$y"), Some(1));
        assert_eq!(intern.get("$z"), None);
    }

    #[test]
    fn compact_name_index_bucket_is_smaller_than_owned_string_bucket() {
        use crate::opcodes::VarId;
        assert!(std::mem::size_of::<(u64, VarId)>() < std::mem::size_of::<(String, VarId)>());
    }

    #[test]
    fn canonicalizes_smack_bv_arithmetic_cast_and_byte_memory_names() {
        for (source, canonical) in [
            ("$add.bv32", "$add.i32"),
            ("$slt.bv64", "$slt.i64"),
            ("$sext.bv8.bv32", "$sext.i8.i32"),
            ("$p2i.ref.bv64", "$p2i.ref.i64"),
            ("$load.bytes.bv32", "$load.i32"),
            ("$store.bytes.bv8", "$store.i8"),
            ("$load.bytes.ref", "$load.ref"),
        ] {
            assert_eq!(
                canonicalize_bv_intrinsic_name(source, SemanticsMode::Bv),
                canonical
            );
        }

        assert_eq!(
            canonicalize_bv_intrinsic_name("$add.bv32", SemanticsMode::Int),
            "$add.bv32"
        );
        assert_eq!(
            canonicalize_bv_intrinsic_name("$load.bytes.float", SemanticsMode::Bv),
            "$load.bytes.float"
        );
        for unsupported in ["$add.bv65", "$add.bv128"] {
            assert_eq!(
                canonicalize_bv_intrinsic_name(unsupported, SemanticsMode::Bv),
                unsupported
            );
        }
    }

    #[test]
    fn canonical_bv_names_reuse_existing_opcode_resolution() {
        for (source, expected) in [
            ("$add.bv32", BuiltinFn::Add { bits: 32 }),
            ("$slt.bv64", BuiltinFn::Slt { bits: 64 }),
            ("$sext.bv8.bv32", BuiltinFn::Sext { src: 8, dst: 32 }),
            ("$p2i.ref.bv64", BuiltinFn::P2i),
        ] {
            let canonical = canonicalize_bv_intrinsic_name(source, SemanticsMode::Bv);
            assert_eq!(
                resolve_builtin(canonical.as_ref(), SemanticsMode::Bv),
                Some(expected),
                "{source}"
            );
        }

        assert_eq!(
            resolve_builtin("$bv2int.64", SemanticsMode::Bv),
            Some(BuiltinFn::Bitcast)
        );
        assert_eq!(resolve_builtin("$bv2int.64", SemanticsMode::Int), None);
    }

    #[test]
    fn folds_native_bitvector_literals_to_their_exact_width() {
        assert_eq!(
            fold_native_bitvector_literal(BigInt::from(0x1ffu64), 8).unwrap(),
            0xff
        );
        assert_eq!(
            fold_native_bitvector_literal(BigInt::from(u64::MAX), 64).unwrap(),
            -1
        );
        assert_eq!(
            fold_native_bitvector_literal((BigInt::from(1u64) << 80) + 5, 32).unwrap(),
            5
        );
        assert!(fold_native_bitvector_literal(BigInt::from(1u64), 65).is_err());
    }

    #[test]
    fn parses_vm_representable_native_bitvector_widths() {
        for width in [1, 7, 8, 16, 32, 63, 64] {
            assert_eq!(
                parse_native_bitvector_width(&format!("bv{width}")),
                Some(width)
            );
        }
    }

    #[test]
    fn rejects_malformed_or_unrepresentable_native_bitvector_widths() {
        for name in ["bv", "bv0", "bv65", "bv128", "bv-1", "i8", "byte"] {
            assert_eq!(parse_native_bitvector_width(name), None, "{name}");
        }
    }
}
