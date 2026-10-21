"""Generate input templates and deterministic seeds from a compiled package.

Primary source: the C harness file (has param names, types, struct fields, buffer sizes).
Fallback: BPL annotations ({:array}, {:field}) when no C source is found.

Each deterministic seed has a lane-copy form (only base lanes are written; the
trace pipeline completes every shadow lane as a copy) and, when the entry
contract's ``private_in`` ranges all resolve to entry inputs, a distinct-secret
twin with the same base lane whose shadow lane takes independently drawn
private_in bytes (``interpreter.utils.inputs`` owns that relation).
"""

import copy
import hashlib
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

from interpreter.parser.declaration import (
    ImplementationDeclaration, ProcedureDeclaration,
)
from interpreter.parser.statement import CallStatement
from interpreter.utils.inputs import (
    ENTRY_LANE_PRECONDITION,
    SHADOW_SUFFIX,
    _buffer_bytes,
    classify_entry_lanes,
    complete_shadow_lanes,
    draw_distinct_bytes,
    draw_distinct_scalar,
    entry_lane_contract,
    scalar_in_declared_domain,
    input_contract_from_requires, input_equalities_from_requires,
    preprocess_external_inputs,
    process_field_stmt, process_array_stmt,
)
from interpreter.utils.program import RE_SMACK, RE_SMACK_NONDET, RE_VERIFIER


# ---------------------------------------------------------------------------
# C harness parser
# ---------------------------------------------------------------------------

# Matches: public_in(__SMACK_value(expr)) or public_in(__SMACK_values(expr, size))
_ANN_RE = re.compile(
    r'(public_in|private_in)\s*\(\s*__SMACK_values?\s*\(\s*([^)]+)\s*\)\s*\)'
)
# Matches a C function signature (return_type name(params))
_SIG_RE = re.compile(
    r'(?:[\w\s\*]+?)\s+(\w+)\s*\(([^)]+)\)\s*\{'
)


def _benchmark_path_score(path, benchmark_name):
    """Rank same-entrypoint harnesses using stable target-name fragments."""
    if not benchmark_name:
        return 0
    path_text = str(path).lower()
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", benchmark_name.lower())
        if len(token) >= 2 and token not in {"bearssl", "test"}
    }
    return sum(len(token) for token in tokens if token in path_text)


def _examples_dir_for_package(pkg_path):
    """Resolve the repository examples directory from legacy or v2 packages."""
    path = Path(pkg_path).resolve()
    for parent in (path, *path.parents):
        candidate = parent / "examples"
        if candidate.is_dir():
            return candidate
    return path.parent.parent / "examples"


def _find_c_harness(entry_point_name, examples_dir, benchmark_name=None):
    """Find the C file containing the entry point wrapper function.

    Prefer examples/<benchmark_name>/ before the broader examples/ scan so
    similarly named wrappers in neighboring benchmarks do not win by directory
    traversal order.
    """
    examples = Path(examples_dir)
    if not examples.is_dir():
        return None

    roots = []
    if benchmark_name:
        preferred = examples / benchmark_name
        if preferred.is_dir():
            roots.append(preferred)
    roots.append(examples)

    seen = set()
    matches = []
    for root in roots:
        for c_file in sorted(root.rglob("*.c")):
            if c_file in seen:
                continue
            seen.add(c_file)
            try:
                text = c_file.read_text()
            except Exception:
                continue
            # Look for the function definition
            if re.search(rf'\b{re.escape(entry_point_name)}\s*\(', text):
                matches.append(c_file)
    if not matches:
        return None
    return min(
        matches,
        key=lambda path: (
            -_benchmark_path_score(path, benchmark_name),
            str(path),
        ),
    )


def _find_package_harness(
    pkg_path, entry_point_name, benchmark_name, *, source_root=None
):
    """Find a harness using an exact manifest root or legacy package layout."""
    if source_root is not None:
        return _find_c_harness(entry_point_name, Path(source_root))
    return _find_c_harness(
        entry_point_name,
        _examples_dir_for_package(pkg_path),
        benchmark_name=benchmark_name,
    )

def _parse_c_harness(c_file, entry_point_name):
    """Parse a C harness file to extract parameter info and SMACK annotations.

    Returns:
        params: list of (c_type, c_name) tuples in order
        annotations: list of (privacy, base_expr, size_or_None) tuples
    """
    text = Path(c_file).read_text()

    # Find the wrapper function signature
    params = []
    for m in _SIG_RE.finditer(text):
        if m.group(1) == entry_point_name:
            params_str = m.group(2)
            for p in params_str.split(','):
                p = p.strip()
                # Split "const unsigned char *hash_oid" -> type + name
                # Find last word as name, everything before as type
                parts = p.rsplit(None, 1)
                if len(parts) == 2:
                    c_type, c_name = parts
                    c_name = c_name.lstrip('*')
                    c_type = c_type.rstrip() + ' *' if '*' in p else c_type.rstrip()
                    params.append((c_type, c_name))
            break

    # Extract all SMACK annotations within the wrapper function body
    # Find the function body
    func_start = text.find(f'{entry_point_name}')
    if func_start == -1:
        return params, []

    # Find opening brace
    brace_pos = text.find('{', func_start)
    if brace_pos == -1:
        return params, []

    # Find the function call (last statement before closing brace) to bound our search
    # Just search from brace to end of file — annotations come before the actual call
    body = text[brace_pos:]

    annotations = []
    for m in _ANN_RE.finditer(body):
        privacy = m.group(1)  # "public_in" or "private_in"
        args = m.group(2).strip()

        # Parse args: either "expr" or "expr, size"
        # Handle expressions like "sk->p + 2, 254"
        # Split on the LAST comma to separate size from expression
        parts = args.rsplit(',', 1)
        if len(parts) == 2:
            expr = parts[0].strip()
            size_str = parts[1].strip()
            # Check if size_str is numeric or a known constant
            try:
                size = int(size_str, 0)
            except ValueError:
                size = size_str  # keep as string (e.g., "sizeof(*clen_p)")
        else:
            expr = args
            size = None  # __SMACK_value (single value, not buffer)

        annotations.append((privacy, expr, size))

    return params, annotations


def _build_template_from_c(params, annotations, bpl_param_names,
                           impl_decl=None):
    """Build template JSON from parsed C harness info.

    Maps C parameter names to BPL parameter names ($p0, $i2, etc.) by position.
    Uses BPL {:field} annotations for accurate field sizes when available.
    """
    # Map C name -> BPL name by position
    c_to_bpl = {}
    for i, (c_type, c_name) in enumerate(params):
        if i < len(bpl_param_names):
            c_to_bpl[c_name] = bpl_param_names[i]

    # Extract BPL metadata for accurate field sizes and buffer fallback sizes
    bpl_field_sizes_map = {}  # bpl_name -> [size, size, ...]
    bpl_arr_map = {}
    if impl_decl is not None:
        bpl_arr_map, _ = preprocess_external_inputs(impl_decl)
        for bpl_name in bpl_param_names:
            layout = _gather_struct_layout(impl_decl, bpl_name)
            if layout:
                sizes = []
                for kind, stmt in layout:
                    fi = process_field_stmt(stmt, is_shadow=False)
                    sizes.append(fi.size)
                bpl_field_sizes_map[bpl_name] = sizes

    # For each parameter, collect its annotations
    param_info = {}  # c_name -> {type, fields, buffers, privacy, ...}
    for c_type, c_name in params:
        is_pointer = '*' in c_type
        param_info[c_name] = {
            'c_type': c_type,
            'c_name': c_name,
            'bpl_name': c_to_bpl.get(c_name, c_name),
            'is_pointer': is_pointer,
            'fields': [],       # struct fields: [field_name, size, privacy]
            'buffer_size': 0,   # total buffer size (for simple buffers)
            'has_private': False,
            'is_struct': False,
        }

    # Process annotations
    for privacy, expr, size in annotations:
        base_param = None
        field_name = None

        # Check for struct field access: param->field or param->field + offset
        field_match = re.match(r'(\w+)->(\w+)(?:\s*\+\s*\d+)?$', expr)
        if field_match:
            base_param = field_match.group(1)
            field_name = field_match.group(2)
        else:
            # Simple parameter reference: "param" or "param + offset"
            param_match = re.match(r'(\w+)(?:\s*\+\s*\d+)?$', expr)
            if param_match:
                base_param = param_match.group(1)

        if base_param not in param_info:
            continue

        info = param_info[base_param]
        if privacy == 'private_in':
            info['has_private'] = True

        if field_name:
            info['is_struct'] = True
            int_size = size if isinstance(size, int) else 0
            existing = [f for f in info['fields'] if f[0] == field_name]
            if existing:
                existing[0][1] += int_size  # accumulate size
            else:
                if size is not None:
                    info['fields'].append([field_name, int_size, privacy])
                else:
                    info['fields'].append([field_name, None, privacy])  # scalar field
        elif size is not None:
            int_size = size if isinstance(size, int) else 0
            info['buffer_size'] += int_size

    # Build template entries
    template = []
    for c_type, c_name in params:
        info = param_info[c_name]
        bpl_name = info['bpl_name']
        # A struct param is public (only its contents may be private)
        is_private = info['has_private'] and not info['is_struct']

        if info['is_struct']:
            bpl_sizes = bpl_field_sizes_map.get(bpl_name)
            entry = _build_struct_from_c(bpl_name, False, c_name, info,
                                         bpl_field_sizes=bpl_sizes)
        elif info['buffer_size'] > 0:
            entry = {
                'var': bpl_name,
                'private': is_private,
                '_comment': f'{c_name} — buffer ({info["buffer_size"]} bytes)',
                'buffers': [{'contents': f'zeros({info["buffer_size"]})', 'size': info['buffer_size']}],
            }
        elif info['is_pointer']:
            # Try to get size from BPL array annotation as fallback
            arr_infos = [ai for ai in bpl_arr_map.get(bpl_name, [])
                         if '.shadow' not in ai.mem_map]
            if arr_infos:
                bpl_size = arr_infos[0].elem_size * arr_infos[0].num_elements
                entry = {
                    'var': bpl_name,
                    'private': is_private,
                    '_comment': f'{c_name} — buffer ({bpl_size} bytes)',
                    'buffers': [{'contents': f'zeros({bpl_size})', 'size': bpl_size}],
                }
            else:
                entry = {
                    'var': bpl_name,
                    'private': is_private,
                    '_comment': f'{c_name} — buffer (set size)',
                    'buffers': [{'contents': 'zeros(0)', 'size': 0}],
                }
        else:
            entry = {
                'var': bpl_name,
                'private': is_private,
                '_comment': f'{c_name} — scalar ({info["c_type"]})',
                'value': 0,
            }

        template.append(entry)

    return template


def _build_struct_from_c(bpl_name, is_private, c_name, info, bpl_field_sizes=None):
    """Build a struct template entry from C harness field annotations.

    bpl_field_sizes: list of int sizes from BPL {:field} annotations, in order.
    """
    fields = []
    seen_fields = {}  # field_name -> entry index (dedup)

    for field_name, size, privacy in info['fields']:
        if field_name in seen_fields:
            # Accumulate buffer size for split annotations (e.g., public 2 + private 254)
            idx = seen_fields[field_name]
            if 'buffer' in fields[idx]:
                fields[idx]['buffer']['size'] += (size or 0)
                fields[idx]['buffer']['contents'] = f'zeros({fields[idx]["buffer"]["size"]})'
            continue

        # Use BPL field size if available, otherwise default
        field_idx = len(fields)
        if bpl_field_sizes and field_idx < len(bpl_field_sizes):
            field_size = bpl_field_sizes[field_idx]
        else:
            field_size = 8 if (size is not None and size > 0) else 4

        seen_fields[field_name] = field_idx
        if size is not None and size > 0:
            # Pointer field (buffer)
            fields.append({
                'name': field_name,
                'size': field_size,
                'buffer': {'contents': f'zeros({size})', 'size': size},
            })
        else:
            # Scalar field
            fields.append({
                'name': field_name,
                'size': field_size,
                'value': '0x' + '00' * field_size,
            })

    comment = f'{c_name} — struct ({len(fields)} fields)'
    return {
        'var': bpl_name,
        'private': is_private,
        '_comment': comment,
        'struct': fields,
    }


# ---------------------------------------------------------------------------
# BPL-only fallback (when no C source is found)
# ---------------------------------------------------------------------------

def _find_declarations(program):
    """Find the entry-point implementation and its matching procedure declaration."""
    impl_decl = None
    for d in program.declarations:
        if isinstance(d, ImplementationDeclaration) and d.has_attribute("entrypoint"):
            impl_decl = d
            break
    if impl_decl is None:
        return None, None

    proc_decl = None
    for d in program.declarations:
        if (isinstance(d, ProcedureDeclaration)
                and not isinstance(d, ImplementationDeclaration)
                and d.name == impl_decl.name):
            proc_decl = d
            break
    return impl_decl, proc_decl


def _get_bpl_param_names(program):
    """Get BPL parameter names (non-shadow) from the entry point."""
    impl_decl, proc_decl = _find_declarations(program)
    if impl_decl is None:
        return [], impl_decl, proc_decl

    source = proc_decl if proc_decl and proc_decl.parameters else impl_decl
    names = []
    for param in source.parameters:
        assert len(param.names) == 1
        name = param.names[0]
        if '.shadow' not in name:
            names.append(name)
    return names, impl_decl, proc_decl


def _safe_c_name(name):
    """Return a declaration-safe C-ish name for generated .input files."""
    out = re.sub(r'[^A-Za-z0-9_$]', '_', str(name).lstrip('$'))
    if not out:
        out = "input"
    if out[0].isdigit():
        out = f"v_{out}"
    return out


def _template_params_map(json_template, c_name_order):
    """Map rendered identifiers to BPL inputs without comment-derived aliases."""
    params = []
    used = set()
    for index, entry in enumerate(json_template):
        bpl_name = entry['var']
        preferred = (
            c_name_order[index]
            if index < len(c_name_order)
            else _safe_c_name(bpl_name)
        )
        c_name = _safe_c_name(preferred)
        if c_name in used:
            c_name = f"{c_name}_{index}"
        used.add(c_name)
        params.append((c_name, bpl_name))
    return params


def _find_havoc_vars(program):
    """Find source-level nondet vars that can be driven by int_seq inputs.

    SMACK-heavy crypto packages contain thousands of compiler-internal
    ``__SMACK_nondet_*`` temporaries.  Exposing all of them makes templates
    unusable and does not help target user-controlled paths.  Keep only the
    inline source-level nondet names, such as Code2Inv's
    ``inline$__VERIFIER_nondet_int$...`` variables.
    """
    names = []
    seen = set()
    for decl in getattr(program, "declarations", []):
        if isinstance(decl, ImplementationDeclaration):
            for block in getattr(decl.body, "blocks", []):
                for stmt in getattr(block, "statements", []):
                    if not isinstance(stmt, CallStatement):
                        continue
                    proc_name = getattr(getattr(stmt, "procedure", None),
                                        "name", "")
                    if not (RE_VERIFIER.match(proc_name)
                            or RE_SMACK_NONDET.match(proc_name)):
                        continue
                    for ident in getattr(stmt, "assignments", []) or []:
                        name = str(getattr(ident, "name", ident))
                        if ".shadow" in name or name in seen:
                            continue
                        # The enclosing call is already confirmed nondet by
                        # proc_name above. Under LLVM 12 the assignee carried
                        # the nondet name (inline$__VERIFIER_nondet_int$...);
                        # under LLVM 22's new pass manager it is a plain SSA
                        # temp ($i12). Accept both so uninitialized-variable
                        # nondets remain seedable via int_seq.
                        if not (re.match(r"\$i\d+$", name)
                                or "__VERIFIER_nondet" in name
                                or "__SMACK_nondet" in name):
                            continue
                        seen.add(name)
                        names.append(name)
    return names


def _gather_struct_layout(proc, param_name):
    """BPL fallback: determine struct field layout from {:field}/{:array} annotations."""
    layout = []
    seen_offsets = set()
    for block in proc.body.blocks:
        for stmt in block.statements:
            if not isinstance(stmt, CallStatement):
                continue
            if not RE_SMACK.match(stmt.procedure.name):
                continue
            if not stmt.has_attribute("field"):
                continue
            name_attr = stmt.get_attribute("name")
            if not name_attr or name_attr[0].name != param_name:
                continue
            field_attr = stmt.get_attribute("field")
            key = (name_attr[0].name, str(field_attr[2]))
            if key in seen_offsets:
                continue
            seen_offsets.add(key)
            if stmt.has_attribute("array"):
                layout.append(("pointer", stmt))
            else:
                layout.append(("scalar", stmt))
    return layout


def _generate_bpl_fallback(program, bpl_param_names, impl_decl, proc_decl):
    """Generate template using only BPL annotations (no C source available)."""
    arr_map, field_map = preprocess_external_inputs(impl_decl)
    private_params = _private_inputs_from_requires(proc_decl, bpl_param_names)

    template = []
    for param_name in bpl_param_names:
        field_infos = [fi for fi in field_map.get(param_name, [])
                       if '.shadow' not in fi.mem_map]
        arr_infos = [ai for ai in arr_map.get(param_name, [])
                     if '.shadow' not in ai.mem_map]
        is_private = param_name in private_params

        if field_infos:
            layout = _gather_struct_layout(impl_decl, param_name)
            fields = []
            for kind, stmt in layout:
                fi = process_field_stmt(stmt, is_shadow=False)
                if kind == "scalar":
                    fields.append({
                        'name': f'field_{len(fields)}',
                        'size': fi.size,
                        'value': '0x' + '00' * fi.size,
                    })
                else:
                    ai = process_array_stmt(stmt, is_shadow=False)
                    buf_size = ai.elem_size * ai.num_elements
                    fields.append({
                        'name': f'field_{len(fields)}',
                        'size': fi.size,
                        'buffer': {'contents': f'zeros({buf_size})', 'size': buf_size},
                    })
            entry = {
                'var': param_name, 'private': is_private,
                '_comment': f'struct ({len(fields)} fields) — sizes may need adjustment',
                'struct': fields,
            }
        elif arr_infos:
            ai = arr_infos[0]
            size = ai.elem_size * ai.num_elements
            entry = {
                'var': param_name, 'private': is_private,
                '_comment': f'buffer ({size} bytes) — size may need adjustment',
                'buffers': [{'contents': f'zeros({size})', 'size': size}],
            }
        else:
            entry = {
                'var': param_name, 'private': is_private,
                '_comment': 'scalar', 'value': 0,
            }
        template.append(entry)

    return template


def _private_inputs_from_requires(proc_decl, bpl_param_names):
    _public, private = input_contract_from_requires(proc_decl, bpl_param_names)
    return private


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_template(pkg_path, *, program=None, source_root=None):
    """Generate a JSON-serializable template list from a compiled package.

    Tries to find and parse the C harness file for accurate names/sizes.
    Falls back to BPL annotations if no C source is found.

    Args:
        pkg_path: Path to test_packages/<name>_pkg/
        source_root: Exact CMake source root from the target manifest. Legacy
            callers may omit it to discover a harness from the package path.
    Returns:
        list of dicts suitable for json.dump
    """
    pkg_path = Path(pkg_path)
    name = pkg_path.name.removesuffix("_pkg")
    if program is None:
        program_pkl = pkg_path / f"{name}.pkl"
        with open(program_pkl, 'rb') as f:
            program = pickle.load(f)

    bpl_param_names, impl_decl, proc_decl = _get_bpl_param_names(program)
    assert impl_decl is not None, "No {:entrypoint} implementation found in program"

    # Get entry point name (strip .cross_product suffix)
    entry_name = impl_decl.name.rsplit('.cross_product', 1)[0]

    # Try to find the C harness
    c_file = _find_package_harness(
        pkg_path, entry_name, name, source_root=source_root
    )

    if c_file:
        params, annotations = _parse_c_harness(c_file, entry_name)
        if params:
            print(f"[gen-input] Using C harness: {c_file}")
            return _build_template_from_c(params, annotations, bpl_param_names,
                                          impl_decl=impl_decl)

    # Fallback to BPL annotations
    print(f"[gen-input] No C harness found for '{entry_name}', using BPL annotations (sizes may be inaccurate)")
    return _generate_bpl_fallback(program, bpl_param_names, impl_decl, proc_decl)


def _load_template_context(pkg_path, *, program=None, source_root=None):
    """Load template plus enough metadata to render C-style .input files."""
    pkg_path = Path(pkg_path)
    name = pkg_path.name.removesuffix("_pkg")
    if program is None:
        program_pkl = pkg_path / f"{name}.pkl"
        with open(program_pkl, 'rb') as f:
            program = pickle.load(f)
    json_template = generate_template(
        pkg_path, program=program, source_root=source_root
    )
    bpl_param_names, impl_decl, proc_decl = _get_bpl_param_names(program)
    entry_name = impl_decl.name.rsplit('.cross_product', 1)[0]

    c_file = _find_package_harness(
        pkg_path, entry_name, name, source_root=source_root
    )
    c_params = {}
    c_name_order = []
    if c_file:
        params, _ = _parse_c_harness(c_file, entry_name)
        for c_type, c_name in params:
            c_params[c_name] = c_type
            c_name_order.append(c_name)

    params_map = _template_params_map(json_template, c_name_order)
    seen_bpl = {entry['var'] for entry in json_template}

    havoc_vars = [v for v in _find_havoc_vars(program) if v not in seen_bpl]
    for var in havoc_vars:
        params_map.append((_safe_c_name(var), var))

    return {
        "name": name,
        "json_template": json_template,
        "params_map": params_map,
        "c_params": c_params,
        "havoc_vars": havoc_vars,
        "input_equalities": input_equalities_from_requires(
            proc_decl if proc_decl is not None else impl_decl,
            bpl_param_names,
        ),
        "lane_contract": entry_lane_contract(program),
    }


def _with_havoc_entries(json_template, havoc_vars):
    """Return template entries plus explicit int_seq entries for havoc vars."""
    entries = copy.deepcopy(json_template)
    for var in havoc_vars:
        entries.append({
            'var': var,
            'private': False,
            '_comment': f'{var} - havoc sequence',
            'havoc_seq': [0],
        })
    return entries


def _lookup_c_name(params_map, bpl_name, index):
    if index < len(params_map) and params_map[index][1] == bpl_name:
        return params_map[index][0]
    for c_name, mapped in params_map:
        if mapped == bpl_name:
            return c_name
    return _safe_c_name(bpl_name)


def _buffer_expr(contents, size):
    contents = str(contents or f'zeros({size})')
    if (contents.startswith("zeros(") or contents.startswith("ones(")
            or contents.startswith("random(") or contents.startswith("bytes(")
            or contents.startswith("{") or contents.startswith('"')):
        return contents
    if contents.startswith("0x"):
        return f'bytes("{contents}", {size})'
    return contents


def _scalar_text(value, size=None):
    if isinstance(value, str):
        try:
            return str(int(value, 16)) if value.startswith("0x") else str(int(value, 0))
        except (TypeError, ValueError):
            return value
    try:
        val = int(value)
    except (TypeError, ValueError):
        val = 0
    if size is not None and size > 0:
        val &= (1 << (size * 8)) - 1
    return str(val)


def _render_c_input(pkg_name, json_template, params_map, c_params):
    lines = []
    lines.append(f"// Auto-generated by: swoosh gen-input {pkg_name}")
    lines.append(f"// @params {' '.join(f'{c}:{b}' for c, b in params_map)}")
    lines.append("")

    for i, entry in enumerate(json_template):
        bpl_name = entry['var']
        c_name = _lookup_c_name(params_map, bpl_name, i)
        c_type = c_params.get(c_name, '')
        is_private = entry.get('private', False)
        comment = entry.get('_comment', '')

        if is_private:
            lines.append("// @private")

        if entry.get('struct'):
            struct_type = c_type.replace('const ', '').replace(' *', '').replace('*', '').strip()
            if not struct_type:
                struct_type = f"struct_{c_name}"
            lines.append(f"// {comment}")
            lines.append(f"struct {struct_type} {c_name} = {{")
            for field in entry['struct']:
                fname = field['name']
                if 'buffer' in field:
                    buf = field['buffer']
                    size = int(buf.get('size', 0) or 0)
                    expr = _buffer_expr(buf.get('contents'), size)
                    lines.append(f"    .{fname} = {expr},")
                else:
                    lines.append(
                        f"    .{fname} = "
                        f"{_scalar_text(field.get('value', 0), field.get('size'))},")
            lines.append("};")

        elif entry.get('buffers'):
            buf = entry['buffers'][0]
            size = int(buf.get('size', 0) or 0)
            c_type_str = c_type if c_type else 'unsigned char'
            c_type_str = c_type_str.replace('const ', '').replace('*', '').strip()
            if not c_type_str or c_type_str in ('ref',):
                c_type_str = 'unsigned char'
            lines.append(f"// {comment}")
            lines.append(
                f"{c_type_str} {c_name}[{size}] = "
                f"{_buffer_expr(buf.get('contents'), size)};")

        elif 'havoc_seq' in entry:
            seq = ", ".join(str(int(v)) for v in entry.get('havoc_seq', []))
            lines.append(f"// {comment or bpl_name + ' - havoc sequence'}")
            lines.append(f"int_seq {c_name} = {{{seq}}};")

        elif 'value' in entry:
            c_type_str = c_type if c_type else 'size_t'
            c_type_str = c_type_str.replace('const ', '').strip()
            lines.append(f"// {comment}")
            lines.append(f"{c_type_str} {c_name} = {_scalar_text(entry['value'])};")

        lines.append("")

    return '\n'.join(lines)


def _repeat_hex(size, pattern):
    if size <= 0:
        return "0x"
    data = bytes(pattern[i % len(pattern)] for i in range(size))
    return "0x" + data.hex()


def _random_hex(size, salt):
    rng = random.Random(int(hashlib.sha256(salt.encode()).hexdigest()[:16], 16))
    return "0x" + bytes(rng.randrange(0, 256) for _ in range(size)).hex()


def _set_buffer(buf, variant, salt):
    size = int(buf.get('size', 0) or 0)
    if variant == "zeros":
        buf['contents'] = f'zeros({size})'
    elif variant == "ones":
        buf['contents'] = f'ones({size})'
    elif variant == "boundaries":
        buf['contents'] = _repeat_hex(size, [0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff])
    elif variant == "alternating":
        buf['contents'] = _repeat_hex(size, [0xaa, 0x55])
    elif variant == "random":
        buf['contents'] = _random_hex(size, salt)


def _set_scalar(container, key, variant, index, size=None):
    values = {
        "zeros": 0,
        "ones": 1,
        "boundaries": [0, 1, 127, 128, 255, 256, 65535][index % 7],
        "alternating": 0xaa if index % 2 == 0 else 0x55,
        # Seed execution must stay bounded: unconstrained 32-bit values are
        # commonly loop lengths and make canonical tracing non-terminating.
        # Later coverage phases still probe wide integer boundaries directly.
        "random": random.Random(index + 0x51A7).randrange(0, 257),
    }
    value = values.get(variant, 0)
    if size is not None and size > 0:
        value &= (1 << (size * 8)) - 1
        container[key] = '0x' + f"{value:0{size * 2}x}"
    else:
        container[key] = value


def _apply_seed_variant(entries, variant):
    scalar_idx = 0
    for entry in entries:
        if entry.get('buffers'):
            for buf_idx, buf in enumerate(entry['buffers']):
                _set_buffer(buf, variant, f"{variant}:{entry['var']}:{buf_idx}")
        elif entry.get('struct'):
            for field_idx, field in enumerate(entry['struct']):
                if 'buffer' in field:
                    _set_buffer(field['buffer'], variant,
                                f"{variant}:{entry['var']}:{field_idx}")
                elif 'value' in field:
                    _set_scalar(field, 'value', variant, scalar_idx,
                                size=field.get('size'))
                    scalar_idx += 1
        elif 'havoc_seq' in entry:
            entry['havoc_seq'] = {
                "zeros": [0],
                "ones": [1, 0],
                "boundaries": [1, 1, 0],
                "alternating": [1, 0, 1, 0],
                "random": [1, 1, 1, 0],
            }.get(variant, [0])
        elif 'value' in entry:
            _set_scalar(entry, 'value', variant, scalar_idx)
            scalar_idx += 1


def _apply_input_equalities(entries, equalities):
    """Make deterministic fields satisfy typed entry-parameter equalities."""
    by_name = {str(entry.get("var", "")): entry for entry in entries}
    parent = {name: name for name in by_name}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for left, right in equalities:
        if left not in by_name or right not in by_name:
            raise ValueError(
                f"input equality names undeclared template field: {left}, {right}"
            )
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    groups = defaultdict(list)
    for name in by_name:
        groups[find(name)].append(name)

    payload_keys = ("buffers", "struct", "havoc_seq", "value")
    for names in groups.values():
        if len(names) < 2:
            continue
        source = by_name[names[0]]
        source_kinds = [key for key in payload_keys if key in source]
        if len(source_kinds) != 1:
            raise ValueError(
                f"input equality source {names[0]!r} has ambiguous payload"
            )
        source_kind = source_kinds[0]
        for name in names[1:]:
            target = by_name[name]
            target_kinds = [key for key in payload_keys if key in target]
            if target_kinds != [source_kind]:
                raise ValueError(
                    "input equality requires matching payload shapes: "
                    f"{names[0]}={source_kind}, {name}={target_kinds}"
                )
            target[source_kind] = copy.deepcopy(source[source_kind])


def generate_seed_inputs(pkg_path, *, program=None, source_root=None):
    """Return deterministic seed .input contents keyed by filename."""
    ctx = _load_template_context(
        pkg_path, program=program, source_root=source_root
    )
    base_entries = _with_havoc_entries(
        ctx["json_template"], ctx["havoc_vars"])

    variants = [
        ("seed_00_zeros.input", "zeros"),
        ("seed_01_ones.input", "ones"),
        ("seed_02_boundaries.input", "boundaries"),
        ("seed_03_alternating.input", "alternating"),
        ("seed_04_random.input", "random"),
    ]
    out = {}
    twins = {}
    contract = ctx.get("lane_contract")
    for index, (filename, variant) in enumerate(variants):
        entries = copy.deepcopy(base_entries)
        _apply_seed_variant(entries, variant)
        _apply_input_equalities(entries, ctx["input_equalities"])
        out[filename] = _render_c_input(
            ctx["name"], entries, ctx["params_map"], ctx["c_params"])
        twin = _distinct_secret_twin(ctx, contract, entries, variant)
        if twin is not None:
            twin_name = (
                f"seed_{len(variants) + index:02d}_{variant}"
                f"{DISTINCT_SECRET_SEED_SUFFIX}.input")
            twins[twin_name] = twin
    # Lane-copy seeds stay: each lane of a lane-copy execution is a genuine
    # single-key run, and an input the program accepts only with matching
    # private lanes (a MAC check, say) reaches its success path only there.
    out.update(twins)
    return out


# A distinct-secret twin's filename: ``seed_<NN>_<variant>`` + this suffix,
# numbered after the lane-copy seeds so their execution order is unchanged.
DISTINCT_SECRET_SEED_SUFFIX = "_distinct_secret"


def _distinct_secret_rng(variant, param):
    digest = hashlib.sha256(
        f"distinct-secret:{variant}:{param}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _distinct_secret_twin(ctx, contract, entries, variant):
    """Render ``entries`` with an explicit, independently drawn private lane.

    The base lane is ``entries`` unchanged.  For every entry input that a
    ``private_in`` range names, an explicit ``.shadow`` entry is added whose
    private_in bytes (or private scalar) are drawn from a deterministic seed
    and each differ from the base lane; every other byte and every other
    input is left for the pipeline to complete as a copy of the base lane.
    Returns None when the target has no private_in input, or when one cannot
    be drawn exactly (an unresolved range, a struct or multi-buffer input, a
    range past the input, an input equality naming a private input, or a
    private scalar whose base value lies outside its declared width).
    The rendered twin is parsed back and must classify as
    ``entry_precondition``.
    """
    if contract is None or not contract.private_regions or not contract.resolved:
        return None
    equal_params = {
        name for pair in ctx.get("input_equalities") or () for name in pair}
    by_name = {str(entry.get("var")): entry for entry in entries}
    shadows = {}
    for param in contract.private_params:
        entry = by_name.get(param)
        if entry is None or param in equal_params:
            return None
        regions = contract.regions_for(param)
        rng = _distinct_secret_rng(variant, param)
        shadow = copy.deepcopy(entry)
        shadow["var"] = f"{param}{SHADOW_SUFFIX}"
        shadow["private"] = True
        kinds = {region.kind for region in regions}
        if kinds == {"scalar"} and len(regions) == 1 and "value" in entry:
            try:
                base = int(_scalar_text(entry["value"]))
            except (TypeError, ValueError):
                return None
            if not scalar_in_declared_domain(base, regions[0].bits):
                # The seed's base lane is no value of the declared type, so
                # no shadow drawn for it satisfies the precondition.
                return None
            shadow["value"] = draw_distinct_scalar(
                base, rng, bits=regions[0].bits)
        elif kinds == {"buffer"} and len(entry.get("buffers") or ()) == 1:
            buffer = entry["buffers"][0]
            base = _buffer_bytes(buffer)
            if base is None:
                return None
            private = set()
            for region in regions:
                end = region.offset + region.byte_size
                if end > len(base):
                    return None
                private.update(range(region.offset, end))
            data = draw_distinct_bytes(base, private, rng)
            shadow["buffers"] = [{"contents": "0x" + data.hex(), "size": len(data)}]
        else:
            return None
        shadow["_comment"] = (
            f"{entry.get('_comment') or param} - shadow lane: each private_in "
            "byte drawn independently, unequal to the base lane")
        shadows[param] = shadow

    twin_entries = []
    params_map = list(ctx["params_map"])
    c_params = dict(ctx["c_params"])
    for index, entry in enumerate(entries):
        twin_entries.append(entry)
        param = str(entry.get("var"))
        if param not in shadows:
            continue
        twin_entries.append(shadows[param])
        c_name = _lookup_c_name(params_map, param, index)
        shadow_c_name = f"{c_name}_shadow"
        params_map.append((shadow_c_name, f"{param}{SHADOW_SUFFIX}"))
        if c_name in c_params:
            c_params[shadow_c_name] = c_params[c_name]
    text = _render_c_input(ctx["name"], twin_entries, params_map, c_params)

    from interpreter.utils.input_parser import parse_input_text

    parsed = complete_shadow_lanes(contract.shadow_params, parse_input_text(text))
    relation = classify_entry_lanes(contract, parsed)
    if relation.relation != ENTRY_LANE_PRECONDITION:
        raise ValueError(
            f"distinct-secret seed for variant {variant!r} does not satisfy "
            f"the entry precondition: {relation.detail}")
    return text


class PrivateLaneVariant:
    """``private_lane_variant``'s result: ``text`` (None when not drawn) and
    ``reason`` (why not, else None)."""

    __slots__ = ("text", "reason")

    def __init__(self, text, reason):
        self.text = text
        self.reason = reason


def private_lane_variant(program, input_text, base_digest, *, field_sizes=None):
    """A deterministic private-lane variant of one existing program input.

    The base lane is the input unchanged.  For every entry input a
    ``private_in`` range names, an explicit ``.shadow`` lane is appended
    whose private_in bytes (or private scalar) are drawn exactly as the
    distinct-secret seeds draw theirs (``draw_distinct_bytes`` /
    ``draw_distinct_scalar``), from a generator seeded by ``base_digest``
    (the base input's materialized digest) and the parameter, each differing
    from the base lane; every other byte and every other input stays the
    base input's (the pipeline completes the other ``.shadow`` lanes as
    copies).  The variant must classify ``entry_precondition``.

    Returns ``PrivateLaneVariant(text, None)``, or ``(None, reason)`` when
    the variant is not drawn: the lane contract is unresolved or names no
    private input, a private input is not one buffer or one scalar (or its
    range runs past it), the base input already has every private lane
    distinct, or the variant does not satisfy the entry precondition (the
    base input differs between lanes outside private_in).  Used only by the
    root input screen; a variant is never added to the input corpus.
    """
    from interpreter.utils.input_parser import parse_input_text

    contract = entry_lane_contract(program)
    if not contract.self_composed:
        return PrivateLaneVariant(None, "the program has one lane")
    if contract.unresolved:
        return PrivateLaneVariant(
            None, "the lane contract is unresolved: "
            + "; ".join(contract.unresolved)[:300])
    if not contract.private_regions:
        return PrivateLaneVariant(None, "the program declares no private_in input")
    try:
        parsed = parse_input_text(input_text, field_sizes=field_sizes)
    except Exception as exc:
        return PrivateLaneVariant(None, f"the input does not parse: {exc}"[:300])
    completed = complete_shadow_lanes(contract.shadow_params, parsed)
    if classify_entry_lanes(contract, completed).relation == ENTRY_LANE_PRECONDITION:
        return PrivateLaneVariant(
            None, "the input's private lanes already differ everywhere private_in "
            "says (its own execution is that lead)")
    lines = []
    for param in contract.private_params:
        base = parsed.variables.get(param)
        if base is None:
            return PrivateLaneVariant(None, f"the input does not name {param}")
        regions = contract.regions_for(param)
        digest = hashlib.sha256(
            f"private-lane-variant:{base_digest}:{param}".encode()).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        kinds = {region.kind for region in regions}
        if kinds == {"scalar"} and len(regions) == 1 and base.value is not None:
            value = int(base.value)
            if not scalar_in_declared_domain(value, regions[0].bits):
                return PrivateLaneVariant(
                    None, f"{param}'s base value is outside its declared type")
            shadow = draw_distinct_scalar(value, rng, bits=regions[0].bits)
            lines.append(f"long {param}{SHADOW_SUFFIX} = {shadow};")
        elif kinds == {"buffer"} and len(base.buffers or ()) == 1:
            data = _buffer_bytes(base.buffers[0])
            if data is None:
                return PrivateLaneVariant(None, f"{param}'s buffer is unreadable")
            private = set()
            for region in regions:
                end = region.offset + region.byte_size
                if end > len(data):
                    return PrivateLaneVariant(
                        None, f"{param}'s private_in range runs past the input")
                private.update(range(region.offset, end))
            drawn = draw_distinct_bytes(data, private, rng)
            lines.append(f"unsigned char {param}{SHADOW_SUFFIX}[{len(drawn)}] = "
                         f'bytes("0x{drawn.hex()}", {len(drawn)});')
        else:
            return PrivateLaneVariant(
                None, f"{param} is not one buffer or one scalar")
    text = (input_text.rstrip("\n") + "\n\n"
            "// private-lane variant (root input screen): each private_in byte "
            f"of the shadow lane drawn unequal to the base lane, seed {base_digest}\n"
            + "".join(f"// @private\n{line}\n" for line in lines))
    variant = complete_shadow_lanes(
        contract.shadow_params, parse_input_text(text, field_sizes=field_sizes))
    relation = classify_entry_lanes(contract, variant)
    if relation.relation != ENTRY_LANE_PRECONDITION:
        return PrivateLaneVariant(
            None, "the variant does not satisfy the entry precondition: "
            + str(relation.detail)[:300])
    return PrivateLaneVariant(text, None)


def generate_c_template(pkg_path):
    """Generate a C-style .input template from a compiled package.

    Returns the template as a string.
    """
    ctx = _load_template_context(pkg_path)
    entries = _with_havoc_entries(ctx["json_template"], ctx["havoc_vars"])
    return _render_c_input(
        ctx["name"], entries, ctx["params_map"], ctx["c_params"])
