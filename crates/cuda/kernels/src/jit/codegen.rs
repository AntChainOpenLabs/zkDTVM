//! Static constraint analysis and generation of CUDA gate kernels.

use super::{
    analyze::{
        bind_column_sums, ext_round_base_nodes, factor_roots, gate_operands,
        independent_lane_roots, is_base_ext, partition_roots, structurally_base_nodes, GateDag,
        LeafKind,
    },
    cache::CUBIN_CACHE_VERSION,
    emit::{emit_cubic_group, emit_gate_families, emit_group_fn},
    module::GateStaticSpec,
    E, F,
};
use p3_field::AbstractExtensionField;
use prover_core::ir::program::{Known, Node, Program, RowVar, Source};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

// Slope groups in one lane share an equality factor and a reduction bucket,
// so their parts can move between warps.
fn balance_slopes(launches: &mut [Vec<usize>], costs: &[usize]) {
    let warps = launches.len();
    let mut parts: Vec<_> = launches.iter().flatten().copied().collect();
    parts.sort_unstable_by_key(|&part| (std::cmp::Reverse(costs[part]), part));
    let mut loads = vec![0; warps];
    let mut plan = vec![Vec::new(); warps];
    for part in parts {
        let warp = (0..warps).min_by_key(|&i| (loads[i], plan[i].len())).unwrap();
        loads[warp] += costs[part];
        plan[warp].push(part);
    }
    let original_loads =
        launches.iter().map(|parts| parts.iter().map(|&i| costs[i]).sum::<usize>());
    if plan.iter().all(|parts| !parts.is_empty()) && loads.into_iter().max() < original_loads.max()
    {
        launches.swap_with_slice(&mut plan);
    }
}

fn emit_tile_columns(code: &mut String, name: &str, cols: &BTreeSet<usize>) {
    let entries = cols.iter().map(usize::to_string).collect::<Vec<_>>();
    writeln!(code, "#define {name}_COUNT {}", entries.len()).unwrap();
    writeln!(code, "__device__ __constant__ unsigned {name}_COLS[] = {{{}}};", entries.join(","))
        .unwrap();
}

fn field_monty_u32(f: F) -> u32 {
    unsafe { std::mem::transmute::<F, u32>(f) }
}

/// Narrow scalar programs can retain low-round bit planes; wide packed lanes use dense Ext5 folds.
pub fn uses_boolean_basis(main_width: usize) -> bool {
    main_width <= 96
}

/// The scalar step-count table can retain bit planes with up to 104 main columns.
pub fn uses_paired_basis(program: &Program<E>) -> bool {
    uses_boolean_basis(program.main_width)
        || (program.main_width <= 104
            && program.prep_width == 0
            && program.public_width != 0
            && program.step_count.is_some())
}

pub(super) fn generate_cuda_source(program: &Program<E>, placed: bool) -> (GateStaticSpec, String) {
    let raw_base = structurally_base_nodes(program);
    let ext_base = ext_round_base_nodes(program, &raw_base);

    // Deduplicate nonlinear gate roots while preserving deterministic order.
    let mut unique_roots = Vec::<usize>::new();
    let mut root_slot_map = BTreeMap::<usize, usize>::new();
    let mut gate_to_root = Vec::<(usize, usize)>::new();
    let mut degree = 0usize;
    for (gate_idx, &node_id) in program.gates.iter().enumerate() {
        if program.info[node_id].row_degree <= 1 {
            continue;
        }
        degree = degree.max(program.info[node_id].row_degree);
        let slot = *root_slot_map.entry(node_id).or_insert_with(|| {
            let s = unique_roots.len();
            unique_roots.push(node_id);
            s
        });
        gate_to_root.push((gate_idx, slot));
    }

    let base_gates = unique_roots.iter().all(|&r| raw_base[r]);

    // Reachable nodes from nonlinear roots (stopping at row_degree == 0).
    let mut reachable = vec![false; program.nodes.len()];
    for &r in &unique_roots {
        reachable[r] = true;
    }
    for i in (0..program.nodes.len()).rev() {
        if !reachable[i] || program.info[i].row_degree == 0 {
            continue;
        }
        match program.nodes[i] {
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => {
                reachable[a] = true;
                reachable[b] = true;
            }
            Node::Neg(a) => reachable[a] = true,
            _ => {}
        }
    }

    // Collect row_degree == 0 dynamic constants and positional metadata.
    let mut const_base_nodes = Vec::new();
    let mut const_ext_nodes = Vec::new();
    let mut extra_vars = Vec::<RowVar>::new();
    let mut extra_slot = BTreeMap::<RowVar, usize>::new();
    let mut uses_first = false;
    let mut uses_last = false;
    let mut uses_varying_position = placed;

    let mut get_extra = |var: RowVar| -> usize {
        *extra_slot.entry(var).or_insert_with(|| {
            let s = extra_vars.len();
            extra_vars.push(var);
            s
        })
    };

    let mut leaf_of = vec![None::<LeafKind>; program.nodes.len()];
    for (i, node) in program.nodes.iter().enumerate() {
        if !reachable[i] {
            continue;
        }
        if program.info[i].row_degree == 0 {
            if let Node::Constant(c) = *node {
                if is_base_ext(c) {
                    leaf_of[i] =
                        Some(LeafKind::ConstBaseLit(field_monty_u32(c.as_base_slice()[0])));
                    continue;
                }
            }
            if raw_base[i] {
                let s = const_base_nodes.len();
                const_base_nodes.push(i);
                leaf_of[i] = Some(LeafKind::ConstBaseSlot(s));
            } else {
                let s = const_ext_nodes.len();
                const_ext_nodes.push(i);
                leaf_of[i] = Some(LeafKind::ConstExtSlot(s));
            }
            continue;
        }
        match *node {
            Node::Source(Source::Main(c)) => leaf_of[i] = Some(LeafKind::Main(c)),
            Node::Source(Source::Prep(c)) => leaf_of[i] = Some(LeafKind::Prep(c)),
            Node::Constant(c) => {
                if is_base_ext(c) {
                    leaf_of[i] =
                        Some(LeafKind::ConstBaseLit(field_monty_u32(c.as_base_slice()[0])));
                } else {
                    let s = const_ext_nodes.len();
                    const_ext_nodes.push(i);
                    leaf_of[i] = Some(LeafKind::ConstExtSlot(s));
                }
            }
            Node::Known(k) => match k {
                Known::First => {
                    if placed {
                        let s = get_extra(RowVar::First);
                        leaf_of[i] = Some(LeafKind::Extra(s));
                    } else {
                        uses_first = true;
                        leaf_of[i] = Some(LeafKind::First);
                    }
                }
                Known::Last => {
                    if placed {
                        let s = get_extra(RowVar::Last);
                        leaf_of[i] = Some(LeafKind::Extra(s));
                    } else {
                        uses_last = true;
                        leaf_of[i] = Some(LeafKind::Last);
                    }
                }
                Known::Index => {
                    uses_varying_position = true;
                    if placed {
                        let s = get_extra(RowVar::Index);
                        leaf_of[i] = Some(LeafKind::Extra(s));
                    } else {
                        leaf_of[i] = Some(LeafKind::Index);
                    }
                }
                Known::IndexLimb { origin, high } => {
                    uses_varying_position = true;
                    let s = get_extra(RowVar::IndexLimb { origin, high });
                    leaf_of[i] = Some(LeafKind::Extra(s));
                }
                Known::Scope => {
                    uses_varying_position = true;
                    let s = get_extra(RowVar::Scope);
                    leaf_of[i] = Some(LeafKind::Extra(s));
                }
                _ => unreachable!("row_degree > 0 non-positional Known"),
            },
            Node::Add(..) | Node::Sub(..) | Node::Neg(..) | Node::Mul(..) => {}
        }
    }

    // Scalar evaluators determine launch geometry. A two-point evaluator may
    // need smaller live ranges within the same launch group.
    let weighted = unique_roots
        .iter()
        .copied()
        .enumerate()
        .map(|(slot, root)| (root, slot))
        .collect::<Vec<_>>();
    let lane_roots = independent_lane_roots(program, &weighted);
    let header = program.kernel_hints.shared_lane_header;
    let shared = header != 0 && !placed && degree == 3 && base_gates && lane_roots.is_some();
    let lane_roots = lane_roots.filter(|_| program.main_width <= 180 || shared);
    if program.main_width > 180 && !shared {
        bind_column_sums(program, &reachable, &mut leaf_of);
    }
    // Evaluate the more register-intensive child first. A right-nested sum
    // otherwise retains every left column until the deepest term is evaluated.
    let mut pressure = Vec::<usize>::with_capacity(program.nodes.len());
    for (i, node) in program.nodes.iter().enumerate() {
        let rank = if reachable[i] {
            match gate_operands(node, leaf_of[i]) {
                [Some(a), Some(b)] => {
                    pressure[a].max(pressure[b]) + usize::from(pressure[a] == pressure[b])
                }
                [Some(a), None] => pressure[a],
                _ => usize::from(!matches!(leaf_of[i], Some(LeafKind::ConstBaseLit(_)))),
            }
        } else {
            0
        };
        pressure.push(rank);
    }
    let paired_basis = uses_paired_basis(program);
    let paired = !placed && degree == 3 && (paired_basis || lane_roots.is_some());
    let narrow_pair = paired && paired_basis;
    // These paired programs evaluate a single Ext5 element per thread.
    let scalar_pair = narrow_pair && (program.kernel_hints.full_cubic || program.main_width > 96);
    let ext_words = if paired && !scalar_pair && !shared { 10 } else { 5 };
    let scalar_words = if narrow_pair { 5 } else { ext_words };
    let partition = |live, operations| {
        partition_roots(
            program,
            &weighted,
            None,
            &leaf_of,
            &pressure,
            &ext_base,
            live,
            operations,
            scalar_words,
        )
    };
    let mut wide = program.main_width > 180 && !shared;
    let wide_budget = (36, 384);
    let mut groups =
        if wide { partition(wide_budget.0, wide_budget.1) } else { partition(56, 768) };
    if lane_roots.is_none() && !narrow_pair && !wide && groups.len() > 16 {
        wide = true;
        groups = partition(wide_budget.0, wide_budget.1);
    }
    let mut packed_groups = None;
    let mut lane_offsets = vec![0usize];
    if let Some(lanes) = lane_roots {
        groups.clear();
        for lane in lanes {
            // Each pair evaluator stays within one lane's live-value budget.
            groups.extend(partition_roots(
                program, &lane, None, &leaf_of, &pressure, &ext_base, 40, 384, ext_words,
            ));
            lane_offsets.push(groups.len());
        }
        packed_groups = Some((0..groups.len()).map(|i| vec![i]).collect::<Vec<_>>());
    } else if narrow_pair || (!wide && !placed && program.prep_width == 0 && groups.len() >= 4) {
        let factors = factor_roots(program, &unique_roots);
        let factored = factors
            .iter()
            .flat_map(|(&factor, roots)| {
                partition_roots(
                    program, roots, factor, &leaf_of, &pressure, &ext_base, 56, 768, ext_words,
                )
            })
            .collect::<Vec<_>>();
        if factored.len() <= 16 {
            groups = factored;
        } else {
            // Independent factor branches have disjoint live ranges.
            // Keep them in separate inline evaluators, sharing one launch
            // group and one weighted row reduction.
            let launch_count = if narrow_pair { groups.len().min(16) } else { groups.len() };
            let mut slots = vec![(0, Vec::new()); launch_count];
            let mut order = (0..factored.len()).collect::<Vec<_>>();
            order.sort_by_key(|&i| std::cmp::Reverse(factored[i].order.len()));
            for i in order {
                let (work, members) = slots.iter_mut().min_by_key(|(work, _)| *work).unwrap();
                *work += factored[i].order.len();
                members.push(i);
            }
            groups = factored;
            packed_groups = Some(slots.into_iter().map(|(_, pieces)| pieces).collect::<Vec<_>>());
        }
    }

    let group_degree = |dag: &GateDag| {
        dag.sinks
            .values()
            .flatten()
            .map(|&slot| program.info[unique_roots[slot]].row_degree)
            .max()
            .unwrap()
    };
    if packed_groups.is_none() && base_gates && (3..=4).contains(&degree) {
        let (live, operations) = if wide { wide_budget } else { (56, 768) };
        let separated = (2..=degree)
            .flat_map(|d| {
                let roots = weighted
                    .iter()
                    .copied()
                    .filter(|&(root, _)| program.info[root].row_degree == d)
                    .collect::<Vec<_>>();
                partition_roots(
                    program, &roots, None, &leaf_of, &pressure, &ext_base, live, operations,
                    ext_words,
                )
            })
            .collect::<Vec<_>>();
        let base_work = |dags: &[GateDag]| dags.iter().map(|d| d.order.len()).sum::<usize>();
        let replay_work = |dags: &[GateDag]| {
            dags.iter().map(|d| (1 + group_degree(d)) * d.order.len()).sum::<usize>()
        };
        if separated.len() <= groups.len()
            && base_work(&separated) <= base_work(&groups)
            && replay_work(&separated) < replay_work(&groups)
        {
            groups = separated;
        }
    }
    let mut launches =
        packed_groups.unwrap_or_else(|| (0..groups.len()).map(|i| vec![i]).collect());
    // A single tile has eight warps. Combine the two evaluations per warp
    // before applying the common row equality factor. Keep DAG boundaries
    // intact and let the replay schedule derive the maximum degree per sum.
    if narrow_pair
        && !wide
        && base_gates
        && program.kernel_hints.full_cubic
        && program.prep_width == 0
        && extra_vars.is_empty()
        && lane_offsets.len() == 1
        && launches.len() == 16
    {
        let second = launches.split_off(8);
        for (first, rest) in launches.iter_mut().zip(second) {
            first.extend(rest);
        }
    }
    let num_groups = launches.len();
    let parallel_points = !placed
        && program.prep_width == 0
        && program.public_width != 0
        && program.gates.len() >= 64
        && (32..=180).contains(&program.main_width);
    let subwarp_points = program.main_width > 380 && num_groups >= 8 && (3..=4).contains(&degree);
    let affine_pair = paired && !wide;
    let full_cubic = affine_pair && program.kernel_hints.full_cubic;
    let tile_cubic = full_cubic
        && narrow_pair
        && program.prep_width == 0
        && extra_vars.is_empty()
        && num_groups <= 16;
    let raw_pair = base_gates && !placed && !wide && degree == 3;
    if lane_offsets.len() == 1 {
        lane_offsets.push(num_groups);
    }
    let max_lane_groups = lane_offsets.windows(2).map(|r| r[1] - r[0]).max().unwrap();
    // Include the shared header and lane zero's active flag in each tile.
    let raw_tile = raw_pair
        && (header == 0 || shared)
        && (narrow_pair || lane_offsets.len() == 5)
        && (6..=16).contains(&max_lane_groups);
    let raw_tiles = if raw_tile { (lane_offsets.len() - 1) as u32 } else { 0 };
    let tile_width = if !raw_tile {
        0
    } else if shared {
        header + 1 + (program.main_width - header) / 4
    } else {
        program.main_width / raw_tiles as usize
    };
    let prep_base_col = program.main_width;
    let extra_base_col = program.main_width + program.prep_width;

    let mut code = String::with_capacity(16384 + program.nodes.len() * 40);
    code.push_str("#define QEXT_INLINE __device__ __forceinline__\n");
    code.push_str("#define RD_INLINE __device__ __forceinline__\n");
    writeln!(code, "#define FOLDED_BITS {}", u8::from(paired_basis)).unwrap();
    code.push_str(CUDA_PRELUDE);
    if leaf_of.iter().any(|node| matches!(node, Some(LeafKind::ColumnSum { .. }))) {
        code.push_str(CUDA_COLUMN_SUM);
    }
    if affine_pair || raw_pair {
        writeln!(code, "// zkdtvm-gates-affine-pair {CUBIN_CACHE_VERSION}").unwrap();
        code.push_str(CUDA_AFFINE_PAIR);
    }
    if raw_pair {
        code.push_str(CUDA_RAW_PAIR);
    }

    // Wide repeated constraint families differ only in source and weight indices.
    // Compile one device evaluator per consecutive family, retaining every gate.
    let share_families = wide && groups.len() >= 24;
    let mut family_starts = [Vec::new(), Vec::new()];
    if share_families {
        for (side, raw) in [true, false].into_iter().enumerate() {
            let functions = groups
                .iter()
                .map(|dag| {
                    let mut function = String::new();
                    let mut indices = Vec::new();
                    emit_group_fn(
                        &mut function,
                        0,
                        raw,
                        false,
                        program,
                        dag,
                        &leaf_of,
                        if raw { &raw_base } else { &ext_base },
                        prep_base_col,
                        extra_base_col,
                        0,
                        Some(&mut indices),
                    );
                    (function, indices)
                })
                .collect::<Vec<_>>();
            family_starts[side] = emit_gate_families(&mut code, &functions, raw);
        }
    } else {
        // Emit raw and ext device evaluators per group.
        for (g_idx, dag) in groups.iter().enumerate() {
            emit_group_fn(
                &mut code,
                g_idx,
                true,
                false,
                program,
                dag,
                &leaf_of,
                &raw_base,
                prep_base_col,
                extra_base_col,
                0,
                None,
            );
            emit_group_fn(
                &mut code,
                g_idx,
                false,
                false,
                program,
                dag,
                &leaf_of,
                &ext_base,
                prep_base_col,
                extra_base_col,
                0,
                None,
            );
            if affine_pair {
                emit_group_fn(
                    &mut code,
                    g_idx,
                    false,
                    true,
                    program,
                    dag,
                    &leaf_of,
                    &ext_base,
                    prep_base_col,
                    extra_base_col,
                    0,
                    None,
                );
            }
            if raw_pair {
                emit_group_fn(
                    &mut code,
                    g_idx,
                    true,
                    true,
                    program,
                    dag,
                    &leaf_of,
                    &raw_base,
                    prep_base_col,
                    extra_base_col,
                    tile_width,
                    None,
                );
            }
        }
    }

    // Dispatchers
    writeln!(
        code,
        "__device__ __forceinline__ QuinticExt dispatch_raw(unsigned g, const GateRawLaunchArgs &a, unsigned pair, unsigned x, unsigned s, bool is_replay, bool is_pad) {{"
    )
    .unwrap();
    writeln!(code, "    switch (g) {{").unwrap();
    for (g_idx, pieces) in launches.iter().enumerate() {
        write!(code, "    case {g_idx}: return ").unwrap();
        for (i, &part) in pieces.iter().enumerate() {
            if i != 0 {
                code.push_str(" + ");
            }
            if share_families {
                let first = family_starts[0][part];
                write!(code, "eval_raw_g{first}(a, pair, x, s, is_replay, is_pad, g - {first}u)")
                    .unwrap();
            } else {
                write!(code, "eval_raw_g{part}(a, pair, x, s, is_replay, is_pad)").unwrap();
            }
        }
        code.push_str(";\n");
    }
    writeln!(code, "    default: return QuinticExt::zero();\n    }}\n}}").unwrap();

    let dispatch_inline = if wide || parallel_points || subwarp_points || num_groups >= 6 {
        "__noinline__"
    } else {
        "__forceinline__"
    };
    writeln!(
        code,
        "__device__ {dispatch_inline} QuinticExt dispatch_ext(unsigned g, const GateExtLaunchArgs &a, unsigned pair, unsigned x, bool is_pad) {{"
    )
    .unwrap();
    writeln!(code, "    switch (g) {{").unwrap();
    for (g_idx, pieces) in launches.iter().enumerate() {
        write!(code, "    case {g_idx}: return ").unwrap();
        for (i, &part) in pieces.iter().enumerate() {
            if i != 0 {
                code.push_str(" + ");
            }
            if share_families {
                let first = family_starts[1][part];
                write!(code, "eval_ext_g{first}(a, pair, x, is_pad, g - {first}u)").unwrap();
            } else {
                write!(code, "eval_ext_g{part}(a, pair, x, is_pad)").unwrap();
            }
        }
        code.push_str(";\n");
    }
    writeln!(code, "    default: return QuinticExt::zero();\n    }}\n}}").unwrap();

    writeln!(code, "constexpr unsigned GATE_ROUND_POINTS = {degree}u;").unwrap();
    write!(code, "__device__ __constant__ unsigned GROUP_DEGREES[{num_groups}] = {{").unwrap();
    for pieces in &launches {
        let degree = pieces.iter().map(|&i| group_degree(&groups[i])).max().unwrap();
        write!(code, "{degree},").unwrap();
    }
    code.push_str("};\n");
    if parallel_points || subwarp_points {
        let ext = CUDA_KERNELS_TAIL.find("void gate_ext_kernel").unwrap();
        let begin =
            ext + CUDA_KERNELS_TAIL[ext..].find("    QuinticExt acc[GATE_ROUND_POINTS];").unwrap();
        code.push_str(&CUDA_KERNELS_TAIL[..begin]);
        if subwarp_points {
            code.push_str(CUDA_SUBWARP_POINTS);
        }
        if parallel_points {
            code.push_str(CUDA_PARALLEL_POINTS);
        }
        code.push_str(&CUDA_KERNELS_TAIL[begin..]);
    } else {
        code.push_str(CUDA_KERNELS_TAIL);
    }
    let first_split = base_gates && !placed && (2..=4).contains(&degree);
    if first_split && !raw_pair {
        code.push_str(CUDA_RAW_FIRST_SPLIT);
    }
    let mut r1_samples = 0;
    if raw_pair {
        code.push_str("__device__ __constant__ unsigned R1_NODES[] = {");
        for (g, parts) in launches.iter().enumerate() {
            let degree = parts.iter().map(|&i| group_degree(&groups[i])).max().unwrap();
            for s in 0..=degree {
                write!(code, "{},", 4 * g + s).unwrap();
                r1_samples += 1;
            }
        }
        code.push_str("};\n");
        let tile_param = if raw_tile { ", const RawPair *tile" } else { "" };
        let tile_arg = if raw_tile { ", tile" } else { "" };
        writeln!(code, "__device__ __forceinline__ AffinePair raw_pair_value(unsigned g, const GateRawLaunchArgs &a, unsigned pair, unsigned s, bool is_replay, bool is_pad{tile_param}) {{\n switch (g) {{").unwrap();
        for (g, parts) in launches.iter().enumerate() {
            write!(code, "case {g}: return ").unwrap();
            for (i, part) in parts.iter().enumerate() {
                if i != 0 {
                    code.push_str(" + ");
                }
                write!(code, "eval_raw_pair_g{part}(a, pair, s, is_replay, is_pad{tile_arg})")
                    .unwrap();
            }
            code.push_str(";\n");
        }
        code.push_str("default: return AffinePair::zero(); } }\n");
        if raw_tile {
            writeln!(code, "constexpr unsigned TILE_WIDTH = {tile_width}, TILE_PASSES = {}, R1_COUNT = {r1_samples};", max_lane_groups.div_ceil(8)).unwrap();
            let offsets = lane_offsets.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            writeln!(code, "__device__ __constant__ unsigned TILE_GROUPS[] = {{{offsets}}};")
                .unwrap();
            code.push_str("__device__ __constant__ unsigned R1_OFFSETS[] = {");
            let mut offset = 0;
            for parts in &launches {
                write!(code, "{offset},").unwrap();
                offset += 1 + parts.iter().map(|&i| group_degree(&groups[i])).max().unwrap();
            }
            code.push_str("};\n");
            if shared {
                writeln!(code, "#define TILE_HEADER {header}").unwrap();
            }
            code.push_str(CUDA_RAW_TILED_PAIR);
        } else {
            code.push_str(CUDA_RAW_PAIR_KERNEL);
            code.push_str(CUDA_RAW_FIRST_PAIR);
        }
    }
    if affine_pair {
        code.push_str("__device__ __noinline__ QuinticExt dispatch_affine_pair(unsigned g, const GateExtLaunchArgs &a, unsigned pair) {\n    switch (g) {\n");
        for (g_idx, pieces) in launches.iter().enumerate() {
            write!(code, "    case {g_idx}: return ").unwrap();
            for (i, &part) in pieces.iter().enumerate() {
                if i != 0 {
                    code.push_str(" + ");
                }
                write!(code, "eval_affine_pair_g{part}(a, pair)").unwrap();
            }
            code.push_str(";\n");
        }
        code.push_str("    default: return QuinticExt::zero();\n    }\n}\n");
        code.push_str(CUDA_AFFINE_PAIR_KERNEL);
        if full_cubic {
            code.push_str(CUDA_FULL_AFFINE_PAIR_KERNEL);
            let mut slope_columns = BTreeSet::new();
            let mut costs = Vec::with_capacity(groups.len());
            for (part, dag) in groups.iter().enumerate() {
                costs.push(emit_cubic_group(
                    &mut code,
                    part,
                    program,
                    dag,
                    &leaf_of,
                    tile_cubic,
                    &mut slope_columns,
                    &ext_base,
                ));
                if tile_cubic {
                    emit_group_fn(
                        &mut code,
                        part,
                        false,
                        false,
                        program,
                        dag,
                        &leaf_of,
                        &ext_base,
                        prep_base_col,
                        extra_base_col,
                        program.main_width,
                        None,
                    );
                }
            }
            if tile_cubic {
                writeln!(
                    code,
                    "#define CUBIC_COLUMNS {}\n#define CUBIC_GROUPS {}",
                    program.main_width, num_groups
                )
                .unwrap();
                code.push_str("__device__ __noinline__ QuinticExt dispatch_tile(unsigned g, const GateExtLaunchArgs &a, unsigned pair, const QuinticExt *tile, unsigned x) {\n switch (g) {\n");
                for (g, pieces) in launches.iter().enumerate() {
                    write!(code, "case {g}: return ").unwrap();
                    for (i, &part) in pieces.iter().enumerate() {
                        if i != 0 {
                            code.push_str(" + ");
                        }
                        write!(code, "eval_tile_g{part}(a,pair,tile,x)").unwrap();
                    }
                    code.push_str(";\n");
                }
                code.push_str("default: return QuinticExt::zero(); } }\n");
            }
            let mut slope_launches = launches;
            if tile_cubic && lane_offsets.len() == 2 && (2..=8).contains(&num_groups) {
                balance_slopes(&mut slope_launches, &costs);
            }
            let tile_param = if tile_cubic { ", const QuinticExt *tile" } else { "" };
            let tile_arg = if tile_cubic { ", tile" } else { "" };
            writeln!(code, "__device__ __noinline__ QuinticExt dispatch_cubic(unsigned g, const GateExtLaunchArgs &a, unsigned pair{tile_param}) {{\n    switch (g) {{").unwrap();
            for (g_idx, pieces) in slope_launches.iter().enumerate() {
                write!(code, "    case {g_idx}: return ").unwrap();
                for (i, &part) in pieces.iter().enumerate() {
                    if i != 0 {
                        code.push_str(" + ");
                    }
                    write!(code, "eval_cubic_g{part}(a, pair{tile_arg})").unwrap();
                }
                code.push_str(";\n");
            }
            code.push_str("    default: return QuinticExt::zero();\n    }\n}\n");
            if tile_cubic && !slope_columns.is_empty() && slope_columns.len() < program.main_width {
                emit_tile_columns(&mut code, "CUBIC_SLOPE", &slope_columns);
                // Only a single unplaced tile uses the main column numbering
                // directly. Ordinary evaluations also need lower-degree terms.
                if raw_tiles == 1
                    && header == 0
                    && !placed
                    && num_groups <= 8
                    && tile_width == program.main_width
                {
                    let mut ordinary = BTreeSet::new();
                    for dag in &groups {
                        for &id in &dag.order {
                            if let Some(LeafKind::Main(col)) = leaf_of[id] {
                                ordinary.insert(col);
                            }
                        }
                    }
                    if !ordinary.is_empty() && ordinary.len() < program.main_width {
                        emit_tile_columns(&mut code, "CUBIC_VALUE", &ordinary);
                    }
                }
            }
            code.push_str(CUDA_FULL_CUBIC_KERNEL);
        }
    }

    let spec = GateStaticSpec {
        num_groups,
        r1_samples,
        raw_tiles,
        unique_roots,
        gate_to_root,
        const_base_nodes,
        const_ext_nodes,
        extra_vars,
        uses_first,
        uses_last,
        uses_varying_position,
        base_gates,
        degree,
        first_split,
        affine_pair,
        full_cubic,
        cubic_bytes: if tile_cubic { (program.main_width * 32 * size_of::<E>()) as u32 } else { 0 },
        parallel_points,
        subwarp_points,
    };
    (spec, code)
}

const CUDA_COLUMN_SUM: &str = include_str!("../../cuda/jit/column_sum.cuh");

const CUDA_PRELUDE: &str = concat!(
    include_str!("../../cuda/packed_column.cuh"),
    include_str!("../../cuda/jit/prelude_0.cuh"),
    include_str!("../../cuda/quintic_product.cuh"),
    include_str!("../../cuda/jit/prelude_1.cuh"),
    include_str!("../../cuda/boolean_fold.cuh"),
    include_str!("../../cuda/jit/prelude_2.cuh")
);

const CUDA_RAW_FIRST_SPLIT: &str = include_str!("../../cuda/jit/raw_first_split.cuh");

const CUDA_AFFINE_PAIR: &str = include_str!("../../cuda/jit/affine_pair.cuh");

const CUDA_RAW_PAIR: &str = include_str!("../../cuda/jit/raw_pair.cuh");

const CUDA_RAW_TILED_PAIR: &str = include_str!("../../cuda/jit/raw_tiled_pair.cuh");

const CUDA_RAW_PAIR_KERNEL: &str = include_str!("../../cuda/jit/raw_pair_kernel.cuh");

const CUDA_RAW_FIRST_PAIR: &str = include_str!("../../cuda/jit/raw_first_pair.cuh");

const CUDA_AFFINE_PAIR_KERNEL: &str = include_str!("../../cuda/jit/affine_pair_kernel.cuh");

const CUDA_FULL_AFFINE_PAIR_KERNEL: &str =
    include_str!("../../cuda/jit/full_affine_pair_kernel.cuh");

const CUDA_FULL_CUBIC_KERNEL: &str = include_str!("../../cuda/jit/full_cubic_kernel.cuh");

const CUDA_KERNELS_TAIL: &str = include_str!("../../cuda/jit/kernels_tail.cuh");

const CUDA_PARALLEL_POINTS: &str = include_str!("../../cuda/jit/parallel_points.cuh");

const CUDA_SUBWARP_POINTS: &str = include_str!("../../cuda/jit/subwarp_points.cuh");
