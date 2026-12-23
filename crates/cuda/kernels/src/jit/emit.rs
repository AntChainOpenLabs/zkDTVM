//! CUDA source emission for planned evaluator groups.

use super::{
    analyze::{gate_operands, GateDag, LeafKind},
    E,
};
use prover_core::ir::program::{Node, Program};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

/// Emit the leading cubic coefficient and return its estimated arithmetic cost.
pub(super) fn emit_cubic_group(
    code: &mut String,
    group: usize,
    program: &Program<E>,
    dag: &GateDag,
    leaves: &[Option<LeafKind>],
    tiled: bool,
    slope_columns: &mut BTreeSet<usize>,
    ext_base: &[bool],
) -> usize {
    let degree = |node: usize| program.info[node].row_degree;
    let inner_degree = 3 - dag.factor.map_or(0, degree);
    let has_cubic = dag.sinks.keys().any(|&root| degree(root) == inner_degree);
    let tile = if tiled { ", const QuinticExt *tile" } else { "" };
    writeln!(code, "__device__ __noinline__ QuinticExt eval_cubic_g{group}(const GateExtLaunchArgs &a, unsigned pair{tile}) {{").unwrap();
    if !has_cubic {
        code.push_str("    return QuinticExt::zero();\n}\n");
        return 0;
    }

    let operands = |id| match (leaves[id], &program.nodes[id]) {
        (None, Node::Add(a, b) | Node::Sub(a, b)) => {
            [*a, *b].map(|child| (degree(child) == degree(id)).then_some(child))
        }
        (leaf, node) => gate_operands(node, leaf),
    };
    let words = |id: usize| if ext_base[id] { 1usize } else { 5 };
    let mut needed = BTreeSet::new();
    needed.extend(dag.sinks.keys().copied().filter(|&id| degree(id) == inner_degree));
    needed.extend(dag.factor);
    for &id in dag.order.iter().rev() {
        if needed.contains(&id) {
            needed.extend(operands(id).into_iter().flatten());
        }
    }
    let mut cost = 0;
    code.push_str("    QuinticExt acc = QuinticExt::zero();\n");
    for &id in &dag.order {
        if !needed.contains(&id) {
            continue;
        }
        // A copy is free. A product costs one base multiplication per pair of words.
        cost += match (leaves[id], &program.nodes[id]) {
            (Some(LeafKind::ConstBaseLit(_)), _) => 0,
            (Some(_), _) => words(id),
            (_, Node::Mul(x, y)) => words(*x) * words(*y),
            (_, Node::Add(..) | Node::Sub(..)) => match operands(id) {
                [Some(_), Some(_)] => words(id),
                [None, Some(_)] if matches!(program.nodes[id], Node::Sub(..)) => words(id),
                _ => 0,
            },
            _ => words(id),
        };
        let expr = match leaves[id] {
            Some(LeafKind::ConstBaseLit(value)) => format!("Field({value}u)"),
            Some(LeafKind::ConstBaseSlot(slot)) => {
                format!("static_cast<const Field *>(a.const_base)[{slot}]")
            }
            Some(LeafKind::ConstExtSlot(slot)) => {
                format!("static_cast<const QuinticExt *>(a.const_ext)[{slot}]")
            }
            Some(LeafKind::Main(col)) if tiled => {
                slope_columns.insert(col);
                format!("tile[32 * {col}u]")
            }
            Some(LeafKind::Main(col)) => format!("folded_slope(a.orig, {col}, pair)"),
            Some(LeafKind::Prep(col)) => {
                format!("folded_slope(a.orig, {}, pair)", program.main_width + col)
            }
            Some(LeafKind::Extra(col)) => format!(
                "folded_slope(a.orig, {}, pair)",
                program.main_width + program.prep_width + col
            ),
            Some(LeafKind::First) => {
                "(pair == 0 ? a.pos.first_scale.neg() : QuinticExt::zero())".into()
            }
            Some(LeafKind::Last) => {
                "(pair + 1 == a.pos.total_pairs ? a.pos.last_scale : QuinticExt::zero())".into()
            }
            Some(LeafKind::Index) => "Field::from_u32_dynamic(1u << a.pos.round_k)".into(),
            Some(LeafKind::ColumnSum { .. }) => unreachable!("cubic kernel uses narrow gates"),
            None => match program.nodes[id] {
                Node::Add(a, b) | Node::Sub(a, b) => {
                    let subtract = matches!(program.nodes[id], Node::Sub(..));
                    match operands(id) {
                        [Some(_), Some(_)] if subtract => format!("v{a} - v{b}"),
                        [Some(_), Some(_)] => format!("v{a} + v{b}"),
                        [Some(_), None] => format!("v{a}"),
                        [None, Some(_)] if subtract => format!("v{b}.neg()"),
                        [None, Some(_)] => format!("v{b}"),
                        _ => unreachable!(),
                    }
                }
                Node::Mul(a, b) if a == b => format!("v{a}.sqr()"),
                Node::Mul(a, b) => format!("v{a} * v{b}"),
                Node::Neg(a) => format!("v{a}.neg()"),
                _ => unreachable!(),
            },
        };
        writeln!(code, "    const auto v{id} = {expr};").unwrap();
        if dag.factor == Some(id) {
            writeln!(code, "    const QuinticExt factor = QuinticExt(v{id});").unwrap();
            code.push_str("    if ((factor.bases[0].val | factor.bases[1].val | factor.bases[2].val | factor.bases[3].val | factor.bases[4].val) == 0u) return QuinticExt::zero();\n");
        }
        if degree(id) == inner_degree {
            for &slot in dag.sinks.get(&id).into_iter().flatten() {
                cost += 30;
                writeln!(
                    code,
                    "    acc = acc + static_cast<const QuinticExt *>(a.weights)[{slot}] * v{id};"
                )
                .unwrap();
            }
        }
    }
    match dag.factor {
        Some(factor) => writeln!(code, "    return acc * v{factor};\n}}").unwrap(),
        None => code.push_str("    return acc;\n}\n"),
    }
    cost + 25 * usize::from(dag.factor.is_some())
}

/// Render indexed evaluator templates. Constant or evenly spaced indices require
/// no device table. Other indices use a read-only array shared by the warp.
pub(super) fn emit_gate_families(
    code: &mut String,
    functions: &[(String, Vec<usize>)],
    raw: bool,
) -> Vec<usize> {
    let mut starts = Vec::with_capacity(functions.len());
    let kind = if raw { "raw" } else { "ext" };
    for run in functions.chunk_by(|a, b| a.0 == b.0) {
        let first = starts.len();
        starts.resize(first + run.len(), first);
        let template = run[0].0.replace('$', &first.to_string());
        let mut pieces = template.split('@');
        let mut function = pieces.next().unwrap().to_owned();
        for (i, rest) in pieces.enumerate() {
            let initial = run[0].1[i] as i64;
            let step = run.get(1).map_or(0, |f| f.1[i] as i64 - initial);
            if run.iter().enumerate().all(|(j, f)| f.1[i] as i64 == initial + j as i64 * step) {
                if step == 0 {
                    write!(function, "{initial}").unwrap();
                } else {
                    write!(function, "({initial} + ({step}) * variant)").unwrap();
                }
            } else {
                let name = format!("index_{kind}_{first}_{i}");
                write!(code, "__device__ const unsigned {name}[] = {{").unwrap();
                for f in run {
                    write!(code, "{},", f.1[i]).unwrap();
                }
                code.push_str("};\n");
                write!(function, "{name}[variant]").unwrap();
            }
            function.push_str(rest);
        }
        code.push_str(&function);
    }
    starts
}

pub(super) fn emit_group_fn(
    code: &mut String,
    g_idx: usize,
    raw: bool,
    affine_pair: bool,
    program: &Program<E>,
    dag: &GateDag,
    leaf_of: &[Option<LeafKind>],
    is_base: &[bool],
    prep_base_col: usize,
    extra_base_col: usize,
    tile_width: usize,
    mut indices: Option<&mut Vec<usize>>,
) {
    let variant = if indices.is_some() { ", unsigned variant" } else { "" };
    let g_idx = if indices.is_some() { "$".to_owned() } else { g_idx.to_string() };
    let mut parameter = |index: usize| {
        if let Some(ids) = &mut indices {
            ids.push(index);
            "@".to_owned()
        } else {
            index.to_string()
        }
    };
    let raw_pair = raw && affine_pair;
    let ext_type = if raw_pair { "AffinePair" } else { "QuinticExt" };
    let base_type = if raw_pair { "RawPair" } else { "Field" };
    let reader = if affine_pair { "pair" } else { "ext" };
    let suffix = "ext";
    let mut uses = dag.uses.clone();

    // Slot allocator with free-list recycling for bounded register footprint.
    #[derive(Clone, Copy)]
    enum ValRef {
        Lit(u32),
        BaseSlot(usize),
        ExtSlot(usize),
    }

    let mut base_slots = 0usize;
    let mut ext_slots = 0usize;
    let mut free_base = Vec::<usize>::new();
    let mut free_ext = Vec::<usize>::new();
    let mut node_ref = BTreeMap::<usize, ValRef>::new();
    let mut body = String::new();

    let fmt_ref = |v: ValRef| -> String {
        match v {
            ValRef::Lit(m) => format!("Field({m}u)"),
            ValRef::BaseSlot(s) => format!("b{s}"),
            ValRef::ExtSlot(s) => format!("e{s}"),
        }
    };

    for &id in &dag.order {
        let b_type = is_base[id];
        let assigned = if let Some(leaf) =
            leaf_of[id].filter(|v| !matches!(v, LeafKind::ColumnSum { .. }))
        {
            match leaf {
                LeafKind::ColumnSum { .. } => unreachable!(),
                LeafKind::ConstBaseLit(m) => ValRef::Lit(m),
                LeafKind::ConstBaseSlot(s) => {
                    let dst = free_base.pop().unwrap_or_else(|| {
                        let k = base_slots;
                        base_slots += 1;
                        k
                    });
                    writeln!(body, "    b{dst} = cb[{}];", parameter(s)).unwrap();
                    ValRef::BaseSlot(dst)
                }
                LeafKind::ConstExtSlot(s) => {
                    let dst = free_ext.pop().unwrap_or_else(|| {
                        let k = ext_slots;
                        ext_slots += 1;
                        k
                    });
                    writeln!(body, "    e{dst} = ce[{}];", parameter(s)).unwrap();
                    ValRef::ExtSlot(dst)
                }
                LeafKind::Main(c) => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        if tile_width != 0 {
                            let header = program.kernel_hints.shared_lane_header;
                            let slot = if header == 0 {
                                c % tile_width
                            } else if c <= header {
                                c
                            } else {
                                header + 1 + (c - header) % (tile_width - header - 1)
                            };
                            writeln!(body, "    b{dst} = tile[32 * {slot}u];").unwrap();
                        } else {
                            writeln!(body, "    b{dst} = rd_raw(a.main_raw, {}, pair, fx, fs, x, s, is_replay, is_pad);", parameter(c)).unwrap();
                        }
                        ValRef::BaseSlot(dst)
                    } else {
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        if tile_width != 0 {
                            writeln!(body, "    e{dst} = tile[32 * {c}u];").unwrap();
                        } else {
                            writeln!(
                                body,
                                "    e{dst} = rd_{reader}(a.orig, {}, pair, fx, x, is_pad);",
                                parameter(c)
                            )
                            .unwrap();
                        }
                        ValRef::ExtSlot(dst)
                    }
                }
                LeafKind::Prep(c) => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        writeln!(body, "    b{dst} = rd_raw(a.prep_raw, {}, pair, fx, fs, x, s, is_replay, is_pad);", parameter(c)).unwrap();
                        ValRef::BaseSlot(dst)
                    } else {
                        let col = prep_base_col + c;
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        writeln!(
                            body,
                            "    e{dst} = rd_{reader}(a.orig, {}, pair, fx, x, is_pad);",
                            parameter(col)
                        )
                        .unwrap();
                        ValRef::ExtSlot(dst)
                    }
                }
                LeafKind::Extra(c) => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        writeln!(body, "    b{dst} = rd_raw(a.extra_raw, {}, pair, fx, fs, x, s, is_replay, is_pad);", parameter(c)).unwrap();
                        ValRef::BaseSlot(dst)
                    } else {
                        let col = extra_base_col + c;
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        writeln!(
                            body,
                            "    e{dst} = rd_{reader}(a.orig, {}, pair, fx, x, is_pad);",
                            parameter(col)
                        )
                        .unwrap();
                        ValRef::ExtSlot(dst)
                    }
                }
                LeafKind::First => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        writeln!(
                            body,
                            "    b{dst} = eval_first_raw(pair, fx, fs, is_replay, is_pad);"
                        )
                        .unwrap();
                        ValRef::BaseSlot(dst)
                    } else {
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        writeln!(
                            body,
                            "    e{dst} = eval_first_{suffix}(a.pos, pair, fx, is_pad);"
                        )
                        .unwrap();
                        ValRef::ExtSlot(dst)
                    }
                }
                LeafKind::Last => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        writeln!(body, "    b{dst} = eval_last_raw(pair, a.total_pairs, fx, fs, is_replay, is_pad);").unwrap();
                        ValRef::BaseSlot(dst)
                    } else {
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        writeln!(body, "    e{dst} = eval_last_{suffix}(a.pos, pair, fx, is_pad);")
                            .unwrap();
                        ValRef::ExtSlot(dst)
                    }
                }
                LeafKind::Index => {
                    if raw {
                        let dst = free_base.pop().unwrap_or_else(|| {
                            let k = base_slots;
                            base_slots += 1;
                            k
                        });
                        writeln!(body, "    b{dst} = eval_index_raw(pair, fx, fs, is_replay);")
                            .unwrap();
                        ValRef::BaseSlot(dst)
                    } else {
                        let dst = free_ext.pop().unwrap_or_else(|| {
                            let k = ext_slots;
                            ext_slots += 1;
                            k
                        });
                        writeln!(body, "    e{dst} = eval_index_{suffix}(a.pos, pair, fx);")
                            .unwrap();
                        ValRef::ExtSlot(dst)
                    }
                }
            }
        } else {
            let expr = if let Some(LeafKind::ColumnSum { seed, column, weight, count, bias }) =
                leaf_of[id]
            {
                let seed = fmt_ref(node_ref[&seed]);
                if raw {
                    format!("{seed} + column_sum_raw(a, {column}, {weight}, {count}, Field({bias}u), pair, x, s, is_replay, is_pad)")
                } else {
                    format!("{seed} + column_sum_ext(a, {column}, {weight}, {count}, Field({bias}u), pair, x, is_pad)")
                }
            } else {
                match program.nodes[id] {
                    Node::Add(a, b) => {
                        format!("{} + {}", fmt_ref(node_ref[&a]), fmt_ref(node_ref[&b]))
                    }
                    Node::Sub(a, b) => {
                        format!("{} - {}", fmt_ref(node_ref[&a]), fmt_ref(node_ref[&b]))
                    }
                    Node::Mul(a, b) => {
                        let ra = node_ref[&a];
                        let rb = node_ref[&b];
                        if a == b && matches!(ra, ValRef::BaseSlot(_) | ValRef::ExtSlot(_)) {
                            format!("{}.sqr()", fmt_ref(ra))
                        } else {
                            format!("{} * {}", fmt_ref(ra), fmt_ref(rb))
                        }
                    }
                    Node::Neg(a) => format!("{}.neg()", fmt_ref(node_ref[&a])),
                    _ => unreachable!("non-op gate node"),
                }
            };

            // Retire children before allocating destination slot so dst can reuse a dead child's register!
            let mut retire = |child: usize| {
                if let Some(cnt) = uses.get_mut(&child) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        match node_ref[&child] {
                            ValRef::BaseSlot(s) => free_base.push(s),
                            ValRef::ExtSlot(s) => free_ext.push(s),
                            ValRef::Lit(_) => {}
                        }
                    }
                }
            };
            for child in gate_operands(&program.nodes[id], leaf_of[id]).into_iter().flatten() {
                retire(child);
            }

            if b_type {
                let dst = free_base.pop().unwrap_or_else(|| {
                    let k = base_slots;
                    base_slots += 1;
                    k
                });
                writeln!(body, "    b{dst} = {expr};").unwrap();
                ValRef::BaseSlot(dst)
            } else {
                let dst = free_ext.pop().unwrap_or_else(|| {
                    let k = ext_slots;
                    ext_slots += 1;
                    k
                });
                writeln!(body, "    e{dst} = {expr};").unwrap();
                ValRef::ExtSlot(dst)
            }
        };

        node_ref.insert(id, assigned);

        if dag.factor == Some(id) {
            let value = fmt_ref(assigned);
            let zero = match assigned {
                ValRef::ExtSlot(_) if raw_pair => format!("{value}.is_zero()"),
                ValRef::ExtSlot(_) => format!("({value}.bases[0].val | {value}.bases[1].val | {value}.bases[2].val | {value}.bases[3].val | {value}.bases[4].val) == 0u"),
                ValRef::BaseSlot(_) if raw_pair => format!("{value}.is_zero()"),
                _ => format!("{value}.val == 0u"),
            };
            if affine_pair && !raw {
                writeln!(body, "    if (__all_sync(3u << (threadIdx.x & 30u), {zero})) return QuinticExt::zero();").unwrap();
            } else {
                writeln!(body, "    if ({zero}) return {ext_type}::zero();").unwrap();
            }
        }
        if let Some(sinks) = dag.sinks.get(&id) {
            for &rs in sinks {
                let rs = parameter(rs);
                match assigned {
                    ValRef::Lit(m) => {
                        writeln!(body, "    acc = acc + w[{rs}].mul_base(Field({m}u));").unwrap()
                    }
                    ValRef::BaseSlot(s) => {
                        if raw_pair {
                            writeln!(body, "    acc = acc + weighted_pair(w[{rs}], b{s});").unwrap()
                        } else {
                            writeln!(body, "    acc = acc + w[{rs}].mul_base(b{s});").unwrap()
                        }
                    }
                    ValRef::ExtSlot(s) => {
                        writeln!(body, "    acc = acc + w[{rs}] * e{s};").unwrap()
                    }
                }
            }
            let count = uses.get_mut(&id).unwrap();
            *count -= sinks.len();
            if *count == 0 {
                match assigned {
                    ValRef::BaseSlot(s) => free_base.push(s),
                    ValRef::ExtSlot(s) => free_ext.push(s),
                    ValRef::Lit(_) => {}
                }
            }
        }
    }

    if raw_pair {
        let tile = if tile_width != 0 { ", const RawPair *tile" } else { "" };
        writeln!(code, "__device__ __noinline__ AffinePair eval_raw_pair_g{g_idx}(const GateRawLaunchArgs &a, unsigned pair, unsigned s, bool is_replay, bool is_pad{tile}) {{").unwrap();
        code.push_str("    constexpr unsigned x = 2;\n    const RawPair fx(Field::from_u32_static(2), Field::from_u32_static(3)); const Field fs = Field::from_u32_dynamic(s);\n");
    } else if raw {
        writeln!(
            code,
            "__device__ __noinline__ QuinticExt eval_raw_g{g_idx}(const GateRawLaunchArgs &a, unsigned pair, unsigned x, unsigned s, bool is_replay, bool is_pad{variant}) {{"
        )
        .unwrap();
        writeln!(code, "    const Field fx = Field::from_u32_dynamic(x); (void)fx;").unwrap();
        writeln!(code, "    const Field fs = Field::from_u32_dynamic(s); (void)fs;").unwrap();
    } else if tile_width != 0 {
        writeln!(code, "__device__ __noinline__ QuinticExt eval_tile_g{g_idx}(const GateExtLaunchArgs &a, unsigned pair, const QuinticExt *tile, unsigned x) {{").unwrap();
        code.push_str(
            "    constexpr bool is_pad = false; const Field fx = Field::from_u32_dynamic(x);\n",
        );
    } else if affine_pair {
        writeln!(code, "__device__ __noinline__ QuinticExt eval_affine_pair_g{g_idx}(const GateExtLaunchArgs &a, unsigned pair) {{").unwrap();
        code.push_str("    const unsigned x = 2u + (threadIdx.x & 1u); constexpr bool is_pad = false; const Field fx = Field::from_u32_dynamic(x);\n");
    } else {
        writeln!(
            code,
            "__device__ __noinline__ QuinticExt eval_ext_g{g_idx}(const GateExtLaunchArgs &a, unsigned pair, unsigned x, bool is_pad{variant}) {{"
        )
        .unwrap();
        writeln!(code, "    const Field fx = Field::from_u32_dynamic(x); (void)fx;").unwrap();
    }
    writeln!(code, "    const Field *cb = static_cast<const Field*>(a.const_base); (void)cb;")
        .unwrap();
    writeln!(
        code,
        "    const QuinticExt *ce = static_cast<const QuinticExt*>(a.const_ext); (void)ce;"
    )
    .unwrap();
    writeln!(code, "    const QuinticExt *w = static_cast<const QuinticExt*>(a.weights); (void)w;")
        .unwrap();
    writeln!(code, "    {ext_type} acc = {ext_type}::zero();").unwrap();
    if base_slots > 0 {
        write!(code, "    {base_type} ").unwrap();
        for s in 0..base_slots {
            if s > 0 {
                code.push_str(", ");
            }
            write!(code, "b{s}").unwrap();
        }
        writeln!(code, ";").unwrap();
    }
    if ext_slots > 0 {
        write!(code, "    {ext_type} ").unwrap();
        for s in 0..ext_slots {
            if s > 0 {
                code.push_str(", ");
            }
            write!(code, "e{s}").unwrap();
        }
        writeln!(code, ";").unwrap();
    }
    code.push_str(&body);
    if let Some(factor) = dag.factor {
        writeln!(code, "    return acc * {};\n}}", fmt_ref(node_ref[&factor])).unwrap();
    } else {
        writeln!(code, "    return acc;\n}}").unwrap();
    }
}
