//! 专用于独立、非计时的一帧。只改变片元调用链中的记账，不替换求交、输出或深度测试。
//! 合法非 helper 片元在原来的 discard **之前**或返回之前结账；光栅 helper 的外部写不生效。
//! 计数口径是插桩 draw 中可产生存储副作用的 invocation，不是屏幕唯一像素、SIMD lane、
//! 硬件指令、cache/TBDR 事件或非插桩 draw 的物理调度。raw_hits 是 trace_brick 非空返回；
//! shader_final_hits 是通过 q.z 裁剪并返回 Output 的次数，仍可能在固定功能深度测试中落败。
//! 邻查的 same_brick4 比较 owner 与相邻体素的**有符号、对齐 4³ 坐标**，不是缓存命中。
//! symbol_* 仅计 symbol_at 内的源码逻辑访问；不含 VS、代理自身 node(in.leaf) 或 DDA 载荷。
//! shape_* 是实际 trace_shape 调用（含 Uniform、同体素重复检测），不是场景唯一形状数；
//! axis/slope_back_or_parallel 对应 den <= 0，t_rejects 对应近平面之前或不优于已有 best。
//! 单 invocation 最多 10 个格 × 6 个轴面 × 32 次目录二分，局部 u32 不会溢出。

use std::fmt::Write as _;

const FROZEN: &str = include_str!("../../src/gpu/tree64/tree64.wgsl");
const SUPPORT: &str = include_str!("counters_support.wgsl");
const SHARDS: usize = 16 * 16;
const STEP_BINS: usize = 11; // mixed ray 检查 0..=10 格（而非跨越边界的次数）

macro_rules! schema {
    ($($key:ident),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum Id { $($key),+ }
        const KEYS: &[(&str, Id)] = &[$((stringify!($key), Id::$key)),+];
    };
}

schema! {
    fs_invocations, facing_discards, accepted_rays, accepted_front, accepted_back,
    raw_hits, raw_misses, depth_clip_discards, shader_final_hits, fs_discards,
    uniform_rays, mixed_rays, uniform_raw_hits, mixed_raw_hits,
    mixed_slab_misses, dda_exit_t, dda_exit_bounds, dda_exit_cap,
    dda_cells, dda_empty, dda_nonempty, dda_payload_reads,
    shape_calls, shape_full, shape_ramp, shape_outer_corner, shape_inner_corner, shape_hits,
    axis_planes, slope_planes, axis_back_or_parallel, slope_back_or_parallel,
    axis_t_rejects, slope_t_rejects, axis_bounds_rejects, slope_bounds_rejects,
    axis_self_coverage_rejects, slope_other_plane_rejects, axis_best_updates, slope_best_updates,
    axis_neighbor_calls, neighbor_same_brick4, neighbor_other_brick4, neighbor_mixed, neighbor_uniform,
    neighbor_air, neighbor_solid, axis_internal_rejects,
    symbol_at_calls, symbol_binary_root_reads, symbol_candidate_root_reads, symbol_directory_end,
    symbol_sector_mismatch, symbol_root_node_reads, symbol_node_reads, symbol_uniform_returns,
    symbol_branch_mask_tests, symbol_branch_absent, symbol_branch_ranks,
    symbol_leaf_mask_tests, symbol_leaf_absent, symbol_leaf_ranks, symbol_payload_reads,
}

const METRICS: usize = KEYS.len() + STEP_BINS;
const OVERFLOW: usize = METRICS * SHARDS;
/// binding 4 的精确 u32 字数。**整个**缓冲每帧先清零，包含末尾 sticky overflow 标志。
pub const WORDS: usize = OVERFLOW + 1;

fn unique(s: &str, needle: &str) -> usize {
    let mut matches = s.match_indices(needle);
    let (at, _) = matches
        .next()
        .unwrap_or_else(|| panic!("missing frozen counter hook: {needle}"));
    assert!(
        matches.next().is_none(),
        "ambiguous frozen counter hook: {needle}"
    );
    at
}

fn replace(s: &mut String, needle: &str, new: &str) {
    let at = unique(s, needle);
    s.replace_range(at..at + needle.len(), new);
}

fn before(s: &mut String, needle: &str, code: &str) {
    let at = unique(s, needle);
    s.insert_str(at, code);
}

fn after(s: &mut String, needle: &str, code: &str) {
    let at = unique(s, needle) + needle.len();
    s.insert_str(at, code);
}

// 冻结原文中，多行函数只有末尾的右花括号独占第 1 列。先精确匹配整个正文，再在
// 局部作用域内对每个插点要求恰好一次；不要求 VS 的源码或 VS 专用 helper 保持不变。
fn frozen_fn(signature: &str) -> &'static str {
    let start = unique(FROZEN, signature);
    let rest = &FROZEN[start..];
    let first = rest.lines().next().unwrap();
    if first.ends_with('}') {
        first
    } else {
        &rest[..rest.find("\n}").expect("frozen WGSL function terminator") + 2]
    }
}

fn instrument(s: &mut String, signature: &str, edit: fn(&mut String)) {
    let old = frozen_fn(signature);
    let mut f = old.to_owned();
    edit(&mut f);
    replace(s, old, &f);
}

// 保留公共 payload 供任何其他入口使用；只从这两处片元调用点接入克隆，仍用原 mask、
// rank、索引和实际的 bricks[...] 读取，既不重复读，也不凭返回值推测有无访问。
fn counted_payload() -> String {
    let mut f = frozen_fn("fn payload(").to_owned();
    replace(
        &mut f,
        "fn payload(n: vec4u, slot: u32)",
        "fn rca_payload(n: vec4u, slot: u32, neighbor: bool)",
    );
    before(
        &mut f,
        "if !has_bit",
        "if neighbor { rca_tick(c_symbol_leaf_mask_tests); }\n    ",
    );
    before(
        &mut f,
        "return 0u;",
        "if neighbor { rca_tick(c_symbol_leaf_absent); } ",
    );
    before(
        &mut f,
        "return bricks[",
        "if neighbor { rca_tick(c_symbol_leaf_ranks); rca_tick(c_symbol_payload_reads); } else { rca_tick(c_dda_payload_reads); }\n    ",
    );
    f
}

fn symbol(f: &mut String) {
    before(f, "let sector =", "rca_tick(c_symbol_at_calls);\n    ");
    before(
        f,
        "if less3(bitcast<vec3i>(root(m).xyz)",
        "rca_tick(c_symbol_binary_root_reads);\n        ",
    );
    after(
        f,
        "if lo == f.screen.z {",
        " rca_tick(c_symbol_directory_end);",
    );
    before(
        f,
        "let r = root(lo);",
        "rca_tick(c_symbol_candidate_root_reads);\n    ",
    );
    after(
        f,
        "if any(bitcast<vec3i>(r.xyz) != sector) {",
        " rca_tick(c_symbol_sector_mismatch);",
    );
    before(
        f,
        "var n = node(r.w);",
        "rca_tick(c_symbol_root_node_reads); rca_tick(c_symbol_node_reads);\n    ",
    );
    after(
        f,
        "\n        if n.w == UNIFORM {",
        " rca_tick(c_symbol_uniform_returns);",
    );
    after(
        f,
        "\n    if n.w == UNIFORM {",
        " rca_tick(c_symbol_uniform_returns);",
    );
    before(
        f,
        "if !has_bit(n,slot)",
        "rca_tick(c_symbol_branch_mask_tests);\n        ",
    );
    after(
        f,
        "if !has_bit(n,slot) {",
        " rca_tick(c_symbol_branch_absent);",
    );
    before(
        f,
        "n=node(n.z+rank(n,slot));",
        "rca_tick(c_symbol_branch_ranks); rca_tick(c_symbol_node_reads);\n        ",
    );
    replace(
        f,
        "return payload(n,ordinal(p & vec3i(3)));",
        "return rca_payload(n,ordinal(p & vec3i(3)),true);",
    );
}

fn shape(f: &mut String) {
    after(
        f,
        "let h=height(symbol&31u); let extent=f32(edge);",
        r#"
    rca_tick(c_shape_calls);
    if h.count==0u { rca_tick(c_shape_full); }
    else if h.count==1u { rca_tick(c_shape_ramp); }
    else { rca_tick(select(c_shape_outer_corner,c_shape_inner_corner,h.inner)); }"#,
    );
    before(
        f,
        "let axis=k/2u;",
        "rca_tick(select(c_slope_planes,c_axis_planes,k<6u));\n        ",
    );
    after(
        f,
        "if den<=0. {",
        " rca_tick(select(c_slope_back_or_parallel,c_axis_back_or_parallel,k<6u));",
    );
    after(
        f,
        "if t<f.right.w || t>=best.t {",
        " rca_tick(select(c_slope_t_rejects,c_axis_t_rejects,k<6u));",
    );
    after(
        f,
        "if !valid {",
        " rca_tick(select(c_slope_bounds_rejects,c_axis_bounds_rejects,k<6u));",
    );
    after(
        f,
        "if !covers(h,vec4f(p,den),dx,dy) {",
        " rca_tick(c_axis_self_coverage_rejects);",
    );
    before(
        f,
        "let adj=symbol_at(owner+vec3i(n));",
        r#"rca_tick(c_axis_neighbor_calls);
            let same = all((owner >> vec3u(2)) == ((owner+vec3i(n)) >> vec3u(2)));
            rca_tick(select(c_neighbor_other_brick4,c_neighbor_same_brick4,same));
            rca_tick(select(c_neighbor_uniform,c_neighbor_mixed,rca_local[c_mixed_rays]!=0u));
            "#,
    );
    after(
        f,
        "let adj=symbol_at(owner+vec3i(n));",
        "\n            rca_tick(select(c_neighbor_air,c_neighbor_solid,adj!=0u));",
    );
    after(
        f,
        "if adj!=0u && covers(height(adj&31u),vec4f(p-(vec3f(v)+n)*den,den),dx,dy) {",
        " rca_tick(c_axis_internal_rejects);",
    );
    after(
        f,
        "if !under(select(other,-other,h.inner),vec4f(p,den),dx,dy) {",
        " rca_tick(c_slope_other_plane_rejects);",
    );
    before(
        f,
        "best=Hit(t,n,owner,symbol);",
        "rca_tick(select(c_slope_best_updates,c_axis_best_updates,k<6u));\n        ",
    );
    before(
        f,
        "return best;",
        "if best.symbol!=0u { rca_tick(c_shape_hits); }\n    ",
    );
}

fn brick(f: &mut String) {
    after(f, "if n.w==UNIFORM {", " rca_tick(c_uniform_rays);");
    before(f, "var entry=f.right.w;", "rca_tick(c_mixed_rays);\n    ");
    after(
        f,
        "if o[a]<0. || o[a]>4. {",
        " rca_tick(c_mixed_slab_misses);",
    );
    after(f, "if entry>exit {", " rca_tick(c_mixed_slab_misses);");
    replace(
        f,
        "let s=payload(n,ordinal(v));",
        "rca_tick(c_dda_cells);\n        let s=rca_payload(n,ordinal(v),false);\n        rca_tick(select(c_dda_empty,c_dda_nonempty,s!=0u));",
    );
    after(f, "if next>exit {", " rca_tick(c_dda_exit_t);");
    after(
        f,
        "if v[axis]<0 || v[axis]>3 {",
        " rca_tick(c_dda_exit_bounds);",
    );
    // 到第 10 格不代表触发上限：最后一格 hit 或 break 仍算原退出原因。
    after(
        f,
        "rca_tick(c_dda_exit_bounds); break; }",
        "\n        if i==9u { rca_tick(c_dda_exit_cap); }",
    );
}

fn fragment(f: &mut String) {
    before(
        f,
        "if front==(in.back!=0u)",
        "rca_init(in.position.xy);\n    ",
    );
    after(
        f,
        "if front==(in.back!=0u) {",
        " rca_tick(c_facing_discards); rca_before_discard();",
    );
    before(
        f,
        "let pixel=",
        "rca_tick(c_accepted_rays); rca_tick(select(c_accepted_back,c_accepted_front,front));\n    ",
    );
    after(
        f,
        "let hit=trace_brick(o,r,in.box,node(in.leaf));",
        r#"
    let mixed = rca_local[c_mixed_rays]!=0u;
    if mixed { rca_tick(RCA_HIST + rca_local[c_dda_cells]); }"#,
    );
    after(
        f,
        "if hit.symbol==0u {",
        " rca_tick(c_raw_misses); rca_before_discard();",
    );
    before(
        f,
        "let q=f.clip*",
        "rca_tick(c_raw_hits); rca_tick(select(c_uniform_raw_hits,c_mixed_raw_hits,mixed));\n    ",
    );
    after(
        f,
        "if q.z<=0. || q.z>q.w {",
        " rca_tick(c_depth_clip_discards); rca_before_discard();",
    );
    before(
        f,
        "return Output(",
        "rca_tick(c_shader_final_hits); rca_publish();\n    ",
    );
}

/// 从产品原文或仅更改了代理 VS 的 tight 原文生成插桩模块。计时模式直接使用原 shader。
pub fn shader(original: &str) -> String {
    assert!(
        !original.contains("@binding(4)") && !original.contains("rca_words"),
        "diagnostic binding already present"
    );
    // 这些函数不改写，但计数解释依赖其原语义（如一次 node()/root() 恰读一个 vec4u）。
    for signature in [
        "fn ordinal(",
        "fn node(",
        "fn root(",
        "fn has_bit(",
        "fn rank(",
        "fn payload(",
        "fn less3(",
        "fn nonnegative(",
        "fn unit_cell(",
        "fn height(",
        "fn under(",
        "fn covers(",
        "fn face_code(",
        "fn miss(",
    ] {
        unique(original, frozen_fn(signature));
    }
    let mut s = original.to_owned();
    instrument(&mut s, "fn symbol_at(", symbol);
    instrument(&mut s, "fn trace_shape(", shape);
    instrument(&mut s, "fn trace_brick(", brick);
    instrument(&mut s, "@fragment fn fs(", fragment);
    let mut probe = String::new();
    for &(name, id) in KEYS {
        writeln!(probe, "const c_{name} = {}u;", id as usize).unwrap();
    }
    writeln!(probe, "const RCA_HIST = {}u;\nconst RCA_METRICS = {METRICS}u;\nconst RCA_SHARDS = {SHARDS}u;\nconst RCA_OVERFLOW = {OVERFLOW}u;", KEYS.len()).unwrap();
    probe.push_str(SUPPORT);
    probe.push('\n');
    probe.push_str(&counted_payload());
    probe.push('\n');
    probe.push_str(&s);
    probe
}

fn validate(t: &[u64; METRICS]) {
    use Id::*;
    let n = |id: Id| t[id as usize];
    macro_rules! parts {
        ($total:ident = $($part:ident)+) => {
            assert_eq!(n($total), 0 $(+ n($part))+, "counter conservation: {} = {}", stringify!($total), stringify!($($part)+));
        };
    }
    parts!(fs_invocations = facing_discards accepted_rays);
    parts!(accepted_rays = accepted_front accepted_back);
    parts!(accepted_rays = uniform_rays mixed_rays);
    parts!(accepted_rays = raw_hits raw_misses);
    parts!(raw_hits = uniform_raw_hits mixed_raw_hits);
    parts!(raw_hits = depth_clip_discards shader_final_hits);
    parts!(fs_discards = facing_discards raw_misses depth_clip_discards);
    parts!(fs_invocations = fs_discards shader_final_hits);
    assert!(n(uniform_raw_hits) <= n(uniform_rays));
    parts!(mixed_rays = mixed_slab_misses mixed_raw_hits dda_exit_t dda_exit_bounds dda_exit_cap);
    let hist = &t[KEYS.len()..];
    assert_eq!(
        n(mixed_rays),
        hist.iter().sum::<u64>(),
        "DDA histogram rays"
    );
    assert_eq!(
        n(dda_cells),
        hist.iter()
            .enumerate()
            .map(|(i, &v)| i as u64 * v)
            .sum::<u64>(),
        "DDA histogram cells"
    );
    assert_eq!(n(mixed_slab_misses), hist[0]);
    assert!(n(dda_exit_cap) <= hist[10]);
    parts!(dda_cells = dda_empty dda_nonempty);
    parts!(dda_payload_reads = dda_nonempty); // 占用 mask 置位的载荷必须非空
    parts!(shape_calls = uniform_rays dda_nonempty);
    parts!(shape_calls = shape_full shape_ramp shape_outer_corner shape_inner_corner);
    parts!(shape_hits = raw_hits); // 首个非空形状命中即退出该代理
    assert_eq!(n(axis_planes), 6 * n(shape_calls));
    assert_eq!(
        n(slope_planes),
        n(shape_ramp) + 2 * (n(shape_outer_corner) + n(shape_inner_corner))
    );
    parts!(axis_planes = axis_back_or_parallel axis_t_rejects axis_bounds_rejects axis_self_coverage_rejects axis_neighbor_calls);
    parts!(slope_planes = slope_back_or_parallel slope_t_rejects slope_bounds_rejects slope_other_plane_rejects slope_best_updates);
    assert!(n(shape_hits) <= n(axis_best_updates) + n(slope_best_updates));
    parts!(axis_neighbor_calls = axis_internal_rejects axis_best_updates);
    parts!(axis_neighbor_calls = neighbor_same_brick4 neighbor_other_brick4);
    parts!(axis_neighbor_calls = neighbor_mixed neighbor_uniform);
    parts!(axis_neighbor_calls = neighbor_air neighbor_solid);
    assert!(n(axis_internal_rejects) <= n(neighbor_solid));
    parts!(axis_neighbor_calls = symbol_at_calls);
    parts!(symbol_at_calls = symbol_directory_end symbol_candidate_root_reads);
    parts!(symbol_candidate_root_reads = symbol_sector_mismatch symbol_root_node_reads);
    parts!(symbol_node_reads = symbol_root_node_reads symbol_branch_ranks);
    parts!(symbol_root_node_reads = symbol_uniform_returns symbol_branch_absent symbol_leaf_mask_tests);
    parts!(symbol_branch_mask_tests = symbol_branch_absent symbol_branch_ranks);
    parts!(symbol_leaf_mask_tests = symbol_leaf_absent symbol_leaf_ranks);
    parts!(symbol_leaf_ranks = symbol_payload_reads);
    parts!(neighbor_air = symbol_directory_end symbol_sector_mismatch symbol_branch_absent symbol_leaf_absent);
    parts!(neighbor_solid = symbol_uniform_returns symbol_payload_reads);
    assert!(n(symbol_binary_root_reads) <= 32 * n(symbol_at_calls));
    assert!(n(symbol_branch_mask_tests) <= 3 * n(symbol_root_node_reads));
}

fn totals(words: &[u32]) -> [u64; METRICS] {
    assert_eq!(
        words.len(),
        WORDS,
        "counter bindings/readback must match exactly"
    );
    assert_eq!(
        words[OVERFLOW], 0,
        "a diagnostic u32 shard wrapped: discard this frame"
    );
    let mut total = [0; METRICS];
    for shard in 0..SHARDS {
        let t = std::array::from_fn(|m| u64::from(words[m * SHARDS + shard]));
        validate(&t);
        for (sum, value) in total.iter_mut().zip(t) {
            *sum += value;
        }
    }
    // 固定闸的 counts/counts-tight 在开、闭均画未剔面的不透明代理；两类路径必然都有。
    // 缓冲全零或后端未保留 discard 前的写，不可将其当作“守恒通过”的实际工作量。
    assert!(
        total[Id::facing_discards as usize] != 0,
        "gate draw: no pre-discard facing writes observed"
    );
    assert!(
        total[Id::shader_final_hits as usize] != 0,
        "gate draw: no output writes observed"
    );
    total
}

/// 回读后先验证长度、无溢出和逐分片守恒，最后只输出完整可信的一帧。CPU 总和使用 u64。
pub fn emit(words: &[u32]) {
    let total = totals(words);
    for &(name, id) in KEYS {
        println!("counter name={name} value={}", total[id as usize]);
    }
    for (step, count) in total[KEYS.len()..].iter().enumerate() {
        println!("counter name=dda_steps_{step} value={count}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naga_validates_and_only_fragment_reaches_atomics() {
        // 令这个 VS 也使用 payload，证明公共访问器没有间接拉入 binding 4。
        let mut vs_variant = FROZEN.to_owned();
        after(
            &mut vs_variant,
            "let r = root(path.x);",
            " let only_vs = payload(node(r.w),0u);",
        );
        for original in [FROZEN, &vs_variant] {
            validate_entry_points(&shader(original));
        }
        assert!(!FROZEN.contains("atomic"));
    }

    fn validate_entry_points(s: &str) {
        let module =
            naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        let (words, _) = module
            .global_variables
            .iter()
            .find(|(_, g)| g.name.as_deref() == Some("rca_words"))
            .unwrap();
        assert_eq!(module.entry_points.len(), 2);
        for (i, ep) in module.entry_points.iter().enumerate() {
            assert_eq!(
                !info.get_entry_point(i)[words].is_empty(),
                ep.stage == naga::ShaderStage::Fragment,
                "entry {}",
                ep.name
            );
        }
    }

    #[test]
    #[should_panic(expected = "missing frozen counter hook")]
    fn refuses_partial_instrumentation() {
        shader(&FROZEN.replace("if den<=0.", "if den<0."));
    }

    #[test]
    #[should_panic(expected = "a diagnostic u32 shard wrapped")]
    fn refuses_wrapped_readback() {
        let mut words = vec![0; WORDS];
        words[OVERFLOW] = 1;
        emit(&words);
    }

    #[test]
    #[should_panic(expected = "counter conservation")]
    fn refuses_unbalanced_readback() {
        let mut words = vec![0; WORDS];
        words[Id::accepted_rays as usize * SHARDS + 7] = 1;
        emit(&words);
    }

    #[test]
    fn decodes_valid_mix_and_sums_shards_in_u64() {
        use Id::*;
        let mut words = vec![0; WORDS];
        // 两个分片各有大量朝向丢弃；总和超 u32，但没有任何单分片绕回。
        for shard in [0, SHARDS - 1] {
            for id in [fs_invocations, facing_discards, fs_discards] {
                words[id as usize * SHARDS + shard] = u32::MAX;
            }
        }
        // 中间分片：mixed ray 第 1 格即命中 Full；6 个轴面中 3 个背向、2 个越界，
        // 余下轴面跨 4³ 块查邻，落在目录末尾（空气），返回 Output。
        for id in [
            fs_invocations,
            accepted_rays,
            accepted_front,
            mixed_rays,
            mixed_raw_hits,
            raw_hits,
            shader_final_hits,
            dda_cells,
            dda_nonempty,
            dda_payload_reads,
            shape_calls,
            shape_full,
            shape_hits,
            axis_best_updates,
            axis_neighbor_calls,
            neighbor_other_brick4,
            neighbor_mixed,
            neighbor_air,
            symbol_at_calls,
            symbol_directory_end,
            symbol_binary_root_reads,
        ] {
            words[id as usize * SHARDS + 1] = 1;
        }
        words[axis_planes as usize * SHARDS + 1] = 6;
        words[axis_back_or_parallel as usize * SHARDS + 1] = 3;
        words[axis_bounds_rejects as usize * SHARDS + 1] = 2;
        words[(KEYS.len() + 1) * SHARDS + 1] = 1;
        let t = totals(&words);
        assert_eq!(t[fs_invocations as usize], 2 * u64::from(u32::MAX) + 1);
        assert_eq!(t[KEYS.len() + 1], 1);
    }
}
