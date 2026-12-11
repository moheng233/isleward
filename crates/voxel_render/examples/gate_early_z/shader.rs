//! 只基于冻结的 tight-mask 生成本实验 shader。Reverse-Z：真实输出不大于入口深度时，
//! `entry < final` 方能保证被已有的最终 D32 拒绝；等号在 GreaterEqual 下一律保留。
//! 审计计的是在该无保守深度声明、带存储副作用的 draw 中有效的片元调用，而非物理 HSR、
//! 唯一像素、被硬件省去的 invocation 或已实际省去的 GPU 时间。

use std::fmt::Write as _;

const TIGHT_CLIP: &str = "let clip=f.clip * vec4f(base+offset,1.);";
const GUARDED: &str =
    "var clip=f.clip * vec4f(base+offset,1.);\n    clip.z=min(clip.z+2e-6f*clip.w,clip.w);";
const FS: &str = "@fragment fn fs(in: Proxy, @builtin(front_facing) front: bool) -> Output {";
const FACING: &str = "if front==(in.back!=0u) { discard; }";
const OUTPUT: &str =
    "return Output(vec4i(hit.voxel,i32(tag)),vec4f(normalize(hit.normal),0.),q.z/q.w);";
const TAIL: &str = include_str!("tail.wgsl");

fn replace(s: &mut String, from: &str, to: &str) {
    let mut hits = s.match_indices(from);
    let pos = hits
        .next()
        .unwrap_or_else(|| panic!("冻结 WGSL 锚点缺失：{from}"))
        .0;
    assert!(hits.next().is_none(), "冻结 WGSL 锚点不唯一：{from}");
    s.replace_range(pos..pos + from.len(), to);
}

/// tree/near/far 改路径顺序，load-* 改预填 D32，固定组改只读 D32：这些均是宿主因素。
/// 对照组共享同一 shader 文本，而不是给 `zero`/`pass` 编译掉表读或判定。
pub fn build(mode: &str, original_tight_mask: &str) -> String {
    let base = original_tight_mask;
    for hook in [
        TIGHT_CLIP,
        "@group(0) @binding(4) var<storage,read> face_aux:array<u32>;",
        "if k<6u && (sealed&(1u<<k))!=0u {continue;}",
        FS,
        FACING,
        OUTPUT,
    ] {
        assert_eq!(base.matches(hook).count(), 1, "不是冻结 tight-mask：{hook}");
    }
    assert!(!base.contains("@binding(5)") && !base.contains("@early_depth_test"));
    let mut s = base.to_owned();
    if mode == "base" {
        return s;
    }
    if mode != "audit-none" {
        replace(&mut s, TIGHT_CLIP, GUARDED);
    }
    match mode {
        "tree-any" | "near-any" | "far-any" | "load-zero-any" | "load-truth-any"
        | "load-solid-any" => {}
        "tree-less" | "near-less" | "far-less" | "load-zero-less" | "load-truth-less"
        | "load-solid-less" => {
            replace(&mut s, FS, &format!("@early_depth_test(less_equal) {FS}"));
        }
        "sw-zero" | "sw-final" => {
            replace(
                &mut s,
                FACING,
                &format!(
                    "{FACING}\n    let final_z=bitcast<f32>(ez_depth(ez_pixel(in.position.xy)));\n    if in.position.z<final_z {{ discard; }}"
                ),
            );
            s.insert_str(0, TAIL);
        }
        "sw-winner" | "sw-winner-pass" => {
            replace(
                &mut s,
                FACING,
                &format!(
                    "{FACING}\n    let code=ez_winner(ez_pixel(in.position.xy));\n    if code!=0xffffffffu && code!=in.leaf+1u {{ discard; }}"
                ),
            );
            s.insert_str(0, TAIL);
        }
        "audit-none" | "audit-guard" => instrument(&mut s),
        "fixed-zero" | "fixed-truth" | "fixed-solid" => {
            replace(&mut s, ", @builtin(frag_depth) depth: f32", "");
            replace(&mut s, FS, &format!("@early_depth_test(force) {FS}"));
            // q.z/q.w 是本次真实求交的计算结果；颜色中保留其位模式，无需将预填 D32 当答案。
            // 末端筛选只是保证只读 D32 时的可比较颜色，不给原 trace 提供提前的 winner 捷径。
            replace(
                &mut s,
                OUTPUT,
                r#"let z=q.z/q.w;
    let idx=ez_pixel(in.position.xy);
    if bitcast<u32>(z)!=ez_depth(idx) || ez_winner(idx)!=in.leaf+1u { discard; }
    let packed_z_tag=((hit.voxel.z+128)<<17u)|i32(tag);
    return Output(vec4i(hit.voxel.xy,packed_z_tag,bitcast<i32>(z)),vec4f(normalize(hit.normal),0.));"#,
            );
            s.insert_str(0, TAIL);
        }
        _ => panic!("未知 early-z 模式：{mode}"),
    }
    s
}

const SHARDS: usize = 16 * 16;
const HEADER: [&str; 12] = [
    "fs",
    "facing_discard",
    "accepted_front",
    "accepted_back",
    "background",
    "entry_lt_final",
    "entry_eq_final",
    "entry_gt_final",
    "raw_hits",
    "written",
    "above_entry",
    "bad_depth",
];
// 前景比较列只含非背景。工作量只统计通过朝向的射线。相对 final 的较远/较近均为 Reverse-Z。
const ROW: [&str; 4] = ["background", "lt", "eq", "gt"];
const OUTCOME: [&str; 5] = ["raw_miss", "clipped", "same_final", "farther", "nearer"];
const FIELD: [&str; 7] = [
    "candidates",
    "dda_cells",
    "dda_empty",
    "dda_nonempty",
    "shape_calls",
    "neighbor_calls",
    "uniform",
];
const GROUP_BASE: usize = HEADER.len();
const SUM_METRICS: usize = GROUP_BASE + ROW.len() * OUTCOME.len() * FIELD.len();
const MAX_DELTA: usize = SUM_METRICS;
const MAX_ULP: usize = MAX_DELTA + 1;
const OVERFLOW: usize = (MAX_ULP + 1) * SHARDS;
/// 独立 binding 5，严格一帧、非计时、整段清零；最后一字为 sticky overflow。
pub const WORDS: usize = OVERFLOW + 1;

fn instrument(s: &mut String) {
    // 只补记账，所有原始判定与 return/discard 去向不变；不执行任何估算式提前剔除。
    replace(
        s,
        FACING,
        r#"ez_before_face(in.position.xy);
    if front==(in.back!=0u) { ez_add(eh_facing_discard,1u); discard; }
    ez_accepted(in.position,front);"#,
    );
    replace(
        s,
        "fn symbol_at(p: vec3i) -> u32 {",
        "fn symbol_at(p: vec3i) -> u32 {\n    ez_local.neighbors+=1u;",
    );
    replace(
        s,
        "let h=height(symbol&31u); let extent=f32(edge);",
        "ez_local.shapes+=1u;\n    let h=height(symbol&31u); let extent=f32(edge);",
    );
    replace(
        s,
        "if n.w==UNIFORM { return trace_shape(o,r,box.xyz,box.w,n.z); }",
        "if n.w==UNIFORM { ez_local.uniforms+=1u; return trace_shape(o,r,box.xyz,box.w,n.z); }",
    );
    replace(
        s,
        "let s=payload(n,ordinal(v));",
        "let s=payload(n,ordinal(v));\n        ez_local.cells+=1u;\n        if s==0u { ez_local.empty+=1u; } else { ez_local.nonempty+=1u; }",
    );
    replace(
        s,
        "if hit.symbol==0u { discard; }",
        "if hit.symbol==0u { ez_finish(eo_raw_miss); discard; }\n    ez_add(eh_raw_hits,1u);",
    );
    replace(
        s,
        "if q.z<=0. || q.z>q.w { discard; }",
        "if q.z<=0. || q.z>q.w { ez_finish(eo_clipped); discard; }",
    );
    replace(
        s,
        OUTPUT,
        "let out=Output(vec4i(hit.voxel,i32(tag)),vec4f(normalize(hit.normal),0.),q.z/q.w);\n    ez_written(out.depth);\n    return out;",
    );
    let mut pre = String::from(TAIL);
    for (prefix, names) in [
        ("eh", HEADER.as_slice()),
        ("er", ROW.as_slice()),
        ("eo", OUTCOME.as_slice()),
        ("ef", FIELD.as_slice()),
    ] {
        for (i, name) in names.iter().enumerate() {
            writeln!(pre, "const {prefix}_{name}={i}u;").unwrap();
        }
    }
    writeln!(pre,"const EZ_SHARDS={SHARDS}u; const EZ_GROUP_BASE={GROUP_BASE}u; const EZ_OUTCOMES={}u; const EZ_FIELDS={}u; const EZ_MAX_DELTA={MAX_DELTA}u; const EZ_MAX_ULP={MAX_ULP}u; const EZ_OVERFLOW={OVERFLOW}u;", OUTCOME.len(),FIELD.len()).unwrap();
    pre.push_str(include_str!("audit.wgsl"));
    s.insert_str(0, &pre);
}

type Work = [u64; FIELD.len()];
type Table = [[Work; OUTCOME.len()]; ROW.len()];

fn add(to: &mut Work, x: &Work) {
    for (a, b) in to.iter_mut().zip(x) {
        *a += b;
    }
}
fn sum_work<'a>(items: impl Iterator<Item = &'a Work>) -> Work {
    let mut w = [0; FIELD.len()];
    for x in items {
        add(&mut w, x);
    }
    w
}

#[derive(Default)]
struct Audit {
    h: [u64; HEADER.len()],
    table: Table,
    max_delta: u32,
    max_ulp: u32,
}

fn verify(a: &Audit) {
    let [
        fs,
        reject,
        front,
        back,
        bg,
        lt,
        eq,
        gt,
        raw_hits,
        written,
        above,
        bad,
    ] = a.h;
    assert_eq!(bad, 0, "审计发现非法 raster、参考或输出深度");
    assert_eq!(fs, reject + front + back, "FS 朝向守恒");
    assert_eq!(
        front + back,
        bg + lt + eq + gt,
        "通过朝向的候选必须穷尽四种关系"
    );
    let mut by_outcome = [0u64; OUTCOME.len()];
    for (row, expected) in a.table.iter().zip([bg, lt, eq, gt]) {
        assert_eq!(
            sum_work(row.iter())[0],
            expected,
            "深度关系和最终结账必须守恒"
        );
        for (i, &[rays, cells, empty, nonempty, shapes, neighbors, uniform]) in
            row.iter().enumerate()
        {
            by_outcome[i] += rays;
            assert_eq!(cells, empty + nonempty, "DDA cells = empty + nonempty");
            assert_eq!(
                shapes,
                nonempty + uniform,
                "shape calls = occupied visits + uniform rays"
            );
            assert!(uniform <= rays && cells <= 10 * (rays - uniform));
            assert!(neighbors <= 6 * shapes);
            if i != 0 {
                assert!(rays <= shapes, "真实命中至少执行一次形状查询");
            }
        }
    }
    let [miss, clip, same, far, near] = by_outcome;
    assert_eq!(front + back, miss + raw_hits);
    assert_eq!(raw_hits, clip + written);
    assert_eq!(written, same + far + near);
    assert!(above <= written);
    // 若入口已在前景真深度之后，但实际输出同真深度或更近，必定破坏承诺。
    assert!(a.table[1][2][0] + a.table[1][4][0] <= above);
    assert!((0.0..=1.0).contains(&f32::from_bits(a.max_delta)));
    assert!(a.max_ulp <= 1f32.to_bits());
    assert_eq!(above > 0, a.max_delta != 0);
    assert_eq!(above > 0, a.max_ulp != 0);
}

fn decode(words: &[u32]) -> Audit {
    assert_eq!(words.len(), WORDS, "审计长度与绑定不一致");
    assert_eq!(words[OVERFLOW], 0, "审计计数分片溢出");
    let mut total = Audit::default();
    for shard in 0..SHARDS {
        let read = |m: usize| words[m * SHARDS + shard];
        let a = Audit {
            h: std::array::from_fn(|i| u64::from(read(i))),
            table: std::array::from_fn(|r| {
                std::array::from_fn(|o| {
                    std::array::from_fn(|f| {
                        u64::from(read(GROUP_BASE + (r * OUTCOME.len() + o) * FIELD.len() + f))
                    })
                })
            }),
            max_delta: read(MAX_DELTA),
            max_ulp: read(MAX_ULP),
        };
        verify(&a);
        for (n, v) in total.h.iter_mut().zip(a.h) {
            *n += v;
        }
        for (dest, src) in total
            .table
            .iter_mut()
            .flatten()
            .zip(a.table.iter().flatten())
        {
            add(dest, src);
        }
        total.max_delta = total.max_delta.max(a.max_delta);
        total.max_ulp = total.max_ulp.max(a.max_ulp);
    }
    verify(&total);
    assert!(
        total.h[1] > 0
            && total.h[2] > 0
            && total.h[9] > 0
            && sum_work(total.table.iter().flatten())[1] > 0,
        "没有观测到此闸应有的朝向丢弃、前向、几何写出和 DDA，不放行承诺"
    );
    total
}

/// 每次 less 实验之前从未声明承诺的 audit-guard 里取值；非零则宿主必须拒绝创建 less pipeline。
pub fn violations(words: &[u32]) -> u64 {
    decode(words).h[10]
}

fn print_work(prefix: &str, w: &Work) {
    print!("{prefix}");
    for (name, value) in FIELD.iter().zip(w) {
        print!(" {name}={value}");
    }
    println!();
}

/// 每组工作量是计数 shader 中有效的源码事件，绝非硬件计数器。raw_hit 包括后续 clip。
pub fn emit(words: &[u32]) {
    let a = decode(words);
    let [_, _, front, back, _, lt, _, _, _, _, above, _] = a.h;
    print!(
        "audit_summary accepted={} safe={} keep={}",
        front + back,
        lt,
        front + back - lt
    );
    for (name, value) in HEADER.iter().zip(a.h) {
        print!(" {name}={value}");
    }
    println!();
    println!(
        "audit_promise output_gt_raster={above} max_positive_f32={:.9e} max_positive_f32_bits={} max_positive_ulp={} measured_candidate_outputs={} conservative_ok={}",
        f32::from_bits(a.max_delta),
        a.max_delta,
        a.max_ulp,
        a.h[9],
        above == 0
    );
    for (r, row) in a.table.iter().enumerate() {
        for (o, w) in row.iter().enumerate() {
            print_work(
                &format!("audit_cell entry={} outcome={}", ROW[r], OUTCOME[o]),
                w,
            );
        }
    }
    for (group, safe) in [("safe", true), ("keep", false)] {
        let mut outcomes = [[0u64; FIELD.len()]; OUTCOME.len()];
        for (r, row) in a.table.iter().enumerate() {
            if (r == 1) == safe {
                for (a, b) in outcomes.iter_mut().zip(row) {
                    add(a, b);
                }
            }
        }
        for (o, w) in OUTCOME.iter().zip(&outcomes) {
            print_work(&format!("audit_work group={group} outcome={o}"), w);
        }
        print_work(
            &format!("audit_work group={group} outcome=raw_hit"),
            &sum_work(outcomes[1..].iter()),
        );
        print_work(
            &format!("audit_work group={group} outcome=all"),
            &sum_work(outcomes.iter()),
        );
    }
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../gate_dda_rca/mask.rs"]
mod frozen_mask;
#[cfg(test)]
#[path = "../gate_dda_rca/tight.rs"]
mod frozen_tight;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn original() -> String {
        frozen_tight::shader(&frozen_mask::shader(include_str!(
            "../../src/gpu/tree64/tree64.wgsl"
        )))
    }
    const MODES: &[&str] = &[
        "base",
        "tree-any",
        "tree-less",
        "near-any",
        "near-less",
        "far-any",
        "far-less",
        "load-zero-any",
        "load-zero-less",
        "load-truth-any",
        "load-truth-less",
        "load-solid-any",
        "load-solid-less",
        "sw-zero",
        "sw-final",
        "sw-winner",
        "sw-winner-pass",
        "audit-none",
        "audit-guard",
        "fixed-zero",
        "fixed-truth",
        "fixed-solid",
    ];

    // 直接读取编译产物的指令，不在文本中匹配注释/符号，也不把 Naga IR 当 Vulkan 二进制。
    // SPIR-V core: OpExecutionMode=16；EarlyFragmentTests=9, DepthReplacing=12, DepthLess=15。
    fn inspect_spv(spv: &[u32]) -> (BTreeSet<u32>, BTreeSet<u32>) {
        assert_eq!(spv[0], 0x0723_0203);
        let (mut ops, mut modes) = (BTreeSet::new(), BTreeSet::new());
        let mut rest = &spv[5..];
        while !rest.is_empty() {
            let count = (rest[0] >> 16) as usize;
            let op = rest[0] & 65535;
            assert!(count > 0 && count <= rest.len());
            ops.insert(op);
            if op == 16 {
                assert!(count >= 3);
                modes.insert(rest[2]);
            }
            rest = &rest[count..];
        }
        (ops, modes)
    }

    #[test]
    fn actual_spirv_modes_and_atomics_for_every_pipeline() {
        let base = original();
        for &mode in MODES {
            verify_spv(&build(mode, &base), mode, mode.starts_with("fixed-"));
        }
        // 没有可选能力时，宿主只为固定只读组移除这一字面属性；保守 less 绝不走回退。
        let fixed = build("fixed-truth", &base);
        assert_eq!(fixed.matches("@early_depth_test(force)").count(), 1);
        verify_spv(
            &fixed.replace("@early_depth_test(force)", ""),
            "fixed-truth",
            false,
        );
    }

    fn verify_spv(s: &str, mode: &str, force: bool) {
        let less = mode.ends_with("-less");
        let fixed = mode.starts_with("fixed-");
        let audit = mode.starts_with("audit-");
        let module = naga::front::wgsl::parse_str(s)
            .unwrap_or_else(|e| panic!("{mode}: {}", e.emit_to_string(s)));
        let caps = if less || force {
            naga::valid::Capabilities::EARLY_DEPTH_TEST
        } else {
            naga::valid::Capabilities::empty()
        };
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{mode}: {}", e.emit_to_string(s)));
        for (i, entry) in module.entry_points.iter().enumerate() {
            let fs = entry.stage == naga::ShaderStage::Fragment;
            if let Some((counter, _)) = module
                .global_variables
                .iter()
                .find(|(_, g)| g.binding.is_some_and(|b| b.group == 0 && b.binding == 5))
            {
                assert!(audit);
                assert_eq!(!info.get_entry_point(i)[counter].is_empty(), fs);
            } else {
                assert!(!audit);
            }
            let spirv = naga::back::spv::write_vec(
                &module,
                &info,
                &Default::default(),
                Some(&naga::back::spv::PipelineOptions {
                    shader_stage: entry.stage,
                    entry_point: entry.name.clone(),
                }),
            )
            .unwrap();
            let (ops, modes) = inspect_spv(&spirv);
            let atomic = ops
                .iter()
                .any(|op| (227..=242).contains(op) || matches!(op, 318 | 319));
            assert_eq!(atomic, audit && fs, "{mode} {} atomics", entry.name);
            assert_eq!(modes.contains(&9), fs && force, "{mode} EarlyFragmentTests");
            assert_eq!(modes.contains(&12), fs && !fixed, "{mode} DepthReplacing");
            assert_eq!(modes.contains(&15), fs && less, "{mode} DepthLess");
            if fs {
                assert!(
                    ops.iter().any(|op| matches!(op, 252 | 4416 | 5380)),
                    "{mode}: FS discard lost"
                );
            }
        }
    }

    #[test]
    fn controlled_pairs_share_source_and_guard_only_biases_clip_z() {
        let base = original();
        assert_eq!(build("base", &base), base);
        let guarded = base.replace(TIGHT_CLIP, GUARDED);
        for any in [
            "tree-any",
            "near-any",
            "far-any",
            "load-zero-any",
            "load-truth-any",
            "load-solid-any",
        ] {
            assert_eq!(build(any, &base), guarded);
        }
        assert_eq!(build("sw-final", &base), build("sw-zero", &base));
        assert_eq!(build("sw-winner", &base), build("sw-winner-pass", &base));
        assert!(build("sw-final", &base).contains("if in.position.z<final_z { discard; }"));
        assert_eq!(build("fixed-truth", &base), build("fixed-zero", &base));
        assert_eq!(build("fixed-truth", &base), build("fixed-solid", &base));
        assert_eq!(
            build("audit-guard", &base),
            build("audit-none", &base).replace(TIGHT_CLIP, GUARDED)
        );
    }

    fn fixture(above: u32) -> Vec<u32> {
        let mut w = vec![0u32; WORDS];
        let mut put = |key: usize, v: u32| w[key * SHARDS + 123] = v;
        // 一条朝向丢弃、背景 mixed 空格 miss、一条 safe 但更远的实体、一条 keep 最终深度实体。
        for (i, n) in [4, 1, 3, 0, 1, 1, 0, 1, 2, 2, above, 0]
            .into_iter()
            .enumerate()
        {
            put(i, n);
        }
        for (r, o, work) in [
            (0, 0, [1, 1, 1, 0, 0, 0, 0]),
            (1, 3, [1, 1, 0, 1, 1, 1, 0]),
            (3, 2, [1, 0, 0, 0, 1, 1, 1]),
        ] {
            for (f, n) in work.into_iter().enumerate() {
                put(GROUP_BASE + (r * OUTCOME.len() + o) * FIELD.len() + f, n);
            }
        }
        if above != 0 {
            put(MAX_DELTA, 0.125f32.to_bits());
            put(MAX_ULP, 0.375f32.to_bits() - 0.25f32.to_bits());
        }
        w
    }

    #[test]
    fn distinguishes_a_single_nonwinning_violation_from_a_proven_bound() {
        assert_eq!(violations(&fixture(0)), 0);
        assert_eq!(violations(&fixture(1)), 1);
        let mut w = fixture(0);
        w[OVERFLOW] = 1;
        assert!(std::panic::catch_unwind(|| violations(&w)).is_err());
        w[OVERFLOW] = 0;
        w[4 * SHARDS + 123] = 0;
        assert!(std::panic::catch_unwind(|| violations(&w)).is_err());
        assert!(std::panic::catch_unwind(|| violations(&vec![0; WORDS])).is_err());
    }
}
