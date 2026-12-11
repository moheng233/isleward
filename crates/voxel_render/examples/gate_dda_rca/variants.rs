//! 检修闸静态消融；不改产品 shader，也不在计时区构建查找表或解析 WGSL。
//! `proxy`/`walk` 改几何语义；其余三种声明等价，须与原 shader 的三个附件逐位比较。
//!
//! * `proxy` 保留绘制、VS、光栅化、朝向筛选及三个附件，移除射线查询。不同的覆盖和
//!   深度会改变片元交叠/存储；不能把它当作纯 VS、早深度测试或裸附件带宽的时间。
//! * `walk` 保留砖内 DDA 和 payload，每个非空形状当作无邻居的完整 cube。命中 ID 仍为
//!   实际表层体素坐标、原材质和 cube 面码，深度来自 cube 表面；它不是纯 DDA 计时，
//!   提前返回的位置、斜面覆盖和内面可见性都可能改变。`proxy` 和 `walk` 都非保真。
//! * `lookup` 只换邻居 `symbol_at`；衡量固定小 AABB 查表相对原层级查找的净影响，
//!   不能从中推出每次查找的绝对耗时，也不包含 CPU 构建、上传或大场景的存储代价。
//! * `fast-full` 只特化 Full 命中（含其对 Full 邻居的短路），其余形状仍走原路径。
//!   `lookup-fast` 将两个因素交叉；差值可有交互，不预设两项收益相加。

use std::ops::Range;

use voxel::{I3, ModelVersion};

const HEADER_WORDS: usize = 6;
const TRACE_SHAPE: &str =
    "fn trace_shape(origin: vec3f, ray: Ray, cell: vec3i, edge: i32, symbol: u32) -> Hit {";
const ORIGINAL_FS: &str = r#"@fragment fn fs(in: Proxy, @builtin(front_facing) front: bool) -> Output {
    if front==(in.back!=0u) { discard; }
    let pixel=in.position.xy-0.5*vec2f(f.screen.xy);
    let r=Ray(f.forward.xyz*f.forward.w+f.right.xyz*pixel.x+f.down.xyz*pixel.y,f.right.xyz,f.down.xyz);
    let o=f.eye_frac.xyz-vec3f(in.box.xyz-f.anchor.xyz);
    let hit=trace_brick(o,r,in.box,node(in.leaf));
    if hit.symbol==0u { discard; }
    let q=f.clip*vec4f(hit.t*r.d,1.);
    if q.z<=0. || q.z>q.w { discard; }
    let tag=0x10000u|((hit.symbol>>5u)<<8u)|face_code(hit.normal);
    return Output(vec4i(hit.voxel,i32(tag)),vec4f(normalize(hit.normal),0.),q.z/q.w);
}"#;

fn function_span(source: &str, name: &str) -> Range<usize> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let (id, _) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("缺少 WGSL 函数 {name}"));
    let span = module.functions.get_span(id).to_range().unwrap();
    assert!(source[span.clone()].starts_with(&format!("fn {name}(")));
    assert!(source[span.clone()].ends_with('}'));
    span
}

/// 非入口函数按 Naga 的源码 span 替换；其余插入点要求整段恰好命中一次，漂移即失败。
fn replace_once(source: &str, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "WGSL 替换锚点已漂移：{from}"
    );
    source.replacen(from, to, 1)
}

/// 只接收实验模式。raw full 由宿主直接传原 WGSL，不在这里重建或包装。
pub fn shader(mode: &str, original: &str) -> String {
    let mut out = original.to_owned();
    match mode {
        "proxy" => {
            return replace_once(
                &out,
                ORIGINAL_FS,
                include_str!("variant_proxy.wgsl").trim_end(),
            );
        }
        "walk" => {
            let span = function_span(&out, "trace_shape");
            out.replace_range(span, include_str!("variant_walk.wgsl").trim_end());
            return out;
        }
        "lookup" | "lookup-fast" | "fast-full" => {}
        _ => panic!("未知消融模式：{mode}"),
    }
    if matches!(mode, "lookup" | "lookup-fast") {
        assert!(!out.contains("@binding(4)"), "只接受原始 Tree64 绑定");
        let span = function_span(&out, "symbol_at");
        out.replace_range(span, include_str!("variant_lookup.wgsl").trim_end());
    }
    if matches!(mode, "fast-full" | "lookup-fast") {
        let dispatch = format!(
            "{}\n\n{TRACE_SHAPE}\n    if (symbol&31u)==1u {{ return trace_full(origin,ray,cell,edge,symbol); }}",
            include_str!("variant_full.wgsl").trim_end()
        );
        out = replace_once(&out, TRACE_SHAPE, &dispatch);
    }
    out
}

/// binding 4：min.xyz（i32 位模式）、size.xyz（u32）、紧接每个 word 两个原始 u16。
/// X 最快。全在快照 setup 中构建；无整块 padding、无 halo、无“负坐标当零”。
pub fn aux(mode: &str, source: &ModelVersion) -> Vec<u32> {
    match mode {
        "lookup" | "lookup-fast" => {}
        "proxy" | "walk" | "fast-full" => return Vec::new(),
        _ => panic!("未知消融模式：{mode}"),
    }
    let Some(b) = source.aabb() else {
        return vec![0; HEADER_WORDS]; // 零尺寸，任何坐标读为空气；binding 仍非零长。
    };
    let size: [u32; 3] = std::array::from_fn(|a| {
        u32::try_from(i64::from(b.max[a]) - i64::from(b.min[a]) + 1)
            .expect("消融 AABB 单轴超出 u32 索引范围")
    });
    let count = size
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .expect("消融 AABB 体素数超出 WGSL u32 线性索引范围");
    let mut table = Vec::with_capacity(HEADER_WORDS + count.div_ceil(2) as usize);
    table.extend(b.min.to_array().map(|v| v as u32));
    table.extend(size);
    table.resize(HEADER_WORDS + count.div_ceil(2) as usize, 0);
    let mut i = 0usize;
    for z in b.min.z..=b.max.z {
        for y in b.min.y..=b.max.y {
            for x in b.min.x..=b.max.x {
                let bits = source.symbol_at(I3::new(x, y, z)).0;
                table[HEADER_WORDS + i / 2] |= u32::from(bits) << (16 * (i % 2));
                i += 1;
            }
        }
    }
    assert_eq!(i, count as usize);
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use voxel::{Symbol, VoxelModel};

    const ORIGINAL: &str = include_str!("../../src/gpu/tree64/tree64.wgsl");

    #[test]
    fn all_variants_validate_and_keep_the_intended_fragment_storage_reads() {
        for mode in ["proxy", "walk", "lookup", "fast-full", "lookup-fast"] {
            let src = shader(mode, ORIGINAL);
            let m = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{mode}: {}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{mode}: {}", e.emit_to_string(&src)));
            let resources = |stage| {
                let idx = m
                    .entry_points
                    .iter()
                    .position(|ep| ep.stage == stage)
                    .unwrap();
                let ep = info.get_entry_point(idx);
                m.global_variables
                    .iter()
                    .filter_map(|(h, g)| {
                        g.binding
                            .filter(|_| !ep[h].is_empty())
                            .map(|r| (r.group, r.binding))
                    })
                    .collect::<BTreeSet<_>>()
            };
            assert_eq!(
                resources(naga::ShaderStage::Vertex),
                [(0, 0), (0, 1), (0, 3)].into(),
                "{mode}"
            );
            let fragment = match mode {
                "proxy" => BTreeSet::new(), // 输出只依赖插值深度/朝向、常量标签。
                "walk" | "fast-full" => [(0, 0), (0, 1), (0, 2)].into(),
                _ => [(0, 0), (0, 1), (0, 2), (0, 4)].into(),
            };
            assert_eq!(resources(naga::ShaderStage::Fragment), fragment, "{mode}");
            assert_eq!(
                &ORIGINAL[function_span(ORIGINAL, "trace_brick")],
                &src[function_span(&src, "trace_brick")],
                "砖内 DDA 被修改：{mode}"
            );
        }
    }

    // 独立主机解码，不读 ModelVersion；按 WGSL 的有符号下界、无符号相减及半字布局。
    fn unpack(table: &[u32], p: I3) -> u16 {
        let lo = I3::from_array([table[0] as i32, table[1] as i32, table[2] as i32]);
        if p.cmplt(lo).any() {
            return 0;
        }
        let q = (p.as_uvec3()).wrapping_sub(lo.as_uvec3());
        if q.x >= table[3] || q.y >= table[4] || q.z >= table[5] {
            return 0;
        }
        let i = q.x + table[3] * (q.y + table[4] * q.z);
        (table[HEADER_WORDS + (i >> 1) as usize] >> (16 * (i & 1))) as u16
    }

    #[test]
    fn table_covers_exact_signed_bounds_and_zeroes_air_and_odd_padding() {
        let mut model = VoxelModel::empty();
        let empty = aux("lookup", &model.snapshot());
        assert_eq!(empty.as_slice(), [0; HEADER_WORDS]);
        assert_eq!(unpack(&empty, I3::ZERO), 0);
        let mut edit = model.begin_edit();
        let lo = I3::new(-2, -1, -3);
        let hi = I3::new(0, 1, -1);
        for (p, s) in [
            (lo, Symbol::new(1, 255)),
            (lo + I3::X, Symbol::new(5, 6)),
            (hi, Symbol::new(22, 77)),
        ] {
            edit.set(p, s).unwrap();
        }
        edit.publish();
        let snap = model.snapshot();
        let table = aux("lookup", &snap);
        assert_eq!(table, aux("lookup-fast", &snap));
        assert_eq!(
            &table[..6],
            &[(-2i32) as u32, u32::MAX, (-3i32) as u32, 3, 3, 3]
        );
        assert_eq!(table.len(), HEADER_WORDS + 14); // 27 体素，最后半字为空。
        assert_eq!(table.last().unwrap() >> 16, 0);
        assert_eq!(
            table[6],
            u32::from(Symbol::new(1, 255).0) | (u32::from(Symbol::new(5, 6).0) << 16)
        );
        for z in lo.z - 1..=hi.z + 1 {
            for y in lo.y - 1..=hi.y + 1 {
                for x in lo.x - 1..=hi.x + 1 {
                    let p = I3::new(x, y, z);
                    assert_eq!(unpack(&table, p), snap.symbol_at(p).0, "{p:?}");
                }
            }
        }
        for a in 0..3 {
            for extreme in [i32::MIN, i32::MAX] {
                let mut p = lo;
                p[a] = extreme;
                assert_eq!(unpack(&table, p), 0);
            }
        }
        for mode in ["proxy", "walk", "fast-full"] {
            assert!(aux(mode, &snap).is_empty());
        }
    }

    #[test]
    fn open_and_closed_tables_match_real_gate_snapshots_including_the_air_halo() {
        let mut gate = crate::fixture::gate();
        let closed = gate.snapshot();
        crate::fixture::remove_panel(&mut gate);
        let open = gate.snapshot();
        let panel_cell = I3::new(0, 1, 5);
        assert!(!closed.symbol_at(panel_cell).is_air());
        assert!(open.symbol_at(panel_cell).is_air());
        for snap in [&closed, &open] {
            let table = aux("lookup", snap);
            let bounds = snap.aabb().unwrap();
            assert_eq!(bounds.min, I3::new(-15, -11, -2));
            assert_eq!(bounds.max, I3::new(14, 8, 15));
            assert_eq!(table.len() * 4, 24 + 2 * 30 * 20 * 18);
            let mut occupied = 0u64;
            for z in bounds.min.z - 1..=bounds.max.z + 1 {
                for y in bounds.min.y - 1..=bounds.max.y + 1 {
                    for x in bounds.min.x - 1..=bounds.max.x + 1 {
                        let p = I3::new(x, y, z);
                        let s = unpack(&table, p);
                        assert_eq!(s, snap.symbol_at(p).0, "rev {} {p:?}", snap.version());
                        occupied += u64::from(s != 0);
                    }
                }
            }
            assert_eq!(occupied, snap.occupied_voxels());
        }
    }
}
