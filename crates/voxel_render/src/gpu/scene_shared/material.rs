//! 四字节图元：低 23 位几何、8 位材质、最高位表示均质。材质 0 有效。
//! 只对同一渲染类别、已确认覆盖的源格归约；不负责形状可见性或光照失效。

use std::fmt::Write;

use voxel::{SHAPE_COUNT, STATE_COUNT, STATE_GEOMETRY, Symbol};

const MATERIAL_SHIFT: u32 = 23;
pub const GEOMETRY_MASK: u32 = (1 << MATERIAL_SHIFT) - 1;
const VALID: u32 = 1 << (MATERIAL_SHIFT + u8::BITS);
const RAW_MASK: u16 = Symbol::STATE_MASK | Symbol::MATERIAL_MASK;
const _: () = {
    assert!(RAW_MASK == u16::MAX);
    assert!(STATE_GEOMETRY[0] == 0);
    let mut state = 1;
    while state < STATE_COUNT {
        let geometry = STATE_GEOMETRY[state] as usize;
        assert!(geometry != 0 && geometry < SHAPE_COUNT);
        state += 1;
    }
};

pub const fn geometry(word: u32) -> u32 {
    word & GEOMETRY_MASK
}

pub const fn summary(word: u32) -> Option<u8> {
    if word & VALID == 0 {
        None
    } else {
        Some((word >> MATERIAL_SHIFT) as u8)
    }
}

/// 输入可以带有旧摘要。混色、空集合或无效源格都必须清除整个旧位段。
pub fn recolor(word: u32, cells: impl IntoIterator<Item = Symbol>) -> u32 {
    let mut cells = cells.into_iter();
    let geom = geometry(word);
    let Some(first) = cells.next() else {
        return geom;
    };
    let eligible = |s: Symbol| s.is_valid() && !s.is_air();
    if eligible(first) && cells.all(|s| eligible(s) && s.material() == first.material()) {
        geom | VALID | (u32::from(first.material()) << MATERIAL_SHIFT)
    } else {
        geom
    }
}

pub(crate) fn symbol_abi_wgsl() -> String {
    format!(
        "const GS_RAW_MASK: u32 = {RAW_MASK}u;
         const GS_STATE_COUNT: u32 = {STATE_COUNT}u;
         const GS_STATE_MASK: u32 = {}u;
         const GS_MATERIAL_MASK: u32 = {}u;
         const GS_SYMBOL_SHIFT: u32 = {}u;\n",
        Symbol::STATE_MASK,
        Symbol::MATERIAL_MASK,
        Symbol::MATERIAL_MASK.trailing_zeros(),
    )
}

/// 不绑定特定页表。用首格的 `gs_summary_bits` 初始化，后续格用 `gs_merge_bits`
/// 归约；空集合传 0。读取 `gs_material` 前必须检查 `gs_has_summary`。
pub fn abi_wgsl() -> String {
    let mut source = symbol_abi_wgsl();
    write!(
        source,
        "const GS_GEOMETRY_MASK: u32 = {GEOMETRY_MASK}u;
         const GS_VALID: u32 = {VALID}u;
         const GS_SHIFT: u32 = {MATERIAL_SHIFT}u;
         const GS_STATE_GEOMETRY: array<u32, GS_STATE_COUNT> = array("
    )
    .unwrap();
    for geometry in STATE_GEOMETRY {
        write!(source, "{geometry}u,").unwrap();
    }
    source.push_str(");\n");
    source.push_str(include_str!("material.wgsl"));
    source
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_support::headless::HeadlessContext;

    #[test]
    fn recolor_preserves_geometry_and_clears_stale_bits() {
        let mut word = 0x456789;
        for m in 0..=255 {
            let s = Symbol::from_geometry(1, m);
            word = recolor(word, [s, Symbol::from_geometry(2, m)]);
            assert_eq!((geometry(word), summary(word)), (0x456789, Some(m)));
            for other in [
                Symbol::AIR,
                Symbol(u16::from(m | 1) << 8),
                Symbol((u16::from(m) << 8) | STATE_COUNT as u16),
                Symbol((u16::from(m) << 8) | 255),
                Symbol::from_geometry(1, !m),
            ] {
                assert_eq!(recolor(word, [s, other, s]), geometry(word));
            }
        }
        assert_eq!(recolor(word, []), geometry(word));
    }

    #[test]
    fn gpu_summary_matches_cpu() {
        check_summary(HeadlessContext::create().expect("GPU material ABI"));
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn vulkan_summary_matches_cpu() {
        use bootstarp_render::{GraphicsOptions, OffscreenDevice};
        let gpu = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan()).unwrap();
        assert_eq!(gpu.adapter_info.backend, wgpu::Backend::Vulkan);
        check_summary(HeadlessContext {
            info: gpu.adapter_info,
            device: gpu.device,
            queue: gpu.queue,
        });
    }

    fn check_summary(ctx: HeadlessContext) {
        eprintln!("material ABI: {:?} {}", ctx.info.backend, ctx.info.name);
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for m in 0..=255 {
            let first = Symbol::from_geometry(1, m);
            for other in [
                Symbol::from_geometry(2, m),
                Symbol::from_geometry(1, !m),
                Symbol::AIR,
                Symbol(u16::from(m | 1) << 8),
                Symbol((u16::from(m) << 8) | STATE_COUNT as u16),
                Symbol((u16::from(m) << 8) | 255),
            ] {
                let old = 0xffab_cdef;
                input.push([old, u32::from(first.0), u32::from(other.0)]);
                let word = recolor(old, [first, other]);
                expected.push([
                    word,
                    u32::from(summary(word).is_some()),
                    u32::from(summary(word).unwrap_or_default()),
                ]);
            }
        }
        let src = abi_wgsl()
            + r#"
            @group(0) @binding(0) var<storage, read_write> data: array<u32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let i = id.x * 3u;
                let bits = gs_merge_bits(gs_summary_bits(data[i+1u]), gs_summary_bits(data[i+2u]));
                let word = gs_recolor(data[i], bits);
                data[i] = word;
                data[i+1u] = u32(gs_has_summary(word));
                data[i+2u] = gs_material(word);
            }"#;
        let device = &ctx.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buf = ctx.create_storage_buffer("material words", bytemuck::cast_slice(&input));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            }],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(input.len() as u32 / 64, 1, 1);
        }
        ctx.submit([enc.finish()]);
        assert_eq!(
            ctx.read_back(&buf, buf.size()).unwrap(),
            bytemuck::cast_slice::<_, u8>(&expected)
        );
    }
}
