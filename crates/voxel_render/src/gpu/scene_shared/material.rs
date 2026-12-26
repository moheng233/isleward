//! 四字节图元：低 23 位几何、8 位材质、最高位表示均质。材质 0 有效。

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

pub(crate) fn summary_word(slot: u8) -> u32 {
    VALID | (u32::from(slot) << MATERIAL_SHIFT)
}

#[cfg(test)]
pub const fn geometry(word: u32) -> u32 {
    word & GEOMETRY_MASK
}

#[cfg(test)]
pub const fn summary(word: u32) -> Option<u8> {
    if word & VALID == 0 {
        None
    } else {
        Some((word >> MATERIAL_SHIFT) as u8)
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
    fn material_summary_distinguishes_zero_from_absent() {
        let geom = 0x456789;
        for m in 0..=255 {
            let payload = geom | (u32::from(m as u8) << 23);
            assert_eq!(geometry(payload | 0x8000_0000), geom);
            assert_eq!(summary(payload | 0x8000_0000), Some(m as u8));
            assert_eq!(summary(payload), None);
        }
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
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for m in 0..=255 {
            for symbol in [
                Symbol::from_geometry(1, m),
                Symbol::from_geometry(2, m),
                Symbol::AIR,
                Symbol(u16::from(m | 1) << 8),
                Symbol((u16::from(m) << 8) | STATE_COUNT as u16),
                Symbol((u16::from(m) << 8) | 255),
            ] {
                for class in [0, 2] {
                    let packed = u32::from(symbol.0) | (class << 16);
                    input.push([0xffab_cdef_u32, packed]);
                    let valid = symbol.is_valid();
                    let bits = if valid && !symbol.is_air() {
                        0x8000_0000 | (u32::from(symbol.material()) << 23)
                    } else {
                        0
                    };
                    expected.push([0x2b_cdef | bits, u32::from(valid)]);
                }
            }
        }
        let src = abi_wgsl()
            + r#"
            @group(0) @binding(0) var<storage, read_write> data: array<u32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let i = id.x * 2u;
                let raw = data[i+1u];
                data[i] = gs_recolor(data[i], gs_summary_bits(raw));
                data[i+1u] = u32(gs_valid_symbol(raw));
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
