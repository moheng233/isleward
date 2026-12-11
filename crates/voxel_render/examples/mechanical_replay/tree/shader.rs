use super::{camera::Frame, mask, tight};

const KERNEL: &str = include_str!("../../../src/gpu/tree64/tree64.wgsl");
const MATERIAL: &str = include_str!("../material.wgsl");
const OUTPUT: &str = include_str!("../tree_output.wgsl");

fn patch(s: &str, from: &str, to: &str) -> String {
    assert_eq!(
        s.matches(from).count(),
        1,
        "frozen tree anchor changed: {from}"
    );
    s.replacen(from, to, 1)
}

pub(super) fn source(use_tight: bool) -> String {
    // 两个候选共用相同 kernel；tight 只增加有价的派生表与原盒顶点收缩。
    let s = if use_tight {
        tight::shader(&mask::shader(KERNEL))
    } else {
        KERNEL.to_owned()
    };
    let s = patch(
        &s,
        "screen: vec4u, bases: vec4u,",
        "screen: vec4u, bases: vec4u, rotation: vec4f,",
    );
    let s = patch(
        &s,
        "let wrow=vec3f(f.clip[0].w,f.clip[1].w,f.clip[2].w);\n    let min_w=dot(wrow,base)+f32(edge)*dot(min(wrow,vec3f(0.)),vec3f(1.));\n    return Proxy(clip,vec4i(origin,edge),id,u32(min_w <= f.eye_frac.w));",
        r#"// 投影的 w 行在正交下恒为 1。用相机轴在原盒上的支撑点测量最近的前向距离。
    let dir=f.forward.xyz;
    let min_forward=dot(dir,base)+f32(edge)*dot(min(dir,vec3f(0.)),vec3f(1.));
    let roundoff=4.e-7*max(1.,dot(abs(dir),abs(base)+vec3f(f32(edge))));
    let back=min_forward<=f.eye_frac.w+roundoff;
    var raster=clip;
    // 穿越近面/眼在盒内：出口背面覆盖整条有效光线。即使出口越过远面也须能光栅化。
    // 只改变回退代理的 z，不改变 xy/w 和 front_facing；真正的近远裁剪在解析命中后执行。
    if back { raster.z=0.5*raster.w; }
    return Proxy(raster,vec4i(origin,edge),id,u32(back));"#,
    );
    assert_eq!(
        s.matches("struct Output {").count(),
        1,
        "frozen output changed"
    );
    let (kernel, _) = s.split_once("struct Output {").unwrap();
    format!("{kernel}\n{MATERIAL}\n{OUTPUT}")
}

pub(super) fn bindings(d: &wgpu::Device, tight: bool) -> wgpu::BindGroupLayout {
    use wgpu::{BufferBindingType as B, ShaderStages as S};
    let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as u32,
        visibility: match i {
            0 | 1 => S::VERTEX_FRAGMENT,
            3 => S::VERTEX,
            _ => S::FRAGMENT,
        },
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                B::Uniform
            } else {
                B::Storage { read_only: true }
            },
            has_dynamic_offset: i == 0,
            min_binding_size: if i == 0 {
                wgpu::BufferSize::new(size_of::<Frame>() as u64)
            } else {
                None
            },
        },
        count: None,
    });
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("replay: tree camera and entity image"),
        entries: &entries[..if tight { 5 } else { 4 }],
    })
}

pub(super) fn pipelines(
    d: &wgpu::Device,
    bindings: &wgpu::BindGroupLayout,
    tight: bool,
) -> [wgpu::RenderPipeline; 2] {
    use wgpu::TextureFormat as F;
    let label = if tight {
        "replay: tree-tight"
    } else {
        "replay: tree"
    };
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source(tight).into()),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bindings)],
        immediate_size: 0,
    });
    let colors = [F::Rgba8Unorm, F::Rgba16Float].map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    });
    std::array::from_fn(|i| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: F::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if i == 0 { "main_fs" } else { "shadow_fs" }),
                compilation_options: Default::default(),
                targets: if i == 0 { &colors } else { &[] },
            }),
            multiview_mask: None,
            cache: None,
        })
    })
}
