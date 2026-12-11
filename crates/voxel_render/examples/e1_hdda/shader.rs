const TREE: &str = include_str!("../../src/gpu/tree64/tree64.wgsl");
fn section<'a>(s: &'a str, start: &str, end: &str) -> &'a str {
    let a = s.find(start).expect("frozen WGSL start");
    let b = s[a..].find(end).expect("frozen WGSL end");
    &s[a..a + b]
}
fn one(s: &str, old: &str, new: &str) -> String {
    assert_eq!(s.matches(old).count(), 1, "changed frozen anchor {old}");
    s.replacen(old, new, 1)
}
pub fn source(probe: bool) -> String {
    let mut access = section(TREE, "const BRANCH", "struct Proxy").to_owned();
    for s in [
        "return nodes[f.bases.y + id];",
        "return nodes[f.bases.x + id];",
    ] {
        access = one(&access, s, &format!("if PROBE {{ counts.x++; }} {s}"));
    }
    let shape = section(TREE, "struct Ray", "fn trace_brick");
    // Specialize the frozen analytic routine rather than rewrite its homogeneous top-left
    // predicates. For unique Full entry, enumerate exactly one plane; for non-Full, retain all.
    let shape = one(
        shape,
        "for (var k=0u; k<6u+h.count; k++) {",
        r#"var first_plane=0u; var past=6u+h.count;
    if direct && (symbol&31u)==1u { first_plane=face_code(vec3f(incoming)); past=first_plane+1u; }
    for (var k=first_plane; k<past; k++) {"#,
    );
    let shape = one(
        &shape,
        "let adj=symbol_at(owner+vec3i(n));",
        "var adj=previous; if !direct || any(vec3i(n)!=incoming) { adj=symbol_at(owner+vec3i(n)); }",
    );
    let shape = one(
        &shape,
        "var p=origin*den+num*ray.d;",
        "var p=homogeneous(origin,den,num,ray.d);",
    );
    let shape = one(
        &shape,
        "let dx=ray.rx*den+ray.d*dot(n,ray.rx);",
        "let nx=dot(n,ray.rx); let dx=homogeneous(ray.rx,den,nx,ray.d);",
    );
    let shape = one(
        &shape,
        "let dy=ray.ry*den+ray.d*dot(n,ray.ry);",
        "let ny=dot(n,ray.ry); let dy=homogeneous(ray.ry,den,ny,ray.d);",
    );
    // Evaluate p>=0 and extent*den-p>=0 *before* rounding the homogeneous coordinate.
    let shape = one(
        &shape,
        "valid = valid && nonnegative(p[a],dx[a],dy[a]) && nonnegative(extent*den-p[a],-dx[a],-dy[a]);",
        "valid = valid && side(origin[a],den,num,ray.d[a],ray.rx[a],ray.ry[a],nx,ny)>=0 && side(origin[a]-extent,den,num,ray.d[a],ray.rx[a],ray.ry[a],nx,ny)<=0;",
    );
    let shape = one(
        &shape,
        "var v=vec3i(unit_cell(p.x/den,dx.x,dy.x),unit_cell(p.y/den,dx.y,dy.y),unit_cell(p.z/den,dx.z,dy.z));",
        r#"var v=vec3i(0);
            if edge!=1 {for(var j=0u;j<3u;j++) {if j!=axis {
                var q=clamp(i32(floor(p[j]/den)),0,edge);
                while q>0 && side(origin[j]-f32(q),den,num,ray.d[j],ray.rx[j],ray.ry[j],nx,ny)<0 {q--;}
                while q<edge && side(origin[j]-f32(q+1),den,num,ray.d[j],ray.rx[j],ray.ry[j],nx,ny)>=0 {q++;}
                v[j]=q;
            }}}"#,
    );
    let shape = one(
        &shape,
        "voxel: vec3i, symbol: u32 };",
        "voxel: vec3i, symbol: u32, num:f32, den:f32 };",
    );
    let shape = one(
        &shape,
        "return Hit(BIG,vec3f(0.),vec3i(0),0u);",
        "return Hit(BIG,vec3f(0.),vec3i(0),0u,BIG,1.);",
    );
    let shape = one(
        &shape,
        "if t<f.right.w || t>=best.t { continue; }",
        "if product_sign(num,1.,f.right.w,den)<0 || product_sign(num,best.den,best.num,den)>=0 { continue; }",
    );
    let shape = one(
        &shape,
        "best=Hit(t,n,owner,symbol);",
        "best=Hit(t,n,owner,symbol,num,den);",
    );
    let kernel = include_str!("kernel.wgsl")
        .replace("// __TREE_ACCESS__", &access)
        .replace("// __PREDICATES__", include_str!("predicates.wgsl"))
        .replace("// __TREE_SHAPE__", &shape)
        .replace(
            "// __MATERIAL__",
            include_str!("../mechanical_replay/material.wgsl"),
        );
    if probe {
        one(&kernel, "const PROBE=false;", "const PROBE=true;")
    } else {
        kernel
    }
}
pub fn bindings(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as _,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: true }
            },
            has_dynamic_offset: i == 0,
            min_binding_size: None,
        },
        count: None,
    });
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("E1 read-only view and trees"),
        entries: &entries,
    })
}
pub fn pipelines(
    d: &wgpu::Device,
    bindings: &wgpu::BindGroupLayout,
    probe: bool,
) -> Vec<wgpu::RenderPipeline> {
    use wgpu::TextureFormat as F;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("E1 exact primary and orthographic HDDA"),
        source: wgpu::ShaderSource::Wgsl(source(probe).into()),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("E1"),
        bind_group_layouts: &[Some(bindings)],
        immediate_size: 0,
    });
    let sets = [
        vec![F::Rgba8Unorm, F::Rgba16Float],
        vec![],
        vec![F::Rgba32Uint, F::Rgba32Sint],
    ];
    (if probe { 2..3 } else { 0..2 })
        .map(|i| {
            let targets: Vec<_> = sets[i].iter().map(|&f| Some(f.into())).collect();
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(["E1 primary", "E1 CSM", "E1 untimed identity/counters"][i]),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: (i != 2).then_some(wgpu::DepthStencilState {
                    format: F::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(["main_fs", "shadow_fs", "probe_fs"][i]),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        })
        .collect()
}
