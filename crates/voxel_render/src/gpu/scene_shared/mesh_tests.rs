//! 通过真实提交校验编译产物。参考端只读模板顶点，不使用编译器面表或贪婪算法。
use super::{
    decode, halo, material,
    mesh::{CAPACITY_FAULT, Capacity, ChunkMeta, HALO_WORDS, MeshBuffers, MeshCompiler},
};
use crate::gpu::test_support::headless::HeadlessContext;
use voxel::{
    I3, MaterialId, SHAPE_TEMPLATES, STATE_COUNT, StateId, Symbol, VoxelModel,
    surface_ir::codec::RenderClass,
};

const SENTINEL: u32 = 0xdead_beef;
type Record = [u32; HALO_WORDS];

#[cfg(not(target_family = "wasm"))]
#[test]
fn pool_subranges_preserve_guards_across_scan_boundary() {
    use super::pages::{PagePool, PageRequest, SubmissionKind};
    let ctx = HeadlessContext::create().unwrap();
    let compiler = MeshCompiler::new(&ctx.device).unwrap();
    let mut pool = PagePool::new(&ctx.device, &ctx.queue, &[5], 2).unwrap();
    let bytes = u64::from(ctx.device.limits().min_storage_buffer_offset_alignment).max(4096);
    let stride = bytes as usize / 4;
    let storage = ctx.create_storage_buffer(
        "page bank",
        bytemuck::cast_slice(&vec![SENTINEL; 5 * stride]),
    );
    let reservation = pool
        .reserve(&[PageRequest { bank: 0, units: 1 }; 5])
        .unwrap();
    let slots = reservation
        .extents()
        .map(|extent| wgpu::BufferBinding {
            buffer: &storage,
            offset: extent.start * bytes,
            size: wgpu::BufferSize::new(bytes),
        })
        .collect::<Vec<_>>();
    // 65 个 5 面块让最后一个前缀落在第二轮；第一页和末页完全不写。
    let records = vec![fixtures()[0]; 65];
    let input = ctx.create_storage_buffer("65 halos", bytemuck::cast_slice(&records));
    let buffers = MeshBuffers {
        halo: input.as_entire_buffer_binding(),
        directory: slots[1].clone(),
        quads: slots[2].clone(),
        slopes: slots[3].clone(),
    };
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let cap = Capacity {
        quads: 325,
        slopes: 0,
    };
    let mut overlap = buffers.clone();
    overlap.slopes = overlap.quads.clone();
    assert!(compiler.encode(&mut encoder, 65, cap, overlap).is_err());
    let mut alias = buffers.clone();
    alias.halo = slots[0].clone();
    // 字节范围不重叠，但同一物理缓冲不能同时是只读和可写 storage。
    assert!(compiler.encode(&mut encoder, 1, cap, alias).is_err());
    let mut short = buffers.clone();
    short.directory.size = wgpu::BufferSize::new(65 * 32);
    assert!(compiler.encode(&mut encoder, 65, cap, short).is_err());
    compiler.encode(&mut encoder, 65, cap, buffers).unwrap();
    let submitted = reservation
        .submit(SubmissionKind::Upload, [encoder.finish()], &mut vec![])
        .unwrap();
    assert_eq!(submitted.ticket.frame(), 0);
    let words: Vec<u32> =
        bytemuck::pod_collect_to_vec(&ctx.read_back(&storage, storage.size()).unwrap());
    let meta: Vec<ChunkMeta> = bytemuck::pod_collect_to_vec(&words[stride..stride + 66 * 8]);
    assert_eq!(
        (meta[65].quads, meta[65].slopes, meta[65].faults),
        (325, 0, 0)
    );
    for (i, chunk) in meta[..65].iter().enumerate() {
        assert_eq!((chunk.quad_base, chunk.quads), (5 * i as u32, 5));
        let start = 2 * stride + 5 * i;
        assert_eq!(&words[start..start + 5], &words[2 * stride..2 * stride + 5]);
    }
    assert!(
        words[..stride]
            .iter()
            .chain(&words[stride + 66 * 8..2 * stride])
            .chain(&words[2 * stride + 325..])
            .all(|&w| w == SENTINEL)
    );
}

#[test]
fn gpu_gather_feeds_compiler_without_cpu_roundtrip() {
    let ctx = HeadlessContext::create().unwrap();
    let compiler = MeshCompiler::new(&ctx.device).unwrap();
    // 独立紧排数据源：4³ 个 Brick4，每砖 x-fast；Chunk8 = (-1, 0, 0)。
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let mut bricks = vec![0u32; 4096];
    let classes = [RenderClass::Opaque; 256];
    let xyz4 = |i: usize| I3::new((i & 3) as i32, ((i >> 2) & 3) as i32, (i >> 4) as i32);
    for (i, word) in bricks.iter_mut().enumerate() {
        let p = I3::new(-12, -4, -4) + xyz4(i / 64) * 4 + xyz4(i % 64);
        let symbol = Symbol::from_geometry(1, ((p.x + 13 * p.y + 67 * p.z) & 31) as u8);
        if p.x < 0 {
            edit.set(p, symbol).unwrap();
            *word = u32::from(symbol.0);
        }
    }
    edit.publish();
    let expected = halo::gather(&model.snapshot(), [-1, 0, 0], &classes).unwrap();
    let source = String::from(halo::GATHER_WGSL)
        + r#"
        @group(0) @binding(0) var<storage,read> bricks: array<u32>;
        @group(0) @binding(1) var<storage,read_write> gs_halo: array<u32>;
        fn gs_chunk(i:u32)->vec3<i32> { return vec3<i32>(-1,0,0); }
        fn gs_brick(i:u32, coord:vec3<i32>)->u32 {
            let b = vec3<u32>(coord - vec3<i32>(-3,-1,-1));
            let handle = b.x + 4u*b.y + 16u*b.z;
            return select(handle, ~0u, handle == 0u && bricks[0] == 0u);
        }
        fn gs_cell(handle:u32, p:vec3<u32>)->u32 {
            return bricks[64u*handle + p.x + 4u*p.y + 16u*p.z];
        }"#;
    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipe = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("gs_gather"),
            compilation_options: Default::default(),
            cache: None,
        });
    let storage =
        |words: &[u32]| ctx.create_storage_buffer("brick gather", bytemuck::cast_slice(words));
    let src = storage(&bricks);
    let dst = storage(&[SENTINEL; HALO_WORDS]);
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: src.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dst.as_entire_binding(),
            },
        ],
    });
    for missing in [false, true] {
        if missing {
            ctx.queue.write_buffer(&src, 0, &[0; 4]);
        }
        let dir = storage(&[SENTINEL; 16]);
        let q = storage(&[SENTINEL]);
        let s = storage(&[SENTINEL]);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        compiler
            .encode(
                &mut encoder,
                1,
                Capacity {
                    quads: 1,
                    slopes: 0,
                },
                MeshBuffers::new(&dst, &dir, &q, &s),
            )
            .unwrap();
        ctx.submit([encoder.finish()]);
        let meta: Vec<ChunkMeta> = bytemuck::pod_collect_to_vec(&ctx.read_back(&dir, 64).unwrap());
        let word = u32::from_le_bytes(ctx.read_back(&q, 4).unwrap().try_into().unwrap());
        if missing {
            assert_eq!(meta[1].faults, super::mesh::INVALID_HALO_FAULT);
            assert_eq!(word, SENTINEL);
        } else {
            assert_eq!(
                ctx.read_back(&dst, dst.size()).unwrap(),
                bytemuck::cast_slice::<_, u8>(&expected)
            );
            assert_eq!((meta[1].quads, meta[1].slopes, meta[1].faults), (1, 0, 0));
            verify(&expected, &[word], &[]);
            let primitive = decode::quad([-1, 0, 0], word).unwrap();
            assert_eq!(primitive.source, [-1, 0, 0]);
            assert!(decode::quad([0; 3], word).is_none());
            assert_eq!(
                decode::quad([-1, 0, 0], material::geometry(word)),
                Some(primitive)
            );
        }
    }
}

fn compile(
    ctx: &HeadlessContext,
    compiler: &MeshCompiler,
    records: &[Record],
    quads: u32,
    slopes: u32,
) -> (Vec<ChunkMeta>, Vec<u32>, Vec<u32>) {
    let n = records.len();
    let input = ctx.create_storage_buffer(
        "halo",
        if records.is_empty() {
            &[0; 4]
        } else {
            bytemuck::cast_slice(records)
        },
    );
    let output = |count: usize| {
        ctx.create_storage_buffer("sentinel", bytemuck::cast_slice(&vec![SENTINEL; count]))
    };
    let directory = output((n + 1) * 8);
    // 额外保留空间，确保测的是逻辑上限而非物理缓冲越界。
    let q = output(quads as usize + 1);
    let s = output(slopes as usize + 1);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    compiler
        .encode(
            &mut encoder,
            n as u32,
            Capacity { quads, slopes },
            MeshBuffers::new(&input, &directory, &q, &s),
        )
        .unwrap();
    ctx.submit([encoder.finish()]);
    let read = |buf: &wgpu::Buffer| ctx.read_back(buf, buf.size()).unwrap();
    (
        bytemuck::pod_collect_to_vec(&read(&directory)),
        bytemuck::pod_collect_to_vec(&read(&q)),
        bytemuck::pod_collect_to_vec(&read(&s)),
    )
}

fn fixtures() -> Vec<Record> {
    let mut model = VoxelModel::empty();
    let mut classes = [RenderClass::Opaque; 256];
    classes[1] = RenderClass::Masked;
    classes[2] = RenderClass::Blend;
    let mut edit = model.begin_edit();
    // 跨零点的两块：同类别混色合并，边界两个不透明面相消。
    edit.fill(
        I3::new(-8, 0, 0),
        I3::new(7, 7, 7),
        Symbol::from_geometry(1, 0),
    )
    .unwrap();
    edit.set(I3::new(-4, 0, 3), Symbol::from_geometry(1, 255))
        .unwrap();
    // 非遮挡类别交错：单切片需要 64 个矩形，覆盖共享暂存之外的重放路径。
    for y in 0..8 {
        for x in 0..8 {
            edit.set(
                I3::new(x, y, 16),
                Symbol::from_geometry(1, 1 + ((x + y) % 2) as u8),
            )
            .unwrap();
        }
    }
    // 全状态密集混排，包含半轴面、斜面和相邻完整面遮挡。
    for i in 0..512 {
        let p = I3::new(i % 8, (i / 8) % 8, 32 + i / 64);
        let id = (i as usize % STATE_COUNT) as u8;
        let state = StateId::from_u8(id).unwrap();
        let mat = if id == 0 { 0 } else { 255 - id };
        edit.set(p, Symbol::new(state, MaterialId(mat))).unwrap();
    }
    edit.publish();
    let snapshot = model.snapshot();
    let mut records = [[-1, 0, 0], [0, 0, 0], [0, 0, 2], [0, 0, 4], [0, 0, 6]]
        .map(|c| halo::gather(&snapshot, c, &classes).unwrap())
        .to_vec();
    // 独立 ABI 压力输入覆盖所有材质。
    let mut checker = [0; HALO_WORDS];
    let mut materials = 0;
    for i in 0..512 {
        let (x, y, z) = (i % 8, (i / 8) % 8, i / 64);
        if (x + y + z) % 2 == 0 {
            checker[112 + x + 10 * y + 100 * z] =
                u32::from(Symbol::from_geometry(1, materials as u8).0);
            materials += 1;
        }
    }
    assert_eq!(materials, 256);
    records.push(checker);
    records
}

fn xyz(word: u32) -> [usize; 3] {
    [0, 4, 8].map(|shift| ((word >> shift) & 15) as usize)
}
fn at(record: &Record, [x, y, z]: [usize; 3]) -> u32 {
    record[112 + x + 10 * y + 100 * z]
}

fn verify(record: &Record, quads: &[u32], slopes: &[u32]) {
    let origin = xyz(record[0]);
    let local = |word| {
        let p = xyz(word);
        let cell = std::array::from_fn(|i| p[i] - origin[i]);
        assert!(cell.iter().all(|&x| x < 8));
        cell
    };
    let mut axes = Vec::new();
    for &word in quads {
        let dir = ((word >> 18) & 7) as usize;
        assert!(dir < 6);
        let mut symbols = Vec::new();
        for v in 0..=((word >> 15) & 7) {
            for u in 0..=((word >> 12) & 7) {
                let mut cell = local(word);
                cell[(dir / 2 + 1) % 3] += u as usize;
                cell[(dir / 2 + 2) % 3] += v as usize;
                assert!(cell.iter().all(|&x| x < 8));
                let raw = at(record, cell);
                assert_eq!((word >> 21) & 3, raw >> 16);
                symbols.push(Symbol(raw as u16));
                axes.push((cell, dir));
            }
        }
        assert_eq!(material::recolor(word, symbols), word);
    }
    let mut triangles = Vec::new();
    for &word in slopes {
        let cell = local(word);
        let symbol = Symbol(at(record, cell) as u16);
        assert_eq!((word >> 12) & 63, u32::from(symbol.shape()));
        assert_eq!(material::summary(word), Some(symbol.material()));
        triangles.push((cell, ((word >> 18) & 15) as usize));
    }
    // 单元格角模板的每个轴向三角形覆盖半格，两片才是完整遮挡面。
    let dirs: Vec<Vec<_>> = SHAPE_TEMPLATES
        .iter()
        .map(|shape| {
            shape
                .triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.vertices;
                    let n = (b - a).cross(c - a);
                    (0..3)
                        .find(|&k| {
                            n[k].abs() == 1.0 && n[(k + 1) % 3] == 0.0 && n[(k + 2) % 3] == 0.0
                        })
                        .map(|k| 2 * k + usize::from(n[k] > 0.0))
                })
                .collect()
        })
        .collect();
    let full = |shape: usize, d: usize| dirs[shape].iter().filter(|&&v| v == Some(d)).count() == 2;
    let mut expected_axes = Vec::new();
    let mut expected_triangles = Vec::new();
    for i in 0..512 {
        let cell = [i % 8, (i / 8) % 8, i / 64];
        let shape = usize::from(Symbol(at(record, cell) as u16).shape());
        let blocked = |d: usize| {
            let offset = [-1, 1, -10, 10, -100, 100][d];
            let raw = record[(112 + cell[0] + 10 * cell[1] + 100 * cell[2])
                .checked_add_signed(offset)
                .unwrap()];
            raw >> 16 == 0 && full(usize::from(Symbol(raw as u16).shape()), d ^ 1)
        };
        for d in 0..6 {
            if full(shape, d) && !blocked(d) {
                expected_axes.push((cell, d));
            }
        }
        for (tri, &dir) in dirs[shape].iter().enumerate() {
            if dir.is_none_or(|d| !full(shape, d) && !blocked(d)) {
                expected_triangles.push((cell, tri));
            }
        }
    }
    axes.sort_unstable();
    expected_axes.sort_unstable();
    triangles.sort_unstable();
    expected_triangles.sort_unstable();
    assert_eq!(axes, expected_axes);
    assert_eq!(triangles, expected_triangles);
}

#[test]
fn chunk8_geometry_and_capacity_are_batch_atomic() {
    let ctx = HeadlessContext::create().unwrap();
    let compiler = MeshCompiler::new(&ctx.device).unwrap();
    let (empty, q, s) = compile(&ctx, &compiler, &[], 0, 0);
    assert_eq!(empty, [ChunkMeta::default()]);
    assert_eq!(q, [SENTINEL]);
    assert_eq!(s, [SENTINEL]);
    let records = fixtures();
    let (meta, q, s) = compile(&ctx, &compiler, &records, 8192, 8192);
    let total = meta.last().unwrap();
    assert_eq!(total.faults, 0);
    assert_eq!((meta[0].quads, meta[1].quads), (5, 5));
    assert!(q[..5].iter().any(|&word| material::summary(word).is_none()));
    assert_eq!(meta[2].max_slice, 64);
    assert!(meta[2].spill > 0);
    assert!(meta[3].slopes > 512);
    assert_eq!((meta[4].quads, meta[4].slopes), (0, 0));
    assert_eq!(meta[5].quads, 256 * 6);
    for &word in &s[..total.slopes as usize] {
        let p = decode::template([0, 0, 4], word).unwrap();
        assert_eq!(p.source.map(|v| v.div_euclid(8)), [0, 0, 4]);
        let tri =
            &SHAPE_TEMPLATES[((word >> 12) & 63) as usize].triangles[((word >> 18) & 15) as usize];
        let actual = p
            .triangulate(super::edges::EdgeMasks::NONE)
            .unwrap()
            .triangle_at(0)
            .unwrap();
        assert_eq!(actual, tri.vertices.map(|v| v.to_array().map(|x| x as u8)));
    }
    let (mut nq, mut ns) = (0, 0);
    for (r, c) in records.iter().zip(&meta) {
        assert_eq!((c.quad_base, c.slope_base), (nq, ns));
        nq += c.quads;
        ns += c.slopes;
        verify(
            r,
            &q[c.quad_base as usize..nq as usize],
            &s[c.slope_base as usize..ns as usize],
        );
    }
    assert_eq!((nq, ns), (total.quads, total.slopes));
    let (again, qq, ss) = compile(&ctx, &compiler, &records, nq, ns);
    assert_eq!(again, meta);
    assert_eq!(qq, &q[..=nq as usize]);
    assert_eq!(ss, &s[..=ns as usize]);
    assert_eq!((qq[nq as usize], ss[ns as usize]), (SENTINEL, SENTINEL));
    for (a, b) in [(nq - 1, ns), (nq, ns - 1), (0, 0)] {
        let (dir, q, s) = compile(&ctx, &compiler, &records, a, b);
        let end = dir.last().unwrap();
        assert_eq!(
            (end.quads, end.slopes, end.faults),
            (nq, ns, CAPACITY_FAULT)
        );
        assert!(q.iter().chain(&s).all(|&w| w == SENTINEL));
    }
    for (offset, invalid) in [
        (0, 1),
        (1000, STATE_COUNT as u32),
        (112, 0xffff),
        (112, 0x8000),
        (112, 3 << 16),
    ] {
        let mut bad = records.clone();
        bad.last_mut().unwrap()[offset] = invalid;
        let (dir, q, s) = compile(&ctx, &compiler, &bad, 8192, 8192);
        assert_eq!(dir.last().unwrap().faults, super::mesh::INVALID_HALO_FAULT);
        assert!(q.iter().chain(&s).all(|&w| w == SENTINEL));
    }
}
