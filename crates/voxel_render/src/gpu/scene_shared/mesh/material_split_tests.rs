//! GPU 回读仅验证合并键、材质 ABI 和批次故障，不构建参考网格。

use super::*;
use crate::gpu::test_support::headless::HeadlessContext;
use voxel::{MaterialId, STATE_COUNT, StateId};

const GUARD: u32 = 0xdead_beef;
type Record = [u32; HALO_WORDS];

fn set(record: &mut Record, [x, y, z]: [usize; 3], shape: u8, mat: u8, class: RenderClass) {
    record[112 + x + 10 * y + 100 * z] = cell_word(Symbol::from_geometry(shape, mat), class);
}

fn compile(
    ctx: &HeadlessContext,
    compiler: &MeshCompiler,
    records: &[Record],
    capacity: Capacity,
) -> (Vec<ChunkMeta>, Vec<u32>, Vec<u32>) {
    let output =
        |label, words| ctx.create_storage_buffer(label, bytemuck::cast_slice(&vec![GUARD; words]));
    let input = ctx.create_storage_buffer("halo", bytemuck::cast_slice(records));
    let directory = output(
        "directory",
        (records.len() + 1) * size_of::<ChunkMeta>() / 4,
    );
    // 物理末尾保留 guard，检查逻辑容量和拒绝批次时不写图元。
    let q = output("quads", capacity.quads as usize + 1);
    let s = output("templates", capacity.slopes as usize + 1);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    compiler
        .encode(
            &mut encoder,
            records.len() as u32,
            capacity,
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

#[test]
fn shared_scratch_matches_separate_batches_after_size_and_content_changes() {
    let ctx = HeadlessContext::create().unwrap();
    let compiler = MeshCompiler::new_material_split(&ctx.device).unwrap();
    let scratch = compiler.scratch(3).unwrap();
    let mut records = [[0; HALO_WORDS]; 3];
    set(&mut records[0], [3, 4, 5], 2, 42, RenderClass::Opaque);
    set(&mut records[2], [6, 5, 4], 1, 255, RenderClass::Masked);
    let cap = Capacity {
        quads: 32,
        slopes: 32,
    };
    let batches = [&records[..], &records[1..2], &records[2..], &records[0..2]];
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let output =
        |label, words| ctx.create_storage_buffer(label, bytemuck::cast_slice(&vec![GUARD; words]));
    let halo = output("wave halo", 3 * HALO_WORDS);
    let results = batches.map(|batch| {
        let source = ctx.create_storage_buffer("batch", bytemuck::cast_slice(batch));
        encoder.copy_buffer_to_buffer(&source, 0, &halo, 0, source.size());
        let directory = output("directory", (batch.len() + 1) * size_of::<ChunkMeta>() / 4);
        let q = output("quads", cap.quads as usize + 1);
        let s = output("templates", cap.slopes as usize + 1);
        compiler
            .encode_batch(
                &mut encoder,
                batch.len() as u32,
                cap,
                MeshBuffers::new(&halo, &directory, &q, &s),
                None,
                Some(&scratch),
            )
            .unwrap();
        (directory, q, s)
    });
    ctx.submit([encoder.finish()]);
    for (batch, (directory, q, s)) in batches.into_iter().zip(results) {
        let (meta, quads, slopes) = compile(&ctx, &compiler, batch, cap);
        assert_eq!(meta.last().unwrap().faults, 0);
        for (buf, expected) in [
            (directory, bytemuck::cast_slice(&meta)),
            (q, bytemuck::cast_slice(&quads)),
            (s, bytemuck::cast_slice(&slopes)),
        ] {
            let bytes = ctx.read_back(&buf, buf.size()).unwrap();
            assert_eq!(bytes.as_slice(), expected);
        }
    }
}

#[test]
fn split_greedy_key_and_all_template_material_flags() {
    use RenderClass::{Blend, Masked, Opaque};

    let ctx = HeadlessContext::create().expect("GPU material-split compiler");
    let legacy = MeshCompiler::new(&ctx.device).unwrap();
    let split = MeshCompiler::new_material_split(&ctx.device).unwrap();
    let mut panel = [0; HALO_WORDS];
    for (y, row) in [[0, 0, 255, 255], [0, 0, 255, 255], [0, 255, 255, 255]]
        .into_iter()
        .enumerate()
    {
        for (x, mat) in row.into_iter().enumerate() {
            set(&mut panel, [x, y, 0], 1, mat, Opaque);
        }
    }
    // 手写输入复用同一材质号，单独确认类别也是合并键。
    set(&mut panel, [5, 0, 0], 1, 0, Masked);
    set(&mut panel, [6, 0, 0], 1, 0, Blend);

    let attributes = |state: usize| {
        (
            if state == 0 || state % 2 == 0 { 0 } else { 255 },
            [Opaque, Masked, Blend][state % 3],
        )
    };
    let mut records = vec![panel];
    for id in 0..STATE_COUNT {
        let (mat, class) = attributes(id);
        let symbol = Symbol::new(StateId::from_u8(id as u8).unwrap(), MaterialId(mat));
        let mut record = [0; HALO_WORDS];
        record[0] = octant_word([-1, 0, -1]);
        record[112 + 1 + 20 + 300] = cell_word(symbol, class);
        records.push(record);
    }
    let cap = Capacity {
        quads: 512,
        slopes: STATE_COUNT as u32 * 16,
    };
    let top_rectangles = |words: &[u32], n: u32| {
        words[..n as usize]
            .iter()
            .copied()
            .filter(|w| (w >> 18) & 7 == 5)
            .map(|w| {
                (
                    [w & 15, (w >> 4) & 15],
                    [((w >> 12) & 7) + 1, ((w >> 15) & 7) + 1],
                    (w >> 21) & 3,
                    material::summary(w),
                )
            })
            .collect::<Vec<_>>()
    };
    let (old, q, _) = compile(&ctx, &legacy, &records[..1], cap);
    assert_eq!(old[1].faults, 0);
    assert_eq!(
        top_rectangles(&q, old[0].quads),
        [
            ([0, 0], [4, 3], 0, None),
            ([5, 0], [1, 1], 1, Some(0)),
            ([6, 0], [1, 1], 2, Some(0)),
        ]
    );

    let (dir, q, s) = compile(&ctx, &split, &records, cap);
    assert_eq!(dir.last().unwrap().faults, 0);
    assert_eq!(
        top_rectangles(&q, dir[0].quads),
        [
            ([0, 0], [2, 2], 0, Some(0)),
            ([2, 0], [2, 3], 0, Some(255)),
            ([0, 2], [1, 1], 0, Some(0)),
            ([1, 2], [1, 1], 0, Some(255)),
            ([5, 0], [1, 1], 1, Some(0)),
            ([6, 0], [1, 1], 2, Some(0)),
        ]
    );
    assert!(
        q[..dir[0].quads as usize]
            .iter()
            .all(|&w| material::summary(w).is_some())
    );
    let mut seen = [false; SHAPE_COUNT];
    for (id, c) in (0..STATE_COUNT).zip(&dir[1..records.len()]) {
        let state = StateId::from_u8(id as u8).unwrap();
        let shape = usize::from(state.geometry().as_u8());
        seen[shape] = true;
        let (mat, class) = attributes(id);
        let full_faces = (0..6)
            .filter(|&d| SHAPE_FACES[shape].axis_face_area(d) == 1.0)
            .count();
        assert_eq!(c.quads as usize, full_faces, "state {id}, shape {shape}");
        assert_eq!(
            c.slopes as usize,
            SHAPE_TEMPLATES[shape].triangles.len() - 2 * full_faces,
            "state {id}, shape {shape}"
        );
        for &w in &s[c.slope_base as usize..(c.slope_base + c.slopes) as usize] {
            assert_eq!((w >> 12) & 63, shape as u32);
            assert_eq!((w >> 22) & 1, 0);
            assert_eq!(material::summary(w), Some(mat));
        }
        for &w in &q[c.quad_base as usize..(c.quad_base + c.quads) as usize] {
            assert_eq!((w >> 21) & 3, class as u32);
            assert_eq!(material::summary(w), Some(mat));
        }
    }
    assert!(seen.into_iter().all(|covered| covered));
}

#[test]
fn split_slice_replay_preserves_material_and_rejects_faulted_batches() {
    let ctx = HeadlessContext::create().expect("GPU material-split compiler");
    let split = MeshCompiler::new_material_split(&ctx.device).unwrap();
    let mut records = [[0; HALO_WORDS]; 2];
    for y in 0..8 {
        for x in 0..8 {
            let mat = if (x + y) % 2 == 0 { 0 } else { 255 };
            set(&mut records[0], [x, y, 0], 1, mat, RenderClass::Opaque);
        }
    }
    set(&mut records[1], [0, 0, 0], 2, 0, RenderClass::Opaque);
    let (dir, q, s) = compile(
        &ctx,
        &split,
        &records,
        Capacity {
            quads: 166,
            slopes: 16,
        },
    );
    let batch = dir[2];
    assert_eq!(batch.faults, 0);
    let c = dir[0];
    // 两个 64 图元的水平切片重放；四条边各 8 个，内部不产生图元。
    assert_eq!(
        (c.quads, c.max_slice, c.spill, c.overflow_slices),
        (160, 64, 64, 2)
    );
    for mat in [0, 255] {
        assert_eq!(
            q[..160]
                .iter()
                .filter(|&&w| material::summary(w) == Some(mat))
                .count(),
            80
        );
    }
    assert!(batch.slopes > 0);
    let exact = Capacity {
        quads: batch.quads,
        slopes: batch.slopes,
    };
    let (new_dir, new_q, new_s) = compile(&ctx, &split, &records, exact);
    assert_eq!(new_dir, dir);
    assert_eq!(&new_q[..batch.quads as usize], &q[..batch.quads as usize]);
    assert_eq!(&new_s[..batch.slopes as usize], &s[..batch.slopes as usize]);
    assert_eq!(
        (new_q[batch.quads as usize], new_s[batch.slopes as usize]),
        (GUARD, GUARD)
    );

    for cap in [
        Capacity {
            quads: exact.quads - 1,
            ..exact
        },
        Capacity {
            slopes: exact.slopes - 1,
            ..exact
        },
    ] {
        let (dir, q, s) = compile(&ctx, &split, &records, cap);
        assert_eq!(
            dir[2],
            ChunkMeta {
                faults: CAPACITY_FAULT,
                ..batch
            }
        );
        assert!(q.iter().chain(&s).all(|&w| w == GUARD));
    }

    records[1][1] = 3 << 16; // 邻域非法类别，不能按空气处理。
    let (dir, q, s) = compile(&ctx, &split, &records, exact);
    assert_eq!(dir[0].faults, 0);
    assert_eq!(dir[1].faults, INVALID_HALO_FAULT);
    assert_eq!(dir[2].faults, INVALID_HALO_FAULT);
    assert!(q.iter().chain(&s).all(|&w| w == GUARD));
}
