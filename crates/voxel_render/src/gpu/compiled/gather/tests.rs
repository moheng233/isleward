use super::super::{
    draw::{CompactBuffers, Draw},
    input::build_batch,
    packed::{DIRECTORY_START, PackedBatch},
};
use super::{Gather, HALO_WORDS, shader_source};
use crate::gpu::{
    scene_shared::mesh::{
        Capacity, ChunkMeta, INVALID_HALO_FAULT, MAX_QUADS, MAX_SLOPES, MeshBuffers, MeshCompiler,
        cell_word, octant_word,
    },
    test_support::headless::HeadlessContext,
};
use voxel::{
    I3, MaterialId, ModelVersion, STATE_COUNT, StateId, Symbol, VoxelModel,
    surface_ir::codec::RenderClass,
};

const GUARD: u32 = 0xdead_beef;

#[test]
fn packed_gather_wgsl_validates() {
    let source = shader_source();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 1);
    let entry = &module.entry_points[0];
    assert_eq!(entry.name, "gs_gather");
    assert_eq!(entry.workgroup_size, [64, 1, 1]);
}

fn guarded(ctx: &HeadlessContext, label: &str, words: usize) -> wgpu::Buffer {
    ctx.create_storage_buffer(label, bytemuck::cast_slice(&vec![GUARD; words]))
}

fn read<T: bytemuck::Pod>(ctx: &HeadlessContext, buffer: &wgpu::Buffer) -> Vec<T> {
    bytemuck::pod_collect_to_vec(&ctx.read_back(buffer, buffer.size()).unwrap())
}

fn snapshot_symbol(snapshot: &ModelVersion, point: [i64; 3]) -> Symbol {
    let [Ok(x), Ok(y), Ok(z)] = point.map(i32::try_from) else {
        return Symbol::AIR;
    };
    snapshot.symbol_at(I3::new(x, y, z))
}

fn check_halos(
    ctx: &HeadlessContext,
    gather: &Gather,
    packed: &PackedBatch,
    snapshot: &ModelVersion,
    chunks: &[I3],
    classes: &[RenderClass; 256],
) {
    let words = ctx.create_storage_buffer("packed words", bytemuck::cast_slice(&packed.words));
    let origins =
        ctx.create_storage_buffer("packed origins", bytemuck::cast_slice(&packed.origins));
    let halo = guarded(ctx, "gathered halo", chunks.len() * HALO_WORDS);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    gather
        .encode(
            &mut encoder,
            chunks.len() as u32,
            &words,
            &origins,
            &halo,
            None,
        )
        .unwrap();
    ctx.submit([encoder.finish()]);

    let actual = read::<u32>(ctx, &halo);
    let (records, remainder) = actual.as_chunks::<HALO_WORDS>();
    assert!(remainder.is_empty());
    for (&chunk, record) in chunks.iter().zip(records) {
        let key = chunk.to_array();
        assert_eq!(record[0], octant_word(key), "Chunk8 {key:?}");
        for (i, &value) in record[1..].iter().enumerate() {
            let local = [i % 10, i / 10 % 10, i / 100];
            let point =
                std::array::from_fn(|axis| i64::from(key[axis]) * 8 + local[axis] as i64 - 1);
            let symbol = snapshot_symbol(snapshot, point);
            assert_eq!(
                value,
                cell_word(symbol, classes[usize::from(symbol.material())]),
                "Chunk8 {key:?} halo {local:?}, voxel {point:?}",
            );
        }
    }
}

#[test]
fn all_states_survive_snapshot_raw_and_packed_gpu_halos() {
    let ctx = HeadlessContext::create().expect("GPU packed gather");
    let gather = Gather::new(&ctx.device).unwrap();
    let classes = std::array::from_fn(|m| match m % 3 {
        0 => RenderClass::Opaque,
        1 => RenderClass::Masked,
        _ => RenderClass::Blend,
    });
    let chunks = [I3::new(-2, 0, 0), I3::new(-1, 0, 0)];
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let (positions, symbols): (Vec<_>, Vec<_>) = (0..STATE_COUNT as u8)
        .map(|id| {
            let i = i32::from(id);
            let p = I3::new(-9 - i % 8, i / 8 % 8, i / 64);
            let material = match id {
                0 => 0,
                1 => 255,
                _ => id.wrapping_mul(7),
            };
            let symbol = Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(material));
            edit.set(p, symbol).unwrap();
            (p, symbol)
        })
        .unzip();
    edit.publish();
    let snapshot = model.snapshot();
    let raw = build_batch(&snapshot, &chunks, &classes);
    for (p, symbol) in positions.into_iter().zip(symbols) {
        let local = p + I3::new(17, 1, 1);
        let at = 1 + (local.x + 10 * local.y + 100 * local.z) as usize;
        assert_eq!(snapshot.symbol_at(p), symbol);
        assert_eq!(
            raw.halo[at],
            cell_word(symbol, classes[usize::from(symbol.material())])
        );
    }
    let mut packed = PackedBatch::default();
    packed.refill(&snapshot, &chunks, &classes).unwrap();
    check_halos(&ctx, &gather, &packed, &snapshot, &chunks, &classes);
    packed
        .tiled(
            chunks.into_iter().map(|key| (snapshot.as_ref(), key)),
            chunks.len(),
            &classes,
        )
        .unwrap();
    check_halos(&ctx, &gather, &packed, &snapshot, &chunks, &classes);
}

#[test]
#[ignore = "需要真实 GPU 设备"]
fn packed_gather_matches_snapshot_halos() {
    let ctx = HeadlessContext::create().expect("真实 GPU packed gather");
    let gather = Gather::new(&ctx.device).unwrap();
    let mut classes = [RenderClass::Opaque; 256];
    classes[0] = RenderClass::Masked;
    classes[17] = RenderClass::Masked;
    classes[255] = RenderClass::Blend;

    // 部分重叠、非立方目录、奇偶混合；每个邻域含内联空气、实砖及稠密混合砖。
    let chunks = [
        I3::new(-5, -4, -3),
        I3::new(-4, -4, -3),
        I3::new(-4, -1, -1),
    ];
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for chunk in chunks {
        for z in -1..=8 {
            for y in -1..=8 {
                for x in -1..=8 {
                    let p = chunk * 8 + I3::new(x, y, z);
                    let b = p.div_euclid(I3::splat(4));
                    let symbol = match (b.x + 2 * b.y + 3 * b.z).rem_euclid(7) {
                        0 => Symbol::AIR,
                        1 => Symbol::from_geometry(1, 255),
                        2 => Symbol::from_geometry(1, 17),
                        _ => match (p.x + 3 * p.y + 7 * p.z).rem_euclid(5) {
                            0 => Symbol::AIR,
                            1 => Symbol::from_geometry(1, 0),
                            2 => Symbol::from_geometry(2, 255),
                            3 => Symbol::from_geometry(1, 117),
                            _ => Symbol::from_geometry(2, 17),
                        },
                    };
                    edit.set(p, symbol).unwrap();
                }
            }
        }
    }
    edit.publish();
    let snapshot = model.snapshot();
    let mut packed = PackedBatch::default();
    packed.refill(&snapshot, &chunks, &classes).unwrap();
    assert_eq!(packed.words[..3], [6, 10, 8]);
    let directory = &packed.words[DIRECTORY_START..DIRECTORY_START + packed.words[3] as usize];
    assert!(directory.contains(&0));
    assert!(directory.contains(&u32::from(Symbol::from_geometry(1, 255).0)));
    assert!(directory.iter().any(|&h| h != u32::MAX && h >> 31 != 0));
    assert!(directory.contains(&u32::MAX)); // 包围盒中的未请求间隙不能影响已覆盖邻域。
    check_halos(&ctx, &gather, &packed, &snapshot, &chunks, &classes);

    // 单独取最负 Chunk8；x=-1 的 halo 列超出 i32 体素网格，但目录仍记录已知空气。
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(I3::new(i32::MIN, 3, 2), Symbol::from_geometry(2, 255))
        .unwrap();
    edit.set(I3::new(i32::MIN + 1, 3, 2), Symbol::from_geometry(1, 17))
        .unwrap();
    edit.publish();
    let snapshot = model.snapshot();
    let chunks = [I3::new(i32::MIN / 8, 0, 0)];
    packed.refill(&snapshot, &chunks, &classes).unwrap();
    check_halos(&ctx, &gather, &packed, &snapshot, &chunks, &classes);
}

#[test]
#[ignore = "需要真实 GPU 设备"]
fn packed_gather_fault_rejects_whole_compile_batch() {
    let ctx = HeadlessContext::create().expect("真实 GPU packed gather");
    let gather = Gather::new(&ctx.device).unwrap();
    let compiler = MeshCompiler::new_material_split(&ctx.device).unwrap();
    let draw = Draw::new(&ctx.device).unwrap();
    let chunks = [I3::new(-4, -3, -2), I3::new(-1, -3, -2)];
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for p in chunks {
        edit.set(p * 8, Symbol::from_geometry(1, 17)).unwrap();
    }
    edit.publish();
    let mut packed = PackedBatch::default();
    packed
        .refill(&model.snapshot(), &chunks, &[RenderClass::Opaque; 256])
        .unwrap();
    let n = chunks.len() as u32;
    let capacity = Capacity {
        quads: n * MAX_QUADS,
        slopes: n * MAX_SLOPES,
    };
    let reject = |label: &str, words: &[u32], origins: &[[i32; 4]], corner_word| {
        let words = ctx.create_storage_buffer("packed words", bytemuck::cast_slice(words));
        let origins = ctx.create_storage_buffer("packed origins", bytemuck::cast_slice(origins));
        let halo = guarded(&ctx, "gathered halo", n as usize * HALO_WORDS);
        let directory = guarded(
            &ctx,
            "Chunk8 directory",
            (n as usize + 1) * size_of::<ChunkMeta>() / 4,
        );
        let quads = guarded(&ctx, "quad output", capacity.quads as usize);
        let slopes = guarded(&ctx, "template output", capacity.slopes as usize);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        gather
            .encode(&mut encoder, n, &words, &origins, &halo, None)
            .unwrap();
        compiler
            .encode(
                &mut encoder,
                n,
                capacity,
                MeshBuffers::new(&halo, &directory, &quads, &slopes),
            )
            .unwrap();
        ctx.submit([encoder.finish()]);

        // 两个 Chunk8 邻域不重叠；仅篡改第二个请求。角邻域也必须拒绝，不能当空气。
        assert_eq!(
            read::<u32>(&ctx, &halo)[2 * HALO_WORDS - 1],
            corner_word,
            "{label}"
        );
        let metas = read::<ChunkMeta>(&ctx, &directory);
        assert_eq!(metas[0].faults, 0, "{label}");
        assert!(metas[0].quads > 0, "{label}");
        assert_eq!(metas[1].faults, INVALID_HALO_FAULT, "{label}");
        assert_eq!(metas[2].faults, INVALID_HALO_FAULT, "{label}");
        assert!(
            read::<u32>(&ctx, &quads).iter().all(|&word| word == GUARD),
            "{label}"
        );
        assert!(
            read::<u32>(&ctx, &slopes).iter().all(|&word| word == GUARD),
            "{label}"
        );

        // 真实发布前的压实接口也拒绝该批，即使健康的首块本来会产生几何。
        let records = guarded(&ctx, "not publishable", 4);
        let mut compact = ctx.device.create_command_encoder(&Default::default());
        let error = draw
            .encode_compact(
                &mut compact,
                n,
                metas[2],
                CompactBuffers {
                    origins: origins.as_entire_buffer_binding(),
                    directory: directory.as_entire_buffer_binding(),
                    quads: quads.as_entire_buffer_binding(),
                    slopes: slopes.as_entire_buffer_binding(),
                    records: records.as_entire_buffer_binding(),
                },
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("invalid compiler batch footer"),
            "{label}: {error}"
        );
    };

    let start = (packed.origins[1][3] as u32 >> 3) as usize;
    let [sx, sy] = [packed.words[0] as usize, packed.words[1] as usize];
    let corner = DIRECTORY_START + start + 2 * (1 + sx * (1 + sy));
    assert_eq!(packed.words[corner], 0); // 权威快照中原本是已知空气。
    let payload_start = DIRECTORY_START + packed.words[3] as usize;
    assert_eq!(packed.words.len(), payload_start + 64);
    let dense = 1u32 << 31;
    for (label, handle, padding) in [
        ("未驻留角砖", u32::MAX, 0),
        ("非法内联句柄", 1 << 16, 0),
        ("稠密指针落在目录", dense | corner as u32, 0),
        ("稠密指针非砖起点", dense | (payload_start as u32 + 1), 0),
        ("稠密载荷截断", dense | packed.words.len() as u32, 31),
    ] {
        let mut words = packed.words.clone();
        words[corner] = handle;
        words.resize(words.len() + padding, 0);
        reject(label, &words, &packed.origins, u32::MAX);
    }
    let mut words = packed.words.clone();
    words[corner] = 0xffff;
    reject("内联保留状态完整送入 halo", &words, &packed.origins, 0xffff);
    words[corner] = dense | words.len() as u32;
    words.push(0x8000);
    words.extend([0; 31]);
    reject("稠密非法空气完整送入 halo", &words, &packed.origins, 0x8000);
    let mut origins = packed.origins.clone();
    origins[1][3] = ((packed.words[3] as i32) << 3) | (origins[1][3] & 7);
    reject("起始 Brick4 超出目录", &packed.words, &origins, u32::MAX);
    origins[1][3] = packed.origins[1][3] + 8;
    reject("目录行尾不能折回下一行", &packed.words, &origins, u32::MAX);
}
