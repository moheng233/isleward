use crate::{Engine, OPAQUE, Result, bench, publish, synthetic, verify_halo, workload};
use glam::{DVec3, IVec3};
use std::rc::Rc;
use voxel::{Symbol, VoxelModel};
use voxel_render::gpu::{
    chunk8_mesh::Halo,
    e2_m1::DirectBatch,
    tree64_pool::{GpuTree, PoolConfig},
};

#[allow(dead_code, unused_imports)]
#[path = "../../crates/voxel_render/examples/mechanical_replay/workload.rs"]
mod frozen_ship;

const SMALL_TREE: PoolConfig = PoolConfig {
    node: 8 << 20,
    brick_header: 8 << 20,
    brick_payload: [8 << 20; 3],
};

pub fn island() -> Result<VoxelModel> {
    let model = isleward::demo::island::world(workload::SEED, DVec3::ZERO)
        .entities
        .into_iter()
        .next()
        .ok_or("missing default island")?
        .model;
    if (model.occupied_blocks(), model.occupied_voxels()) != (20_742, 355_311_360) {
        return Err("default island fixture changed".into());
    }
    Ok(model)
}

fn synth_model(chunks: &[synthetic::SyntheticChunk]) -> Result<VoxelModel> {
    let mut m = VoxelModel::empty();
    publish(
        &mut m,
        chunks.iter().flat_map(|h| {
            (0..512).filter_map(move |i| {
                let p = IVec3::new(i % 8, (i / 8) % 8, i / 64);
                let raw = h.raw[(111 + p.x + 10 * p.y + 100 * p.z) as usize];
                (raw != 0).then_some((h.coord * 8 + p, Symbol(raw)))
            })
        }),
    )?;
    Ok(m)
}

fn synth_fingerprint(chunks: &[synthetic::SyntheticChunk], classes: &[u8; 256]) -> u64 {
    classes
        .iter()
        .copied()
        .chain(chunks.iter().flat_map(|h| {
            h.coord
                .to_array()
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .chain(h.raw.iter().copied().flat_map(u16::to_le_bytes))
        }))
        .fold(0xcbf29ce484222325_u64, |acc, b| {
            (acc ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

enum Halos {
    Real(workload::Batch),
    Synthetic(Vec<synthetic::SyntheticChunk>),
}

pub struct Item {
    pub desc: bench::Case<'static>,
    tree: Rc<GpuTree>,
    halos: Halos,
    classes: [u8; 256],
}
impl Item {
    fn halos(&self) -> Vec<Halo<'_>> {
        match &self.halos {
            Halos::Real(b) => b
                .chunks
                .iter()
                .map(|h| Halo {
                    chunk: h.coord.to_array(),
                    raw: &h.raw,
                })
                .collect(),
            Halos::Synthetic(xs) => xs
                .iter()
                .map(|h| Halo {
                    chunk: h.coord.to_array(),
                    raw: &h.raw,
                })
                .collect(),
        }
    }
    pub fn prepare(&self, e: &Engine) -> Result<DirectBatch> {
        let coords = self
            .halos()
            .into_iter()
            .map(|h| h.chunk)
            .collect::<Vec<_>>();
        Ok(e.prepare(&self.tree, &coords, &self.classes)?)
    }
    pub fn with_work(
        &self,
        e: &Engine,
        f: impl FnOnce(bench::Work<'_>, &dyn Fn() -> Result<bench::Output>) -> Result<()>,
    ) -> Result<()> {
        let b = self.prepare(e)?;
        let run = |enc: &mut wgpu::CommandEncoder| e.encode(enc, &b);
        let marker = |enc: &mut wgpu::CommandEncoder, stamp: Option<(&wgpu::QuerySet, u32)>| {
            e.marker(enc, &b, stamp)
        };
        let census = || {
            let (m, digest) = e.census(&b)?;
            if m.faults != 0 {
                return Err(format!("{} benchmark mesh faults: {}", self.desc.id, m.faults).into());
            }
            Ok(bench::Output {
                quads: m.quads,
                slopes: m.slopes,
                spill: m.spill,
                overflow_slices: m.overflow_slices,
                max_slice: m.max_slice,
                digest,
            })
        };
        f(
            bench::Work {
                round: &run,
                marker: &marker,
            },
            &census,
        )
    }
}

pub struct Corpus {
    pub cases: Vec<Item>,
}
impl Corpus {
    pub fn new(e: &Engine, calibration_only: bool) -> Result<Self> {
        let cases = workload::real_batches()?;
        let frozen = frozen_ship::World::new(u64::from(workload::SEED))?;
        if frozen.models.len() != 31 || frozen.initial_hash() != 0x16aa_554d_a563_5d15 {
            return Err("frozen ship fixture changed".into());
        }
        let (t, st) = e.load_tree(frozen.models[0].snapshot(), SMALL_TREE)?;
        println!("corpus source=ship load={st:?} usage={:?}", t.usage());
        let ship = Rc::new(t);
        let island = if calibration_only {
            None
        } else {
            let (t, st) = e.load_tree(island()?.snapshot(), PoolConfig::ISLAND)?;
            println!("corpus source=island load={st:?} usage={:?}", t.usage());
            Some(Rc::new(t))
        };
        let mut out = Vec::new();
        for b in cases {
            if calibration_only && b.id != "ship-1000" {
                continue;
            }
            let tree = if b.id.starts_with("ship-") {
                ship.clone()
            } else {
                island.as_ref().unwrap().clone()
            };
            let desc = bench::Case {
                id: b.id,
                primary: b.primary,
                chunks: b.chunks.len(),
                fixture: b.fixture,
                fingerprint: b.fingerprint,
            };
            out.push(Item {
                desc,
                tree,
                halos: Halos::Real(b),
                classes: OPAQUE,
            });
        }
        if !calibration_only {
            let (stress, classes) = synthetic::worst(synthetic::PRESSURE_TILES);
            let hash = synth_fingerprint(&stress, &classes);
            if hash != 0xbcfed7464400214c {
                return Err(format!("frozen synthetic fixture changed: {hash:016x}").into());
            }
            let (tree, st) = e.load_tree(synth_model(&stress)?.snapshot(), SMALL_TREE)?;
            println!(
                "corpus source=synthetic load={st:?} usage={:?}",
                tree.usage()
            );
            let desc = bench::Case {
                id: "synthetic-worst",
                primary: false,
                chunks: stress.len(),
                fixture: 0,
                fingerprint: hash,
            };
            out.push(Item {
                desc,
                tree: Rc::new(tree),
                halos: Halos::Synthetic(stress),
                classes,
            });
        }
        Ok(Self { cases: out })
    }
    pub fn ordered(&self, order: &str) -> impl Iterator<Item = &Item> {
        let n = self.cases.len();
        (0..n).map(move |i| &self.cases[if order == "asc" { i } else { n - 1 - i }])
    }
}

pub fn audit(e: &Engine) -> Result<()> {
    let data = Corpus::new(e, false)?;
    for b in &data.cases {
        println!(
            "halo begin case={} chunks={} fixture={:016x} fingerprint={:016x}",
            b.desc.id, b.desc.chunks, b.desc.fixture, b.desc.fingerprint
        );
        let m = verify_halo::check(e, &b.tree, b.desc.id, &b.halos(), &b.classes)?;
        if let Halos::Synthetic(xs) = &b.halos {
            for (x, m) in xs.iter().zip(&m.chunks) {
                assert_eq!(m.slopes, x.exact_template_count);
                match x.label {
                    "class-checkerboard" => {
                        assert_eq!(m.max_slice, 64);
                        assert!(m.spill >= 64 && m.overflow_slices >= 2);
                    }
                    "opaque-merge-crossing" => assert_eq!(m.quads, 5),
                    _ => assert!(m.slopes != 0 && m.quads != 0),
                }
            }
        }
    }
    Ok(())
}
