use std::{
    collections::BTreeSet,
    fmt::Write as _,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use bootstarp_render::{GraphicsOptions, OffscreenDevice, scene::RigidPose};
use glam::{DQuat, DVec3, IVec3};
use voxel::{ModelVersion, Symbol, VoxelModel};

use super::{
    CAP,
    frames::{MeshFrame, read_tree},
    reference::{Oracle, Ray, Sample},
    *,
};
use crate::{
    gpu::test_support::headless::HeadlessContext,
    scene::{BuildConfig, METERS_PER_VOXEL},
};

// Frozen before the first GPU comparison. No tolerance for coverage, identity,
// material, or B's voxel owner; no edge masks and no percent-passing allowance.
const DEPTH_TOL: f64 = 2e-5;
const ANGLE_DEGREES: f64 = 0.1;
// A/B normal attachments are binary16. Even truncating all three components
// toward zero incurs less than sqrt(3)*2^-11 absolute length error. Never
// normalize a zero, NaN, infinity or grossly non-unit vector into agreement.
const NORMAL_LENGTH_TOL: f64 = 1. / 1024.;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    size: [u32; 2],
    eye: DVec3,
    forward: DVec3,
    up: DVec3,
    focal: f64,
    pose: RigidPose,
}

impl Case {
    fn camera(self) -> TreeView {
        TreeView::perspective(
            self.pose,
            self.pose.transform_point(self.eye * METERS_PER_VOXEL),
            self.pose.transform_normal(self.forward),
            self.pose.transform_normal(self.up),
            2. * (f64::from(self.size[1]) / (2. * self.focal)).atan(),
            self.size[0],
            self.size[1],
        )
        .unwrap()
    }

    fn ray(self, eye: DVec3, x: u32, y: u32) -> Ray {
        // No projection matrix, inverse, shader arithmetic, or B hit as input.
        let dir = self.forward.normalize();
        let right = dir.cross(self.up).normalize();
        let down = dir.cross(right);
        let u = (f64::from(x) + 0.5 - f64::from(self.size[0]) * 0.5) / self.focal;
        let v = (f64::from(y) + 0.5 - f64::from(self.size[1]) * 0.5) / self.focal;
        Ray {
            eye,
            dir: dir + right * u + down * v,
            right,
            down,
        }
    }
}

#[derive(Debug, Default)]
struct Diff {
    bad: u32,
    invalid: u32,
    coverage: u32,
    material: u32,
    face: u32,
    voxel: u32,
    depth: u32,
    angle: u32,
    max_depth: f64,
    max_angle: f64,
}

impl Diff {
    fn compare(&mut self, a: Option<Sample>, b: Option<Sample>) -> bool {
        let valid = |s: Sample| {
            s.depth.is_finite()
                && s.depth > 0.
                && s.depth <= 1.
                && s.face < 14
                && s.normal.is_finite()
                && (s.normal.length() - 1.).abs() <= NORMAL_LENGTH_TOL
        };
        if a.is_some_and(|s| !valid(s)) || b.is_some_and(|s| !valid(s)) {
            self.invalid += 1;
            self.bad += 1;
            return true;
        }
        let mut bad = false;
        match (a, b) {
            (None, None) => {}
            (None, Some(_)) | (Some(_), None) => {
                self.coverage += 1;
                bad = true;
            }
            (Some(a), Some(b)) => {
                let d = (a.depth - b.depth).abs();
                let n = a
                    .normal
                    .normalize()
                    .dot(b.normal.normalize())
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees();
                self.max_depth = self.max_depth.max(d);
                self.max_angle = self.max_angle.max(n);
                for (failed, count) in [
                    (a.material != b.material, &mut self.material),
                    (a.face != b.face, &mut self.face),
                    (
                        a.voxel.zip(b.voxel).is_some_and(|(x, y)| x != y),
                        &mut self.voxel,
                    ),
                    (d > DEPTH_TOL, &mut self.depth),
                    (!n.is_finite() || n > ANGLE_DEGREES, &mut self.angle),
                ] {
                    if failed {
                        *count += 1;
                        bad = true;
                    }
                }
            }
        }
        self.bad += u32::from(bad);
        bad
    }
}

#[test]
fn invalid_samples_never_compare_equal() {
    let good = Sample {
        depth: 1.,
        face: 0,
        material: 0,
        normal: -DVec3::X,
        voxel: None,
    };
    for sample in [
        Sample {
            depth: f64::NAN,
            ..good
        },
        Sample { depth: 0., ..good },
        Sample {
            depth: 1.01,
            ..good
        },
        Sample {
            normal: DVec3::ZERO,
            ..good
        },
        Sample {
            normal: DVec3::NAN,
            ..good
        },
        Sample {
            normal: DVec3::X * 2.,
            ..good
        },
        Sample { face: 14, ..good },
    ] {
        let mut d = Diff::default();
        assert!(d.compare(Some(sample), Some(sample)));
        assert_eq!(d.invalid, 1);
    }
}

fn fingerprint(snap: &ModelVersion) -> u64 {
    let mut words = Vec::new();
    snap.for_each_block(|b, slot| {
        let bb = slot.block_aabb(b);
        for z in bb.min.z..=bb.max.z {
            for y in bb.min.y..=bb.max.y {
                for x in bb.min.x..=bb.max.x {
                    let s = snap.symbol_at(IVec3::new(x, y, z));
                    if !s.is_air() {
                        words.push(([x, y, z], s.0));
                    }
                }
            }
        }
    });
    words.sort_unstable();
    let mut hash = 0xcbf29ce484222325u64;
    for (p, s) in words {
        for byte in p
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .chain(s.to_le_bytes())
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

struct Snapshot {
    src: Arc<ModelVersion>,
    id: u64,
    mesh: MeshFrame,
    tree: ResidentTree,
    oracle: Oracle,
}

impl Snapshot {
    fn load(
        ctx: &HeadlessContext,
        arena: &mut TreeArena,
        model: &VoxelModel,
        config: BuildConfig,
    ) -> Self {
        let src = model.snapshot();
        let id = fingerprint(&src);
        let image = TreeImage::compile(&src, &config, arena.capacity()).unwrap();
        let tree = arena.upload(&ctx.queue, &image).unwrap();
        println!(
            "tree64 image={id:016x} {:?} gpu_high_water={:?} reserved={:?}",
            image.stats(),
            arena.high_water(),
            arena.capacity()
        );
        Self {
            mesh: MeshFrame::new(ctx, &src, config),
            tree,
            oracle: Oracle::new(&src),
            src,
            id,
        }
    }

    fn compare(
        &mut self,
        ctx: &HeadlessContext,
        pipeline: &TreeDraw,
        case: Case,
        capture: &Option<PathBuf>,
    ) -> (u32, u32, usize, BTreeSet<u8>) {
        let camera = case.camera();
        let a = self.mesh.read(ctx, &camera, case.size);
        let b = read_tree(ctx, pipeline, &self.tree, &camera, case.size);
        let eye = camera.pose.inverse_point(camera.eye) / METERS_PER_VOXEL;
        let mut diffs = [Diff::default(), Diff::default(), Diff::default()];
        let mut positions = Vec::new();
        let mut materials = BTreeSet::new();
        let mut hits = 0;
        let mut csv = String::from(
            "x,y,A_vs_R,B_vs_R,A_vs_B,A(face/material/depth),B(face/material/depth/voxel),R(face/material/depth/voxel)\n",
        );
        let mut rgb = Vec::new();
        for y in 0..case.size[1] {
            for x in 0..case.size[0] {
                let idx = (y * case.size[0] + x) as usize;
                let a = a[idx];
                let b = b[idx];
                let reference = self.oracle.trace(&case.ray(eye, x, y));
                if let Some(hit) = reference {
                    hits += 1;
                    materials.insert(hit.material);
                }
                let flags = [
                    diffs[0].compare(a, reference),
                    diffs[1].compare(b, reference),
                    diffs[2].compare(a, b),
                ];
                if flags.into_iter().any(|v| v) {
                    positions.push((x, y));
                    let describe = |s: Option<Sample>| {
                        s.map_or_else(
                            || "miss".to_string(),
                            |s| {
                                format!(
                                    "{}/{}/{:.9}/{:?}",
                                    s.face,
                                    s.material,
                                    s.depth,
                                    s.voxel.map(|v| v.to_array())
                                )
                            },
                        )
                    };
                    writeln!(
                        csv,
                        "{x},{y},{},{},{},\"{}\",\"{}\",\"{}\"",
                        flags[0],
                        flags[1],
                        flags[2],
                        describe(a),
                        describe(b),
                        describe(reference)
                    )
                    .unwrap();
                }
                if capture.is_some() {
                    // Visualization of the actual GPU readback only; never participates
                    // in generating candidate hits, reference pixels, or pass/fail.
                    rgb.extend_from_slice(
                        &b.map_or([0, 0, 0], |h| [h.material, 16 * (h.face + 1), 255]),
                    );
                }
            }
        }
        println!(
            "tree64 case={} snapshot={:016x} revision={} viewport={}x{} pixels={} hits[A/B/R]={}/{}/{} materials_R={:?} A-R={:?} B-R={:?} A-B={:?} unique_bad={}",
            case.name,
            self.id,
            self.src.version(),
            case.size[0],
            case.size[1],
            a.len(),
            a.iter().flatten().count(),
            b.iter().flatten().count(),
            hits,
            materials,
            diffs[0],
            diffs[1],
            diffs[2],
            positions.len()
        );
        if !positions.is_empty() {
            println!(
                "tree64 {} diff_positions(x,y)={positions:?}\n{}",
                case.name,
                csv.lines().take(13).collect::<Vec<_>>().join("\n")
            );
        }
        if let Some(dir) = capture {
            std::fs::write(dir.join(format!("{}-diff.csv", case.name)), csv).unwrap();
            let mut ppm = format!("P6\n{} {}\n255\n", case.size[0], case.size[1]).into_bytes();
            ppm.extend_from_slice(&rgb);
            std::fs::write(dir.join(format!("{}-B.ppm", case.name)), ppm).unwrap();
        }
        (positions.len() as u32, diffs[1].bad, hits, materials)
    }
}

// Each test process renders this exact matrix once. Both gates use these very
// same observations, even when only one assertion is selected by cargo's filter.
struct Matrix {
    any_bad: u32,
    tree_bad: u32,
}
static MATRIX: OnceLock<Matrix> = OnceLock::new();

fn run_matrix() -> Matrix {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())
        .expect("tree64 acceptance requires a physical Vulkan adapter; never skip or fallback");
    assert_eq!(gpu.adapter_info.backend, wgpu::Backend::Vulkan);
    assert!(matches!(
        gpu.adapter_info.device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    ));
    let ctx = HeadlessContext {
        info: gpu.adapter_info,
        device: gpu.device,
        queue: gpu.queue,
    };
    let capture = std::env::var_os("ISLEWARD_TREE64_CAPTURE_DIR").map(PathBuf::from);
    if let Some(p) = &capture {
        std::fs::create_dir_all(p).unwrap();
    }
    println!(
        "tree64 adapter={:?} depth_abs_tol={DEPTH_TOL} normal_angle_deg={ANGLE_DEGREES} clip=[0.025,2048]m 1sample/hardware top-left strict Greater; capture={capture:?}",
        ctx.info
    );
    let pipeline = TreeDraw::new(&ctx.device);
    let cfg = BuildConfig {
        revision: 11,
        material_geometry_revision: 7,
        ..Default::default()
    };
    let identity = RigidPose::default();
    let oblique_pose = RigidPose::new(
        DVec3::new(1e8, -1e8, 2e8),
        DQuat::from_rotation_z(0.37) * DQuat::from_rotation_x(-0.23),
    )
    .unwrap();
    let down = Case {
        name: "atlas-top",
        size: [97, 81],
        eye: DVec3::new(0.25, -0.375, 18.5),
        forward: -DVec3::Z,
        up: DVec3::Y,
        focal: 83.,
        pose: identity,
    };
    let mut bad = 0;
    let mut tree_bad = 0;
    let mut total = 0;
    let mut ref_hits = 0;
    let mut check = |snap: &mut Snapshot, case: Case| {
        let (errors, tree_errors, hits, materials) = snap.compare(&ctx, &pipeline, case, &capture);
        bad += errors;
        tree_bad += tree_errors;
        total += case.size[0] * case.size[1];
        ref_hits += hits;
        (hits, materials)
    };

    let mut arena = TreeArena::new(&ctx.device, CAP).unwrap();
    let mut empty = Snapshot::load(&ctx, &mut arena, &VoxelModel::empty(), cfg);
    assert_eq!(
        check(
            &mut empty,
            Case {
                name: "empty",
                size: [29, 23],
                ..down
            }
        )
        .0,
        0
    );

    let mut atlas = VoxelModel::empty();
    let mut edit = atlas.begin_edit();
    for s in 1..=25u8 {
        let i = i32::from(s) - 1;
        let material = match s {
            1 => 0,
            25 => 255,
            _ => 7 * s,
        };
        edit.set(
            IVec3::new(3 * (i % 5 - 2), 3 * (i / 5 - 2), 0),
            Symbol::new(s, material),
        )
        .unwrap();
    }
    edit.publish();
    let mut atlas = Snapshot::load(&ctx, &mut arena, &atlas, cfg);
    assert_eq!(check(&mut atlas, down).1.len(), 25);
    assert_eq!(
        check(
            &mut atlas,
            Case {
                name: "atlas-bottom",
                eye: DVec3::new(0.25, -0.375, -17.25),
                forward: DVec3::Z,
                ..down
            }
        )
        .1
        .len(),
        25
    );

    let mut seams = VoxelModel::empty();
    let mut edit = seams.begin_edit();
    for x in -4..0 {
        for y in 0..4 {
            for z in 0..4 {
                edit.set(IVec3::new(x, y, z), Symbol::new(1, 241)).unwrap();
            }
        }
    }
    for y in 0..4 {
        for x in 0..4 {
            edit.set(IVec3::new(x, y, 0), Symbol::new(1, 7)).unwrap();
        }
    }
    for (p, s, m) in [
        ([0, 1, 1], 3, 21),
        ([0, 1, 2], 10, 35),
        ([3, 1, 1], 18, 56),
        ([4, 1, 1], 1, 77),
        ([-5, 2, 3], 21, 91),
        ([5, 2, 3], 5, 122),
    ] {
        edit.set(IVec3::from_array(p), Symbol::new(s, m)).unwrap();
    }
    edit.publish();
    let mut edit_arena = TreeArena::new(&ctx.device, CAP).unwrap();
    let mut before = Snapshot::load(&ctx, &mut edit_arena, &seams, cfg);
    let static_water = edit_arena.high_water();
    let oblique = Case {
        name: "cross-brick",
        size: [63, 49],
        eye: DVec3::new(8.25, 6.75, 9.375),
        forward: DVec3::new(-0.85, -0.41, -0.78),
        up: DVec3::Z,
        focal: 48.25,
        pose: oblique_pose,
    };
    let before_hits = check(&mut before, oblique);
    assert!(before_hits.0 > 0 && before_hits.1.contains(&241));
    let mut edit = seams.begin_edit();
    edit.set(IVec3::new(-1, 3, 3), Symbol::new(18, 199))
        .unwrap();
    edit.set(IVec3::new(3, 1, 1), Symbol::AIR).unwrap();
    edit.publish();
    let mut after = Snapshot::load(&ctx, &mut edit_arena, &seams, cfg);
    println!(
        "tree64 edit old_and_new_both_resident static_high_water={static_water:?} edit_high_water={:?} reserved={:?}",
        edit_arena.high_water(),
        edit_arena.capacity()
    );
    assert!(
        check(
            &mut after,
            Case {
                name: "edited",
                ..oblique
            }
        )
        .1
        .contains(&199)
    );
    assert_eq!(
        check(
            &mut before,
            Case {
                name: "old-after-upload",
                ..oblique
            }
        ),
        before_hits
    );
    let mut tiny = TreeArena::new(
        &ctx.device,
        ArenaBytes {
            proxy: edit_arena.high_water().proxy - 8,
            ..CAP
        },
    )
    .unwrap();
    let image = TreeImage::compile(&before.src, &cfg, CAP).unwrap();
    let _old = tiny.upload(&ctx.queue, &image).unwrap();
    assert!(matches!(
        tiny.upload(
            &ctx.queue,
            &TreeImage::compile(&after.src, &cfg, CAP).unwrap()
        ),
        Err(TreeError::Capacity {
            arena: ArenaKind::Proxy,
            ..
        })
    ));
    assert_eq!(tiny.high_water(), static_water);

    let mut clipped = VoxelModel::empty();
    let mut edit = clipped.begin_edit();
    for (p, s, m) in [
        ([1, 1, 3], 2, 201),
        ([1, 1, 2], 1, 5),
        ([1, 2, 2], 10, 32),
        ([2, 1, 1], 18, 63),
        ([0, 0, 0], 1, 128),
        ([2, 2, 0], 1, 9),
        ([1, 1, -2], 1, 175),
    ] {
        edit.set(IVec3::from_array(p), Symbol::new(s, m)).unwrap();
    }
    edit.publish();
    let mut clipped = Snapshot::load(&ctx, &mut arena, &clipped, cfg);
    let near = Case {
        name: "near-cuts-proxy",
        size: [55, 43],
        eye: DVec3::new(1.375, 1.4375, 4.125),
        focal: 28.75,
        ..down
    };
    assert!(check(&mut clipped, near).1.contains(&201));
    assert!(
        check(
            &mut clipped,
            Case {
                name: "eye-in-proxy",
                eye: DVec3::new(1.375, 1.4375, 3.6875),
                ..near
            }
        )
        .1
        .contains(&175)
    );

    let mut edge = VoxelModel::empty();
    let mut edit = edge.begin_edit();
    edit.set(IVec3::new(-1, 0, 0), Symbol::new(1, 200)).unwrap();
    edit.set(IVec3::ZERO, Symbol::new(1, 201)).unwrap();
    edit.publish();
    let mut edge = Snapshot::load(&ctx, &mut arena, &edge, cfg);
    let tied = Case {
        name: "exact-shared-edge",
        size: [65, 49],
        eye: DVec3::new(0., 0.375, 4.),
        focal: 48.,
        ..down
    };
    assert_eq!(check(&mut edge, tied).1.len(), 2);
    println!(
        "tree64 total compared_pixels={total} reference_hits={ref_hits} unique_bad={bad} tree_vs_reference_bad={tree_bad}"
    );
    Matrix {
        any_bad: bad,
        tree_bad,
    }
}

#[test]
fn strict_vulkan_mesh_tree_and_f64_pixels() {
    assert_eq!(
        MATRIX.get_or_init(run_matrix).any_bad,
        0,
        "unfiltered per-pixel comparison; see coordinates and independent pair counts above"
    );
}

#[test]
fn strict_vulkan_tree_matches_f64() {
    assert_eq!(
        MATRIX.get_or_init(run_matrix).tree_bad,
        0,
        "independent tree-vs-f64 gate (does not waive the MeshCell gate)"
    );
}
