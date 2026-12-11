use glam::{DVec3, IVec3};
use voxel::{Symbol, VoxelModel};

use super::{oracle::{Hit, Oracle, Ray}, orig_tests};
use crate::Result;

pub fn model(cells: &[(IVec3, u16)]) -> Result<VoxelModel> {
    let mut m = VoxelModel::empty();
    let mut e = m.begin_edit();
    for &(p, s) in cells {
        e.set(p, Symbol(s)).map_err(|x| format!("{x:?}"))?;
    }
    e.publish();
    Ok(m)
}

pub fn grid_model(grid: &super::Grid) -> Result<VoxelModel> {
    let mut m = VoxelModel::empty();
    let mut e = m.begin_edit();
    for (p, s) in grid.cells() {
        if s != 0 {
            e.set(p, Symbol(s)).map_err(|x| format!("{x:?}"))?;
        }
    }
    e.publish();
    Ok(m)
}

fn ray(eye: DVec3, dir: DVec3) -> Ray {
    let dir = dir.normalize();
    let right = if dir.cross(DVec3::Z).length_squared() > 0.0 {
        dir.cross(DVec3::Z).normalize()
    } else {
        DVec3::X
    };
    Ray { eye, dir, right, down: dir.cross(right) }
}

fn identity(h: Option<Hit>) -> Option<(u64, u8, u8, [i32; 3])> {
    h.map(|h| (
        h.sample.depth.to_bits(),
        h.sample.material,
        h.sample.face,
        h.sample.voxel.unwrap().to_array(),
    ))
}

fn ensure(ok: bool, message: impl Into<String>) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into().into()) }
}

pub fn run(_args: &[String]) -> Result<()> {
    let mut cells = Vec::new();
    for s in 1..=25u8 {
        let i = i32::from(s) - 1;
        cells.push((IVec3::new(3 * (i % 5 - 2), 3 * (i / 5 - 2), 0),
            Symbol::new(s, if s == 1 { 0 } else if s == 25 { 255 } else { 7 * s }).0));
    }
    for x in -4..0 { for y in 0..4 { for z in 0..4 {
        cells.push((IVec3::new(x, y, z), Symbol::new(1, 241).0));
    }}}
    for y in 0..4 { for x in 0..4 {
        cells.push((IVec3::new(x, y, 0), Symbol::new(1, 7).0));
    }}
    for (p, s, mat) in [([0, 1, 1], 3, 21), ([0, 1, 2], 10, 35),
        ([3, 1, 1], 18, 56), ([4, 1, 1], 1, 77), ([-5, 2, 3], 21, 91), ([5, 2, 3], 5, 122)] {
        cells.push((IVec3::from_array(p), Symbol::new(s, mat).0));
    }
    let m = model(&cells)?;
    let oracle = Oracle::new(&m.snapshot());
    let bvh = super::oracle::Bvh::build(&oracle.0);
    let mut rays = Vec::new();
    for dir in [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y, DVec3::Z, -DVec3::Z,
        DVec3::new(1.0, 1.0, 1.0), DVec3::new(-1.0, 0.3, 0.7)] {
        rays.push(ray(DVec3::new(-15.0, -15.0, 20.0), dir));
        rays.push(ray(DVec3::new(0.0, 1.5, 1.5), dir));
        rays.push(ray(DVec3::new(-1.0, -1.0, 0.0), dir));
    }
    for eye in [DVec3::new(8.25, 6.75, 9.375), DVec3::new(0.25, -0.375, 18.5)] {
        let forward = DVec3::new(-0.85, -0.41, -0.78).normalize();
        let right = forward.cross(DVec3::Z).normalize();
        let down = forward.cross(right);
        for y in 0..49 { for x in 0..63 {
            let u = (f64::from(x) + 0.5 - 31.5) / 48.25;
            let v = (f64::from(y) + 0.5 - 24.5) / 48.25;
            rays.push(Ray { eye, dir: forward + right * u + down * v, right, down });
        }}
    }
    for (i, r) in rays.iter().enumerate() {
        let orig = orig_tests::one(&m.snapshot(), r.eye, r.dir, r.right, r.down);
        let full = oracle.trace_with_clip(r, crate::draw::NEAR, crate::draw::FAR);
        let fast = oracle.trace_bvh_with_clip(&bvh, r, crate::draw::NEAR, crate::draw::FAR);
        ensure(identity(full) == identity(fast), format!("BVH 与全三角形不符 ray={i}"))?;
        let fp = full.map(|h| (
            h.sample.depth.to_bits(), h.sample.material, h.sample.face,
            h.sample.voxel.unwrap().to_array(),
            [h.sample.normal.x.to_bits(), h.sample.normal.y.to_bits(), h.sample.normal.z.to_bits()],
        ));
        ensure(orig == fp, format!("原 reference 与 f64 副本不符 ray={i}: {:?} {:?}", orig, fp))?;
    }
    println!("selftest reference_original=PASS rays={} full_equals_bvh=PASS", rays.len());

    let m = model(&[(IVec3::ZERO, Symbol::new(18, 9).0)])?;
    let o = Oracle::new(&m.snapshot());
    let r = Ray { eye: DVec3::new(1.0, 0.0, 0.75), dir: DVec3::new(-1.0, 1.0, 0.0), right: DVec3::X, down: DVec3::Y };
    let h = o.trace_with_clip(&r, crate::draw::NEAR, crate::draw::FAR).ok_or("内角再入漏命中")?;
    ensure((h.t - 0.75).abs() < 1e-12, format!("内角再入 t={} != .75", h.t))?;
    println!("selftest inner_corner_reentry=PASS t={:.12}", h.t);

    let m = model(&[(IVec3::new(-1, -1, -1), Symbol::new(1, 7).0),
        (IVec3::new(0, 0, 0), Symbol::new(2, 5).0)])?;
    let o = Oracle::new(&m.snapshot());
    for (name, r, t, face, vox) in [
        ("negative_ortho_zero", ray(DVec3::new(-0.5, 3.0, -0.5), -DVec3::Y), 3.0, 3, [-1, -1, -1]),
        ("near_clipped_solid", ray(DVec3::new(-0.75, -0.625, -1.208001), DVec3::Z), 0.208001, 4, [-1, -1, -1]),
    ] {
        let h = o.trace_with_clip(&r, crate::draw::NEAR, crate::draw::FAR).ok_or_else(|| {
            let n = o.0.iter().filter_map(|tri| super::oracle::Oracle::crossing_clip(tri, &r, 0.0, crate::draw::FAR)).count();
            let t = o.0.iter().filter_map(|tri| super::oracle::Oracle::crossing_clip(tri, &r, 0.0, crate::draw::FAR)).map(|c| c.t).fold(f64::INFINITY, f64::min);
            let c = o.0.iter().find_map(|tri| super::oracle::Oracle::crossing_clip(tri, &r, 0.0, crate::draw::FAR)).map(|c|c.t);
            let ts = o.0.iter().enumerate().filter_map(|(i,tri)|super::oracle::Oracle::crossing_clip(tri,&r,0.0,crate::draw::FAR).map(|c|(i,c.t,c.front,c.tri.face,c.tri.voxel))).collect::<Vec<_>>();
            let all = o.0.iter().enumerate().take(4).map(|(i,tri)| { let den=tri.normal.dot(r.dir); let t=tri.normal.dot(tri.p[0]-r.eye)/den; (i,t,t*crate::scene::METERS_PER_VOXEL,tri.face,tri.voxel) }).collect::<Vec<_>>();
            let orig = orig_tests::one(&m.snapshot(), r.eye, r.dir, r.right, r.down);
            format!("{name}: miss origin={:?} dir={:?} near={} far={} M={} crossings0={n} t0={t} c={c:?} ts={ts:?} all={all:?} orig={orig:?} tri={}", r.eye, r.dir, crate::draw::NEAR, crate::draw::FAR, crate::scene::METERS_PER_VOXEL, o.0.len())
        })?;
        ensure((h.t - t).abs() < 1e-10 && h.sample.face == face && h.sample.voxel == Some(IVec3::from_array(vox)),
            format!("{name}: t={} face={} voxel={:?}", h.t, h.sample.face, h.sample.voxel))?;
        println!("selftest {name}=PASS t={:.12} face={face}", h.t);
    }
    let m = model(&[(IVec3::new(0, 0, 0), Symbol::new(1, 7).0),
        (IVec3::new(2, 0, 0), Symbol::new(1, 5).0)])?;
    let o = Oracle::new(&m.snapshot());
    let r = ray(DVec3::new(0.5, 0.5, 0.5), DVec3::X);
    let h = o.trace_with_clip(&r, crate::draw::NEAR, crate::draw::FAR).ok_or("眼在 Full 内漏后续入射")?;
    ensure((h.t-1.5).abs()<1e-12 && h.sample.face==0 && h.sample.voxel==Some(IVec3::new(2,0,0)),
        format!("eye_inside_uniform: {:?}",h.sample))?;
    println!("selftest eye_inside_uniform=PASS t=1.5 face=0 voxel=[2,0,0]");
    let m = model(&[(IVec3::new(0, 0, 0), Symbol::new(2, 5).0),
        (IVec3::new(-2, 0, 0), Symbol::new(1, 7).0)])?;
    let o = Oracle::new(&m.snapshot());
    let r = ray(DVec3::new(0.25, 0.125, 0.5), -DVec3::X);
    let h = o.trace_with_clip(&r, crate::draw::NEAR, crate::draw::FAR).ok_or("眼在坡内漏后续入射")?;
    ensure((h.t-1.25).abs()<1e-12 && h.sample.face==1 && h.sample.voxel==Some(IVec3::new(-2,0,0)),
        format!("eye_inside_slope: {:?}",h.sample))?;
    println!("selftest eye_inside_slope=PASS t=1.25 face=1 voxel=[-2,0,0]");

    let tape = super::Tape::load(&super::default_tape(&super::repo_root()))?;
    tape.validate()?;
    for i in [0, 24, 75, 149, 299, 377, 525, 623] {
        let motion = crate::workload::motion(i, tape.period);
        let f = tape.frame(i);
        ensure(motion.eye == f.eye && motion.forward == f.forward && motion.up == f.up,
            format!("相机与输入带不符 tick={i}"))?;
        for (j, (a, b)) in motion.poses.iter().zip(&f.poses).enumerate() {
            ensure(a.translation() == b.translation() && a.rotation() == b.rotation(),
                format!("pose 不符 tick={i} entity={j}"))?;
        }
        let grids = super::grids_at(&tape, i, true);
        let models = grids.iter().map(grid_model).collect::<Result<Vec<_>>>()?;
        let bounds = crate::view::scene_bounds(&motion, &models)?;
        let (views, splits) = crate::view::views(&motion, bounds, tape.width, tape.height, tape.shadow);
        for (j, (a, b)) in views.iter().zip(&f.views).enumerate() {
            ensure(a.vp == b.vp && a.eye == b.eye && a.forward == b.forward
                && a.right == b.right && a.up == b.up && a.near == b.near && a.far == b.far
                && a.ortho_height.unwrap_or(0.0) == b.ortho_height,
                format!("view VP 与输入带不符 tick={i} view={j}"))?;
        }
        ensure(splits == f.splits, format!("splits 与输入带不符 tick={i}"))?;
    }
    let world = crate::workload::World::new(tape.seed)?;
    ensure(world.initial_hash() == 0x16aa554da5635d15, "World 初始指纹不符")?;
    for (i, (actual, expected)) in world.models.iter().zip(&tape.models).enumerate() {
        let b = actual.aabb().ok_or("empty world")?;
        ensure((b.min, b.max) == (expected.min, expected.max), format!("World bounds 不符 e{i}"))?;
        for (p, s) in expected.cells() {
            ensure(actual.symbol_at(p).0 == s, format!("World symbol 不符 e{i} {p:?}"))?;
        }
    }
    let mut world = world;
    for i in 0..=149 {
        if let Some(edit) = world.edit(i)? {
            for &(id, p, old, new) in &edit.writes {
                ensure(tape.frame(i).writes.contains(&super::Write { entity: id as u32, p, old: old.0, new: new.0 }),
                    format!("World write 与输入带不符 tick={i}"))?;
            }
        }
    }
    println!("selftest tape=PASS sha256=cfb860f0c878a3e6527ef7a88550b59d41050c9608615c9ef29dcffdc5dacbaf world_pose_views_edits=PASS");

    // 透视正交基使 dir·forward=1，ray 参数即 VP forward 深度。
    let v = tape.frame(299).views[0].clone();
    let basis = super::ViewBasis::new(&v);
    let (eye, dir) = basis.world_ray(0, 0);
    let ray_t_m = 20.;
    let projected_t_m = ray_t_m * dir.dot(v.forward);
    let clip = v.vp * (eye + dir * ray_t_m).extend(1.);
    let z = clip.z / clip.w;
    ensure((super::depth_of(&v, projected_t_m) - z).abs() < 1e-14,
        format!("偏轴解析深度与 VP 不同 analytic={} matrix={z}", super::depth_of(&v, projected_t_m)))?;
    ensure((clip.w - ray_t_m).abs() < 1e-14, "VP w 不等于 ray 参数深度")?;
    ensure(dir.length() > 1.1 && (dir.dot(v.forward)-1.).abs() < 1e-14,
        "偏轴射线不应被错误归一化或改变 forward 深度")?;
    let ortho = tape.frame(299).views[2].clone();
    ensure(super::depth_of(&ortho, 17.25) == (ortho.far - 17.25) / (ortho.far - ortho.near),
        "CSM 正交深度被透视修正错误影响")?;
    println!("selftest projected_depth=PASS dir_dot_forward={} ray_length={} vp_w={} d32={z:.17e} csm=PASS", dir.dot(v.forward), dir.length(), clip.w);
    println!("selftest projected_depth=PASS perspective_corner_ray_t_m=20 forward_t_m={projected_t_m} d32={z:.17e} orthogonal_20_10=PASS");
    Ok(())
}
