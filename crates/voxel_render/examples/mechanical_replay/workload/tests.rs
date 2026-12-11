use super::*;
use glam::DVec3;
use std::{collections::BTreeSet, sync::Arc};
use voxel::ModelVersion;
use voxel_render::scene::METERS_PER_VOXEL as M;

/// 有限 AABB 内的独立格 DDA。只承认 Full 命中（楔形绝不被错当完整方块）。
fn first_full(m: &VoxelModel, origin: DVec3, dir: DVec3) -> Option<f64> {
    let a = m.aabb()?;
    let lo = a.min.as_dvec3() * M;
    let hi = (a.max + IVec3::ONE).as_dvec3() * M;
    let (mut start, mut end) = (0_f64, 256_f64);
    for k in 0..3 {
        if dir[k].abs() < 1e-15 {
            if origin[k] < lo[k] || origin[k] >= hi[k] {
                return None;
            }
        } else {
            let t0 = (lo[k] - origin[k]) / dir[k];
            let t1 = (hi[k] - origin[k]) / dir[k];
            start = start.max(t0.min(t1));
            end = end.min(t0.max(t1));
        }
    }
    let mut t = start + 1e-9;
    if t > end {
        return None;
    }
    let mut p = ((origin + dir * t) / M).floor().as_ivec3();
    let mut next = DVec3::splat(f64::INFINITY);
    let mut dt = DVec3::splat(f64::INFINITY);
    let mut step = IVec3::ZERO;
    for k in 0..3 {
        if dir[k].abs() > 1e-15 {
            step[k] = if dir[k] > 0. { 1 } else { -1 };
            let face = p[k] + i32::from(step[k] > 0);
            next[k] = (f64::from(face) * M - origin[k]) / dir[k];
            dt[k] = M / dir[k].abs();
        }
    }
    while t <= end && a.contains(p) {
        if m.symbol_at(p).shape() == Shape::Full as u8 {
            return Some(t);
        }
        t = next.min_element();
        for k in 0..3 {
            if next[k] <= t + 1e-12 {
                p[k] += step[k];
                next[k] += dt[k];
            }
        }
    }
    None
}

#[test]
fn geometry_size_real_variants_hinges_and_clear_paths() {
    let w = World::new(17).unwrap();
    assert_eq!(w.models.len(), 31);
    let hull = &w.models[0];
    let a = hull.aabb().unwrap();
    assert_eq!(a.min, IVec3::new(-128, -32, -32));
    assert_eq!(a.max, IVec3::new(127, 31, 31));
    let density = hull.occupied_voxels() as f64 / (256. * 64. * 64.);
    assert!((0.05..0.22).contains(&density), "壳体密度 {density}");
    // 不依赖坐标锚点、材质 ID 的局部形状签名：六种尺寸不是六个同形换色件。
    let mut variants = BTreeSet::new();
    for m in &w.models[1..] {
        let a = m.aabb().unwrap();
        assert!(a.contains(PIVOT));
        assert!(m.occupied_voxels() >= 30);
        let mut h = Digest::new(0);
        h.grid(a.max - a.min);
        for z in a.min.z..=a.max.z {
            for y in a.min.y..=a.max.y {
                for x in a.min.x..=a.max.x {
                    h.add(u64::from(m.symbol_at(IVec3::new(x, y, z)).shape()));
                }
            }
        }
        assert!(variants.insert(h.0));
    }

    let period = 600;
    let mut crossings = Vec::new();
    let mut prior = motion(period - 1, period);
    let cast_bounds = DVec3::new(21., 9., 9.);
    for i in 0..period {
        let cur = motion(i, period);
        assert_eq!(cur.poses[0], Default::default());
        assert_eq!(cur.poses.len(), 31);
        assert!((cur.forward.length_squared() - 1.).abs() < 1e-12);
        assert!(
            (cur.up.length_squared() - 1.).abs() < 1e-12 && cur.up.dot(cur.forward).abs() < 1e-12
        );
        let connects_door = (prior.eye.x + 16.) * (cur.eye.x + 16.) < 0.
            && (cur.eye.y.abs() < 2. || prior.eye.y.abs() < 2.);
        if connects_door {
            let u = (-16. - prior.eye.x) / (cur.eye.x - prior.eye.x);
            let door = prior.eye.lerp(cur.eye, u);
            assert!(door.y.abs() < 1. && door.z.abs() < 1.);
            crossings.push(cur.phase);
        }
        for (id, (p, m)) in cur.poses.iter().zip(&w.models).enumerate() {
            let local = (p.inverse_point(cur.eye) / M).floor().as_ivec3();
            assert!(
                m.symbol_at(local).is_air(),
                "tick={i} 镜头进入实体{id} {local:?}"
            );
            if id == 0 {
                continue;
            }
            let anchor = p.transform_point(trajectory::pivot());
            let old = prior.poses[id];
            assert!(
                anchor.abs().cmplt(DVec3::new(16., 4., 4.)).all(),
                "{i}/{id}: {anchor:?}"
            );
            assert!(
                anchor.distance_squared(old.transform_point(trajectory::pivot())) > 1e-14,
                "实体枢轴并未平移：{i}/{id}"
            );
            assert!(
                1. - p.rotation().dot(old.rotation()).abs() > 1e-12,
                "实体并未旋转：{i}/{id}"
            );
            let a = m.aabb().unwrap();
            let hi = a.max + IVec3::ONE;
            for x in [a.min.x, hi.x] {
                for y in [a.min.y, hi.y] {
                    for z in [a.min.z, hi.z] {
                        let corner = p.transform_point(IVec3::new(x, y, z).as_dvec3() * M);
                        assert!(
                            corner.abs().cmple(cast_bounds).all(),
                            "CSM 静态盒之外：{i}/{id}: {corner:?}"
                        );
                    }
                }
            }
        }
        prior = cur;
    }
    assert_eq!(crossings, ["cabin", "turn"]);
    assert_eq!(
        first_full(hull, DVec3::new(-15.4, 0., 0.), DVec3::NEG_X),
        None,
        "真门洞必须能看到外部背景"
    );
    for &(x, cy) in &geometry::BULKHEADS {
        assert!(hull.symbol_at(IVec3::new(x, cy, 0)).is_air());
        assert!(!hull.symbol_at(IVec3::new(x, cy + 11, 0)).is_air());
    }
}

#[test]
fn actual_rays_cover_cabin_and_graze_rotating_rail() {
    let mut w = World::new(24_301).unwrap();
    let (width, height) = (128, 72);
    let tan_y = (FOV_Y_DEG.to_radians() / 2.).tan();
    for i in 0..=439 {
        w.edit(i).unwrap(); // 每条射线用实际的当帧已编辑模型，而不是初始场景或碰撞代理。
        if [210, 220, 230, 240].contains(&i) {
            let m: Motion = motion(i, 600);
            assert_eq!(m.phase, "graze");
            let p = m.poses[1];
            let hit = first_full(
                &w.models[1],
                p.inverse_point(m.eye),
                p.rotation().conjugate() * m.forward,
            );
            assert!(
                hit.is_some_and(|v| (0.20..0.95).contains(&v)),
                "擦镜未打到旋转外弦：{i}/{hit:?}"
            );
        }
        if ![350, 365, 380, 400, 417, 439].contains(&i) {
            continue;
        }
        let m = motion(i, 600);
        assert_eq!(m.phase, "cabin");
        assert!(m.eye.x > -16. && m.eye.x < 16.);
        let right = m.forward.cross(m.up).normalize();
        // 逐像素（包括边角），而非仅测中心射线。数学边界：整个视锥的射线向 +X，
        // 唯一通外界的入口却在眼后 -X；其他五个方向均有连续、有限、永久的实墙。
        for y in 0..height {
            for x in 0..width {
                let sx = (2. * (x as f64 + 0.5) / width as f64 - 1.) * tan_y * width as f64
                    / height as f64;
                let sy = (1. - 2. * (y as f64 + 0.5) / height as f64) * tan_y;
                let d = (m.forward + right * sx + m.up * sy).normalize();
                assert!(d.x > 0.);
                let t = first_full(&w.models[0], m.eye, d).expect("舱内不能依赖背景填补漏洞");
                assert!(
                    t > 0.025 && t < 40.,
                    "{i} ({x},{y}) 首次真实 Full 命中 {t}m"
                );
            }
        }
    }
    let far = motion(75, 600);
    assert_eq!(far.phase, "far");
    assert!(
        M * 1440. / (2. * tan_y * far.eye.length()) < 0.85,
        "默认 1440p 远处单格应是亚像素"
    );
    let a = motion(468, 600);
    let b = motion(483, 600);
    assert_eq!((a.phase, b.phase), ("turn", "turn"));
    let angle = a.forward.dot(b.forward).clamp(-1., 1.).acos().to_degrees();
    assert!((angle - 180.).abs() < 1e-7 && angle / (15. / 60.) >= 719.99);
    // 四段交界、周期收口均不传送镜头、不骤换朝向（用精细离散采样逼近左右极限）。
    for t in [
        0, 250_000, 345_000, 405_000, 450_000, 500_000, 750_000, 840_000, 935_000,
    ] {
        let a = motion((t + 999_999) % 1_000_000, 1_000_000);
        let b = motion(t, 1_000_000);
        assert!(
            a.eye.distance(b.eye) < 0.01 && a.forward.dot(b.forward) > 0.99999,
            "轨迹不连续：{t}"
        );
    }
}

/// 独立消费存储层变化日志/旧新快照，不使用事件生成器的入选集或计数器。
fn check_net(before: &[Arc<ModelVersion>], w: &World, e: &Edit) {
    let mut actual = BTreeSet::new();
    let mut ids = Vec::new();
    let (mut removed, mut placed, mut replaced, mut slopes) = (0, 0, 0, 0);
    let mut full = false;
    for (id, m) in w.models.iter().enumerate() {
        let new = m.snapshot();
        let old = &before[id];
        if old.version() == new.version() {
            continue;
        }
        assert_eq!(old.aabb(), new.aabb());
        assert_eq!(old.version() + 1, new.version());
        ids.push(id);
        for change in &new.journal().changes {
            let n = change.local_aabb;
            for z in n.min.z..=n.max.z {
                for y in n.min.y..=n.max.y {
                    for x in n.min.x..=n.max.x {
                        let p = change.block * voxel::BLOCK_SIZE as i32 + IVec3::new(x, y, z);
                        let (a, b) = (old.symbol_at(p), new.symbol_at(p));
                        if a == b {
                            continue;
                        }
                        actual.insert((
                            id,
                            p.x.div_euclid(4),
                            p.y.div_euclid(4),
                            p.z.div_euclid(4),
                        ));
                        removed += u32::from(!a.is_air() && b.is_air());
                        placed += u32::from(a.is_air() && !b.is_air());
                        replaced += u32::from(!a.is_air() && !b.is_air());
                        slopes +=
                            u32::from((2..=9).contains(&a.shape()) || (2..=9).contains(&b.shape()));
                        full |= a.shape() == 1 || b.shape() == 1;
                    }
                }
            }
        }
    }
    assert_eq!(ids, e.entities);
    assert_eq!(
        (actual.len() as u32, removed, placed, replaced, slopes),
        (e.bricks, e.removed, e.placed, e.replaced, e.slopes)
    );
    assert!(
        (10..=30).contains(&e.bricks)
            && removed > 0
            && placed > 0
            && replaced > 0
            && slopes > 0
            && full
    );
}

#[test]
fn edits_are_persistent_net_brick_changes_and_replay_reverses_exactly() {
    let seed = 24_301;
    let mut w = World::new(seed).unwrap();
    let mut replay = World::new(seed).unwrap();
    let initial = w.initial_hash();
    assert_eq!(initial, replay.initial_hash());
    assert_eq!(initial, 0x16aa_554d_a563_5d15);
    let mut used = BTreeSet::new();
    for (i, panel) in w.panels.iter().enumerate() {
        let local: BTreeSet<_> = panel
            .sites()
            .map(|(p, _, _)| {
                (
                    panel.entity,
                    p.x.div_euclid(4),
                    p.y.div_euclid(4),
                    p.z.div_euclid(4),
                )
            })
            .collect();
        assert_eq!(local.len(), 3, "检修件 {i} 不在独立三砖内");
        for key in local {
            assert!(used.insert(key), "不同检修件不能共享砖 {key:?}");
        }
    }
    let mut frames = Vec::new();
    let mut fingerprints = BTreeSet::new();
    let mut loads = BTreeSet::new();
    for i in 0..96 {
        let before: Vec<_> = w.models.iter().map(VoxelModel::snapshot).collect();
        let a = w.edit(i).unwrap();
        let b = replay.edit(i).unwrap();
        assert_eq!(a.is_some(), i % 3 == 2);
        if let Some(e) = a {
            let r = b.unwrap();
            check_net(&before, &w, &e);
            assert_eq!((e.hash, &e.entities), (r.hash, &r.entities));
            if let Some(expected) = [
                0x0b99_5b48_77d9_0a7e,
                0xc668_6d0b_55c8_961b,
                0xe367_04a3_6737_6751,
            ]
            .get((i / 3) as usize)
            {
                assert_eq!(e.hash, *expected, "默认种子事件内容漂移，tick {i}");
            }
            assert!(fingerprints.insert(e.hash));
            loads.insert(e.bricks);
            frames.push(i);
        } else {
            assert!(b.is_none());
            assert!(
                w.models
                    .iter()
                    .zip(&before)
                    .all(|(m, v)| m.version() == v.version())
            );
        }
        assert_eq!(motion(i, 120).hash, motion(i + 120, 120).hash);
    }
    assert_eq!(frames.len(), 32);
    assert!(loads.len() >= 5);
    let final_hash = content_hash(&w.models);
    assert_ne!(final_hash, initial);
    assert_eq!(final_hash, content_hash(&replay.models));
    for i in frames.into_iter().rev() {
        w.edit(i).unwrap();
    }
    assert_eq!(
        content_hash(&w.models),
        initial,
        "逆放必须还原每一格，而不是重建初始模型"
    );
    assert_ne!(World::new(seed + 1).unwrap().initial_hash(), initial);
}
