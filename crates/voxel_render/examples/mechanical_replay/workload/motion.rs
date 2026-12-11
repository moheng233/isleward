//! 一个完整周期由整数 tick 取模；逻辑时基 60 Hz，不因前端预热/掉帧/计时器改变。
use super::{Digest, ENTITIES, PIVOT};
use bootstarp_render::scene::RigidPose;
use glam::{DQuat, DVec3};
use std::f64::consts::TAU;
use voxel_render::scene::METERS_PER_VOXEL as M;

pub const FOV_Y_DEG: f64 = 60.;

pub struct Motion {
    pub eye: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub poses: Vec<RigidPose>,
    pub phase: &'static str,
    pub hash: u64,
}

/// 输入为圈数。先归约到 [-π/4, π/4]，再用固定次序的 Taylor 多项式。
/// 这些有界的小角度不依赖各平台 libm 的 sin/cos 最后几位；误差小于 3e-16。
fn sc(turn: f64) -> (f64, f64) {
    let q = (turn * 4.).round();
    let x = (turn - q * 0.25) * TAU;
    let x2 = x * x;
    let mut s = 1. / 355_687_428_096_000.; // 1/17!
    for c in [
        -1. / 1_307_674_368_000.,
        1. / 6_227_020_800.,
        -1. / 39_916_800.,
        1. / 362_880.,
        -1. / 5040.,
        1. / 120.,
        -1. / 6.,
        1.,
    ] {
        s = s * x2 + c;
    }
    let mut c = -1. / 6_402_373_705_728_000.; // -1/18!
    for a in [
        1. / 20_922_789_888_000.,
        -1. / 87_178_291_200.,
        1. / 479_001_600.,
        -1. / 3_628_800.,
        1. / 40_320.,
        -1. / 720.,
        1. / 24.,
        -1. / 2.,
        1.,
    ] {
        c = c * x2 + a;
    }
    let s = s * x;
    match (q as i32).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

fn rotation(axis: DVec3, turns: f64) -> DQuat {
    let (s, c) = sc(turns * 0.5);
    DQuat::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c)
}

pub(super) fn pivot() -> DVec3 {
    PIVOT.as_dvec3() * M
}

fn machine(id: usize, t: f64) -> RigidPose {
    let j = (id - 1) % 6;
    let k = j as f64;
    let phase = (id * 17 % 37) as f64 / 37.;
    let f = if j % 2 == 0 { 1. } else { -1. };
    let side = if j % 2 == 0 { -1. } else { 1. };
    let (s, c) = sc((1. + (j % 3) as f64) * t + phase);
    let (s2, c2) = sc((2. + (j % 3) as f64) * t + phase + 0.17);
    let (center, offset, rot) = match (id - 1) / 6 {
        0 => {
            // 1 号长桁架位于入口左舷。其余五根采用不同的长度和结构深度。
            let anchors = [
                [-13., -3.7, 0.],
                [-6., -3.6, 0.8],
                [1., -3.6, -0.5],
                [8., -3.6, 1.],
                [12., 3.5, 1.3],
                [-6., 3.5, 0.],
            ];
            (
                DVec3::from_array(anchors[j]),
                DVec3::new(0.14 * c, 0.07 * s2, 0.12 * s),
                rotation(DVec3::Y, f * (2. + k % 3.) * t + phase),
            )
        }
        1 => {
            let x = [-11., -5.5, 0.5, 6.5, 12., -15.15][j];
            // 滑闸始终在门洞一侧；横移同时绕铰轴偏转，并由副轴持续摇摆。
            (
                DVec3::new(x, side * 2.7, 0.10),
                DVec3::new(0.07 * c, 0.20 * c2, 0.35 * s),
                rotation(DVec3::Z, 0.054 * s) * rotation(DVec3::Y, 0.024 * c),
            )
        }
        2 => (
            DVec3::new(-11. + 4.45 * k, side * 1.45, 3.30),
            DVec3::new(0.16 * c, 0.16 * s, 0.07 * s2),
            rotation(DVec3::Z, f * (3. + k) * t + phase),
        ),
        3 => (
            DVec3::new(
                -11. + 4.45 * k,
                side * 3.12,
                if j % 2 == 0 { 1.2 } else { -1.7 },
            ),
            DVec3::new(0.53 * s, 0.10 * c, 0.08 * c2),
            rotation(DVec3::Z, 0.054 * c) * rotation(DVec3::Y, 0.035 * s),
        ),
        4 => (
            DVec3::new(-12. + 4.7 * k, side * 2.8, -3.15),
            DVec3::new(0.23 * c, 0.08 * s2, 0.13 * s),
            rotation(DVec3::Y, f * (3. + k) * t + phase),
        ),
        _ => unreachable!(),
    };
    let rot = rot.normalize();
    // 局部格 16,16,16 是实体真实的物理枢轴（让绝大多数小件只占一个 32³ Cell）。
    // 枢轴轨迹在主体 AABB 内且在每件局部 AABB 内：这是 OBB 相交的构造性证据。
    RigidPose::new(center + offset - rot * pivot(), rot).expect("解析机械位姿必须是有限单位刚体")
}

#[derive(Clone, Copy)]
struct Camera {
    eye: DVec3,
    forward: DVec3,
}
impl Camera {
    fn look(eye: DVec3, target: DVec3) -> Self {
        Self {
            eye,
            forward: (target - eye).normalize(),
        }
    }
    fn blend(self, end: Self, u: f64) -> Self {
        Self {
            eye: self.eye.lerp(end.eye, u),
            forward: self.forward.lerp(end.forward, u).normalize(),
        }
    }
}

fn ease(u: f64) -> f64 {
    // 各跳板的端点速度、加速度都连续。钳制也防止极短 period 的跨段插值外推。
    let u = u.clamp(0., 1.);
    u * u * u * (u * (u * 6. - 15.) + 10.)
}

fn orbit(a: f64) -> Camera {
    let u = ease(a);
    let (s, c) = sc((-145. + 65. * u) / 360.);
    Camera::look(
        DVec3::new(174. * c, 174. * s, 58. + 8. * sc(u * 0.5).0),
        DVec3::ZERO,
    )
}

fn rail_camera(rig: RigidPose, x: f64) -> Camera {
    // 镜头不是擦过静态替身：它在当帧旋转桁架的局部空间沿外弦滑行。
    // 外弦永久钢材在 y=-0.75m，镶片在 -0.875m，镜头位于 -1.16m。
    let eye = rig.transform_point(pivot() + DVec3::new(x, -1.16, 0.115));
    let aim = rig.transform_point(pivot() + DVec3::new(x + 0.56, -0.70, 0.115));
    Camera::look(eye, aim)
}

const ENTRY: DVec3 = DVec3::new(-18.4, 0., 0.16);
const DEEP: f64 = 10.8;

fn graze(a: f64, rig: RigidPose) -> Camera {
    if a < 0.38 {
        let u = ease(a / 0.38);
        let start = orbit(1.);
        let end = rail_camera(rig, -1.35);
        // 远处一直对准实体，近端平滑接入桁架视线；连线全程在壳体 -Y 一侧。
        Camera::look(
            start.eye.lerp(end.eye, u),
            DVec3::ZERO.lerp(end.eye + end.forward * 0.75, u),
        )
    } else if a < 0.62 {
        rail_camera(rig, -1.35 + 2.70 * ease((a - 0.38) / 0.24))
    } else {
        let corner = Camera::look(DVec3::new(-18.6, -5.45, 0.20), DVec3::new(-15., -2.2, 0.16));
        if a < 0.80 {
            rail_camera(rig, 1.35).blend(corner, ease((a - 0.62) / 0.18))
        } else {
            // 先绕到端墙 x<-16 以外，再向入口中心移，绝不穿实体转角。
            corner.blend(
                Camera {
                    eye: ENTRY,
                    forward: DVec3::X,
                },
                ease((a - 0.80) / 0.20),
            )
        }
    }
}

fn corridor(u: f64) -> Camera {
    let window = sc(u * 0.5).0.powi(2);
    let y = 0.31 * sc(3. * u).0 * window;
    let z = ENTRY.z + 0.18 * sc(2. * u).0 * window;
    Camera {
        eye: DVec3::new(ENTRY.x + (DEEP - ENTRY.x) * u, y, z),
        forward: DVec3::new(
            1.,
            0.16 * sc(2. * u).0 * window,
            0.07 * sc(3. * u).0 * window,
        )
        .normalize(),
    }
}

fn turn(t: f64, period: u32) -> Camera {
    let duration = (15. / f64::from(period)).min(0.060);
    if t < 0.84 {
        let u = ((t - 0.78) / duration).clamp(0., 1.);
        let (s, c) = sc(0.5 * ease(u));
        let v = (t - 0.75) / 0.09;
        let eye = DVec3::new(DEEP + 0.24 * sc(v * 0.5).0.powi(2), 0., ENTRY.z);
        Camera {
            eye,
            forward: DVec3::new(c, s, 0.),
        }
    } else if t < 0.935 {
        // 从真门原路退出；此时允许部分像素透过开孔见背景。
        let eye = corridor(1. - ease((t - 0.84) / 0.095)).eye;
        Camera {
            eye,
            forward: DVec3::NEG_X,
        }
    } else {
        Camera {
            eye: ENTRY,
            forward: DVec3::NEG_X,
        }
        .blend(orbit(0.), ease((t - 0.935) / 0.065))
    }
}

fn frame_hash(phase: u64, camera: Camera, up: DVec3, poses: &[RigidPose]) -> u64 {
    let mut h = Digest::new(0x4d4f_5449_4f4e);
    h.add(phase);
    for v in [camera.eye, camera.forward, up] {
        for value in v.to_array() {
            h.add(value.to_bits());
        }
    }
    h.add(poses.len() as u64);
    for (id, p) in poses.iter().enumerate() {
        h.add(id as u64);
        for x in p
            .translation()
            .to_array()
            .into_iter()
            .chain(p.rotation().to_array())
        {
            h.add(x.to_bits());
        }
    }
    h.0
}

/// 固定 60 Hz 的第 i 个逻辑样本，period 为正的整圈 tick 数。运行速度不会进入参数。
pub fn motion(i: u32, period: u32) -> Motion {
    assert!(period > 0, "机械回放周期必须为正");
    let t = f64::from(i % period) / f64::from(period);
    let mut poses = Vec::with_capacity(ENTITIES);
    poses.push(RigidPose::default());
    poses.extend((1..ENTITIES).map(|id| machine(id, t)));
    let (phase, tag, camera) = if t < 0.25 {
        ("far", 0, orbit(t * 4.))
    } else if t < 0.50 {
        ("graze", 1, graze((t - 0.25) * 4., poses[1]))
    } else if t < 0.75 {
        ("cabin", 2, corridor(ease((t - 0.50) * 4.)))
    } else {
        ("turn", 3, turn(t, period))
    };
    let up = camera
        .forward
        .cross(DVec3::Z)
        .cross(camera.forward)
        .normalize();
    let hash = frame_hash(tag, camera, up, &poses);
    Motion {
        eye: camera.eye,
        forward: camera.forward,
        up,
        poses,
        phase,
        hash,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pose_and_camera_participates_in_the_frame_digest() {
        let mut m = motion(74, 200);
        let camera = Camera {
            eye: m.eye,
            forward: m.forward,
        };
        let hash = frame_hash(1, camera, m.up, &m.poses);
        assert_eq!(m.hash, hash);
        assert_eq!(m.hash, motion(74 + 200 * 19, 200).hash);
        assert_ne!(hash, frame_hash(0, camera, m.up, &m.poses));
        assert_ne!(
            hash,
            frame_hash(
                1,
                Camera {
                    eye: m.eye + DVec3::X,
                    ..camera
                },
                m.up,
                &m.poses
            )
        );
        assert_ne!(
            hash,
            frame_hash(
                1,
                Camera {
                    forward: -m.forward,
                    ..camera
                },
                m.up,
                &m.poses
            )
        );
        assert_ne!(hash, frame_hash(1, camera, -m.up, &m.poses));
        for id in 0..m.poses.len() {
            let p = m.poses[id];
            m.poses[id] = RigidPose::new(p.translation() + DVec3::Z, p.rotation()).unwrap();
            assert_ne!(
                hash,
                frame_hash(1, camera, m.up, &m.poses),
                "未覆盖实体 {id} 平移"
            );
            m.poses[id] =
                RigidPose::new(p.translation(), rotation(DVec3::X, 0.02) * p.rotation()).unwrap();
            assert_ne!(
                hash,
                frame_hash(1, camera, m.up, &m.poses),
                "未覆盖实体 {id} 旋转"
            );
            m.poses[id] = p;
        }
        // 多项式直接对照标准三角函数，而非用自身构造的轨迹反证自身。
        for k in -512..=512 {
            let u = f64::from(k) / 137.;
            let (s, c) = sc(u);
            let (sr, cr) = (TAU * u).sin_cos();
            assert!((s - sr).abs() < 3e-15 && (c - cr).abs() < 3e-15);
        }
    }
}
