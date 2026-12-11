//! E2 首测③的固定 1440p CPU 输入：默认岛 + MRINPUT1 entity 0 的真实 hull。
//! 不初始化 GPU，不引入原 mechanical_* 示例 crate，不根据候选的输出选样。

use std::{path::Path, sync::Arc};

use bootstarp_render::scene::RigidPose;
use glam::{DQuat, DVec3, IVec3};
use voxel::{ModelVersion, Symbol, VoxelModel};
use voxel_render::scene::METERS_PER_VOXEL as M;

use crate::Result;

pub const SEED: u32 = 24301;
pub const TAPE_PATH: &str = "reports/mechanical-replay-20261210/measured/inputs.bin";
pub const TAPE_SHA256: &str = "cfb860f0c878a3e6527ef7a88550b59d41050c9608615c9ef29dcffdc5dacbaf";
pub const PERIOD: u32 = 600;
const WIDTH: u32 = 2560;
const HEIGHT: u32 = 1440;
const NEAR: f64 = 0.025;
const FAR: f64 = 512.0;
// 冻结写入表达式为 60° 转弧度，不用重新舍入的 FRAC_PI_3 替代。
const FOV_Y: f64 = 60.0_f64.to_radians();
const TAPE_LEN: usize = 4_720_124;
const TAPE_FNV: u64 = 0x5902_c451_7d90_62a8;
const N: usize = 31;
const EDIT_TICK: u32 = 377;
const ISLAND_OFFSET: DVec3 = DVec3::new(40.0, 0.0, -24.0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub near: f64,
    pub far: f64,
    /// 弧度。
    pub fov_y: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    fn look(eye: DVec3, target: DVec3) -> Self {
        let forward = (target - eye).normalize();
        let up = forward.cross(DVec3::Z).cross(forward).normalize();
        Self {
            eye,
            forward,
            up,
            near: NEAR,
            far: FAR,
            fov_y: FOV_Y,
            width: WIDTH,
            height: HEIGHT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HullWrite {
    pub p: IVec3,
    pub old: Symbol,
    pub new: Symbol,
}

#[derive(Clone, Debug)]
pub struct HullEdit {
    pub before: bool,
    pub old_version: u64,
    pub new_version: u64,
    /// 保留输入带顺序；只含原机械 entity 0 的真实写入。
    pub writes: Arc<[HullWrite]>,
}

pub struct Case {
    pub id: &'static str,
    pub seed: u32,
    /// MRINPUT1 全局 tick，包含 warmup。岛近景无机械镜头 tick。
    pub tick: Option<u32>,
    pub phase: &'static str,
    /// fixture 有效身份：相机、刚体、种子、版本、来源帧和 edit 方向。
    pub hash: u64,
    /// 完整 MRINPUT1 帧字节的 FNV-1a；独立于 E2 case 指纹。
    pub tape_frame_hash: Option<u64>,
    pub camera: Camera,
    /// E2 entity 0=岛，1=船（MRINPUT1 entity 0）。
    pub poses: [RigidPose; 2],
    pub snapshots: [Arc<ModelVersion>; 2],
    pub edit: Option<HullEdit>,
}

pub struct Fixture {
    pub initial: [Arc<ModelVersion>; 2],
    pub cases: Vec<Case>,
}

struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn word(&mut self, word: u64) {
        self.bytes(&word.to_le_bytes());
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = Fnv::new();
    hash.bytes(bytes);
    hash.0
}

impl Case {
    fn fingerprint(&self) -> u64 {
        let mut h = Fnv::new();
        h.bytes(b"E2RESOLVE1\0");
        h.bytes(self.id.as_bytes());
        h.bytes(b"\0");
        h.bytes(self.phase.as_bytes());
        h.bytes(b"\0");
        for word in [
            u64::from(self.seed),
            self.tick.map_or(u64::MAX, u64::from),
            self.tape_frame_hash.unwrap_or(0),
            TAPE_FNV,
            u64::from(self.camera.width),
            u64::from(self.camera.height),
            self.edit
                .as_ref()
                .map_or(0, |edit| 1 + u64::from(edit.before)),
        ] {
            h.word(word);
        }
        for x in self
            .camera
            .eye
            .to_array()
            .into_iter()
            .chain(self.camera.forward.to_array())
            .chain(self.camera.up.to_array())
            .chain([self.camera.near, self.camera.far, self.camera.fov_y])
            .chain(self.poses.iter().flat_map(|p| {
                p.translation()
                    .to_array()
                    .into_iter()
                    .chain(p.rotation().to_array())
            }))
        {
            h.word(x.to_bits());
        }
        for snapshot in &self.snapshots {
            h.word(snapshot.version());
        }
        if let Some(edit) = &self.edit {
            h.word(edit.old_version);
            h.word(edit.new_version);
            h.word(edit.writes.len() as u64);
            for write in &*edit.writes {
                for coord in write.p.to_array() {
                    h.word(u64::from(coord as u32));
                }
                h.word(u64::from(write.old.0) | (u64::from(write.new.0) << 16));
            }
        }
        h.0
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self
            .offset
            .checked_add(n)
            .ok_or("MRINPUT1 offset overflow")?;
        let bytes = self
            .data
            .get(self.offset..end)
            .ok_or("MRINPUT1 truncated")?;
        self.offset = end;
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn vec3(&mut self) -> Result<DVec3> {
        Ok(DVec3::new(self.f64()?, self.f64()?, self.f64()?))
    }
    fn ivec3(&mut self) -> Result<IVec3> {
        Ok(IVec3::new(
            self.u32()? as i32,
            self.u32()? as i32,
            self.u32()? as i32,
        ))
    }
    fn symbol(&mut self) -> Result<Symbol> {
        Ok(Symbol(u16::from_le_bytes(self.take(2)?.try_into()?)))
    }
}

fn read_hull(c: &mut Cursor<'_>) -> Result<VoxelModel> {
    let mut hull = VoxelModel::empty();
    let mut tx = hull.begin_edit();
    for id in 0..N {
        let min = c.ivec3()?;
        let max = c.ivec3()?;
        let n = min.to_array().into_iter().zip(max.to_array()).try_fold(
            2usize,
            |n, (lo, hi)| -> Result<usize> {
                let size = usize::try_from(i64::from(hi) - i64::from(lo) + 1)?;
                n.checked_mul(size)
                    .filter(|_| size > 0)
                    .ok_or_else(|| "MRINPUT1 hull bounds".into())
            },
        )?;
        if id != 0 {
            c.take(n)?;
            continue;
        }
        if min != IVec3::new(-128, -32, -32) || max != IVec3::new(127, 31, 31) {
            return Err("MRINPUT1 initial hull bounds mismatch".into());
        }
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let s = c.symbol()?;
                    if !s.is_air() {
                        tx.set(IVec3::new(x, y, z), s)
                            .map_err(|e| format!("MRINPUT1 initial hull: {e:?}"))?;
                    }
                }
            }
        }
    }
    tx.publish();
    if hull.snapshot().occupied_voxels() != 133_817 {
        return Err("MRINPUT1 initial hull occupancy mismatch".into());
    }
    Ok(hull)
}

/// 缺少本地冻结带时明确报错；不静默改为未冻结镜头或重新生成几何。
pub fn load() -> Result<Fixture> {
    load_from(&Path::new(env!("CARGO_MANIFEST_DIR")).join(TAPE_PATH))
}

pub fn load_from(path: &Path) -> Result<Fixture> {
    let bytes = std::fs::read(path).map_err(|e| {
        format!(
            "读取冻结机械输入带 {} 失败：{e}；需要 MRINPUT1 SHA-256 {TAPE_SHA256}",
            path.display()
        )
    })?;
    if bytes.len() != TAPE_LEN || fnv(&bytes) != TAPE_FNV {
        return Err(format!("MRINPUT1 指纹不符；需要 SHA-256 {TAPE_SHA256}").into());
    }
    let mut c = Cursor {
        data: &bytes,
        offset: 0,
    };
    if c.take(8)? != b"MRINPUT1"
        || c.u64()? != u64::from(SEED)
        || [
            c.u32()?,
            c.u32()?,
            c.u32()?,
            c.u32()?,
            c.u32()?,
            c.u32()?,
            c.u32()?,
        ] != [WIDTH, HEIGHT, 1024, 24, 600, PERIOD, N as u32]
    {
        return Err("MRINPUT1 登记参数不符".into());
    }
    let mut hull = read_hull(&mut c)?;

    let island = isleward::demo::island::world(SEED, DVec3::ZERO)
        .entities
        .into_iter()
        .next()
        .ok_or("缺少默认岛实体")?
        .model
        .snapshot();
    if (island.occupied_blocks(), island.occupied_voxels()) != (20_742, 355_311_360) {
        return Err("默认岛占据指纹不符".into());
    }
    let initial = [Arc::clone(&island), hull.snapshot()];

    // 只平移岛；船与机械相机保持原带位型。岛顶 z=-17m，低于船底 z=-4m；
    // 相机不会被地形埋住，地形仍可通过开口成为远处背景。无共同大锚点舍入。
    let island_pose =
        RigidPose::new(ISLAND_OFFSET, DQuat::IDENTITY).map_err(|e| format!("岛位姿无效：{e:?}"))?;
    let island_top = ISLAND_OFFSET.z + f64::from(island.aabb().ok_or("岛为空")?.max.z + 1) * M;
    let mut cases = Vec::with_capacity(8);
    let mut append = |id, tick, phase, tape_frame_hash, camera, hull_pose, snapshot, edit| {
        let mut case = Case {
            id,
            seed: SEED,
            tick,
            phase,
            hash: 0,
            tape_frame_hash,
            camera,
            poses: [island_pose, hull_pose],
            snapshots: [Arc::clone(&island), snapshot],
            edit,
        };
        case.hash = case.fingerprint();
        cases.push(case);
    };

    let mut island_view_hull = None;
    // 格式来自 mechanical_replay/tape.rs。只消费主视 View[0] 的已正交化相机，
    // 不拿轨迹相机的近似基（forward/up 某些帧有末位差异）。CSM 不属于首测③。
    for expected in 0..624 {
        let start = c.offset;
        let tick = c.u32()?;
        let phase_index = usize::from(c.take(1)?[0]);
        if (tick, phase_index) != (expected, (expected % PERIOD / 150) as usize) {
            return Err(format!("MRINPUT1 tick/phase 不符：{expected}").into());
        }
        let phase = ["far", "graze", "cabin", "turn"][phase_index];
        c.take(9 * 8)?; // 原轨迹相机 eye/forward/up
        let t = c.vec3()?;
        let r = DQuat::from_xyzw(c.f64()?, c.f64()?, c.f64()?, c.f64()?);
        let hull_pose = RigidPose::new(t, r).map_err(|e| format!("MRINPUT1 hull pose: {e:?}"))?;
        if hull_pose != RigidPose::default() || island_top >= -32.0 * M {
            return Err("默认岛与冻结 hull 布局不符".into());
        }
        c.take((N - 1) * 7 * 8)?; // E2 不实例化其他机械件
        c.take(16 * 8)?; // 主视 VP；用同一主视世界基及透视参数构造 E2 投影
        let eye = c.vec3()?;
        let forward = c.vec3()?;
        c.take(3 * 8)?; // right 可由 forward × up 求得
        let up = c.vec3()?;
        let near = c.f64()?;
        let far = c.f64()?;
        let fov_y = c.f64()?;
        let ortho = c.f64()?;
        let width = c.u32()?;
        let height = c.u32()?;
        if (near, far, fov_y, ortho, width, height) != (NEAR, FAR, FOV_Y, 0., WIDTH, HEIGHT) {
            return Err(format!("MRINPUT1 主视透视参数不符：{tick}").into());
        }
        let camera = Camera {
            eye,
            forward,
            up,
            near,
            far,
            fov_y,
            width,
            height,
        };
        c.take(3 * (32 * 8 + 2 * 4) + 3 * 4)?; // 三级 CSM + 分割距离
        let revision = c.u64()?;
        c.take((N - 1) * 8)?;
        let nwrites = c.u32()?;
        if (nwrites != 0) != (tick % 3 == 2) {
            return Err(format!("MRINPUT1 编辑节拍不符：{tick}").into());
        }
        let mut writes = Vec::new();
        for _ in 0..nwrites {
            let entity = c.u32()?;
            let write = HullWrite {
                p: c.ivec3()?,
                old: c.symbol()?,
                new: c.symbol()?,
            };
            if entity == 0 {
                writes.push(write);
            }
        }
        let before = (tick == EDIT_TICK).then(|| hull.snapshot());
        if !writes.is_empty() {
            let mut tx = hull.begin_edit();
            for &HullWrite { p, old, new } in &writes {
                if tx.get(p) != old || old == new {
                    return Err(
                        format!("MRINPUT1 hull 编辑旧值/净变化不符：tick={tick}, p={p}").into(),
                    );
                }
                tx.set(p, new)
                    .map_err(|e| format!("MRINPUT1 hull 编辑失败：tick={tick}, p={p}: {e:?}"))?;
            }
            tx.publish();
        }
        let after = hull.snapshot();
        if after.version() != revision {
            return Err(format!(
                "MRINPUT1 hull revision 不符：tick={tick}, tape={revision}, model={}",
                after.version()
            )
            .into());
        }

        // 官方四张 `preview-{tick}-{phase}.png` 取样的原始全局 tick；
        // 取序列阶段中点而非用候选输出排名。graze 原来贴桁架，E2 有意只留船壳。
        if matches!(tick, 75 | 225 | 375 | 525) {
            append(
                phase,
                Some(tick),
                phase,
                Some(fnv(&bytes[start..c.offset])),
                camera,
                hull_pose,
                Arc::clone(&after),
                None,
            );
        }
        if tick == 525 {
            island_view_hull = Some(Arc::clone(&after));
        }
        if let Some(before) = before {
            if (before.version(), after.version(), writes.len()) != (126, 127, 162) {
                return Err("MRINPUT1 登记的 377 hull 转移不符".into());
            }
            let writes: Arc<[HullWrite]> = writes.into();
            let edit = HullEdit {
                before: true,
                old_version: before.version(),
                new_version: after.version(),
                writes,
            };
            // 独立诊断，不冒充冻结 cabin 相机。几何锚点是 tick 377 改动的外顶三条镶板，
            // x=-116..-106/y=-16..-15/z=30；从上方斜视 45° 坡、12.5cm 外凸和材质边。
            let target = hull_pose.transform_point(DVec3::new(-111.0, -15.0, 31.0) * M);
            let camera = Camera::look(target + DVec3::new(-0.32, -0.42, 1.24), target);
            let hash = Some(fnv(&bytes[start..c.offset]));
            append(
                "hull-panel-old",
                Some(tick),
                "hull-panel",
                hash,
                camera,
                hull_pose,
                before,
                Some(edit.clone()),
            );
            append(
                "hull-panel-new",
                Some(tick),
                "hull-panel",
                hash,
                camera,
                hull_pose,
                after,
                Some(HullEdit {
                    before: false,
                    ..edit
                }),
            );
        }
    }
    if c.offset != bytes.len() {
        return Err("MRINPUT1 有未消费的尾字节".into());
    }

    let island_view_hull = island_view_hull.ok_or("缺少冻结 turn hull 快照")?;
    // 岛默认地形只有 Full。第一张锁定跑道标线 m28 / 平台 m23 的深度与材质跃变；
    // 第二张锁定塔冠 m29 外沿（其下是空气）与塔身 m21，提供近距离剪影/边缘样本。
    for (id, anchor, eye_delta) in [
        (
            "island-runway",
            DVec3::new(-32., -8., 24.),
            DVec3::new(-0.90, -1.26, 1.14),
        ),
        (
            "island-tower",
            DVec3::new(-140., 38., 55.),
            DVec3::new(-2.0, -1.45, 0.75),
        ),
    ] {
        let target = island_pose.transform_point(anchor * M);
        append(
            id,
            None,
            "island",
            None,
            Camera::look(target + eye_delta, target),
            RigidPose::default(),
            Arc::clone(&island_view_hull),
            None,
        );
    }
    Ok(Fixture { initial, cases })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_frames_and_real_adjacent_hull_edit() -> Result<()> {
        let f = load()?;
        assert_eq!(f.cases.len(), 8);
        assert_eq!(f.initial[1].version(), 1);
        for (id, tick, version, source) in [
            ("far", 75, 26, 0x2df7_1aef_eccf_a621),
            ("graze", 225, 76, 0xd214_b966_3667_9c2f),
            ("cabin", 375, 126, 0xf7f4_3b08_bf4a_366d),
            ("turn", 525, 176, 0x00be_ae09_c8cf_d656),
        ] {
            let case = f.cases.iter().find(|case| case.id == id).unwrap();
            assert_eq!(
                (case.tick, case.snapshots[1].version(), case.tape_frame_hash),
                (Some(tick), version, Some(source))
            );
            assert_eq!(case.poses[1], RigidPose::default());
        }
        let old = f
            .cases
            .iter()
            .find(|case| case.id == "hull-panel-old")
            .unwrap();
        let new = f
            .cases
            .iter()
            .find(|case| case.id == "hull-panel-new")
            .unwrap();
        let before = old.edit.as_ref().unwrap();
        let after = new.edit.as_ref().unwrap();
        assert_eq!(old.camera, new.camera);
        assert_eq!(old.poses, new.poses);
        assert_eq!(old.tape_frame_hash, Some(0x75d7_80f9_4de7_6747));
        assert_eq!(old.tape_frame_hash, new.tape_frame_hash);
        assert_ne!(old.hash, new.hash);
        assert!(before.before && !after.before);
        assert!(Arc::ptr_eq(&before.writes, &after.writes));
        assert_eq!(new.snapshots[1].version(), old.snapshots[1].version() + 1);
        assert_eq!(before.writes.len(), 162);
        for &HullWrite {
            p,
            old: s0,
            new: s1,
        } in &*before.writes
        {
            assert_eq!(old.snapshots[1].symbol_at(p), s0);
            assert_eq!(new.snapshots[1].symbol_at(p), s1);
        }
        for p in [
            IVec3::new(-115, -16, 30),
            IVec3::new(-111, -16, 30),
            IVec3::new(-107, -15, 30),
        ] {
            assert!(before.writes.iter().any(|w| w.p == p));
        }
        // 固定像素的入射点直接由两个水平面求交，不依赖任何渲染器/参考遍历器。
        // z>32 vox 在船 AABB 外；穿越 z=32..31 的整段也留在同一空格列。
        let c = old.camera;
        let focal = f64::from(c.height) / (2.0 * (c.fov_y * 0.5).tan());
        let ray = c.forward
            + c.forward.cross(c.up) * ((964.5 - 1280.0) / focal)
            + c.up * ((720.0 - 1015.5) / focal);
        let cell_just_below = |plane_z: f64| {
            let t = (plane_z * M - c.eye.z) / ray.z;
            ((c.eye + ray * (t + 1e-7)) / M).floor().as_ivec3()
        };
        assert_eq!(cell_just_below(32.0), IVec3::new(-115, -16, 31));
        let panel = cell_just_below(31.0);
        assert_eq!(panel, IVec3::new(-115, -16, 30));
        assert!(
            old.snapshots[1]
                .symbol_at(IVec3::new(-115, -16, 31))
                .is_air()
        );
        assert!(
            new.snapshots[1]
                .symbol_at(IVec3::new(-115, -16, 31))
                .is_air()
        );
        assert_eq!(old.snapshots[1].symbol_at(panel).0, 161);
        assert!(new.snapshots[1].symbol_at(panel).is_air());
        let backing = cell_just_below(30.0);
        assert_eq!(backing, IVec3::new(-115, -16, 29));
        assert_eq!(new.snapshots[1].symbol_at(backing).0, 97);
        for case in &f.cases {
            assert_eq!((case.camera.width, case.camera.height), (2560, 1440));
            assert!(Arc::ptr_eq(&case.snapshots[0], &f.initial[0]));
            assert!((case.camera.forward.length_squared() - 1.0).abs() < 1e-14);
            assert!((case.camera.up.length_squared() - 1.0).abs() < 1e-14);
            assert!(case.camera.forward.dot(case.camera.up).abs() < 1e-14);
        }
        assert_eq!(
            f.initial[0].symbol_at(IVec3::new(-33, -8, 24)).material(),
            28
        );
        assert_eq!(
            f.initial[0].symbol_at(IVec3::new(-32, -8, 23)).material(),
            23
        );
        assert_eq!(
            f.initial[0].symbol_at(IVec3::new(-140, 38, 55)).material(),
            29
        );
        assert!(f.initial[0].symbol_at(IVec3::new(-141, 38, 55)).is_air());
        Ok(())
    }
}
