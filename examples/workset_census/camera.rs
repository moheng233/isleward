//! 8³ 运行时 Chunk 的空间测量。坐标单位 m；视点与移动路径预先固定。
use crate::geometry::{LEVELS, Surface};
use glam::DVec3;
use isleward::demo::{FAR_METERS, NEAR_METERS};
use std::ops::Range;

pub const WIDTH: f64 = 2560.0;
pub const HEIGHT: f64 = 1440.0;
pub const PS: [u32; 3] = [2, 3, 4];
pub const HYSTERESIS: f64 = 1.15;
pub const FPS: u32 = 60;
pub const TRAVEL_M: u32 = 120;
pub const SPEEDS: [u32; 3] = [5, 15, 30];
pub const UPLOAD_LIMIT: usize = 256;
pub const FIXED_B: u64 = 64 + 512;

#[derive(Clone, Copy)]
pub struct View {
    pub name: &'static str,
    pub eye: DVec3,
    pub target: DVec3,
}

impl View {
    const fn new(name: &'static str, eye: [f64; 3], target: [f64; 3]) -> Self {
        Self {
            name,
            eye: DVec3::from_array(eye),
            target: DVec3::from_array(target),
        }
    }

    pub fn forward(self) -> DVec3 {
        (self.target - self.eye).normalize()
    }
}

pub fn views() -> [View; 9] {
    let orbit = -0.95_f64;
    [
        View::new("runway", [0.0, -5.0, 4.60], [0.0, 6.0, 3.0]),
        View::new("tower_roof", [-15.0, 7.0, 8.60], [16.0, 10.0, 2.5]),
        View::new("tower_near", [11.5, 10.0, 5.8], [15.0, 10.0, 6.0]),
        View::new("interior", [-70.0, -22.0, 3.975], [-20.0, -2.0, 2.0]),
        View::new("north_cliff", [0.0, 177.0, 7.0], [12.0, 126.0, 1.6]),
        View::new("east_edge", [245.0, 0.0, 3.0], [140.0, 5.0, 1.7]),
        View::new("overlook", [-73.0, -25.0, 35.0], [14.0, 4.0, 1.6]),
        View::new("above_center", [-15.0, -18.0, 130.0], [25.0, 20.0, 1.5]),
        View::new(
            "replay_wide",
            [536.0 * orbit.cos(), 536.0 * orbit.sin(), 160.0],
            [0.0, 0.0, 3.0],
        ),
    ]
}

#[derive(Clone, Copy)]
pub struct Route {
    pub name: &'static str,
    pub view: usize,
    pub axis: usize,
    pub sign: f64,
}

pub const ROUTES: [Route; 3] = [
    Route {
        name: "runway_east",
        view: 0,
        axis: 0,
        sign: 1.0,
    },
    Route {
        name: "north_to_interior",
        view: 4,
        axis: 1,
        sign: -1.0,
    },
    Route {
        name: "east_to_interior",
        view: 5,
        axis: 0,
        sign: -1.0,
    },
];

pub fn tan_y() -> f64 {
    (crate::workload::FOV_Y_DEG.to_radians() / 2.0).tan()
}
pub fn tan_x() -> f64 {
    tan_y() * WIDTH / HEIGHT
}
pub fn theta() -> f64 {
    2.0 * tan_y() / HEIGHT
}

pub fn distances(p: u32) -> [f64; LEVELS + 1] {
    std::array::from_fn(|k| {
        if k == 0 {
            0.0
        } else {
            crate::geometry::VOXEL_M * (1u32 << k) as f64 / (p as f64 * theta())
        }
    })
}

#[derive(Clone, Copy)]
pub struct Bounds {
    pub lo: DVec3,
    pub hi: DVec3,
}

impl Bounds {
    pub fn of(lod: usize, s: &Surface) -> Self {
        let edge = 8.0 * crate::geometry::VOXEL_M * (1u32 << lod) as f64;
        Self {
            lo: s.coord.as_dvec3() * edge,
            hi: (s.coord.as_dvec3() + DVec3::ONE) * edge,
        }
    }

    pub fn distance2(self, point: DVec3) -> f64 {
        (self.lo - point)
            .max(point - self.hi)
            .max(DVec3::ZERO)
            .length_squared()
    }

    fn corners(self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            DVec3::from_array(std::array::from_fn(|a| {
                if i & (1 << a) == 0 {
                    self.lo[a]
                } else {
                    self.hi[a]
                }
            }))
        })
    }
}

#[derive(Clone, Copy)]
struct Plane {
    normal: DVec3,
    offset: f64,
}
impl Plane {
    fn eval(self, p: DVec3) -> f64 {
        self.normal.dot(p) + self.offset
    }
}

struct Frustum {
    eye: DVec3,
    planes: [Plane; 6], // 闭半空间，法向指向内部（相机相对坐标）。
    corners: [DVec3; 8],
}

const CLIP_EPS_M: f64 = 1e-9;
const BOX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

impl Frustum {
    fn new(view: View) -> Self {
        let f = view.forward();
        let r = f.cross(DVec3::Z).normalize();
        let u = r.cross(f);
        let (tx, ty) = (tan_x(), tan_y());
        let planes = [
            Plane {
                normal: (f * tx + r).normalize(),
                offset: 0.0,
            },
            Plane {
                normal: (f * tx - r).normalize(),
                offset: 0.0,
            },
            Plane {
                normal: (f * ty + u).normalize(),
                offset: 0.0,
            },
            Plane {
                normal: (f * ty - u).normalize(),
                offset: 0.0,
            },
            Plane {
                normal: f,
                offset: -NEAR_METERS,
            },
            Plane {
                normal: -f,
                offset: FAR_METERS,
            },
        ];
        let corners = std::array::from_fn(|i| {
            let depth = if i & 4 == 0 { NEAR_METERS } else { FAR_METERS };
            let sx = if i & 1 == 0 { -tx } else { tx };
            let sy = if i & 2 == 0 { -ty } else { ty };
            (f + r * sx + u * sy) * depth
        });
        Self {
            eye: view.eye,
            planes,
            corners,
        }
    }

    fn intersects(&self, world_bounds: Bounds) -> bool {
        let b = Bounds {
            lo: world_bounds.lo - self.eye,
            hi: world_bounds.hi - self.eye,
        };
        let center = 0.5 * (b.hi + b.lo);
        let extent = 0.5 * (b.hi - b.lo);
        let mut fully_in = true;
        for plane in &self.planes {
            let d = plane.eval(center);
            let radius = plane.normal.abs().dot(extent);
            if d + radius < -CLIP_EPS_M {
                return false;
            }
            fully_in &= d - radius >= -CLIP_EPS_M;
        }
        if fully_in {
            return true;
        }

        // 六平面支持点测试可能在棱角给假阳性。剩余候选做精确相交：交多面体的顶点
        // 或来自原角点，或是某一多面体的棱和对方的面相交。闭线段裁剪已含角点。
        let corners = b.corners();
        BOX_EDGES
            .iter()
            .any(|&(a, c)| self.clip_segment(corners[a], corners[c]))
            || BOX_EDGES
                .iter()
                .any(|&(a, c)| clip_segment_box(self.corners[a], self.corners[c], b))
    }

    fn clip_segment(&self, a: DVec3, b: DVec3) -> bool {
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for plane in &self.planes {
            let (da, db) = (plane.eval(a) + CLIP_EPS_M, plane.eval(b) + CLIP_EPS_M);
            if da < 0.0 && db < 0.0 {
                return false;
            }
            if da < 0.0 {
                lo = lo.max(da / (da - db));
            }
            if db < 0.0 {
                hi = hi.min(da / (da - db));
            }
            if lo > hi {
                return false;
            }
        }
        true
    }
}

fn clip_segment_box(a: DVec3, b: DVec3, bounds: Bounds) -> bool {
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    let delta = b - a;
    for axis in 0..3 {
        let (min, max) = (bounds.lo[axis] - CLIP_EPS_M, bounds.hi[axis] + CLIP_EPS_M);
        if delta[axis] == 0.0 {
            if a[axis] < min || a[axis] > max {
                return false;
            }
        } else {
            let t0 = (min - a[axis]) / delta[axis];
            let t1 = (max - a[axis]) / delta[axis];
            lo = lo.max(t0.min(t1));
            hi = hi.min(t0.max(t1));
            if lo > hi {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy, Default)]
pub struct Bytes {
    pub geom: u64,
    pub raw: u64,
    pub fixed_plus_256: u64,
    pub fixed_plus_1024: u64,
    pub packed_256: u64,
    pub packed_1024: u64,
}

impl Bytes {
    pub fn add(&mut self, other: Self) {
        self.geom += other.geom;
        self.raw += other.raw;
        self.fixed_plus_256 += other.fixed_plus_256;
        self.fixed_plus_1024 += other.fixed_plus_1024;
        self.packed_256 += other.packed_256;
        self.packed_1024 += other.packed_1024;
    }

    fn for_surface(s: &Surface) -> Self {
        let geom = 4 * u64::from(s.quads + s.template_triangles);
        let raw = FIXED_B + geom;
        Self {
            geom,
            raw,
            fixed_plus_256: FIXED_B + round(geom, 256),
            fixed_plus_1024: FIXED_B + round(geom, 1024),
            packed_256: round(raw, 256),
            packed_1024: round(raw, 1024),
        }
    }
}

fn round(value: u64, block: u64) -> u64 {
    value.div_ceil(block) * block
}

#[derive(Clone, Copy)]
pub enum Mode {
    All,
    AllH,
    Frustum,
    FrustumH,
}
impl Mode {
    pub const MODES: [Self; 4] = [Self::All, Self::AllH, Self::Frustum, Self::FrustumH];
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "360_nominal",
            Self::AllH => "360_hysteresis",
            Self::Frustum => "frustum_nominal",
            Self::FrustumH => "frustum_hysteresis",
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Group {
    pub counts: [usize; LEVELS],
    pub bytes: [Bytes; LEVELS],
}
impl Group {
    fn note(&mut self, lod: usize, mem: Bytes) {
        self.counts[lod] += 1;
        self.bytes[lod].add(mem);
    }
}

pub fn residency(view: View, levels: &[crate::geometry::Level; LEVELS]) -> [[Group; 4]; PS.len()] {
    let frustum = Frustum::new(view);
    let radii = PS.map(distances);
    let limits = radii.map(|d| d.map(|r| r * r));
    let extended = radii.map(|d| d.map(|r| (r * HYSTERESIS).powi(2)));
    let mut tally = [[Group::default(); 4]; PS.len()];
    for (lod, level) in levels.iter().enumerate() {
        for c in &level.surface {
            let bounds = Bounds::of(lod, c);
            let d2 = bounds.distance2(view.eye);
            if !(0..PS.len()).any(|i| d2 >= limits[i][lod] && d2 < extended[i][lod + 1]) {
                continue;
            }
            let visible = frustum.intersects(bounds);
            let bytes = Bytes::for_surface(c);
            for i in 0..PS.len() {
                if d2 >= limits[i][lod] {
                    if d2 < limits[i][lod + 1] {
                        tally[i][Mode::All as usize].note(lod, bytes);
                        if visible {
                            tally[i][Mode::Frustum as usize].note(lod, bytes);
                        }
                    }
                    if d2 < extended[i][lod + 1] {
                        tally[i][Mode::AllH as usize].note(lod, bytes);
                        if visible {
                            tally[i][Mode::FrustumH as usize].note(lod, bytes);
                        }
                    }
                }
            }
        }
    }
    tally
}

#[derive(Clone, Copy, Default)]
pub struct Frame {
    pub new: [usize; 2],
    pub resident: [i64; 2],
}

/// 一条轴向线段的采样帧区间。常量轴不参与位移；运动轴到 AABB 的距离单调下降—
/// 平坦—单调上升。对两单调半区二分，含初始帧 0；距离恰等于外半径时不算在内。
#[derive(Clone, Copy)]
struct Along {
    axis: usize,
    sign: f64,
    eye: DVec3,
    step: f64,
    samples: usize,
}

impl Along {
    fn interval(self, b: Bounds, r2: f64) -> Range<usize> {
        let mut perpendicular = (b.lo - self.eye).max(self.eye - b.hi).max(DVec3::ZERO);
        perpendicular[self.axis] = 0.0;
        let perp2 = perpendicular.length_squared();
        if perp2 >= r2 {
            return 0..0;
        }
        let bounds = [self.sign * b.lo[self.axis], self.sign * b.hi[self.axis]];
        let (lo, hi) = (bounds[0].min(bounds[1]), bounds[0].max(bounds[1]));
        let origin = self.sign * self.eye[self.axis];
        let pos = |frame: usize| origin + self.step * frame as f64;
        // 快速排除整条轨迹都在距离球外的块；通过者才二分，避免逐帧扫描全岛。
        let delta = (lo - pos(self.samples - 1)).max(pos(0) - hi).max(0.0);
        if delta * delta + perp2 >= r2 {
            return 0..0;
        }
        let first = partition(self.samples, |frame| {
            let d = (lo - pos(frame)).max(0.0);
            d * d + perp2 >= r2
        });
        let end = partition(self.samples, |frame| {
            let d = (pos(frame) - hi).max(0.0);
            d * d + perp2 < r2
        });
        assert!(first <= end);
        first..end
    }
}

fn partition(mut end: usize, test: impl Fn(usize) -> bool) -> usize {
    let mut start = 0;
    while start < end {
        let mid = start + (end - start) / 2;
        if test(mid) {
            start = mid + 1;
        } else {
            end = mid;
        }
    }
    start
}

fn subtract(outer: Range<usize>, inner: Range<usize>) -> [Range<usize>; 2] {
    if outer.is_empty() || inner.is_empty() {
        return [outer, 0..0];
    }
    assert!(outer.start <= inner.start && inner.end <= outer.end);
    [outer.start..inner.start, inner.end..outer.end]
}

pub fn stream(
    view: View,
    route: Route,
    speed: u32,
    p: u32,
    hyst: bool,
    levels: &[crate::geometry::Level; LEVELS],
) -> Vec<Frame> {
    assert_eq!((TRAVEL_M * FPS) % speed, 0);
    let frames = (TRAVEL_M * FPS / speed) as usize;
    let along = Along {
        axis: route.axis,
        sign: route.sign,
        eye: view.eye,
        step: f64::from(speed) / f64::from(FPS),
        samples: frames + 1,
    };
    let mut samples = vec![Frame::default(); frames + 2]; // 末尾哨兵差分。
    let r = distances(p);
    for lod in 0..2 {
        let inner2 = r[lod].powi(2);
        let outer2 = (r[lod + 1] * if hyst { HYSTERESIS } else { 1.0 }).powi(2);
        for c in &levels[lod].surface {
            let b = Bounds::of(lod, c);
            let outer = along.interval(b, outer2);
            if outer.is_empty() {
                continue;
            }
            for band in subtract(outer, along.interval(b, inner2)) {
                if band.is_empty() {
                    continue;
                }
                samples[band.start].resident[lod] += 1;
                samples[band.end].resident[lod] -= 1;
                if band.start != 0 {
                    samples[band.start].new[lod] += 1;
                }
            }
        }
    }
    let mut resident = [0; 2];
    for sample in &mut samples {
        for lod in 0..2 {
            resident[lod] += sample.resident[lod];
        }
        sample.resident = resident;
    }
    assert_eq!(samples.pop().unwrap().resident, [0, 0]);
    samples
}

pub fn self_checks() {
    let f = Frustum::new(View::new("test", [0.0; 3], [1.0, 0.0, 0.0]));
    let bb = |lo, hi| Bounds {
        lo: DVec3::from_array(lo),
        hi: DVec3::from_array(hi),
    };
    assert!(f.intersects(bb([1.0, -0.1, -0.1], [2.0, 0.1, 0.1])));
    assert!(f.intersects(bb([1.0, -5.0, -5.0], [2.0, 5.0, 5.0]))); // 视锥棱进盒，盒角全在外。
    assert!(!f.intersects(bb([-1.0, -0.1, -0.1], [0.0, 0.1, 0.1])));
    assert!(!f.intersects(bb(
        [FAR_METERS + 1.0, -1.0, -1.0],
        [FAR_METERS + 2.0, 1.0, 1.0]
    )));
    assert!(!f.intersects(bb([1.0, 3.0, 0.0], [2.0, 4.0, 1.0])));
    let far_edge = bb(
        [FAR_METERS - 1.0, (FAR_METERS + 0.5) * tan_x(), -1.0],
        [FAR_METERS + 1.0, (FAR_METERS + 1.0) * tan_x(), 1.0],
    );
    assert!(
        f.planes
            .iter()
            .all(|&p| far_edge.corners().into_iter().any(|c| p.eval(c) >= 0.0))
    );
    assert!(!f.intersects(far_edge)); // 每个平面单独都通过，仍与有限视锥不相交。

    for axis in 0..2 {
        for sign in [-1.0, 1.0] {
            let mut eye = DVec3::new(0.0, 0.0, -1.0);
            eye[axis] = -10.0 * sign;
            let along = Along {
                axis,
                sign,
                eye,
                step: 0.25,
                samples: 121,
            };
            for b in [
                bb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
                bb([3.0, -6.0, 0.0], [4.0, -4.0, 7.0]),
            ] {
                for (inner, outer) in [
                    (0.0, 4.0),
                    (2.0, 16.0),
                    (5.0, 24.0),
                    (16.0, 36.0),
                    (99.0, 112.0),
                ] {
                    let ranges = subtract(along.interval(b, outer), along.interval(b, inner));
                    for frame in 0..along.samples {
                        let mut pos = eye;
                        pos[axis] += sign * along.step * frame as f64;
                        assert_eq!(
                            ranges.iter().any(|r| r.contains(&frame)),
                            (inner..outer).contains(&b.distance2(pos))
                        );
                    }
                }
            }
        }
    }
}
