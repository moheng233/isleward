use glam::IVec3;

#[cfg(test)]
mod tests;

pub const GENERATOR_VERSION: u32 = 2;
pub const CELL_MM: i32 = 125;
pub const LIMBS: usize = 7;
pub const CROWNS: usize = LIMBS + 1;
pub const TRUNK: usize = 3;
pub const STEMS: usize = TRUNK + 2 * LIMBS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeConfig {
    pub seed: u32,
    pub height_mm: u32,
    pub crown_width_mm: u32,
    pub trunk_diameter_mm: u32,
    pub yaw_deg: i32,
    pub foliage: [u8; 3],
    pub bark: [u8; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stem {
    pub start: IVec3,
    pub end: IVec3,
    pub radius: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crown {
    pub center: IVec3,
    pub radii: IVec3,
    pub yaw_deg: i32,
    pub tone: u8,
}

#[derive(Debug, PartialEq, Eq)]
pub struct TreeShape {
    pub size_cells: IVec3,
    pub root_cell: IVec3,
    pub stems: [Stem; STEMS],
    pub crowns: [Crown; CROWNS],
}

impl TreeConfig {
    pub const fn validate(self) -> Result<(), &'static str> {
        if self.height_mm < 1500 || self.height_mm > 18000 {
            return Err("height must be in 1500..=18000 mm");
        }
        if self.crown_width_mm < 1000 || self.crown_width_mm > 16000 {
            return Err("crownWidth must be in 1000..=16000 mm");
        }
        if self.trunk_diameter_mm < 100
            || self.trunk_diameter_mm > 2000
            || self.trunk_diameter_mm * 4 > self.crown_width_mm
            || self.trunk_diameter_mm * 5 > self.height_mm
        {
            return Err("trunkDiameter must be 100..=2000 mm and fit crownWidth/4 and height/5");
        }
        Ok(())
    }

    pub fn shape(self) -> Result<TreeShape, String> {
        self.validate()?;
        let height = self.height_mm as i32;
        let width = self.crown_width_mm as i32;
        let radius = (self.trunk_diameter_mm as i32 + 1) / 2;
        let half = ceil_cells(width / 2 + CELL_MM);
        let root_cell = IVec3::new(half, half, 0);
        let root = root_cell * CELL_MM + IVec3::new(62, 62, 0);
        let size_cells = IVec3::new(half * 2 + 1, half * 2 + 1, ceil_cells(height));
        let sample = |stream| variation(self.seed, stream);
        let yaw = self.yaw_deg.rem_euclid(360);
        let lean = yaw + sample(0) % 360;
        let twist = 28 + sample(1) % 88;
        let spread = 76 + sample(2) % 25;
        let flare = height.min(width);
        let fork_level = 265 + sample(3) % 136;
        let shoulder_level = fork_level + 183 + sample(4) % 40;
        let tip_level = 805 + sample(5) % 81;
        let cant = sample(9) % 31;
        let cant_yaw = sample(10) % 165 - 82;
        let offset = |bearing, distance, h| {
            root + radial(bearing, distance) + IVec3::Z * (height * h / 1000)
        };
        let fork = offset(lean, flare * (9 + sample(6) % 39) / 1000, fork_level);
        let shoulder = offset(
            lean + twist,
            flare * (29 + sample(7) % 54) / 1000,
            shoulder_level,
        );
        let top = offset(lean + 18, flare * (24 + sample(8) % 115) / 1000, tip_level);
        let limbs = [
            (-16, 219, 160),
            (106, 181, 137),
            (181, 250, 123),
            (283, 199, 142),
            (52, 180, 173),
            (151, 156, 153),
            (248, 211, 178),
        ];
        let crowns = std::array::from_fn(|i| {
            let n = 16 + 10 * i as u32;
            let (center, rx, rz, bearing) = if i == LIMBS {
                (
                    top,
                    width * (176 + sample(n + 1) % 59) / 1000,
                    height - top.z,
                    lean + twist,
                )
            } else {
                let (azimuth, rise, size) = limbs[i];
                let lower = i < 4;
                let attachment = if lower { fork_level } else { shoulder_level };
                let bearing = lean + azimuth + sample(n) % 35 - 17;
                let rx = width * (size + sample(n + 1) % 61) / 1000;
                let reach = (if lower { 88 } else { 76 }) + radial(azimuth - cant_yaw, cant).x;
                let reach = (reach + sample(n + 2) % 10).min(100);
                let distance = (width / 2 - rx) * reach * spread / 10000;
                let center = offset(
                    bearing,
                    distance,
                    attachment + rise + sample(n + 3) % 67 - 33,
                );
                let depth = (if lower { 68 } else { 96 }) + sample(n + 4) % 48;
                (
                    center,
                    rx,
                    (height * depth / 1000).min(height - center.z),
                    bearing,
                )
            };
            Crown {
                center,
                radii: IVec3::new(rx, rx * (60 + sample(n + 5) % 34) / 100, rz),
                yaw_deg: (bearing + sample(n + 7) % 101 - 50).rem_euclid(360),
                tone: (sample(n + 6) % 256) as u8,
            }
        });
        let stems = std::array::from_fn(|i| {
            let (start, end, radius) = match i {
                0 => (root, fork, radius * 13 / 10),
                1 => (fork, shoulder, radius),
                2 => (shoulder, top, radius * 7 / 10),
                _ => {
                    let j = (i - TRUNK) / 2;
                    let n = 100 + 4 * j as u32;
                    let (a, b) = if j < 4 {
                        (fork, shoulder)
                    } else {
                        (shoulder, top)
                    };
                    let t = match j {
                        0 => 0,
                        1..4 => 10 + sample(n) % 27,
                        _ => 5 + sample(n) % 19,
                    };
                    let start = a + (b - a) * t / 100;
                    let end = crowns[j].center;
                    let delta = end - start;
                    let bend = IVec3::new(-delta.y, delta.x, 0) * (sample(n + 1) % 35 - 17) / 100;
                    let reach = 53 + sample(n + 2) % 19;
                    let rise = 31 + sample(n + 3) % 16;
                    let elbow = start + delta * IVec3::new(reach, reach, rise) / 100 + bend;
                    let r = radius * [61, 45, 36, 50, 48, 34, 42][j] / 100;
                    if (i - TRUNK).is_multiple_of(2) {
                        (start, elbow, r)
                    } else {
                        (elbow, end, r * 7 / 10)
                    }
                }
            };
            Stem { start, end, radius }
        });
        Ok(TreeShape {
            size_cells,
            root_cell,
            stems,
            crowns,
        })
    }
}

fn ceil_cells(mm: i32) -> i32 {
    (mm + CELL_MM - 1) / CELL_MM
}

// Separate channels keep an added visual sample from shifting every spatial decision.
fn variation(seed: u32, channel: u32) -> i32 {
    let mut x = seed.wrapping_add((channel + 1).wrapping_mul(0x9e37_79b9));
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    ((x ^ (x >> 16)) >> 1) as i32
}

fn radial(degrees: i32, distance: i32) -> IVec3 {
    // Gameplay bounds must not depend on the platform's sin/cos implementation.
    const SIN: [i32; 91] = [
        0, 175, 349, 523, 698, 872, 1045, 1219, 1392, 1564, 1736, 1908, 2079, 2250, 2419, 2588,
        2756, 2924, 3090, 3256, 3420, 3584, 3746, 3907, 4067, 4226, 4384, 4540, 4695, 4848, 5000,
        5150, 5299, 5446, 5592, 5736, 5878, 6018, 6157, 6293, 6428, 6561, 6691, 6820, 6947, 7071,
        7193, 7314, 7431, 7547, 7660, 7771, 7880, 7986, 8090, 8192, 8290, 8387, 8480, 8572, 8660,
        8746, 8829, 8910, 8988, 9063, 9135, 9205, 9272, 9336, 9397, 9455, 9511, 9563, 9613, 9659,
        9703, 9744, 9781, 9816, 9848, 9877, 9903, 9925, 9945, 9962, 9976, 9986, 9994, 9998, 10000,
    ];
    let sin = |angle: i32| {
        let a = angle.rem_euclid(360) as usize;
        let s = SIN[(a % 180).min(180 - a % 180)];
        if a < 180 { s } else { -s }
    };
    IVec3::new(sin(degrees + 90), sin(degrees), 0) * distance / 10000
}
