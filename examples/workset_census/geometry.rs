//! 从旧 32³ 快照取样；仅这个普查程序使用临时 Chunk8 位图，不更改模型存储。
use std::collections::{HashMap, HashSet};
use voxel::{Chunk, I3, ModelVersion, SHAPE_TEMPLATES, Shape, Slot, Symbol};

pub const LEVELS: usize = 5;
pub const VOXEL_M: f64 = 0.125;
const EMPTY: Planes = [0; 8];
const SOLID: Planes = [u64::MAX; 8];
const X0: u64 = 0x0101_0101_0101_0101;
const X7: u64 = X0 << 7;
const Y0: u64 = 0x00ff;
const Y7: u64 = Y0 << 56;
const FULL: u8 = Shape::Full as u8;
const AXES: [I3; 3] = [I3::X, I3::Y, I3::Z];
type Planes = [u64; 8]; // z 切片，xy 位号为 x+8*y。

#[derive(Default)]
struct NonFull {
    bits: Planes,
    triangles: u32,
}

struct Grid {
    lo: I3,
    hi: I3, // Chunk8 整数坐标，含边界。
    width: usize,
    area: usize,
    occupancy: Vec<Planes>,
    non_full: HashMap<usize, NonFull>,
}

fn div(p: I3, d: i32) -> I3 {
    p.div_euclid(I3::splat(d))
}

impl Grid {
    fn new(lo: I3, hi: I3) -> Self {
        let [nx, ny, nz] = (hi - lo + I3::ONE)
            .to_array()
            .map(|v| usize::try_from(v).unwrap());
        Self {
            lo,
            hi,
            width: nx,
            area: nx * ny,
            occupancy: vec![EMPTY; nx * ny * nz],
            non_full: HashMap::new(),
        }
    }

    fn index(&self, coord: I3) -> Option<usize> {
        if coord.cmplt(self.lo).any() || coord.cmpgt(self.hi).any() {
            return None;
        }
        let [x, y, z] = (coord - self.lo).to_array().map(|v| v as usize);
        Some(x + y * self.width + z * self.area)
    }

    fn coord(&self, i: usize) -> I3 {
        self.lo
            + I3::new(
                (i % self.width) as i32,
                ((i % self.area) / self.width) as i32,
                (i / self.area) as i32,
            )
    }

    fn full_at(&self, coord: I3) -> Planes {
        if let Some(i) = self.index(coord) {
            let mut p = self.occupancy[i];
            if !self.non_full.is_empty()
                && let Some(other) = self.non_full.get(&i)
            {
                for (bits, non_full) in p.iter_mut().zip(other.bits) {
                    *bits &= !non_full;
                }
            }
            p
        } else {
            EMPTY
        }
    }

    fn downsample(&self) -> Self {
        let mut out = Self::new(div(self.lo, 2), div(self.hi, 2));
        for (i, fine) in self.occupancy.iter().enumerate() {
            if *fine == EMPTY {
                continue;
            }
            let c = self.coord(i);
            let index = out.index(div(c, 2)).unwrap();
            let dst = &mut out.occupancy[index];
            let [x, y, z] = (c & I3::ONE).to_array().map(|v| v as usize * 4);
            // 子 chunk 归约至父 chunk 内的 4³ 八分体。任一子非空就置位；父只含 Full。
            for iz in 0..4 {
                let xy = fine[2 * iz] | fine[2 * iz + 1];
                for iy in 0..4 {
                    let rows = (xy >> (16 * iy)) as u16;
                    let row = (rows | (rows >> 8)) as u8;
                    let pair = row | (row >> 1);
                    let nibble =
                        (pair & 1) | ((pair >> 1) & 2) | ((pair >> 2) & 4) | ((pair >> 3) & 8);
                    dst[z + iz] |= u64::from(nibble) << (x + 8 * (y + iy));
                }
            }
        }
        out
    }

    fn surface(&self) -> (Vec<Surface>, u64, usize) {
        let mut result = Vec::new();
        let (mut occupied_voxels, mut occupied_chunks) = (0, 0);
        for (i, voxels) in self.occupancy.iter().enumerate() {
            if *voxels == EMPTY {
                continue;
            }
            occupied_voxels += popcount(voxels);
            occupied_chunks += 1;
            let coord = self.coord(i);
            let non_full = if self.non_full.is_empty() {
                None
            } else {
                self.non_full.get(&i)
            };
            let own = if let Some(non_full) = non_full {
                std::array::from_fn(|z| voxels[z] & !non_full.bits[z])
            } else {
                *voxels
            };
            let halo = [
                self.full_at(coord - I3::X),
                self.full_at(coord + I3::X),
                self.full_at(coord - I3::Y),
                self.full_at(coord + I3::Y),
                self.full_at(coord - I3::Z),
                self.full_at(coord + I3::Z),
            ];
            let mut s = measure(coord, &own, &halo);
            if let Some(non_full) = non_full {
                s.template_triangles = non_full.triangles;
            }
            if s.exposed_faces != 0 || non_full.is_some() {
                result.push(s);
            }
        }
        (result, occupied_voxels, occupied_chunks)
    }
}

fn popcount(p: &Planes) -> u64 {
    p.iter().map(|v| u64::from(v.count_ones())).sum()
}

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct Surface {
    pub coord: I3,
    pub exposed_faces: u32,
    pub quads: u32,
    pub transposed_quads: u32,
    pub template_triangles: u32,
}

fn measure(coord: I3, own: &Planes, halo: &[Planes; 6]) -> Surface {
    // halo 顺序 -X,+X,-Y,+Y,-Z,+Z。仅 Full 遮挡，跨任意块边界同语义。
    let mut faces = [[0u64; 8]; 6];
    for z in 0..8 {
        let p = own[z];
        if p == 0 {
            continue;
        }
        for (dir, neighbor) in [
            ((p << 1) & !X0) | ((halo[0][z] & X7) >> 7),
            ((p >> 1) & !X7) | ((halo[1][z] & X0) << 7),
            (p << 8) | ((halo[2][z] & Y7) >> 56),
            (p >> 8) | ((halo[3][z] & Y0) << 56),
            if z == 0 { halo[4][7] } else { own[z - 1] },
            if z == 7 { halo[5][0] } else { own[z + 1] },
        ]
        .into_iter()
        .enumerate()
        {
            faces[dir][z] = p & !neighbor;
        }
    }

    let mut s = Surface {
        coord,
        ..Surface::default()
    };
    for (dir, z_planes) in faces.into_iter().enumerate() {
        let axis = dir / 2;
        let slices = if axis == 2 {
            z_planes
        } else {
            // 法向 axis；u=(axis+1)%3，v=(axis+2)%3；行优先 v，行内 u。
            let mut slices = [0; 8];
            for (z, mut plane) in z_planes.into_iter().enumerate() {
                while plane != 0 {
                    let bit = plane.trailing_zeros() as usize;
                    let (x, y) = (bit & 7, bit >> 3);
                    let (slice, u, v) = if axis == 0 { (x, y, z) } else { (y, z, x) };
                    slices[slice] |= 1u64 << (u + 8 * v);
                    plane &= plane - 1;
                }
            }
            slices
        };
        for bits in slices {
            s.exposed_faces += bits.count_ones();
            s.quads += greedy(bits);
            s.transposed_quads += greedy(transpose(bits));
        }
    }
    s
}

fn greedy(mut bits: u64) -> u32 {
    let mut n = 0;
    while bits != 0 {
        let first = bits.trailing_zeros();
        let u = first & 7;
        let w = (bits >> first).trailing_ones().min(8 - u);
        let mut span = ((1u64 << w) - 1) << first;
        // 固定首行最大连续段宽度，逐行向下扩高；row 7 清完后无需再移位。
        while (bits & span) == span {
            bits &= !span;
            if span >> 56 != 0 {
                break;
            }
            span <<= 8;
        }
        n += 1;
    }
    n
}

fn transpose(mut x: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let t = (x ^ (x >> shift)) & mask;
        x ^= t ^ (t << shift);
    }
    x
}

#[derive(Default)]
pub struct Census {
    pub occupied_voxels: u64,
    pub non_full_voxels: u64,
    pub sectors: usize,
    pub occupied_32: u32,
    pub uniform_16: u64,
    pub mixed_16: u64,
    pub uniform_4: u64,
    pub mixed_4: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Empty,
    Uniform(Symbol),
    Mixed,
}

pub struct Level {
    pub occupied_voxels: u64,
    pub occupied_chunks: usize,
    pub surface: Vec<Surface>,
}

fn get_grid(snapshot: &ModelVersion) -> (Grid, Census) {
    let b = snapshot.aabb().expect("普查实体必须非空");
    let mut grid = Grid::new(div(b.min, 8), div(b.max, 8));
    let mut count = Census::default();
    let mut sectors = HashSet::new();
    snapshot.for_each_block(|coord, slot| {
        match slot {
            Slot::Empty => return,
            Slot::Uniform(_) => {
                count.uniform_4 += 512;
                count.uniform_16 += 8;
                for z in 0..4 {
                    for y in 0..4 {
                        for x in 0..4 {
                            let i = grid.index(coord * 4 + I3::new(x, y, z)).unwrap();
                            grid.occupancy[i] = SOLID;
                        }
                    }
                }
            }
            Slot::Chunk(chunk) => {
                for z in [0, 16] {
                    for y in [0, 16] {
                        for x in [0, 16] {
                            read_chunk16(&mut grid, &mut count, coord, chunk, I3::new(x, y, z));
                        }
                    }
                }
            }
        }
        sectors.insert(div(coord, 8)); // 256³ Sector = 八个 32³ 块每轴。
        count.occupied_32 += 1;
    });
    count.sectors = sectors.len();
    count.occupied_voxels = grid.occupancy.iter().map(popcount).sum();
    assert_eq!(count.occupied_voxels, snapshot.occupied_voxels());
    assert_eq!(count.occupied_32, snapshot.occupied_blocks());
    (grid, count)
}

fn read_chunk16(grid: &mut Grid, count: &mut Census, src_coord: I3, chunk: &Chunk, p: I3) {
    let mut first = None;
    let mut same = true;
    let tri_count: &[u32; 32] = &TRIANGLE_COUNTS;
    for dz in [0, 8] {
        for dy in [0, 8] {
            for dx in [0, 8] {
                let q = p + I3::new(dx, dy, dz);
                let mut bits = EMPTY;
                let mut non_full = NonFull::default();
                for bz in [0, 4] {
                    for by in [0, 4] {
                        for bx in [0, 4] {
                            let q4 = q + I3::new(bx as i32, by as i32, bz as i32);
                            let [x4, y4, z4] = q4.to_array().map(|v| v as usize);
                            let symbol = chunk.symbol(x4, y4, z4);
                            let mut all_same = true;
                            let mut has_occupied = false;
                            for z in 0..4 {
                                for y in 0..4 {
                                    let row = chunk.row(y + y4 + 32 * (z + z4));
                                    for x in 0..4 {
                                        let s = Symbol(row[x4 + x]);
                                        all_same &= s == symbol;
                                        if s.is_air() {
                                            continue;
                                        }
                                        let bit = 1u64 << (bx + x + 8 * (by + y));
                                        bits[bz + z] |= bit;
                                        has_occupied = true;
                                        if s.shape() != FULL {
                                            let n = tri_count[s.shape() as usize];
                                            assert_ne!(n, 0, "非法非空符号 {s:?}");
                                            non_full.bits[bz + z] |= bit;
                                            non_full.triangles += n;
                                            count.non_full_voxels += 1;
                                        }
                                    }
                                }
                            }
                            let class = if !has_occupied {
                                Class::Empty
                            } else if all_same && symbol.shape() == FULL {
                                count.uniform_4 += 1;
                                Class::Uniform(symbol)
                            } else {
                                count.mixed_4 += 1;
                                Class::Mixed
                            };
                            same &= first.is_none_or(|prev| prev == class && class != Class::Mixed);
                            first.get_or_insert(class);
                        }
                    }
                }
                if bits != EMPTY {
                    let coord = src_coord * 4 + q / 8;
                    let index = grid.index(coord).unwrap();
                    grid.occupancy[index] = bits;
                    if non_full.bits != EMPTY {
                        grid.non_full.insert(index, non_full);
                    }
                }
            }
        }
    }
    match (same, first.unwrap()) {
        (true, Class::Empty) => (),
        (true, Class::Uniform(_)) => count.uniform_16 += 1,
        _ => count.mixed_16 += 1,
    }
}

static TRIANGLE_COUNTS: std::sync::LazyLock<[u32; 32]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|i| SHAPE_TEMPLATES[i].triangles.len() as u32));

pub fn all_levels(snapshot: &ModelVersion) -> (Census, [Level; LEVELS]) {
    let (grid, census) = get_grid(snapshot);
    // 释放快照由调用方管理；只在归约瞬间持有两个相邻 LOD 的位图。
    let mut current = Some(grid);
    let levels = std::array::from_fn(|lod| {
        let grid = current.take().unwrap();
        let (surface, occupied_voxels, occupied_chunks) = grid.surface();
        if lod + 1 < LEVELS {
            current = Some(grid.downsample());
        }
        Level {
            occupied_voxels,
            occupied_chunks,
            surface,
        }
    });
    (census, levels)
}

#[derive(Debug)]
pub struct ManualCase {
    pub name: &'static str,
    pub chunks: usize,
    pub faces: u32,
    pub quads: u32,
    pub template_triangles: u32,
}

fn check_small(
    name: &'static str,
    voxels: &HashMap<I3, Symbol>,
    expected: Option<(usize, u32, u32, u32)>,
) -> ManualCase {
    let mut world = voxel::VoxelModel::empty();
    let mut edit = world.begin_edit();
    for (&p, &s) in voxels {
        edit.set(p, s).unwrap();
    }
    edit.publish();
    let (c, levels) = all_levels(&world.snapshot());
    assert_eq!(c.occupied_voxels, voxels.len() as u64);
    let mut voxels = voxels.clone();
    for level in &levels {
        assert_eq!(level.occupied_voxels, voxels.len() as u64);
        // 独立真值：逐格读 6 邻，bool 网格上逐格取宽/扩高，不用位移 halo/CTZ/转置。
        let mut masks: HashMap<I3, ([[bool; 64]; 48], u32)> = HashMap::new();
        for (&p, &s) in &voxels {
            let key = div(p, 8);
            if s.shape() != FULL {
                masks.entry(key).or_insert(([[false; 64]; 48], 0)).1 +=
                    TRIANGLE_COUNTS[s.shape() as usize];
                continue;
            }
            let local = (p - key * 8).to_array().map(|n| n as usize);
            for (axis, offset) in AXES.into_iter().enumerate() {
                for (sign, neighbor) in [-offset, offset].into_iter().enumerate() {
                    if voxels
                        .get(&(p + neighbor))
                        .is_some_and(|s| s.shape() == FULL)
                    {
                        continue;
                    }
                    masks.entry(key).or_insert(([[false; 64]; 48], 0)).0
                        [(2 * axis + sign) * 8 + local[axis]]
                        [local[(axis + 1) % 3] + 8 * local[(axis + 2) % 3]] = true;
                }
            }
        }
        assert_eq!(level.surface.len(), masks.len());
        for row in &level.surface {
            let (slices, triangles) = masks
                .remove(&row.coord)
                .expect("表面块必须在逐格真值中存在");
            assert_eq!(row.template_triangles, triangles);
            let (mut faces, mut quads, mut transposed) = (0, 0, 0);
            for slice in slices {
                faces += slice.iter().filter(|&&b| b).count() as u32;
                quads += scalar_greedy(slice);
                transposed += scalar_greedy(std::array::from_fn(|i| slice[(i % 8) * 8 + i / 8]));
            }
            assert_eq!(
                (row.exposed_faces, row.quads, row.transposed_quads),
                (faces, quads, transposed)
            );
        }
        voxels = voxels
            .into_keys()
            .map(|p| (div(p, 2), Symbol::new(FULL, 1)))
            .collect();
    }
    let l0 = &levels[0].surface;
    let result = (
        l0.len(),
        l0.iter().map(|s| s.exposed_faces).sum(),
        l0.iter().map(|s| s.quads).sum(),
        l0.iter().map(|s| s.template_triangles).sum(),
    );
    if let Some(expected) = expected {
        assert_eq!(result, expected, "{name}");
    }
    ManualCase {
        name,
        chunks: result.0,
        faces: result.1,
        quads: result.2,
        template_triangles: result.3,
    }
}

fn scalar_greedy(mut pixels: [bool; 64]) -> u32 {
    let mut n = 0;
    for v in 0..8 {
        for u in 0..8 {
            if !pixels[u + 8 * v] {
                continue;
            }
            let end = (u..8).find(|&x| !pixels[x + 8 * v]).unwrap_or(8);
            for y in v..8 {
                if !(u..end).all(|x| pixels[x + 8 * y]) {
                    break;
                }
                for x in u..end {
                    pixels[x + 8 * y] = false;
                }
            }
            n += 1;
        }
    }
    n
}

pub fn self_checks() -> [ManualCase; 4] {
    let a = Symbol::new(FULL, 7);
    let b = Symbol::new(FULL, 8);
    let slope = Symbol::new(Shape::RampUpXPos as u8, 7);
    let lone = HashMap::from([(I3::splat(-1), a)]);
    let mut plane = HashMap::new();
    for y in 0..8 {
        for x in 248..264 {
            plane.insert(I3::new(x, y, 0), if (x + y) % 2 == 0 { a } else { b });
        }
    }
    let ramp = HashMap::from([
        (I3::new(7, 0, 0), a),
        (I3::new(8, 0, 0), slope),
        (I3::new(8, 0, -1), a),
    ]);
    let mut asymmetric = HashMap::new();
    let mut rng = 24301u32;
    for z in -5..5 {
        for y in -6..9 {
            for x in -262..-246 {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match rng >> 29 {
                    0 => {
                        asymmetric.insert(I3::new(x, y, z), slope);
                    }
                    1..=4 => {
                        asymmetric.insert(I3::new(x, y, z), a);
                    }
                    _ => (),
                }
            }
        }
    }
    [
        check_small("single_voxel", &lone, Some((1, 6, 6, 0))),
        check_small(
            "checker_material_plane_cross_sector",
            &plane,
            Some((2, 304, 10, 0)),
        ),
        check_small("step_full_ramp_cross_chunk", &ramp, Some((3, 12, 12, 8))),
        check_small("deterministic_mixed_scalar_crosscheck", &asymmetric, None),
    ]
}
