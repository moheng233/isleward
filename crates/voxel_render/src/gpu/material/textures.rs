pub(super) const SIZE: u32 = 256;
pub(super) const LAYERS: u32 = 4;
const ROW: usize = SIZE as usize * 4;
const TILE: usize = ROW * SIZE as usize;

fn random(x: u32, y: u32, seed: u32) -> f32 {
    let mut n = x.wrapping_mul(1619) ^ y.wrapping_mul(31337) ^ seed.wrapping_mul(1013549);
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
    ((n ^ (n >> 16)) >> 8) as f32 / 16777216.0
}

fn noise(u: f32, v: f32, w: u32, h: u32, seed: u32) -> f32 {
    let (x, y) = (u * w as f32, v * h as f32);
    let (i, j) = (x as u32, y as u32);
    let value = |a, b| random(a % w, b % h, seed);
    let blend = |a: f32, b: f32, t: f32| a + (b - a) * t * t * (3.0 - 2.0 * t);
    let line = |k| blend(value(i, k), value(i + 1, k), x.fract());
    blend(line(j), line(j + 1), y.fract()) - 0.5
}

fn pebble(u: f32, v: f32) -> f32 {
    let (x, y) = (u * 31.0, v * 39.0);
    let r = |k| random(x as u32, y as u32, k);
    if r(5) < 0.54 {
        return 0.0;
    }
    let a = x.fract() - 0.28 - 0.44 * r(6);
    let b = y.fract() - 0.28 - 0.44 * r(7) + a * (r(8) - 0.5);
    let radius = 0.12 + 0.15 * r(9);
    let d = a.abs().max(b.abs() * 1.25).max((a.abs() + b.abs()) * 0.84);
    if d >= radius {
        return 0.0;
    }
    if b < -0.02 { 0.12 + 0.1 * r(4) } else { -0.14 }
}

fn ground(soil: &mut [u8], grass: &mut [u8]) {
    for y in 0..SIZE {
        for x in 0..SIZE {
            let u = (x as f32 + 0.5) / SIZE as f32;
            let v = (y as f32 + 0.5) / SIZE as f32;
            let patch = 0.56 * noise(u, v, 7, 9, 1)
                + 0.29 * noise(u, v, 21, 19, 2)
                + 0.15 * noise(u, v, 47, 53, 3);
            let tone = 0.68 * patch + 0.04 * (8.0 * patch).round();
            let grain = noise(u, v, 113, 107, 10);
            let dirt = 0.49 + 0.35 * tone + grain * 0.1 + pebble(u, v);
            let meadow = 0.27 * noise(u, v, 17, 19, 8)
                + 0.34 * noise(u, v, 51, 53, 7)
                + 0.39 * noise(u, v, 123, 127, 9);
            let sway =
                |seed| 0.68 * noise(u, v, 65, 71, seed) + 0.32 * noise(u, v, 107, 101, seed + 1);
            let i = y as usize * ROW + x as usize * 4;
            let encode = |v: f32| (v * 255.0 + 0.5) as u8;
            soil[i..i + 4]
                .copy_from_slice(&[dirt + tone * 0.12, dirt, dirt - 0.1 * tone, 1.0].map(encode));
            grass[i..i + 4]
                .copy_from_slice(&[0.34, 0.5 + meadow, 0.5 + sway(12), 0.5 + sway(14)].map(encode));
        }
    }
}

fn dab(grass: &mut [u8], x: f32, y: f32, radius: f32, value: f32) {
    for iy in (y - radius).floor() as i32..(y + radius).ceil() as i32 {
        for ix in (x - radius).floor() as i32..(x + radius).ceil() as i32 {
            let u = ix as f32 + 0.5 - x;
            let v = iy as f32 + 0.5 - y;
            let a = (radius + 0.5 - (u * u + v * v).sqrt()).clamp(0., 1.);
            let i =
                iy.rem_euclid(SIZE as i32) as usize * ROW + ix.rem_euclid(SIZE as i32) as usize * 4;
            grass[i] = (value * 255.0 * a + f32::from(grass[i]) * (1.0 - a) + 0.5) as u8;
        }
    }
}

fn grass_canopy(grass: &mut [u8]) {
    for tuft in 0..1536 {
        let t = |k| random(tuft, 23, k);
        let (x, y) = (SIZE as f32 * t(0), SIZE as f32 * t(1));
        let angle = t(2) * std::f32::consts::TAU;
        for blade in 0..6 {
            let r = |k| random(tuft * 6 + blade, 29, k);
            let (dy, dx) = (angle + 1.45 * (r(0) - 0.5)).sin_cos();
            let length = 9.0 + 12.0 * r(1);
            let curve = 10.0 * (r(2) - 0.5);
            let width = 0.7 + 1.05 * r(3);
            let offset = 14.0 * (r(4) - 0.5);
            let light = 0.81 + 0.38 * r(5);
            for j in 0..=length as usize {
                let q = j as f32 / length;
                let side = offset + q * q * curve;
                let cx = x + j as f32 * dx - side * dy;
                let cy = y + j as f32 * dy + side * dx;
                dab(
                    grass,
                    cx,
                    cy,
                    width * (1.0 - q * q),
                    (0.27 + 0.53 * q) * light,
                );
            }
        }
    }
    balance_canopy(grass);
}

// Only the large meadow field should carry patch brightness. The detail tile
// needs a neutral local mean across its seams as well as within the tile.
fn balance_canopy(grass: &mut [u8]) {
    const N: usize = SIZE as usize;
    const RADIUS: usize = 15;
    const WIDTH: usize = 2 * RADIUS + 1;
    const AREA: usize = WIDTH * WIDTH;

    fn sums(read: impl Fn(usize) -> usize) -> [usize; N] {
        let mut sum: usize = (0..WIDTH).map(|i| read((i + N - RADIUS) % N)).sum();
        std::array::from_fn(|i| {
            let value = sum;
            sum -= read((i + N - RADIUS) % N);
            sum += read((i + RADIUS + 1) % N);
            value
        })
    }

    let rows: Vec<_> = grass
        .chunks_exact(ROW)
        .map(|row| sums(|x| usize::from(row[4 * x])).map(|s| s as u16))
        .collect();
    for x in 0..N {
        let column = sums(|y| usize::from(rows[y][x]));
        for (y, sum) in column.into_iter().enumerate() {
            let mean = (sum + AREA / 2) / AREA;
            let value = &mut grass[y * ROW + 4 * x];
            *value = (i32::from(*value) + 128 - mean as i32).clamp(0, 255) as u8;
        }
    }
}

fn grass_strip(strip: &mut [u8], seed: u32) {
    for tuft in 0..20 {
        let t = |k| random(tuft, seed, k);
        let center = ((tuft % 10) as f32 + t(1)) * 25.6;
        let lean = 26.0 * (t(2) - 0.5);
        let height = (28.0 + 21.0 * t(3)) * if tuft < 10 { 1.0 } else { 0.71 };
        for blade in 0..9 {
            let r = |k| random(tuft * 9 + blade, seed + 17, k);
            let side = 2.0 * r(0) - 1.0;
            let rise = (height * (0.74 + 0.38 * r(1)) * (1.0 - 0.19 * side.abs())).min(47.5);
            let curve = lean + side * (11.0 + 13.0 * r(2));
            let width = 1.9 + 2.8 * r(3);
            let dye = r(4) - 0.5;
            for y in 0..rise.round() as usize {
                let q = (y as f32 + 0.5) / rise;
                let mid = center + side * 9.0 + curve * q * (0.57 + 0.43 * q);
                let radius = width * (1.0 - q * q.sqrt());
                let light = (0.31 + 0.24 * q + 0.18 * q * q) * (0.78 + 0.44 * r(5));
                let color = [light + 0.1 * dye + 0.09 * q, light, light - 0.1 * q, 1.0];
                for x in (mid - radius).floor() as i32..(mid + radius).ceil() as i32 {
                    let a = (radius + 0.5 - (x as f32 + 0.5 - mid).abs()).clamp(0.0, 1.0);
                    let i = (8 + y) * ROW + x.rem_euclid(SIZE as i32) as usize * 4;
                    for (dst, src) in strip[i..i + 4].iter_mut().zip(color) {
                        *dst = (src * 255.0 * a + f32::from(*dst) * (1.0 - a) + 0.5) as u8;
                    }
                }
            }
        }
    }
}

pub(super) fn generate() -> Vec<u8> {
    let mut data = vec![0; TILE * LAYERS as usize];
    let (base, strips) = data.split_at_mut(2 * TILE);
    let (soil, grass) = base.split_at_mut(TILE);
    ground(soil, grass);
    grass_canopy(grass);
    for (seed, strip) in strips
        .as_chunks_mut::<{ TILE / 4 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        grass_strip(strip, seed as u32);
    }
    data
}
