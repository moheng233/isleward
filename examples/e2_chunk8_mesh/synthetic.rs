use glam::IVec3;
use std::collections::BTreeMap;
use voxel::{
    Shape, Symbol,
    shape::{SHAPE_FACES, SHAPE_TEMPLATES},
};

#[derive(Clone)]
pub struct SyntheticChunk {
    pub label: &'static str,
    pub coord: IVec3,
    pub raw: [u16; 1000],
    pub exact_template_count: u32,
}

fn partial_and_sloped(shape: u8) -> u32 {
    let i = usize::from(shape);
    let full = (0..6)
        .filter(|d| SHAPE_FACES[i].axis_face_area(*d) == 1.0)
        .count();
    (SHAPE_TEMPLATES[i].triangles.len() - full * 2) as u32
}

pub const PRESSURE_TILES: i32 = 125;

pub fn worst(tiles: i32) -> (Vec<SyntheticChunk>, [u8; 256]) {
    let mut classes = [0u8; 256];
    classes[201] = 1;
    classes[202] = 2;
    let ramp = Shape::ramps()
        .iter()
        .map(|s| s.as_u8())
        .max_by_key(|&shape| partial_and_sloped(shape))
        .unwrap();
    let corners = Shape::solids()
        .iter()
        .map(|s| s.as_u8())
        .filter(|&s| s >= 10)
        .collect::<Vec<_>>();
    let corner = *corners
        .iter()
        .max_by_key(|&&s| partial_and_sloped(s))
        .unwrap();
    assert!(partial_and_sloped(corner) >= partial_and_sloped(ramp));

    // At x=16 each pair is adjacent across a *real* Node16 boundary. The
    // independent pairs are separated along y, including negative coordinates.
    let rows = [
        ("class-checkerboard", -4, Shape::Full.as_u8(), 0),
        ("slopes-max", -1, ramp, 512 * partial_and_sloped(ramp)),
        ("corners-max", 2, corner, 512 * partial_and_sloped(corner)),
        ("opaque-merge-crossing", 5, Shape::Full.as_u8(), 0),
    ];
    let mut world = BTreeMap::new();
    for &(label, y, shape, _) in &rows {
        for chunk_x in 1..=2 {
            let o = IVec3::new(chunk_x, y, -1) * 8;
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        let p = o + IVec3::new(x, y, z);
                        let material = match label {
                            "class-checkerboard" if z != 7 => continue,
                            "class-checkerboard" => 200 + (p.x + p.y).rem_euclid(3) as u8,
                            "opaque-merge-crossing" => 31 + ((p.x ^ p.y ^ p.z) & 1) as u8,
                            _ => 201 + ((p.x ^ p.y ^ p.z) & 1) as u8,
                        };
                        world.insert(p.to_array(), Symbol::new(shape, material).0);
                    }
                }
            }
        }
    }
    let tile: Vec<_> = rows
        .into_iter()
        .flat_map(|(label, y, _, exact_template_count)| {
            let world = &world;
            (1..=2).map(move |x| {
                let coord = IVec3::new(x, y, -1);
                let origin = coord * 8 - IVec3::ONE;
                let raw = std::array::from_fn(|i| {
                    let p = origin
                        + IVec3::new((i % 10) as i32, (i / 10 % 10) as i32, (i / 100) as i32);
                    world.get(&p.to_array()).copied().unwrap_or(0)
                });
                SyntheticChunk {
                    label,
                    coord,
                    raw,
                    exact_template_count,
                }
            })
        })
        .collect();
    // 12 Chunk8 steps keep adjacent motifs' outermost blocks separated by
    // two untouched chunks and preserve internal Node16 parity.
    let chunks = (0..tiles)
        .flat_map(|t| {
            tile.iter().cloned().map(move |mut h| {
                h.coord.y += 12 * t;
                h
            })
        })
        .collect();
    (chunks, classes)
}
