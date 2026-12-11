//! 向独立的屏幕空间投影审计导出真实闸架的非空砖（不依赖 GPU 计数器或着色器）。
use glam::IVec3;
use std::collections::BTreeMap;
use voxel_render::{gpu::tree64::TreeImage, scene::BuildConfig};

#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;

fn main() {
    let state = std::env::args().nth(1).expect("open|closed");
    let mut model = fixture::gate();
    match state.as_str() {
        "open" => fixture::remove_panel(&mut model),
        "closed" => (),
        _ => panic!("open|closed"),
    }
    let src = model.snapshot();
    let stats = TreeImage::compile(&src, &BuildConfig::default(), fixture::CAP)
        .unwrap()
        .stats();
    let mut bricks = BTreeMap::<[i32; 3], u64>::new();
    let mut shape = [0u64; 26];
    let bb = src.aabb().unwrap();
    for z in bb.min.z..=bb.max.z {
        for y in bb.min.y..=bb.max.y {
            for x in bb.min.x..=bb.max.x {
                let p = IVec3::new(x, y, z);
                let s = src.symbol_at(p);
                if s.is_air() {
                    continue;
                }
                shape[usize::from(s.shape())] += 1;
                let root = p.to_array().map(|v| v.div_euclid(4) * 4);
                let [lx, ly, lz] = p.to_array().map(|v| v.rem_euclid(4));
                *bricks.entry(root).or_default() |= 1u64 << (lx + 4 * ly + 16 * lz);
            }
        }
    }
    assert_eq!(
        bricks.len(),
        (stats.uniform_nodes + stats.mixed_bricks) as usize,
        "larger uniform proxies: this fixture's per-brick projection would overcount"
    );
    assert_eq!(shape.iter().sum::<u64>(), src.occupied_voxels());
    let csv = |a: [f64; 3]| a.map(|x| x.to_string()).join(",");
    println!(
        "meta state={state} size={}x{} eye={} aim={} up=0,0,1 fov_y={} revision={} occupied={} full={} ramp={} corner={} proxies={}",
        fixture::W,
        fixture::H,
        csv(fixture::eye_grid().to_array()),
        csv(fixture::aim_grid().to_array()),
        fixture::fov_y(),
        src.version(),
        src.occupied_voxels(),
        shape[1],
        shape[2..10].iter().sum::<u64>(),
        shape[10..].iter().sum::<u64>(),
        bricks.len()
    );
    for ([x, y, z], mask) in bricks {
        println!("brick x={x} y={y} z={z} mask={mask:016x}");
    }
}
