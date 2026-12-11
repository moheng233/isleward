//! 无视点先验的等图消融：相邻格为不透明完整立方体时，接触轴面必定不可见。
//! 这是额外的派生缓存；按 AABB 每格 1 B（6 个面掩码、不为每砖分配），不宣称零维护。
use glam::IVec3;
use voxel::{ModelVersion, Shape};

const DELTAS: [IVec3; 6] = [
    IVec3::NEG_X,
    IVec3::X,
    IVec3::NEG_Y,
    IVec3::Y,
    IVec3::NEG_Z,
    IVec3::Z,
];

pub fn aux(source: &ModelVersion) -> Vec<u32> {
    let a = source.aabb().expect("gate fixture empty");
    assert!(a.min.min_element() > i32::MIN && a.max.max_element() < i32::MAX);
    let dim = (a.max.as_i64vec3() - a.min.as_i64vec3() + glam::I64Vec3::ONE).as_uvec3();
    let count = u64::from(dim.x) * u64::from(dim.y) * u64::from(dim.z);
    assert!(count <= 1 << 22, "RCA dense side table only for the gate");
    let mut words = vec![0u32; 6 + (count as usize).div_ceil(4)];
    words[0..3].copy_from_slice(&a.min.as_uvec3().to_array());
    words[3..6].copy_from_slice(&dim.to_array());
    for z in a.min.z..=a.max.z {
        for y in a.min.y..=a.max.y {
            for x in a.min.x..=a.max.x {
                let p = IVec3::new(x, y, z);
                if source.symbol_at(p).is_air() {
                    continue;
                }
                let d = (p - a.min).as_uvec3();
                let i = (d.z * dim.y + d.y) * dim.x + d.x;
                let mut bits = 0u32;
                for (face, step) in DELTAS.iter().enumerate() {
                    if source.symbol_at(p + *step).shape() == Shape::Full as u8 {
                        bits |= 1 << face;
                    }
                }
                words[6 + (i / 4) as usize] |= bits << (8 * (i % 4));
            }
        }
    }
    words
}

fn patch(s: String, needle: &str, to: &str) -> String {
    assert_eq!(s.matches(needle).count(), 1, "frozen FS changed: {needle}");
    s.replacen(needle, to, 1)
}

pub fn shader(original: &str) -> String {
    const HEAD: &str = r#"@group(0) @binding(4) var<storage,read> face_aux:array<u32>;
fn face_mask_rca(cell:vec3i)->u32 {
    let lower=bitcast<vec3i>(vec3u(face_aux[0],face_aux[1],face_aux[2]));
    let d=vec3u(cell-lower); let size=vec3u(face_aux[3],face_aux[4],face_aux[5]);
    if any(d>=size) {return 0u;}
    let i=(d.z*size.y+d.y)*size.x+d.x;
    return (face_aux[6u+i/4u]>>((i%4u)*8u))&63u;
}
"#;
    let s = patch(
        format!("{HEAD}\n{original}"),
        "var best=miss();",
        "var best=miss(); var sealed=0u;\n    if edge==1 {sealed=face_mask_rca(cell); if sealed==63u && h.count==0u {return best;}}",
    );
    patch(
        s,
        "let axis=k/2u; let positive=(k&1u)!=0u;",
        "if k<6u && (sealed&(1u<<k))!=0u {continue;}\n        let axis=k/2u; let positive=(k&1u)!=0u;",
    )
}
