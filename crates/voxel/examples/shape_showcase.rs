//! # 形状系统——Symbol 编码、形状注册表与遮挡判定
//!
//! 74 个状态共享 62 种几何；查几何表时使用几何号，不用状态号。
//!
//! 运行：`cargo run -p voxel --example shape_showcase`

use voxel::{
    ADJACENCY, AXIS_X, Chunk, FACE_ALL, FACE_POS_X, Face, MaterialId, Ramp, SHAPES, Shape, Spin,
    State, Symbol,
};

/// 泥土：完整方块 × 材质 1。
const DIRT: Symbol = Symbol::cube(1);
const SIDE: State<Ramp> = Ramp::builder().base(Face::NegX).spin(Spin::Deg0).build();

fn main() {
    let s = Symbol::new(SIDE.id(), MaterialId(7));
    let floor = Symbol::new(Ramp::builder().build().id(), MaterialId(7));
    assert_ne!(s.state(), floor.state());
    assert_eq!(s.shape(), floor.shape());
    println!(
        "[1] Symbol 编码: 0x{:04x} → {:?} geometry={} material={}",
        s.0,
        s.state().properties(),
        s.shape(),
        s.material()
    );
    assert_eq!(s.shape(), Shape::RampUpXPos as u8);
    assert_eq!(s.material(), 7);
    assert!(Symbol::AIR.is_air() && Symbol::AIR.0 == 0, "零号恒为空气");

    println!("[2] 几何注册表（解析质量属性、面覆盖）:");
    for shape in Shape::solids() {
        let info = &SHAPES[shape as usize];
        println!(
            "    {:>2}  {:<16} volume={:.4}  centroid=({:+.4}, {:+.4}, {:+.4})  faces={:#010b}",
            shape as u8,
            shape.name(),
            info.volume,
            info.centroid[0],
            info.centroid[1],
            info.centroid[2],
            info.faces,
        );
    }
    // 解析值锁定：斜坡 1/2、外凸角 1/3、内凹角 2/3
    assert!((SHAPES[Shape::RampUpXPos as usize].volume - 0.5).abs() < 0.01);
    assert!((SHAPES[Shape::OuterCornerUpXPosYPos as usize].volume - 1.0 / 3.0).abs() < 0.01);
    assert!((SHAPES[Shape::InnerCornerUpXPosYPos as usize].volume - 2.0 / 3.0).abs() < 0.01);

    // 3) 邻接表遮挡判定（方向约定：b 在 a 的 +axis 侧，只回答 a 的 +axis 面）
    //    RampUpXPos 低侧在 +X → 其 -X 接触面（x=0）全高 → 完全遮住立方体的 +X 面。
    let covered = ADJACENCY.occlusion(Shape::Full as u8, Shape::RampUpXPos as u8, AXIS_X);
    println!("[3] 立方体 +X 面 被 RampUpXPos 遮挡: {covered:#010b}（期望 FACE_POS_X）");
    assert_eq!(covered, FACE_POS_X);
    //    RampUpXNeg 低侧在 -X → 其 -X 接触面（x=0）仅底线 → 不遮挡。
    let free = ADJACENCY.occlusion(Shape::Full as u8, Shape::RampUpXNeg as u8, AXIS_X);
    println!("[3] 立方体 +X 面 被 RampUpXNeg 遮挡: {free:#010b}（期望 0）");
    assert_eq!(free, 0);

    // 4) 区块发射表：两个紧邻实心方块 → 接触面被完全遮挡，+X 位清零
    let chunk = {
        let mut edit = Chunk::empty().begin_edit();
        edit.set(0, 0, 0, DIRT).unwrap();
        edit.set(1, 0, 0, DIRT).unwrap();
        edit.publish()
    };
    let slot = chunk.slot_of(DIRT).expect("DIRT 已在槽位表");
    let emit = chunk.emission(slot, slot, AXIS_X); // DIRT 的 +X 侧邻居也是 DIRT
    println!("[4] 相邻 DIRT 的 +X 面发射掩码: {emit:#010b}（+X 位应为 0）");
    assert_eq!(emit & FACE_POS_X, 0, "接触面被完全遮挡");
    assert_ne!(emit & (FACE_ALL & !FACE_POS_X), 0, "其余 5 面仍发射");

    // 5) 部分覆盖不遮挡：立方体 +X 侧是斜坡的低侧贴面（RampUpXNeg 在 x=0 仅底线）
    let ramp = Symbol::new(
        Ramp::builder().spin(Spin::Deg180).build().id(),
        MaterialId(2),
    );
    let chunk = {
        let mut edit = Chunk::empty().begin_edit();
        edit.set(0, 0, 0, DIRT).unwrap();
        edit.set(1, 0, 0, ramp).unwrap();
        edit.publish()
    };
    let s_dirt = chunk.slot_of(DIRT).expect("DIRT 已在槽位表");
    let s_ramp = chunk.slot_of(ramp).expect("斜坡已在槽位表");
    let emit = chunk.emission(s_dirt, s_ramp, AXIS_X);
    println!("[5] DIRT（+X 侧斜坡低侧）的 +X 面发射掩码: {emit:#010b}");
    assert_ne!(emit & FACE_POS_X, 0, "斜坡低侧贴面：仅底线覆盖，不遮挡");
}
