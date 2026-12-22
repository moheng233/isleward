use isleward_render::Material;

pub mod fittings;
pub mod forest;
pub mod hud;
pub mod yard;

pub const MATERIALS: [(Material, &str); 13] = [
    (Material::solid(31, [1., 0.45, 0.08]), "琥珀橙"),
    (Material::solid(25, [0.06, 0.41, 0.61]), "海蓝"),
    (Material::solid(24, [0.85, 0.17, 0.09]), "余烬红"),
    (Material::solid(27, [0.67, 0.75, 0.77]), "冰蓝"),
    (Material::solid(26, [0.90, 0.65, 0.07]), "金黄"),
    (Material::solid(30, [0.08, 0.60, 0.73]), "青蓝"),
    (Material::solid(20, [0.19, 0.43, 0.13]), "苔绿"),
    (Material::solid(21, [0.31, 0.36, 0.40]), "钢灰"),
    (Material::solid(22, [0.27, 0.16, 0.08]), "橡木棕"),
    (Material::solid(23, [0.17, 0.22, 0.26]), "板岩灰"),
    (Material::solid(28, [0.96, 0.85, 0.30]), "柠檬黄"),
    (Material::solid(29, [0.07, 0.28, 0.11]), "松绿"),
    (Material::solid(32, [0.52, 0.62, 0.67]), "雾灰"),
];
