use super::{
    Action, DVec3, IVec3, LogicWorld, Orientation, RenderScene, SpatialSnapshot, Spin, brush,
    forest, overlay::Guidance,
};
use crate::{
    logic::{StructureCommand, pick::HitTarget},
    part::{
        CellBox, MeterBox, PartConfig, PartDefinition, PartInstance, PartType, Placement,
        TreeConfig,
    },
};
use isleward_render::{PartIntent, Vertex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Kind {
    #[default]
    Cargo,
    Beacon,
    Oak,
}

impl Kind {
    pub const ALL: [Self; 3] = [Self::Cargo, Self::Beacon, Self::Oak];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cargo => "货箱",
            Self::Beacon => "航标",
            Self::Oak => "橡树",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Cargo => "7 × 5 × 5 格   贴面放置",
            Self::Beacon => "5 × 5 × 12 格   贴面放置",
            Self::Oak => "仅限平整草地",
        }
    }
}

pub(super) struct Catalog {
    kinds: [PartType; 3],
}

impl Catalog {
    pub fn register(world: &mut LogicWorld, oak: &PartType) -> Result<Self, String> {
        let cargo = world.register_part("workshop:part/cargo", definition(&CARGO)?)?;
        let beacon = world.register_part("workshop:part/beacon", definition(&BEACON)?)?;
        Ok(Self {
            kinds: [cargo, beacon, oak.clone()],
        })
    }

    pub fn meshes(&self, scene: &mut RenderScene) -> Result<(), String> {
        for (kind, mesh) in [(Kind::Cargo, cargo()), (Kind::Beacon, beacon())] {
            scene.register_mesh(&self.kinds[kind as usize], &mesh.vertices, &mesh.indices)?;
        }
        scene.register_tree(&self.kinds[Kind::Oak as usize])
    }

    fn identify(&self, part: &PartInstance) -> Option<Kind> {
        Kind::ALL
            .into_iter()
            .find(|&k| self.kinds[k as usize].same_definition(part.kind()))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PartTool {
    pub selected: Kind,
    pub removing: bool,
    pub spin: Spin,
    sampled: Option<TreeConfig>,
}

pub(super) struct Aim {
    pub guidance: Guidance,
    pub command: Result<StructureCommand, &'static str>,
}

impl PartTool {
    pub fn choose(&mut self, selected: Kind) {
        *self = Self {
            selected,
            ..Self::default()
        };
    }

    pub fn sample(&mut self, catalog: &Catalog, part: &PartInstance) -> bool {
        let Some(selected) = catalog.identify(part) else {
            return false;
        };
        self.choose(selected);
        self.spin = part.attachment().orientation().spin;
        self.sampled = part.tree_config();
        true
    }

    pub fn aim(
        &self,
        catalog: &Catalog,
        state: &SpatialSnapshot,
        hit: HitTarget,
    ) -> Result<Aim, &'static str> {
        let mut cmd = StructureCommand {
            target: state.id,
            action: Action::Place,
            voxels: Vec::new(),
            remove: Vec::new(),
            install: Vec::new(),
        };
        let mut guidance = Guidance::default();
        let (name, blocked) = match hit {
            HitTarget::Part(key) => {
                let part = state.parts.get(key).ok_or("部件已移除")?;
                let name = match catalog.identify(part) {
                    Some(kind) => kind.name(),
                    None => part.kind().name(),
                };
                cmd.action = Action::Dismantle;
                cmd.remove.push(key);
                let blocked = if state.removing(key) {
                    Some("正在拆除")
                } else {
                    (!self.removing).then_some("左键吸取    X 切换拆除")
                };
                guidance.frames.push(part.extent());
                if self.removing {
                    guidance.intent = PartIntent::Remove;
                }
                (name, blocked)
            }
            HitTarget::Voxel { cell, normal } => {
                if self.removing {
                    return Err("请瞄准要拆除的部件");
                }
                let (_, base) = brush::mounting_face(normal).ok_or("请瞄准体素表面")?;
                let target = cell.checked_add(normal).ok_or("超出操作范围")?;
                let kind = &catalog.kinds[self.selected as usize];
                let mut install = Placement::new(
                    kind.clone(),
                    target,
                    Orientation {
                        base,
                        spin: self.spin,
                    },
                );
                let tree = self.selected == Kind::Oak;
                if tree {
                    let mut config = self
                        .sampled
                        .or_else(|| kind.definition().default_tree_config())
                        .ok_or("树木配置无效")?;
                    config.yaw_deg = (config.yaw_deg.rem_euclid(360) + self.spin as i32 * 90) % 360;
                    install.orientation = Orientation::default();
                    install.config = PartConfig::Tree(config);
                }
                let model = install.resolve().map_err(|_| "超出操作范围")?;
                let boxes: Vec<_> = model.occupancy().collect();
                guidance.conflicts = state.placement_conflicts(&boxes);
                if tree {
                    guidance
                        .unsupported
                        .extend(forest::missing_support(&state.voxels, boxes[0]));
                }
                // The accepted scan replaces only an exact duplicate cursor, never a competing placement.
                if guidance.conflicts.occupied.is_empty()
                    && guidance.unsupported.is_empty()
                    && let Some(&cell) = guidance.conflicts.reserved.first()
                    && let Some(part) = state.installing_at(cell)
                    && part.kind().same_definition(model.kind())
                    && part.attachment().orientation() == model.orientation()
                    && part.origin_vertex() == model.origin_vertex()
                    && part.tree_config() == model.tree_config()
                {
                    guidance.label = Some(format!(
                        "{}    #{}    正在放置    预留 {} 格",
                        self.selected.name(),
                        state.id.get(),
                        guidance.conflicts.reserved.len()
                    ));
                    return Ok(Aim {
                        guidance,
                        command: Err("位置已预留"),
                    });
                }
                let blocked = if !guidance.conflicts.occupied.is_empty() {
                    Some("空间冲突")
                } else if !guidance.conflicts.reserved.is_empty() {
                    Some("位置已预留")
                } else if state.reserved(cell) {
                    Some("安装面已预留")
                } else if tree && (normal != IVec3::Z || !guidance.unsupported.is_empty()) {
                    Some("请在平整草地上种树")
                } else {
                    None
                };
                guidance.intent = if blocked.is_some() {
                    PartIntent::Blocked
                } else {
                    PartIntent::Place
                };
                guidance.frames.push(model.extent());
                guidance.model = Some((model, target, base));
                cmd.install.push(install);
                (self.selected.name(), blocked)
            }
        };
        let hint = blocked.unwrap_or(if self.removing {
            "右键拆除"
        } else {
            "右键放置"
        });
        guidance.label = Some(format!(
            "{name}    #{}    {}",
            state.id.get(),
            guidance.issues().unwrap_or_else(|| hint.into())
        ));
        Ok(Aim {
            guidance,
            command: blocked.map_or(Ok(cmd), Err),
        })
    }
}

const CARGO: [CellBox; 1] = [CellBox {
    min: IVec3::ZERO,
    max: IVec3::new(7, 5, 5),
}];
const BEACON: [CellBox; 3] = [
    CellBox {
        min: IVec3::ZERO,
        max: IVec3::new(5, 5, 2),
    },
    CellBox {
        min: IVec3::new(2, 2, 2),
        max: IVec3::new(3, 3, 8),
    },
    CellBox {
        min: IVec3::new(1, 1, 8),
        max: IVec3::new(4, 4, 12),
    },
];

fn definition(boxes: &[CellBox]) -> Result<PartDefinition, String> {
    let size = boxes.iter().fold(IVec3::ZERO, |s, b| s.max(b.max));
    let collision = boxes
        .iter()
        .map(|b| MeterBox {
            min: b.min.as_dvec3() / 8.,
            max: b.max.as_dvec3() / 8.,
        })
        .collect();
    PartDefinition::new(
        size,
        IVec3::new(size.x / 2, size.y / 2, 0),
        boxes.to_vec(),
        collision,
        None,
    )
}

#[derive(Default)]
struct Mesh {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Mesh {
    fn quad(&mut self, points: [DVec3; 4], normal: DVec3, color: [f32; 3]) {
        let i = self.vertices.len() as u32;
        self.vertices.extend(points.map(|pos| Vertex {
            position: (pos / 8.).as_vec3().to_array(),
            normal: normal.as_vec3().to_array(),
            color,
        }));
        self.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }

    fn block(&mut self, lo: [f64; 3], hi: [f64; 3], color: [f32; 3]) {
        for (points, normal) in faces(lo, hi) {
            self.quad(points, normal, color);
        }
    }
}

fn faces(lo: [f64; 3], hi: [f64; 3]) -> impl Iterator<Item = ([DVec3; 4], DVec3)> {
    let min = DVec3::from_array(lo);
    let max = DVec3::from_array(hi);
    (0..3).flat_map(move |axis| {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let u = DVec3::AXES[a] * (max[a] - min[a]);
        let v = DVec3::AXES[b] * (max[b] - min[b]);
        let n = DVec3::AXES[axis];
        [(min, v, u, -n), (max, -u, -v, n)]
            .map(|(p, x, y, normal)| ([p, p + x, p + x + y, p + y], normal))
    })
}

const IRON: [f32; 3] = [0.085, 0.137, 0.185];
const BRASS: [f32; 3] = [1., 0.56, 0.065];

fn cargo() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.block([0.08, 0.1, 0.25], [6.92, 4.90, 4.7], [0.68, 0.26, 0.06]);
    mesh.block([0., 0.04, 0.], [7., 4.96, 0.45], IRON);
    for (outer, normal) in faces([0., 0.04, 4.55], [7., 4.96, 5.]) {
        if normal != DVec3::Z {
            mesh.quad(outer, normal, IRON);
            continue;
        }
        let inset = outer.map(|p| p.clamp(DVec3::new(0.3, 0.2, 5.), DVec3::new(6.7, 4.8, 5.)));
        mesh.quad(inset, normal, [0.82, 0.37, 0.1]);
        for i in 0..4 {
            let j = (i + 1) % 4;
            mesh.quad([outer[i], outer[j], inset[j], inset[i]], normal, IRON);
        }
    }
    for x in [0.5, 5.9] {
        mesh.block([x, 0., 0.1], [x + 0.6, 5., 4.90], [0.31, 0.43, 0.50]);
    }
    mesh.block([2.9, 0., 3.7], [4.1, 0.2, 4.8], BRASS);
    mesh
}

fn beacon() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.block([0.; 3], [5., 5., 1.4], IRON);
    mesh.block([0.6, 0.6, 1.4], [4.4, 4.4, 2.], BRASS);
    mesh.block([2., 2., 2.], [3., 3., 8.], [0.48, 0.65, 0.68]);
    mesh.block([1., 1., 8.], [4., 4., 8.6], IRON);
    mesh.block([1.25, 1.25, 8.6], [3.75, 3.75, 11.5], [0.07, 0.95, 1.]);
    mesh.block([1., 1., 11.5], [4., 4., 12.], BRASS);
    mesh
}

#[test]
fn cargo_lid_and_rim_cover_the_top_once() {
    let mesh = cargo();
    let mut area = 0.;
    let mut wood = 0.;
    let (faces, tail) = mesh.indices.as_chunks::<3>();
    assert!(tail.is_empty());
    for face in faces {
        let [a, b, c] =
            face.map(|i| DVec3::from(mesh.vertices[i as usize].position.map(f64::from)) * 8.);
        if [a, b, c].iter().all(|p| p.z == 5.) {
            let surface = (b - a).cross(c - a).z * 0.5;
            assert!(surface > 0.);
            area += surface;
            if mesh.vertices[face[0] as usize].color != IRON {
                wood += surface;
            }
        }
    }
    assert!((area - 7. * 4.92).abs() < 1e-5, "top area: {area}");
    assert!((wood - 6.4 * 4.6).abs() < 1e-5, "lid area: {wood}");
}
