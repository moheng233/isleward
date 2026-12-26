use super::{
    Action, IVec3, Orientation, RenderScene, SpatialSnapshot, Spin, brush, forest,
    overlay::Guidance,
};
use crate::{
    logic::{StructureCommand, pick::HitTarget},
    part::{PartConfig, PartId, PartInstance, PartType, Placement, TreeConfig},
};
use isleward::scenes::fittings::{beacon, cargo};
use isleward_render::PartIntent;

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
    pub fn native() -> Self {
        Self {
            kinds: [PartId::Cargo, PartId::Beacon, PartId::Oak].map(PartType::native),
        }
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

    pub fn for_kind(mut self, kind: Kind) -> Self {
        if self.selected != kind {
            self.choose(kind);
        }
        self
    }

    pub fn placement(
        &self,
        catalog: &Catalog,
        target: IVec3,
        base: voxel::Face,
    ) -> Result<Placement, &'static str> {
        let kind = catalog.kinds[self.selected as usize];
        let mut install = Placement::new(
            kind,
            target,
            Orientation {
                base,
                spin: self.spin,
            },
        );
        if self.selected == Kind::Oak {
            let mut config = self
                .sampled
                .or_else(|| kind.definition().default_tree_config())
                .ok_or("树木配置无效")?;
            config.yaw_deg = (config.yaw_deg.rem_euclid(360) + self.spin as i32 * 90) % 360;
            install.orientation = Orientation::default();
            install.config = PartConfig::Tree(config);
        }
        Ok(install)
    }

    pub fn aim(
        &self,
        catalog: &Catalog,
        state: &SpatialSnapshot,
        hit: HitTarget,
        removing: bool,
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
                    (!removing).then_some("左键吸取    F 切换拆除")
                };
                guidance.frames.push(part.extent());
                if removing {
                    guidance.intent = PartIntent::Remove;
                }
                (name, blocked)
            }
            HitTarget::Voxel { cell, normal } => {
                if removing {
                    return Err("请瞄准要拆除的部件");
                }
                let (_, base) = brush::mounting_face(normal).ok_or("请瞄准体素表面")?;
                let target = cell.checked_add(normal).ok_or("超出操作范围")?;
                let install = self.placement(catalog, target, base)?.supported_by(cell);
                let tree = self.selected == Kind::Oak;
                let model = install.resolve().map_err(|_| "超出操作范围")?;
                let boxes: Vec<_> = model.occupancy().collect();
                guidance.conflicts = state.placement_conflicts(&boxes);
                guidance.geometric_conflict = state.blocked_part(&model);
                if tree {
                    guidance
                        .unsupported
                        .extend(forest::missing_support(&state.voxels, boxes[0]));
                }
                // The accepted scan replaces only an exact duplicate cursor, never a competing placement.
                if !guidance.geometric_conflict
                    && guidance.conflicts.occupied.is_empty()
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
                let blocked = if guidance.geometric_conflict {
                    Some("实体穿入")
                } else if !guidance.conflicts.occupied.is_empty() {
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
        let hint = blocked.unwrap_or(if removing {
            "右键单击拆除整件"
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
