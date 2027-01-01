use super::{
    Action, IVec3, Orientation, RenderScene, SpatialSnapshot, Spin, brush, forest,
    overlay::Guidance,
};
use crate::{
    logic::{StructureCommand, pick::HitTarget},
    part::{PartConfig, PartId, PartInstance, PartType, Placement, TreeConfig},
};
use isleward::scenes::fittings::{
    beacon, cargo, console, helm, locker, rotor, rotor_dial, rotor_preview, seat, workbench,
};
use isleward_render::{MeshLod, PartIntent};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Kind {
    #[default]
    Cargo,
    Beacon,
    Oak,
    Rotor,
    Helm,
    Console,
    Seat,
    Locker,
    Workbench,
}

impl Kind {
    pub const ALL: [Self; 9] = [
        Self::Cargo,
        Self::Beacon,
        Self::Oak,
        Self::Rotor,
        Self::Helm,
        Self::Console,
        Self::Seat,
        Self::Locker,
        Self::Workbench,
    ];

    fn native(self) -> PartType {
        PartType::native(match self {
            Self::Cargo => PartId::Cargo,
            Self::Beacon => PartId::Beacon,
            Self::Oak => PartId::Oak,
            Self::Rotor => PartId::Rotor,
            Self::Helm => PartId::Helm,
            Self::Console => PartId::Console,
            Self::Seat => PartId::Seat,
            Self::Locker => PartId::Locker,
            Self::Workbench => PartId::Workbench,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cargo => "货箱",
            Self::Beacon => "航标",
            Self::Oak => "橡树",
            Self::Rotor => "旋转轴",
            Self::Helm => "驾驶台",
            Self::Console => "侧控台",
            Self::Seat => "座椅",
            Self::Locker => "储物柜",
            Self::Workbench => "工作台",
        }
    }

    pub fn details(self) -> (&'static str, Option<&'static str>) {
        match self {
            Self::Cargo => ("7 × 5 × 5 格", Some("贴面放置")),
            Self::Beacon => ("5 × 5 × 12 格", Some("贴面放置")),
            Self::Oak => ("仅限平整草地", None),
            Self::Rotor => ("4 × 4 × 2 格", Some("内置马达")),
            Self::Helm => ("8 × 10 × 10 格", Some("贴面放置")),
            Self::Console => ("4 × 13 × 10 格", Some("贴面放置")),
            Self::Seat => ("5 × 7 × 10 格", Some("贴面放置")),
            Self::Locker => ("4 × 5 × 14 格", Some("贴面放置")),
            Self::Workbench => ("5 × 11 × 14 格", Some("贴面放置")),
        }
    }

    pub fn description(self) -> String {
        match self.details() {
            (size, Some(note)) => format!("{size}   {note}"),
            (note, None) => note.to_owned(),
        }
    }
}

pub(super) struct Catalog {
    kinds: [PartType; Kind::ALL.len()],
}

impl Catalog {
    pub fn native() -> Self {
        Self {
            kinds: Kind::ALL.map(Kind::native),
        }
    }

    pub fn meshes(&self, scene: &mut RenderScene) -> Result<(), String> {
        for (kind, mesh) in [(Kind::Cargo, cargo()), (Kind::Beacon, beacon())] {
            scene.register_mesh(&self.kinds[kind as usize], &mesh.vertices, &mesh.indices)?;
        }
        for (kind, [detail, far]) in [
            (Kind::Helm, helm()),
            (Kind::Console, console()),
            (Kind::Seat, seat()),
            (Kind::Locker, locker()),
            (Kind::Workbench, workbench()),
        ] {
            scene.register_mesh_lods(
                &self.kinds[kind as usize],
                &detail.vertices,
                &detail.indices,
                &[MeshLod {
                    below_pixels: 54.,
                    vertices: &far.vertices,
                    indices: &far.indices,
                }],
            )?;
        }
        let seat = rotor();
        let dial = rotor_dial();
        let preview = rotor_preview(&seat, &dial);
        scene.register_rotor(
            &self.kinds[Kind::Rotor as usize],
            (&seat.vertices, &seat.indices),
            (&preview.vertices, &preview.indices),
            (&dial.vertices, &dial.indices),
        )?;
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
                } else if removing && state.rotor(key).is_some_and(|r| r.has_direct_mounts) {
                    Some("请先拆除直接安装在转盘上的部件")
                } else {
                    (!removing).then_some("左键吸取    F 切换拆除")
                };
                guidance.frames.push(part.extent());
                if removing {
                    guidance.intent = if blocked.is_some() {
                        PartIntent::Blocked
                    } else {
                        PartIntent::Remove
                    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logic::{LogicWorld, Pose};
    use glam::DVec3;
    use voxel::{Face, Symbol, VoxelModel};

    #[test]
    fn rotor_follows_every_mounting_face_and_spin() {
        let catalog = Catalog::native();
        let mut tool = PartTool::default().for_kind(Kind::Rotor);
        let cell = IVec3::new(-31, 7, -5);
        for base in Face::ALL {
            for spin in Spin::ALL {
                tool.spin = spin;
                let orientation = Orientation { base, spin };
                let [x, y, z] = orientation
                    .axes()
                    .map(|v| IVec3::from_array(v.map(i32::from)));
                let target = cell + z;
                let placement = tool
                    .placement(&catalog, target, base)
                    .unwrap()
                    .supported_by(cell);
                let model = placement.resolve().unwrap();
                assert_eq!(model.kind().name(), "workshop:part/rotor");
                assert_eq!(model.orientation(), orientation);
                let mut collision = model.collision();
                let seat = collision.next().unwrap();
                assert!(collision.next().is_none());
                assert_eq!(
                    seat.max - seat.min,
                    (4 * x.abs() + 4 * y.abs() + z.abs()).as_dvec3() / 8.
                );
                for i in -1..=2 {
                    for j in -1..=2 {
                        let foot = target + i * x + j * y;
                        assert!(model.occupancy().any(|b| b.contains(foot)));
                        assert!(model.extent().contains(foot + z));
                        assert!(!model.extent().contains(foot + 2 * z));
                        let center = (foot.as_dvec3() + DVec3::splat(0.5)) / 8.;
                        assert!(seat.min.cmplt(center).all() && center.cmplt(seat.max).all());
                    }
                }
            }
        }
    }

    #[test]
    fn rotor_can_be_placed_sampled_and_dismantled_from_the_fixed_seat() {
        let catalog = Catalog::native();
        let mut tool = PartTool::default().for_kind(Kind::Rotor);
        tool.spin = Spin::Deg270;
        let mut world = LogicWorld::default();
        let mut deck = VoxelModel::empty();
        let mut edit = deck.begin_edit();
        let cell = IVec3::ZERO;
        edit.set(cell, Symbol::cube(7)).unwrap();
        edit.publish();
        let id = world.spawn(deck, Pose::IDENTITY).unwrap();
        world.enable_island(id, cell, DVec3::ZERO).unwrap();
        let hit = HitTarget::Voxel {
            cell,
            normal: IVec3::Z,
        };
        let aim = tool
            .aim(&catalog, &world.snapshot(id).unwrap(), hit, false)
            .unwrap();
        let place = aim.command.unwrap();
        assert!(aim.guidance.label.unwrap().contains(Kind::Rotor.name()));
        assert_eq!(place.install[0].support, Some(cell));
        assert_eq!(place.install[0].target, cell + IVec3::Z);
        let commit = |world: &mut LogicWorld, order: StructureCommand| {
            let end = world.next_tick() + order.action.duration() + 1;
            let report = world.step_commands([order.into()]).unwrap();
            assert!(report.accepted[0].is_ok(), "{:?}", report.accepted);
            world.advance_before(end).unwrap();
        };
        commit(&mut world, place);
        let snapshot = world.snapshot(id).unwrap();
        let key = snapshot.parts.occupant(cell + IVec3::Z).unwrap();
        let mut sample = PartTool::default();
        assert!(sample.sample(&catalog, snapshot.parts.get(key).unwrap()));
        assert_eq!(sample.selected, Kind::Rotor);
        assert_eq!(sample.spin, tool.spin);
        let remove = sample
            .aim(&catalog, &snapshot, HitTarget::Part(key), true)
            .unwrap()
            .command
            .unwrap();
        assert_eq!(remove.action, Action::Dismantle);
        assert_eq!(remove.remove, [key]);
        commit(&mut world, remove);
        assert!(world.snapshot(id).unwrap().parts.is_empty());
    }
}
