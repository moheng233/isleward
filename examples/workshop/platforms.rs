use super::{
    Action, Camera, DVec3, IVec3, LogicWorld, Pose, SpatialId, StructureCommand, tree, yard,
};
use crate::part::{PartId, PartType};
use isleward::scenes::forest;
use voxel::{Symbol, VoxelModel};

mod camp;
mod drive;
mod harbor;
mod hull;
mod ship;
#[cfg(test)]
mod tests;

pub(super) use harbor::PINS as DOCK_PINS;

type Block<'a> = dyn FnMut([i32; 3], [i32; 3], u8) + 'a;

#[derive(Clone, Copy)]
pub(super) struct Site {
    pub name: &'static str,
    pub task: &'static str,
    pub origin: IVec3,
    pub size: [i32; 2],
    pub forward: IVec3,
    pub pad: IVec3,
    aim: DVec3,
    accent: u8,
    build: fn(&mut Block<'_>),
}

pub(super) const HOME: usize = 0;
pub(super) const DOCK: usize = 1;
const CARGO: usize = 2;
pub(super) const DRIVE: usize = 3;
pub(super) const FREE: usize = 4;
pub(super) const CAMP: usize = 5;

pub(super) const SITES: [Site; 6] = [
    Site {
        name: "建造工坊",
        task: "按 B 建造，左键吸取样本，右键拖出一面墙",
        origin: IVec3::ZERO,
        size: [60, 48],
        pad: IVec3::new(0, -32, 0),
        forward: IVec3::Y,
        aim: hull::SHOP_AIM,
        accent: 30,
        build: hull::shop,
    },
    Site {
        name: "结构船坞",
        task: "按 B 再按 F，右键依次拆掉两枚黄色吊销",
        origin: IVec3::new(-94, 103, 7),
        size: [72, 44],
        pad: IVec3::new(216, -96, 0),
        forward: IVec3::NEG_X,
        aim: harbor::DOCK_AIM,
        accent: 24,
        build: harbor::dock,
    },
    Site {
        name: "装卸港",
        task: "按 Q，按住右键只抓底箱，向左搬到黄线",
        origin: IVec3::new(90, 112, -4),
        size: [64, 48],
        pad: IVec3::new(-192, -128, 0),
        forward: IVec3::X,
        aim: harbor::CARGO_AIM,
        accent: 26,
        build: harbor::cargo,
    },
    Site {
        name: "动力试场",
        task: "对准转轴按 E，比较青色和黄色两台轴的负载",
        origin: IVec3::new(121, -53, 4),
        size: [56, 56],
        pad: IVec3::new(-152, 144, 0),
        forward: IVec3::X,
        aim: drive::AIM,
        accent: 25,
        build: drive::machinery,
    },
    Site {
        name: "自由建造台",
        task: "按 B，按住 Tab 选择材料和部件，自由搭建",
        origin: IVec3::new(0, -126, -6),
        size: [88, 64],
        pad: IVec3::new(0, 208, 0),
        forward: IVec3::NEG_Y,
        aim: hull::FREE_AIM,
        accent: 27,
        build: hull::free,
    },
    Site {
        name: "林间营地",
        task: "沿栈道进入林间，对准草地或树木按 T 种植或移除",
        origin: IVec3::new(-121, -54, 1),
        size: [80, 68],
        pad: IVec3::new(232, 88, 12),
        forward: IVec3::NEG_X,
        aim: DVec3::new(17., 11., 1.8),
        accent: 29,
        build: camp::boardwalk,
    },
];

pub(super) type Gates = [SpatialId; SITES.len()];

pub(super) fn dock_hint(dock: &super::SpatialSnapshot, removing: bool) -> &'static str {
    match DOCK_PINS.map(|cell| dock.voxels.symbol_at(cell).is_air()) {
        [false, false] if removing => "对准黄色吊销，单击右键拆除",
        [false, false] => SITES[DOCK].task,
        [true, true] => "两枚吊销已拆，按 Q 试着搬动货台",
        _ => "观察货台的支撑，再拆掉另一枚吊销",
    }
}

impl Site {
    fn local_feet(self) -> DVec3 {
        self.pad.as_dvec3() / 8.
    }

    pub fn feet(self) -> DVec3 {
        self.origin.as_dvec3() + self.local_feet()
    }

    pub fn ring(self) -> DVec3 {
        self.feet() + (DVec3::Z * 19. - self.forward.as_dvec3() * 11.5) / 8.
    }

    pub fn arrive(self, camera: &mut Camera, eye: DVec3) {
        camera.position = eye;
        camera.look_at(self.origin.as_dvec3() + self.aim);
    }

    fn model(self, index: usize) -> VoxelModel {
        let mut model = if index == CAMP {
            yard::forest()
        } else {
            VoxelModel::empty()
        };
        let mut edit = model.begin_edit();
        let mut block = |lo, hi, material| {
            edit.fill(
                IVec3::from_array(lo),
                IVec3::from_array(hi),
                Symbol::cube(material),
            )
            .expect("valid platform material");
        };
        if index != CAMP {
            hull::deck(&mut block, self.size[0], self.size[1], self.accent);
        }
        (self.build)(&mut block);
        hull::gate(&mut block, self.pad, self.forward);
        edit.publish();
        match index {
            HOME => hull::samples(&mut model),
            FREE => hull::free_samples(&mut model),
            _ => (),
        }
        model
    }
}

pub(super) fn load() -> Result<tree::Planted, String> {
    let mut scene = populate()?;
    scene.world.spawn_player(SITES[HOME].feet())?;
    scene.world.step([])?;
    Ok(scene)
}

pub(super) fn shipyard() -> Result<tree::Planted, String> {
    let mut scene = populate()?;
    let berth = SITES[DOCK].origin.as_dvec3();
    let pose = Pose {
        translation: berth + DVec3::Z * 0.001,
        ..Pose::IDENTITY
    };
    scene
        .world
        .spawn_rigid(ship::jianyun(), pose, DVec3::ZERO)?;
    scene.world.spawn_player(berth - 16. * DVec3::X)?;
    scene.world.step([])?;
    scene.initial_focus = Some(berth + DVec3::new(-6.5, 0., 3.1));
    Ok(scene)
}

fn populate() -> Result<tree::Planted, String> {
    let mut world = LogicWorld::default();
    let kind = PartType::native(PartId::Oak);
    let mut ids = Vec::with_capacity(SITES.len());
    let mut requests = Vec::new();
    for (index, site) in SITES.into_iter().enumerate() {
        let model = site.model(index);
        let pose = Pose {
            translation: site.origin.as_dvec3(),
            ..Pose::IDENTITY
        };
        let id = world.spawn(model, pose)?;
        ids.push(id);
        match index {
            DOCK => requests.push(harbor::dock_load(id)),
            CAMP => requests.push(StructureCommand {
                target: id,
                action: Action::Place,
                voxels: vec![],
                remove: vec![],
                install: forest::island(
                    &kind,
                    &world.snapshot(id).ok_or("missing forest island")?.voxels,
                )?,
            }),
            _ => (),
        }
    }
    let gates: Gates = ids.try_into().expect("one gate per platform");
    forest::settle_all(&mut world, requests)?;
    for (id, site) in gates.into_iter().zip(SITES) {
        world.enable_island(id, IVec3::NEG_Z, DVec3::ZERO)?;
        world.register_workshop_gate(id, site.local_feet())?;
    }
    drive::start(&mut world, gates[DRIVE])?;
    harbor::stack(&mut world, SITES[CARGO].origin.as_dvec3())?;
    Ok(tree::Planted {
        world,
        id: gates[HOME],
        trees: tree::Oaks {
            kind,
            close_up: None,
        },
        gates: Some(gates),
        initial_focus: None,
    })
}
