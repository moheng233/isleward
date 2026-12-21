use super::*;
use ConfigValue::*;
use glam::{DVec3, IVec3};
use isleward_compiler::compile_sources;
use isleward_logic::{
    logic::{EditCommand, LogicWorld, Outcome, Pose, StructureCommand, pick::HitTarget},
    part::{PartConfig, PartId, PartType, Placement},
    placement::{Action, Change},
};
use std::sync::Arc;
use voxel::{Orientation, Symbol, VoxelModel};

const OAK: &str = include_str!("../../../content/isleward/world/oak.isl");

fn vanilla() -> Package {
    Package::load(
        "isleward",
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../content/isleward/world"),
    )
    .unwrap()
}

#[test]
fn original_definition_drives_instances_without_mutating_the_defaults() {
    let package = vanilla();
    let oak = package.tree("OakTree").unwrap();
    assert_eq!(oak.id(), "isleward:part/OakTree");
    let defaults = oak.configure(&[]).unwrap();
    assert_eq!(
        defaults,
        TreeConfig {
            seed: 73,
            height_mm: 5400,
            crown_width_mm: 4800,
            trunk_diameter_mm: 460,
            yaw_deg: 12,
            foliage: [0x85, 0xba, 0x4b],
            bark: [0x94, 0x58, 0x36],
        }
    );
    let color = oak
        .configure(&[("foliage", Color([255, 0, 9])), ("bark", Color([51; 3]))])
        .unwrap();
    let base = defaults.shape().unwrap();
    assert_eq!(base, color.shape().unwrap());
    let variant = oak
        .configure(&[("seed", UInt(198))])
        .unwrap()
        .shape()
        .unwrap();
    assert_ne!(base.stems, variant.stems);
    assert_ne!(base.crowns, variant.crowns);
    assert_eq!(defaults, oak.configure(&[]).unwrap());
    for bad in [
        vec![("height", UInt(5))],
        vec![("seed", UInt(1)), ("seed", UInt(2))],
        vec![("missing", UInt(0))],
        vec![("height", Length(0))],
        vec![("crownWidth", Length(1100))],
    ] {
        assert!(oak.configure(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn renamed_fields_literal_bindings_and_exports_use_the_compiled_plan() {
    let source = OAK
        .replace("OakTree", "Pear")
        .replace("config height:", "config size:")
        .replace("height: height", "height: size")
        .replace("seed: seed", "seed: 17");
    let compiled = compile_sources(
        &[
            (
                "lib.isl",
                r#"export { Pear as Fruit, Pear as FruitAlias } from "./pear";"#,
            ),
            ("pear.isl", &source),
        ],
        native::MECHANISMS,
    )
    .unwrap();
    let package = Package::link("orchard", &compiled).unwrap();
    let pear = package.tree("Fruit").unwrap();
    assert!(std::ptr::eq(pear, package.tree("FruitAlias").unwrap()));
    assert_eq!(pear.id(), "orchard:part/Pear");
    let params = pear
        .configure(&[("size", Length(6100)), ("seed", UInt(192))])
        .unwrap();
    assert_eq!((params.height_mm, params.seed), (6100, 17));
    assert!(pear.configure(&[("height", Length(6100))]).is_err());
}

#[test]
fn no_partial_blueprint_for_invalid_defaults_missing_space_or_private_render_input() {
    for (bad, message) in [
        (OAK.replace("5.4m", "1200mm"), "height"),
        (
            OAK.replace("use TreeCollision(geometry: tree.geometry);", ""),
            "TreeCollision",
        ),
    ] {
        let compiled = compile_sources(&[("lib.isl", &bad)], native::MECHANISMS).unwrap();
        let err = Package::link("test", &compiled).err().unwrap();
        assert!(err.contains(message), "{err}");
    }
    let private = OAK.replace("@project config foliage", "config foliage");
    let error = compile_sources(&[("lib.isl", &private)], native::MECHANISMS).unwrap_err();
    assert!(error.message.contains("project"), "{error}");
}

#[test]
fn installed_variants_share_identity_of_definition_but_not_space_or_picking() {
    let package = vanilla();
    let tree = package.tree("OakTree").unwrap();
    let mut world = LogicWorld::default();
    let kind = PartType::native(PartId::Oak);
    assert_eq!(kind.name(), tree.id());
    assert_eq!(
        kind.definition().default_tree_config(),
        Some(tree.configure(&[]).unwrap())
    );
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let old = world.snapshot(id).unwrap();
    let cfg = tree
        .configure(&[
            ("height", Length(8000)),
            ("seed", UInt(198)),
            ("crownWidth", Length(5600)),
        ])
        .unwrap();
    let root = IVec3::new(-32, -64, 5);
    let other = root + IVec3::X * 75;
    let recolored = other + IVec3::X * 75;
    let colors = tree
        .configure(&[("bark", Color([60; 3])), ("foliage", Color([185, 42, 89]))])
        .unwrap();
    let command = StructureCommand {
        target: id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![
            Placement::new(kind, other, Orientation::default()),
            Placement {
                config: PartConfig::Tree(cfg),
                ..Placement::new(kind, root, Orientation::default())
            },
            Placement {
                config: PartConfig::Tree(colors),
                ..Placement::new(kind, recolored, Orientation::default())
            },
        ],
    };
    let receipt = world.step_commands([command.into()]).unwrap();
    let tx = receipt.accepted[0].as_ref().unwrap().transaction.unwrap();
    let pending = world.snapshot(id).unwrap();
    assert!(pending.parts.is_empty() && pending.reserved(root));
    world
        .advance_before(receipt.tick + Action::Place.duration())
        .unwrap();
    assert_eq!(
        world.step([]).unwrap().outcomes,
        [Outcome::Committed(tx, 1)]
    );
    let state = world.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&state.voxels, &old.voxels));
    let at = |cell| {
        state
            .parts
            .get(state.parts.occupant(cell).unwrap())
            .unwrap()
    };
    let (a, b) = (at(root), at(other));
    assert!(a.kind().same_definition(b.kind()));
    assert_ne!(a.key(), b.key());
    assert_eq!(a.tree_config(), Some(cfg));
    assert_eq!(b.tree_config(), Some(tree.configure(&[]).unwrap()));
    assert!(!std::ptr::eq(a.geometry(), b.geometry()));
    assert!(std::ptr::eq(at(recolored).geometry(), b.geometry()));
    assert_eq!(at(recolored).tree_config(), Some(colors));
    assert_eq!(a.extent().max.z, root.z + 64);
    let foot = (root.as_dvec3() + DVec3::splat(0.5)) / 8.;
    let hit = state.pick(foot - DVec3::Y * 2., DVec3::Y, 4.).unwrap();
    assert_eq!(hit.target, HitTarget::Part(a.key()));
    let top = cfg.shape().unwrap().crowns.last().unwrap().center;
    let crown = a.attachment().origin() + top / isleward_flora::CELL_MM;
    assert_eq!(state.parts.occupant(crown), Some(a.key()));
    let hole = IVec3::new(a.extent().min.x, a.extent().min.y, crown.z);
    assert!(a.extent().contains(hole) && state.parts.occupant(hole).is_none());
    let above = (crown.as_dvec3() + DVec3::splat(0.5)) / 8. + DVec3::Z * 4.;
    assert_eq!(
        state.pick(above, DVec3::NEG_Z, 6.).unwrap().target,
        HitTarget::Part(a.key())
    );
    let conflict = StructureCommand {
        target: id,
        action: Action::Place,
        remove: vec![b.key()],
        install: vec![],
        voxels: [hole, crown]
            .into_iter()
            .map(|cell| Change {
                cell,
                before: Symbol::AIR,
                after: Symbol::cube(31),
            })
            .collect(),
    };
    let rejected = world.step_commands([conflict.into()]).unwrap();
    assert_eq!(
        rejected.accepted[0].as_ref().err().map(String::as_str),
        Some("voxel overlaps a part")
    );
    let unchanged = world.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&unchanged.voxels, &old.voxels));
    assert!(Arc::ptr_eq(&unchanged.parts, &state.parts));
    assert!(!unchanged.reserved(hole) && !unchanged.reserved(crown));
    let allowed = world
        .step([EditCommand {
            target: id,
            action: Action::Place,
            material: Symbol::cube(31),
            cells: vec![hole, crown],
        }])
        .unwrap();
    assert_eq!(allowed.accepted, [Ok(1)]);
    world
        .advance_before(allowed.tick + Action::Place.duration() + 1)
        .unwrap();
    let updated = world.snapshot(id).unwrap();
    assert_eq!(updated.voxels.symbol_at(hole), Symbol::cube(31));
    assert_eq!(updated.voxels.symbol_at(crown), Symbol::AIR);
    assert_eq!(updated.parts.occupant(crown), Some(a.key()));
    assert_eq!(updated.parts.occupant(other), Some(b.key()));
    assert!(Arc::ptr_eq(&updated.parts, &state.parts));
}
