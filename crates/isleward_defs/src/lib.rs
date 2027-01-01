use glam::IVec3;
use isleward_flora::TreeConfig;

pub mod material;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum PartId {
    Oak,
    Cargo,
    Beacon,
    Rotor,
    Helm,
    Console,
    Seat,
    Locker,
    Workbench,
}

impl PartId {
    pub const fn name(self) -> &'static str {
        PARTS[self as usize].name
    }
}

#[derive(Clone, Copy)]
pub struct PartSpec {
    pub id: PartId,
    name: &'static str,
    pub initial_health: Option<u32>,
    pub mass_kg: f64,
    pub shape: Shape,
}

#[derive(Clone, Copy)]
pub enum Shape {
    Tree(TreeConfig),
    Rotor,
    SolidCells {
        size: IVec3,
        grip: IVec3,
        boxes: &'static [(IVec3, IVec3)],
    },
}

pub const ROTOR_WIDTH: i32 = 4;
pub const PARTS: [PartSpec; 9] = checked_table([
    PartSpec {
        id: PartId::Oak,
        name: "isleward:part/OakTree",
        initial_health: Some(100),
        mass_kg: 480.,
        shape: Shape::Tree(TreeConfig {
            seed: 73,
            height_mm: 5400,
            crown_width_mm: 4800,
            trunk_diameter_mm: 460,
            yaw_deg: 12,
            foliage: [0x85, 0xba, 0x4b],
            bark: [0x94, 0x58, 0x36],
        }),
    },
    PartSpec {
        id: PartId::Cargo,
        name: "workshop:part/cargo",
        initial_health: None,
        mass_kg: 40.,
        shape: Shape::SolidCells {
            size: IVec3::new(7, 5, 5),
            grip: IVec3::new(3, 2, 0),
            boxes: &[(IVec3::ZERO, IVec3::new(7, 5, 5))],
        },
    },
    PartSpec {
        id: PartId::Beacon,
        name: "workshop:part/beacon",
        initial_health: None,
        mass_kg: 24.,
        shape: Shape::SolidCells {
            size: IVec3::new(5, 5, 12),
            grip: IVec3::new(2, 2, 0),
            boxes: &[
                (IVec3::ZERO, IVec3::new(5, 5, 2)),
                (IVec3::new(2, 2, 2), IVec3::new(3, 3, 8)),
                (IVec3::new(1, 1, 8), IVec3::new(4, 4, 12)),
            ],
        },
    },
    PartSpec {
        id: PartId::Rotor,
        name: "workshop:part/rotor",
        initial_health: None,
        mass_kg: 24.,
        shape: Shape::Rotor,
    },
    PartSpec {
        id: PartId::Helm,
        name: "isleward:part/helm",
        initial_health: None,
        mass_kg: 96.,
        shape: Shape::SolidCells {
            size: IVec3::new(8, 10, 10),
            grip: IVec3::new(5, 5, 0),
            boxes: &[
                (IVec3::new(3, 1, 0), IVec3::new(8, 9, 6)),
                (IVec3::new(1, 0, 6), IVec3::new(8, 10, 10)),
                (IVec3::new(0, 2, 6), IVec3::new(1, 8, 10)),
            ],
        },
    },
    PartSpec {
        id: PartId::Console,
        name: "isleward:part/console",
        initial_health: None,
        mass_kg: 54.,
        shape: Shape::SolidCells {
            size: IVec3::new(4, 13, 10),
            grip: IVec3::new(2, 6, 0),
            boxes: &[
                (IVec3::new(1, 0, 0), IVec3::new(4, 13, 6)),
                (IVec3::new(0, 0, 6), IVec3::new(4, 13, 8)),
                (IVec3::new(0, 4, 8), IVec3::new(4, 9, 10)),
            ],
        },
    },
    PartSpec {
        id: PartId::Seat,
        name: "isleward:part/seat",
        initial_health: None,
        mass_kg: 22.,
        shape: Shape::SolidCells {
            size: IVec3::new(5, 7, 10),
            grip: IVec3::new(2, 3, 0),
            boxes: &[
                (IVec3::new(1, 1, 0), IVec3::new(5, 6, 3)),
                (IVec3::new(0, 0, 3), IVec3::new(5, 7, 5)),
                (IVec3::new(3, 0, 5), IVec3::new(5, 7, 10)),
                (IVec3::new(0, 0, 5), IVec3::new(3, 1, 6)),
                (IVec3::new(0, 6, 5), IVec3::new(3, 7, 6)),
            ],
        },
    },
    PartSpec {
        id: PartId::Locker,
        name: "isleward:part/locker",
        initial_health: None,
        mass_kg: 42.,
        shape: Shape::SolidCells {
            size: IVec3::new(4, 5, 14),
            grip: IVec3::new(2, 2, 0),
            boxes: &[(IVec3::ZERO, IVec3::new(4, 5, 14))],
        },
    },
    PartSpec {
        id: PartId::Workbench,
        name: "isleward:part/workbench",
        initial_health: None,
        mass_kg: 76.,
        shape: Shape::SolidCells {
            size: IVec3::new(5, 11, 14),
            grip: IVec3::new(3, 5, 0),
            boxes: &[
                (IVec3::new(1, 0, 0), IVec3::new(5, 11, 6)),
                (IVec3::new(0, 0, 6), IVec3::new(5, 11, 7)),
                (IVec3::new(3, 0, 7), IVec3::new(5, 11, 14)),
            ],
        },
    },
]);

const fn inside(min: IVec3, max: IVec3, size: IVec3) -> bool {
    let mut axis = 0;
    while axis < 3 {
        let lo = min.to_array()[axis];
        let hi = max.to_array()[axis];
        if lo < 0 || lo >= hi || hi > size.to_array()[axis] {
            return false;
        }
        axis += 1;
    }
    true
}

const fn checked_table<const N: usize>(specs: [PartSpec; N]) -> [PartSpec; N] {
    let mut table = specs;
    let mut seen = [false; N];
    let mut i = 0;
    while i < N {
        let spec = specs[i];
        let slot = spec.id as usize;
        assert!(slot < N && !seen[slot], "invalid or duplicate part slot");
        assert!(valid_name(spec.name), "invalid part name");
        assert!(spec.mass_kg > 0. && spec.mass_kg.is_finite());
        assert!(!matches!(spec.initial_health, Some(0)), "invalid health");
        let mut prev = 0;
        while prev < i {
            assert!(
                !matches_name(spec.name.as_bytes(), specs[prev].name.as_bytes()),
                "duplicate part name"
            );
            prev += 1;
        }
        match spec.shape {
            Shape::Tree(config) => assert!(config.validate().is_ok()),
            Shape::Rotor => assert!(matches!(spec.id, PartId::Rotor)),
            Shape::SolidCells { size, grip, boxes } => {
                assert!(inside(grip, size, size) && !boxes.is_empty());
                let mut j = 0;
                while j < boxes.len() {
                    let (lo, hi) = boxes[j];
                    assert!(inside(lo, hi, size));
                    j += 1;
                }
            }
        }
        table[slot] = spec;
        seen[slot] = true;
        i += 1;
    }
    table
}

pub const fn valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    let mut namespace = true;
    let mut empty = true;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b':' if namespace && !empty => {
                namespace = false;
                empty = true;
            }
            b'/' if !namespace && !empty => empty = true,
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-' => empty = false,
            _ => return false,
        }
        i += 1;
    }
    !namespace && !empty
}

const fn matches_name(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarations_can_move_without_renaming_or_rebinding_parts() {
        const PERMUTED: [PartSpec; PARTS.len()] = checked_table([
            PARTS[2], PARTS[3], PARTS[0], PARTS[1], PARTS[8], PARTS[7], PARTS[6], PARTS[4],
            PARTS[5],
        ]);
        for (id, name) in [
            (PartId::Oak, "isleward:part/OakTree"),
            (PartId::Cargo, "workshop:part/cargo"),
            (PartId::Beacon, "workshop:part/beacon"),
            (PartId::Rotor, "workshop:part/rotor"),
            (PartId::Helm, "isleward:part/helm"),
            (PartId::Console, "isleward:part/console"),
            (PartId::Seat, "isleward:part/seat"),
            (PartId::Locker, "isleward:part/locker"),
            (PartId::Workbench, "isleward:part/workbench"),
        ] {
            let spec = PERMUTED[id as usize];
            assert_eq!((spec.id, spec.name), (id, name));
            assert_eq!(id.name(), name);
        }
    }

    #[test]
    fn rejects_ambiguous_or_incomplete_names() {
        for name in [
            "", "oak", ":oak", "a:b:c", "a/b:c", "a:", "a:/b", "a:b/", "a:b//c", "a:../c", "a:b c",
        ] {
            assert!(!valid_name(name), "{name}");
        }
    }
}
