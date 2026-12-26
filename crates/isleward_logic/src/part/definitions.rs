use super::{CellBox, MeterBox, PartDefinition, PartId};
use glam::{DVec3, IVec3};
use isleward_defs::{PARTS, ROTOR_WIDTH, Shape};
use isleward_physics::CELL;
use std::sync::LazyLock;

#[derive(Debug)]
struct Definition {
    index: usize,
    name: &'static str,
    initial_health: Option<u32>,
    mass_kg: f64,
    data: PartDefinition,
}

#[derive(Clone, Copy, Debug)]
pub struct PartType(&'static Definition);

impl PartType {
    pub fn native(id: PartId) -> Self {
        Self(&PartDefinitions::native().entries[id as usize])
    }

    pub fn index(self) -> usize {
        self.0.index
    }

    pub fn same_definition(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }

    pub fn is_rotor(self) -> bool {
        self.index() == PartId::Rotor as usize && self.same_definition(&Self::native(PartId::Rotor))
    }

    pub fn name(self) -> &'static str {
        self.0.name
    }

    pub fn initial_health(self) -> Option<u32> {
        self.0.initial_health
    }

    pub fn mass_kg(self) -> f64 {
        self.0.mass_kg
    }

    pub fn definition(self) -> &'static PartDefinition {
        &self.0.data
    }
}

pub struct PartDefinitions {
    entries: Box<[Definition]>,
}

impl PartDefinitions {
    pub fn native() -> &'static Self {
        static DEFINITIONS: LazyLock<PartDefinitions> = LazyLock::new(|| {
            let entries = PARTS.map(|spec| Definition {
                index: spec.id as usize,
                name: spec.id.name(),
                initial_health: spec.initial_health,
                mass_kg: spec.mass_kg,
                data: geometry(spec.shape).expect("invalid built-in part geometry"),
            });
            PartDefinitions {
                entries: Box::new(entries),
            }
        });
        &DEFINITIONS
    }

    pub fn get(&'static self, name: &str) -> Option<PartType> {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .map(PartType)
    }

    pub(super) fn contains(&self, kind: PartType) -> bool {
        self.entries
            .get(kind.index())
            .is_some_and(|def| std::ptr::eq(def, kind.0))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn fixture<const N: usize>(
        specs: [(&'static str, PartDefinition); N],
    ) -> Result<Self, String> {
        let mut entries = Vec::with_capacity(N);
        for (index, (name, data)) in specs.into_iter().enumerate() {
            if !isleward_defs::valid_name(name) {
                return Err(format!("invalid part name: {name}"));
            }
            if entries.iter().any(|e: &Definition| e.name == name) {
                return Err(format!("duplicate part definition: {name}"));
            }
            entries.push(Definition {
                index,
                name,
                initial_health: None,
                mass_kg: 1.,
                data,
            });
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
        })
    }
}

fn geometry(shape: Shape) -> Result<PartDefinition, String> {
    match shape {
        Shape::Tree(config) => PartDefinition::tree(config),
        Shape::Rotor => {
            let size = IVec3::new(ROTOR_WIDTH, ROTOR_WIDTH, 2);
            let grip = (ROTOR_WIDTH / 2 - 1) * (IVec3::X + IVec3::Y);
            PartDefinition::new(
                size,
                grip,
                vec![CellBox {
                    min: IVec3::ZERO,
                    max: size,
                }],
                vec![MeterBox {
                    min: DVec3::ZERO,
                    max: (size - IVec3::Z).as_dvec3() * CELL,
                }],
                None,
            )
        }
        Shape::SolidCells { size, grip, boxes } => {
            let cells = boxes
                .iter()
                .map(|&(min, max)| CellBox { min, max })
                .collect();
            let collision = boxes
                .iter()
                .map(|&(min, max)| MeterBox {
                    min: min.as_dvec3() / 8.,
                    max: max.as_dvec3() / 8.,
                })
                .collect();
            PartDefinition::new(size, grip, cells, collision, None)
        }
    }
}
