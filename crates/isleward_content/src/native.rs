use isleward_compiler::{
    ConfigType, ExportSpec, MechanismSpec, ParameterSpec, ParameterType, Side,
};

const fn value(name: &'static str, ty: ConfigType) -> ParameterSpec {
    ParameterSpec {
        name,
        ty: ParameterType::Value(ty),
    }
}

const GEOMETRY: ParameterSpec = ParameterSpec {
    name: "geometry",
    ty: ParameterType::Export {
        ty: "TreeGeometry",
        mechanism: Some("TreeShape"),
    },
};

pub const MECHANISMS: &[MechanismSpec] = &[
    MechanismSpec {
        name: "TreeShape",
        side: Side::Logic,
        parameters: &[
            value("seed", ConfigType::UInt),
            value("height", ConfigType::Length),
            value("crownWidth", ConfigType::Length),
            value("trunkDiameter", ConfigType::Length),
            value("yaw", ConfigType::Angle),
        ],
        exports: &[ExportSpec {
            name: "geometry",
            ty: "TreeGeometry",
            project_to_render: true,
        }],
        provides: &["TreeShape"],
        requires: &[],
        requests: &[],
    },
    MechanismSpec {
        name: "TreeCollision",
        side: Side::Logic,
        parameters: &[GEOMETRY],
        exports: &[],
        provides: &["PartSpace"],
        requires: &["TreeShape"],
        requests: &[],
    },
    MechanismSpec {
        name: "TreeRendering",
        side: Side::Render,
        parameters: &[
            GEOMETRY,
            value("foliageColor", ConfigType::Color),
            value("barkColor", ConfigType::Color),
        ],
        exports: &[],
        provides: &["PartMesh"],
        requires: &[],
        requests: &[],
    },
];
