mod native;

#[cfg(test)]
mod tests;

pub use isleward_compiler::ConfigValue;
use isleward_compiler::{Binding, CompiledContent, CompiledDefinition, ConfigType};
pub use isleward_flora::TreeConfig;
use isleward_logic::{
    logic::LogicWorld,
    part::{PartDefinition, PartType},
};
use std::{collections::BTreeMap, path::Path};

pub struct Package {
    exports: BTreeMap<String, String>,
    trees: BTreeMap<String, TreeBlueprint>,
}

impl Package {
    pub fn load(namespace: &str, root: &Path) -> Result<Self, String> {
        let content =
            isleward_compiler::compile(root, native::MECHANISMS).map_err(|e| e.to_string())?;
        Self::link(namespace, &content)
    }

    fn link(namespace: &str, content: &CompiledContent) -> Result<Self, String> {
        if namespace.is_empty()
            || !namespace
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err(format!("invalid bundle namespace: {namespace}"));
        }
        let mut exports = BTreeMap::new();
        let mut trees = BTreeMap::new();
        let mut origins = BTreeMap::new();
        for (alias, definition) in content.definitions() {
            let id = format!("{namespace}:part/{}", definition.name);
            if let Some(previous) = origins.insert(id.clone(), definition) {
                if !std::ptr::eq(previous, definition) {
                    return Err(format!("duplicate part identity: {id}"));
                }
            } else {
                let blueprint =
                    TreeBlueprint::link(&id, definition).map_err(|e| format!("{id}: {e}"))?;
                trees.insert(id.clone(), blueprint);
            }
            exports.insert(alias.to_owned(), id);
        }
        Ok(Self { exports, trees })
    }

    pub fn tree(&self, export: &str) -> Result<&TreeBlueprint, String> {
        self.exports
            .get(export)
            .and_then(|id| self.trees.get(id))
            .ok_or_else(|| format!("unknown tree export: {export}"))
    }
}

#[derive(Clone, Copy)]
enum Input {
    Slot(usize),
    Literal(ConfigValue),
}

impl Input {
    fn read(self, values: &[ConfigValue]) -> ConfigValue {
        match self {
            Self::Slot(index) => values[index],
            Self::Literal(value) => value,
        }
    }
}

pub struct TreeBlueprint {
    id: String,
    fields: BTreeMap<String, usize>,
    defaults: Vec<ConfigValue>,
    inputs: [Input; 7],
}

impl TreeBlueprint {
    fn link(id: &str, definition: &CompiledDefinition) -> Result<Self, String> {
        let fields: BTreeMap<_, _> = definition.config.keys().cloned().zip(0..).collect();
        let defaults = definition.config.values().copied().collect();
        let find = |name: &str| {
            definition
                .uses
                .iter()
                .position(|u| u.mechanism == name)
                .ok_or_else(|| format!("missing native behavior: {name}"))
        };
        let shape = find("TreeShape")?;
        let space = find("TreeCollision")?;
        let render = find("TreeRendering")?;
        for index in [space, render] {
            if !matches!(definition.uses[index].arguments.get("geometry"),
                Some(Binding::Export {use_index, name}) if *use_index == shape && name == "geometry")
            {
                return Err("space and render must bind to the same tree geometry".into());
            }
        }
        let bind = |index: usize, name: &str| -> Result<Input, String> {
            match definition.uses[index].arguments.get(name) {
                Some(Binding::Config(key)) => Ok(Input::Slot(fields[key])),
                Some(Binding::Literal(v)) => Ok(Input::Literal(*v)),
                _ => Err(format!("expected value for {name}")),
            }
        };
        let inputs = [
            bind(shape, "seed")?,
            bind(shape, "height")?,
            bind(shape, "crownWidth")?,
            bind(shape, "trunkDiameter")?,
            bind(shape, "yaw")?,
            bind(render, "foliageColor")?,
            bind(render, "barkColor")?,
        ];
        let blueprint = Self {
            id: id.to_owned(),
            fields,
            defaults,
            inputs,
        };
        blueprint.configure(&[])?;
        Ok(blueprint)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn register(&self, world: &mut LogicWorld) -> Result<PartType, String> {
        world.register_part(&self.id, PartDefinition::tree(self.configure(&[])?)?)
    }

    pub fn fields(&self) -> impl Iterator<Item = (&str, ConfigType)> {
        self.fields
            .iter()
            .map(|(name, &i)| (name.as_str(), self.defaults[i].ty()))
    }

    pub fn configure(&self, overrides: &[(&str, ConfigValue)]) -> Result<TreeConfig, String> {
        use ConfigValue::*;
        let mut values = self.defaults.clone();
        for (i, &(key, value)) in overrides.iter().enumerate() {
            let slot = self
                .fields
                .get(key)
                .ok_or_else(|| format!("{}: unknown config {key}", self.id))?;
            if overrides[..i].iter().any(|(k, _)| *k == key) {
                return Err(format!("{}: duplicate override {key}", self.id));
            }
            if values[*slot].ty() != value.ty() {
                return Err(format!(
                    "{}: expected {:?} for {key}",
                    self.id,
                    values[*slot].ty()
                ));
            }
            values[*slot] = value;
        }
        let [
            UInt(seed),
            Length(height_mm),
            Length(crown_width_mm),
            Length(trunk_diameter_mm),
            Angle(yaw_deg),
            Color(foliage),
            Color(bark),
        ] = self.inputs.map(|i| i.read(&values))
        else {
            return Err("invalid tree mechanism signature".into());
        };
        let config = TreeConfig {
            seed,
            height_mm,
            crown_width_mm,
            trunk_diameter_mm,
            yaw_deg,
            foliage,
            bark,
        };
        config.validate()?;
        Ok(config)
    }
}
