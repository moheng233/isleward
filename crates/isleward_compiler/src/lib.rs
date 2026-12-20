use std::{collections::BTreeMap, path::Path};

mod linker;
mod modules;
mod plan;
mod values;

pub use isleward_syntax::{Diagnostic, Position};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Side {
    Logic,
    Render,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigType {
    UInt,
    Length,
    Angle,
    Color,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigValue {
    UInt(u32),
    Length(u32),
    Angle(i32),
    Color([u8; 3]),
}

impl ConfigValue {
    pub fn parse_literal(text: &str) -> Option<Self> {
        values::literal(text)
    }

    pub const fn ty(self) -> ConfigType {
        match self {
            Self::UInt(_) => ConfigType::UInt,
            Self::Length(_) => ConfigType::Length,
            Self::Angle(_) => ConfigType::Angle,
            Self::Color(_) => ConfigType::Color,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ParameterType {
    Value(ConfigType),
    Export {
        ty: &'static str,
        mechanism: Option<&'static str>,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ParameterSpec {
    pub name: &'static str,
    pub ty: ParameterType,
}

#[derive(Clone, Copy, Debug)]
pub struct ExportSpec {
    pub name: &'static str,
    pub ty: &'static str,
    pub project_to_render: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct MechanismSpec {
    pub name: &'static str,
    pub side: Side,
    pub parameters: &'static [ParameterSpec],
    pub exports: &'static [ExportSpec],
    pub provides: &'static [&'static str],
    pub requires: &'static [&'static str],
    pub requests: &'static [&'static str],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Binding {
    Config(String),
    Export { use_index: usize, name: String },
    Literal(ConfigValue),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompiledUse {
    pub mechanism: String,
    pub side: Side,
    pub arguments: BTreeMap<String, Binding>,
}

#[derive(Debug, Eq, PartialEq)]
pub struct CompiledDefinition {
    pub name: String,
    pub config: BTreeMap<String, ConfigValue>,
    pub uses: Vec<CompiledUse>,
}

#[derive(Debug)]
pub struct CompiledContent {
    definitions: Vec<CompiledDefinition>,
    exports: BTreeMap<String, usize>,
}

impl CompiledContent {
    pub fn definitions(&self) -> impl Iterator<Item = (&str, &CompiledDefinition)> {
        self.exports
            .iter()
            .map(|(name, index)| (name.as_str(), &self.definitions[*index]))
    }

    pub fn definition(&self, export_name: &str) -> Option<&CompiledDefinition> {
        self.exports
            .get(export_name)
            .map(|index| &self.definitions[*index])
    }
}

pub fn compile(root: &Path, mechanisms: &[MechanismSpec]) -> Result<CompiledContent, Diagnostic> {
    modules::compile_directory(root, mechanisms)
}

pub fn compile_sources(
    sources: &[(&str, &str)],
    mechanisms: &[MechanismSpec],
) -> Result<CompiledContent, Diagnostic> {
    modules::compile_sources(sources, mechanisms)
}
