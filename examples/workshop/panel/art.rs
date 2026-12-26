use super::{
    BuildItem, Form, Library, MATERIALS, RenderScene, State,
    fittings::{Catalog, Kind, PartTool},
};
use bootstarp_ui::{Model, ModelPreview, model_preview};
use glam::IVec3;
use std::collections::{HashMap, hash_map::Entry};
use voxel::{Face, Shape, StateId};

#[derive(Default)]
pub(super) struct Art {
    voxels: HashMap<(u8, u8), Model>,
    parts: [Option<(PartTool, Model)>; Kind::ALL.len()],
}

impl Art {
    pub(super) fn prepare(
        &mut self,
        scene: &RenderScene,
        state: &State,
        catalog: Option<&Catalog>,
        tool: PartTool,
    ) -> Result<(), String> {
        let page = state.library.map(Library::page);
        if page.unwrap_or(state.equipped) == BuildItem::Part
            && let Some(catalog) = catalog
        {
            for kind in Kind::ALL {
                if page.is_none() && kind != tool.selected {
                    continue;
                }
                let source = tool.for_kind(kind);
                let entry = &mut self.parts[kind as usize];
                if entry
                    .as_ref()
                    .is_some_and(|(previous, _)| *previous == source)
                {
                    continue;
                }
                let placement = source
                    .placement(catalog, IVec3::ZERO, Face::NegZ)?
                    .resolve()?;
                let model = scene.part_model(
                    placement.kind(),
                    placement.orientation(),
                    placement.tree_config(),
                )?;
                *entry = Some((source, model));
            }
            return Ok(());
        }

        let mut load = |shape: Shape, slot: u8| -> Result<(), String> {
            if let Entry::Vacant(entry) = self.voxels.entry((shape.as_u8(), slot)) {
                entry.insert(scene.voxel_model(shape, slot)?);
            }
            Ok(())
        };
        let active = state.form.state(state.orientation).geometry();
        let slot = MATERIALS[state.material].0.slot;
        if page.is_none() {
            return load(active, slot);
        }
        for (material, _) in &MATERIALS {
            load(StateId::CUBE.geometry(), material.slot)?;
            load(active, material.slot)?;
        }
        for form in Form::ALL {
            load(form.state(state.orientation).geometry(), slot)?;
        }
        Ok(())
    }

    pub(super) fn voxel(&self, shape: Shape, slot: u8, size: f32) -> ModelPreview {
        model_preview(&self.voxels[&(shape.as_u8(), slot)]).size(size)
    }

    pub(super) fn part(&self, kind: Kind, size: f32) -> ModelPreview {
        let (_, model) = self.parts[kind as usize]
            .as_ref()
            .expect("prepared part model");
        model_preview(model).size(size)
    }
}
