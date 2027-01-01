use super::{
    BuildItem, Form, Library, MATERIALS, RenderScene, State,
    fittings::{Catalog, Kind, PartTool},
};
use bootstarp_ui::{Model, ModelPreview, Orbit, model_preview};
use glam::IVec3;
use std::collections::{HashMap, hash_map::Entry};
use voxel::{Face, Shape, StateId};

#[derive(Default)]
pub(super) struct Art {
    voxels: HashMap<(u8, u8), Model>,
    parts: [Option<(PartTool, Model)>; Kind::ALL.len()],
}

impl Art {
    pub(super) fn warm_up(&mut self, scene: &RenderScene, catalog: &Catalog) -> Result<(), String> {
        for (material, _) in &MATERIALS {
            self.load_voxel(scene, StateId::CUBE.geometry(), material.slot)?;
        }
        for kind in Kind::ALL {
            self.load_part(scene, catalog, PartTool::default().for_kind(kind))?;
        }
        Ok(())
    }

    fn load_part(
        &mut self,
        scene: &RenderScene,
        catalog: &Catalog,
        source: PartTool,
    ) -> Result<(), String> {
        let entry = &mut self.parts[source.selected as usize];
        if entry
            .as_ref()
            .is_some_and(|(previous, _)| *previous == source)
        {
            return Ok(());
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
        Ok(())
    }

    fn load_voxel(&mut self, scene: &RenderScene, shape: Shape, slot: u8) -> Result<(), String> {
        if let Entry::Vacant(entry) = self.voxels.entry((shape.as_u8(), slot)) {
            entry.insert(scene.voxel_model(shape, slot)?);
        }
        Ok(())
    }

    pub(super) fn prepare(
        &mut self,
        scene: &RenderScene,
        state: &State,
        catalog: Option<&Catalog>,
        tool: PartTool,
    ) -> Result<(), String> {
        if state.rotor_menu.is_some() {
            let catalog = catalog.ok_or("旋转轴模型未加载")?;
            return self.load_part(scene, catalog, PartTool::default().for_kind(Kind::Rotor));
        }
        let page = state.library.map(Library::page);
        if page.unwrap_or(state.equipped) == BuildItem::Part
            && let Some(catalog) = catalog
        {
            for kind in Kind::ALL {
                if page.is_none() && kind != tool.selected {
                    continue;
                }
                self.load_part(scene, catalog, tool.for_kind(kind))?;
            }
            return Ok(());
        }

        let active = state.form.state(state.orientation).geometry();
        let slot = MATERIALS[state.material].0.slot;
        if page.is_none() {
            return self.load_voxel(scene, active, slot);
        }
        for (material, _) in &MATERIALS {
            self.load_voxel(scene, StateId::CUBE.geometry(), material.slot)?;
            self.load_voxel(scene, active, material.slot)?;
        }
        for form in Form::ALL {
            self.load_voxel(scene, form.state(state.orientation).geometry(), slot)?;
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
        let card = model_preview(model).size(size);
        match kind {
            Kind::Helm | Kind::Console | Kind::Seat | Kind::Locker | Kind::Workbench => {
                card.orbit(Orbit {
                    azimuth: -57_f64.to_radians(),
                    elevation: 30_f64.to_radians(),
                })
            }
            _ => card,
        }
    }
}
