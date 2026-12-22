use super::{Assets, Layout, Pages, ghost::InstanceKey, instance, tree};
use isleward_logic::{
    logic::{SpatialId, SpatialSnapshot},
    part::PartChange,
    placement::Action,
};
use part_render::{PieceEncoding, Scan, ScanBatch, ScanPipeline};
use std::collections::BTreeMap;

type Group = (SpatialId, usize, usize);

#[derive(Default)]
struct Source {
    keys: Vec<InstanceKey>,
    effects: Vec<Scan>,
}

#[derive(Default)]
pub(crate) struct Scans(BTreeMap<Group, Source>);

impl Scans {
    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn collect(&mut self, state: &SpatialSnapshot, assets: &Assets, pages: &Pages) {
        for animation in state
            .active()
            .filter_map(|tx| tx.part_animation(state.tick))
        {
            for change in animation.changes {
                let (part, installing) = match change {
                    PartChange::Install(part) => (part, true),
                    PartChange::Remove(part) => (part, false),
                };
                let Ok(id) = assets.page(part) else { continue };
                let level = if installing {
                    0
                } else {
                    // Match the exact mesh still visible under a removal, even in a coarse view.
                    let Some(page) = pages.pages.get(&id) else {
                        continue;
                    };
                    if page.keys.binary_search(&part.key()).is_err() {
                        continue;
                    }
                    page.level.unwrap_or(0)
                };
                let tree = part.tree_config();
                let scan = if animation.action == Action::Destroy {
                    Scan::flash(animation.flash)
                } else {
                    let (base, height) = match assets.meshes[id.0].layout {
                        Layout::Tree(_) => {
                            (0., tree.expect("registered tree").height_mm as f32 * 0.001)
                        }
                        Layout::Rigid { min, max } => (min.z as f32, (max.z - min.z) as f32),
                    };
                    Scan::sweep(
                        base,
                        height.max(f32::EPSILON),
                        animation.progress,
                        installing,
                    )
                };
                let batch = self.0.entry((state.id, id.0, level)).or_default();
                batch.keys.push(InstanceKey {
                    data: instance(part.origin_vertex(), part.attachment().orientation()),
                    tree,
                });
                batch.effects.push(scan);
            }
        }
    }
}

struct Cached {
    keys: Vec<InstanceKey>,
    batch: ScanBatch,
    pipeline: usize,
}

#[derive(Default)]
pub(crate) struct ScanView {
    pipelines: Vec<(Option<PieceEncoding>, ScanPipeline)>,
    batches: BTreeMap<(Group, usize), Cached>,
}

impl ScanView {
    pub fn prepare_pipeline(
        &mut self,
        device: &wgpu::Device,
        parent: &wgpu::BindGroupLayout,
        encoding: Option<PieceEncoding>,
    ) -> Result<usize, String> {
        if let Some(i) = self.pipelines.iter().position(|p| p.0 == encoding) {
            return Ok(i);
        }
        self.pipelines
            .push((encoding, ScanPipeline::new(device, parent, encoding)?));
        Ok(self.pipelines.len() - 1)
    }

    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        parent: &wgpu::BindGroupLayout,
        assets: &Assets,
        scans: &Scans,
    ) -> Result<(), String> {
        const CHUNK: usize = 1024;
        self.batches.retain(|(group, chunk), _| {
            scans
                .0
                .get(group)
                .is_some_and(|s| chunk * CHUNK < s.keys.len())
        });
        for (&group, source) in &scans.0 {
            let encoding = assets.meshes[group.1].layout.encoding();
            let pipeline = self.prepare_pipeline(device, parent, encoding)?;
            for (chunk, (keys, effects)) in source
                .keys
                .chunks(CHUNK)
                .zip(source.effects.chunks(CHUNK))
                .enumerate()
            {
                let id = (group, chunk);
                if let Some(cached) = self.batches.get(&id)
                    && cached.pipeline == pipeline
                    && cached.keys == keys
                {
                    cached.batch.update(queue, effects);
                    continue;
                }
                let data: Vec<_> = keys.iter().map(|k| k.data).collect();
                let mut pieces = Vec::new();
                let palette = if encoding.is_some() {
                    pieces.reserve(keys.len() * tree::PIECES);
                    for key in keys {
                        tree::append(key.tree.ok_or("missing scan tree config")?, &mut pieces)?;
                    }
                    Some((tree::PIECES as u32, pieces.as_slice()))
                } else {
                    None
                };
                let batch = self.pipelines[pipeline]
                    .1
                    .batch(device, &data, palette, effects)?;
                self.batches.insert(
                    id,
                    Cached {
                        keys: keys.to_vec(),
                        batch,
                        pipeline,
                    },
                );
            }
        }
        Ok(())
    }

    pub fn draw<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        assets: &Assets,
        binding: impl Fn(SpatialId) -> &'a wgpu::BindGroup,
    ) {
        for (&((parent, asset, level), _), cached) in &self.batches {
            let mesh = &assets.meshes[asset].levels[level].mesh;
            self.pipelines[cached.pipeline]
                .1
                .draw(pass, binding(parent), mesh, &cached.batch);
        }
    }
}
