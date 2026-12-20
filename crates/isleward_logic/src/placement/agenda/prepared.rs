use super::{Configuration, Modification};
use crate::part::{PartChange, PartVersion, voxel_overlap};
use std::sync::Arc;
use voxel::{ModelVersion, model::PreparedEdit};

pub(super) struct Prepared {
    pub due: u64,
    pub ids: Vec<u64>,
    pub edit: Option<PreparedEdit>,
    base_voxels: Arc<ModelVersion>,
    base_parts: Arc<PartVersion>,
    pub(super) parts: Option<Arc<PartVersion>>,
}

impl Prepared {
    pub fn priority(&self) -> (u64, u64) {
        (self.due, self.ids[0])
    }

    pub fn build(
        config: &mut Configuration,
        orders: &[(u64, &Modification)],
        previous: Option<Self>,
    ) -> Result<Self, (u64, String)> {
        let (first, tx) = orders[0];
        let base_voxels = config.voxels.snapshot();
        let base_parts = config.parts.current.clone();
        let parts = if tx.parts.is_empty() {
            None
        } else {
            debug_assert_eq!(orders.len(), 1);
            Some(
                config
                    .parts
                    .prepare(tx.parts.clone())
                    .map_err(|e| (first, e))?,
            )
        };
        let layout = parts.as_ref().unwrap_or(&base_parts);
        // Cancellation, preemption and brush clipping invalidate the entire cohort.
        let reusable = previous
            .filter(|p| {
                Arc::ptr_eq(&p.base_voxels, &base_voxels)
                    && p.ids.iter().copied().eq(orders.iter().map(|(id, _)| *id))
            })
            .and_then(|p| p.edit);
        for &(id, order) in orders {
            for c in &order.changes {
                if base_voxels.symbol_at(c.cell) != c.before || c.before == c.after {
                    return Err((id, "stale or empty voxel write".into()));
                }
                if !c.after.is_air() && layout.occupant(c.cell).is_some() {
                    return Err((id, "voxel overlaps a part".into()));
                }
            }
        }
        let edit = if reusable.is_some() || tx.changes.is_empty() {
            reusable
        } else {
            let mut edit = config.voxels.begin_edit();
            for place in [false, true] {
                for &(id, order) in orders {
                    for c in &order.changes {
                        if c.after.is_air() == place {
                            continue;
                        }
                        edit.set(c.cell, c.after)
                            .map_err(|e| (id, format!("invalid voxel write: {e:?}")))?;
                    }
                }
            }
            Some(
                edit.prepare()
                    .ok_or_else(|| (first, "empty voxel edit".into()))?,
            )
        };
        let voxels = edit.as_ref().map_or(&base_voxels, PreparedEdit::candidate);
        for change in &tx.parts {
            if let PartChange::Install(part) = change
                && part.occupancy().any(|b| voxel_overlap(voxels, b))
            {
                return Err((first, "part overlaps a voxel".into()));
            }
        }
        Ok(Self {
            due: tx.due,
            ids: orders.iter().map(|(id, _)| *id).collect(),
            base_voxels,
            base_parts,
            edit,
            parts,
        })
    }

    pub fn matches(&self, config: &Configuration) -> bool {
        Arc::ptr_eq(&self.base_voxels, &config.voxels.snapshot())
            && Arc::ptr_eq(&self.base_parts, &config.parts.current)
    }

    pub fn publish(self, config: &mut Configuration) -> Result<Vec<u64>, String> {
        let revision = config
            .revision
            .checked_add(1)
            .ok_or("structure revision overflow")?;
        if !self.matches(config) {
            return Err("stale structure candidate".into());
        }
        if let Some(edit) = self.edit
            && !edit.try_publish(&mut config.voxels)
        {
            return Err("stale voxel candidate".into());
        }
        // No fallible operation or observer between the two model swaps.
        if let Some(parts) = self.parts {
            config.parts.current = parts;
        }
        config.revision = revision;
        Ok(self.ids)
    }
}
