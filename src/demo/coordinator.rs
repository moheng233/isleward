//! Bounded page preparation on the Demo's shared task executor.
use super::*;
use voxel_render::scene::{BoundarySamples, BuildConfig, CellCoord};

pub(super) struct Preparation {
    pub inputs: Vec<CellBuildInput>,
    pub active: Vec<[Option<(BoundarySamples, BuildConfig)>; 6]>,
    pub progressive: bool,
    pub independent: bool,
}

pub(super) struct PreparedGroup {
    pub members: Vec<usize>,
    /// Direct dependencies, expressed as cell indices. No transitive bit matrix.
    pub wait_for: Vec<usize>,
    pub required_result_bytes: usize,
}

impl Preparation {
    pub fn run(
        self,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<Vec<PreparedGroup>>, VoxelSceneError> {
        let count = self.inputs.len();
        if self.independent {
            return Ok(Some(
                (0..count)
                    .map(|i| PreparedGroup {
                        members: vec![i],
                        wait_for: Vec::new(),
                        required_result_bytes: 0,
                    })
                    .collect(),
            ));
        }
        let lookup: HashMap<_, _> = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, input)| (input.dependencies().center.cell, i))
            .collect();
        let mut edges = vec![Vec::new(); count];
        let mut reverse = vec![Vec::new(); count];
        for (i, input) in self.inputs.iter().enumerate() {
            if cancelled() {
                return Ok(None);
            }
            let boundary = BoundarySamples::capture(input);
            let config = input.dependencies().config;
            for (face, offset) in FACE_OFFSETS.iter().enumerate() {
                let cell = CellCoord(input.dependencies().center.cell.0 + *offset);
                let Some(&neighbor) = lookup.get(&cell) else {
                    continue;
                };
                let active = self.active[i][face].as_ref();
                if self.progressive && active.is_none() {
                    continue;
                }
                if active.is_some_and(|(_, previous)| *previous != config)
                    || !boundary.output_matches_neighbor(
                        active.map(|(boundary, _)| boundary),
                        face,
                        config.materials,
                    )
                {
                    edges[i].push(neighbor);
                    reverse[neighbor].push(i);
                }
            }
        }
        // Iterative Kosaraju: stack space is measured page metadata, never the
        // worker's call stack, and work is O(V+E), E <= 6V.
        let mut visited = vec![false; count];
        let mut order = Vec::with_capacity(count);
        for root in 0..count {
            if visited[root] {
                continue;
            }
            visited[root] = true;
            let mut stack = vec![(root, 0)];
            while let Some((node, next)) = stack.last_mut() {
                if cancelled() {
                    return Ok(None);
                }
                if *next < edges[*node].len() {
                    let adjacent = edges[*node][*next];
                    *next += 1;
                    if !visited[adjacent] {
                        visited[adjacent] = true;
                        stack.push((adjacent, 0));
                    }
                } else {
                    order.push(*node);
                    stack.pop();
                }
            }
        }
        let mut components = vec![usize::MAX; count];
        let mut groups: Vec<PreparedGroup> = Vec::new();
        for root in order.into_iter().rev() {
            if components[root] != usize::MAX {
                continue;
            }
            let component = groups.len();
            let mut members = Vec::new();
            let mut stack = vec![root];
            components[root] = component;
            while let Some(node) = stack.pop() {
                if cancelled() {
                    return Ok(None);
                }
                members.push(node);
                for &adjacent in &reverse[node] {
                    if components[adjacent] == usize::MAX {
                        components[adjacent] = component;
                        stack.push(adjacent);
                    }
                }
            }
            members.sort_unstable();
            groups.push(PreparedGroup {
                members,
                wait_for: Vec::new(),
                required_result_bytes: 0,
            });
        }
        for group in &mut groups {
            let component = components[group.members[0]];
            for &member in &group.members {
                group.wait_for.extend(
                    edges[member]
                        .iter()
                        .copied()
                        .filter(|&i| components[i] != component),
                );
            }
            if group.members.len() > 1 {
                for &member in &group.members {
                    if cancelled() {
                        return Ok(None);
                    }
                    let plan = voxel_render::scene::CellBuildPlan::for_input(&self.inputs[member])?;
                    group.required_result_bytes = group
                        .required_result_bytes
                        .saturating_add(plan.result_bytes + 2 * size_of::<usize>());
                }
            }
            group.wait_for.sort_unstable();
            group.wait_for.dedup();
        }
        // Sink components first (dependencies before their consumers).
        groups.reverse();
        Ok(Some(groups))
    }
}
