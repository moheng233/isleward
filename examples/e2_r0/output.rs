use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use glam::IVec3;
use voxel::{ModelVersion, Symbol};
use voxel_render::gpu::e2_resolve::{
    DrawList, EdgeTable, FrameImage, KIND_SLOPE, ORDINAL, Primitive, SKY, normal_code,
};

use crate::{
    Result, fixture,
    mesh::{self, Catalog, Class, Material},
    topology,
};

const QUAD: usize = 0;
const SLOPE: usize = 1;
const POLICIES: [&str; 13] = [
    "shared_demand",
    "coplanar_same8",
    "coplanar_cross8",
    "noncoplanar_same8",
    "noncoplanar_cross8",
    "shared_cross16",
    "point_only",
    "demand_plus_point",
    "force_shared_cross8",
    "force_cross8_closure",
    "force_any_boundary8",
    "coplanar_any",
    "noncoplanar_any",
];
const KINDS: [&str; 2] = ["quad", "slope"];
const STAGES: [&str; 3] = ["published", "prefix", "winner"];

fn open(dir: &Path, file: &str, header: &str) -> Result<BufWriter<File>> {
    let mut out = BufWriter::new(File::create(dir.join(file))?);
    writeln!(out, "{header}")?;
    Ok(out)
}

pub struct Csv {
    material: BufWriter<File>,
    split: BufWriter<File>,
    checks: BufWriter<File>,
    version: BufWriter<File>,
    edit: BufWriter<File>,
    edits_raw: BufWriter<File>,
}

impl Csv {
    pub fn new(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(Self {
            material: open(
                dir,
                "materials.csv",
                "case,fixture_hash,entity,revision,stage,kind,primitives,uniform,mixed,empty,partial_air,source_cell_visits,air_visits,solid_zero_visits,pixels,uniform_pixels,mixed_pixels,empty_pixels,partial_air_pixels,path2_uniform_pixels,path2_mixed_pixels,b_enabled_edges,b_without_t_edges,t_without_b_edges,non_full_axis_visits,uniform_quad_with_non_full,uniform_quad_with_non_full_pixels",
            )?,
            split: open(
                dir,
                "splits.csv",
                "case,entity,revision,stage,kind,policy,primitives,perimeter_edges,base_triangles,split_primitives,split_edges,interior_sites,extra_triangles,total_triangles,pixels_on_split_primitives,center_fan_extra_triangles,center_fan_total_triangles",
            )?,
            checks: open(
                dir,
                "frame-audit.csv",
                "case,fixture_hash,width,height,screen_pixels,sky_pixels,prefix_island,prefix_hull,prefix_total,draw_vertices,hit_total,hit_island,hit_hull,hit_quad,hit_slope,lookup0,lookup1,lookup2,solid_zero_pixels,frame_list_fnv64,vis_depth_resolve_fnv64",
            )?,
            version: open(
                dir,
                "versions.csv",
                "entity,revision,total_primitives,total_quad,total_slope,gpu_vs_authority_cell_visits,air_visits,solid_zero_visits,old_coplanar_candidate_edges,old_noncoplanar_t_edges,old_a_corner_suppressions,old_a_edges,old_b_edges,non_full_axis_visits,overlapping_edge_pairs,local_force_mismatch_pairs,local_force_mismatch_pair_sites",
            )?,
            edit: open(
                dir,
                "edit-impact.csv",
                "scenario,revision,raw_write_count,distinct_cells,kind,touched_primitives,uniform_at_revision,mixed_at_revision,uniform_to_mixed,mixed_to_uniform,uniform_changed_id,changed_summary,example_x,example_y,example_z,example_old_material,example_new_material",
            )?,
            edits_raw: open(
                dir,
                "edit-writes.csv",
                "write,x,y,z,old_raw,new_raw,old_shape,new_shape,old_material,new_material",
            )?,
        })
    }

    pub fn version(&mut self, cat: &Catalog) -> Result<()> {
        let t = cat.edge_stats;
        let masks = cat.topology.iter().map(|s| s.old_flags);
        let a = masks
            .clone()
            .map(|s| u64::from((s & 15).count_ones()))
            .sum::<u64>();
        let b = masks.map(|s| u64::from((s >> 4).count_ones())).sum::<u64>();
        if (a, b) != (t.a_enabled, t.b_enabled) {
            return Err(format!(
                "published A/B expansion count differs: computed {a}/{b}, existing {}/{}",
                t.a_enabled, t.b_enabled
            )
            .into());
        }
        let sum = |f: fn(&Class) -> u32| cat.classes.iter().map(|c| u64::from(f(c))).sum::<u64>();
        let non_full = cat
            .primitives
            .iter()
            .zip(&cat.classes)
            .filter(|(p, _)| !p.slope)
            .map(|(_, c)| u64::from(c.non_full_solid))
            .sum::<u64>();
        let audit = &cat.topology_audit;
        writeln!(
            self.version,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{non_full},{},{},{}",
            cat.entity,
            cat.revision,
            cat.primitives.len(),
            t.quads,
            cat.primitives.len() as u64 - t.quads,
            sum(|c| c.visits),
            sum(|c| c.air),
            sum(|c| c.solid_zero),
            t.coplanar_edges,
            t.noncoplanar_t_edges,
            t.a_corner_suppressions,
            a,
            b,
            audit.overlapping_pairs,
            audit.local_force_mismatch_pairs,
            audit.local_force_mismatch_pair_sites
        )?;
        if sum(|c| c.air) != 0 {
            return Err("published primitive covers an air source cell".into());
        }
        Ok(())
    }

    pub fn case(
        &mut self,
        case: &fixture::Case,
        cats: [&Catalog; 2],
        tables: [&EdgeTable; 2],
        list: &DrawList,
        prefix: &[Primitive],
        image: &FrameImage,
    ) -> Result<()> {
        let adj = case.snapshots.each_ref();
        if cats
            .iter()
            .zip(adj)
            .any(|(cat, s)| cat.revision != s.version())
        {
            return Err("frame and material catalog use different authority revisions".into());
        }
        let mut catalog_pixel: [Vec<Option<Hit>>; 2] = cats.map(|c| vec![None; c.primitives.len()]);
        let mut ids = Vec::with_capacity(prefix.len());
        for &p in prefix {
            let e = p.entity as usize;
            let i = cats[e].index(p)?;
            if catalog_pixel[e][i].replace(Hit::default()).is_some() {
                return Err("duplicate frame primitive".into());
            }
            if tables[e].flags_at(p.address) != cats[e].topology[i].old_flags {
                return Err(format!(
                    "existing B edge table differs at frame ordinal {}: {p:?}",
                    ids.len()
                )
                .into());
            }
            ids.push(i);
        }
        let mut bbox = [0u64; 2];
        let mut kind = [0u64; 2];
        let mut path = [0u64; 3];
        let mut sky = 0u64;
        let mut zero = 0u64;
        let source = image.source.as_ref().ok_or("missing diagnostic readback")?;
        let n = (image.width * image.height) as usize;
        if (image.width, image.height) != (case.camera.width, case.camera.height)
            || [
                image.vis.len(),
                image.depth.len(),
                image.resolved.len(),
                source.len(),
            ] != [n; 4]
        {
            return Err("readback dimensions are not the expected full frame".into());
        }
        let mut last = [None; 2];
        for pixel in 0..n {
            let id = image.vis[pixel];
            let out = image.resolved[pixel];
            let d32 = image.depth[pixel];
            let raw_src = source[pixel];
            if id == SKY {
                if out != SKY || d32 != 0 || raw_src != [0; 4] {
                    return Err(format!("background clear differs at {}:{pixel}", case.id).into());
                }
                sky += 1;
                continue;
            }
            let ordinal = (id & ORDINAL) as usize;
            let p = *prefix
                .get(ordinal)
                .ok_or("visibility ID outside frame prefix")?;
            let e = p.entity as usize;
            let i = ids[ordinal];
            let z = f32::from_bits(d32);
            let [x, y, z_cell, w] = raw_src;
            let at = IVec3::new(x, y, z_cell);
            let lookup = (w as u32 >> 16) as usize;
            let s = match last[e] {
                Some((q, s)) if q == at => s,
                _ => {
                    let s = case.snapshots[e].symbol_at(at);
                    last[e] = Some((at, s));
                    s
                }
            };
            if (id & KIND_SLOPE != 0) != p.slope
                || id >> 31 != 0
                || !(0.0 < z && z <= 1.0)
                || out >> 17 != 0
                || (out >> 16) as usize != e
                || lookup >= 3
                || !mesh::contains(p, at)
                || s.is_air()
                || s.0 != w as u16
                || out as u8 != s.material()
                || p.normal().map(normal_code) != Some((out >> 8) as u8)
                || matches!(cats[e].classes[i].material, Material::Uniform(m) if m != out as u8)
            {
                return Err(format!("winner/authority mismatch at {}:{pixel}, {p:?}, d32={d32:08x} out={out:08x} source={raw_src:?} symbol={s:?}", case.id).into());
            }
            let h = catalog_pixel[e][i]
                .as_mut()
                .ok_or("winner is not in the prefix")?;
            h.pixels += 1;
            h.path2 += u32::from(lookup == 2);
            bbox[e] += 1;
            kind[usize::from(p.slope)] += 1;
            path[lookup] += 1;
            zero += u64::from(s.material() == 0);
        }
        let hits = kind.iter().sum::<u64>();
        let map_hash = hash(list.entries.iter().flatten().copied());
        let output_hash = hash(
            image
                .vis
                .iter()
                .chain(&image.depth)
                .chain(&image.resolved)
                .copied(),
        );
        let totals = [
            prefix.len() as u64,
            hits,
            kind[SLOPE],
            path[0],
            path[1],
            path[2],
            map_hash,
            output_hash,
        ];
        if frozen(case.id) != Some(totals)
            || hits + sky != n as u64
            || hits != bbox.iter().sum()
            || hits != path.iter().sum()
            || zero != 0
        {
            return Err(format!("frozen B reproduction failed for {}: {totals:x?}, background={sky}, extent={n}, zero={zero}", case.id).into());
        }
        let txn = list.header;
        let vertices =
            u64::from(txn[0]) * u64::from(txn[1]) + u64::from(txn[4]) * u64::from(txn[5]);
        writeln!(
            self.checks,
            "{},{:016x},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{map_hash:016x},{output_hash:016x}",
            case.id,
            case.hash,
            image.width,
            image.height,
            n,
            sky,
            txn[1],
            txn[5],
            prefix.len(),
            vertices,
            hits,
            bbox[0],
            bbox[1],
            kind[QUAD],
            kind[SLOPE],
            path[0],
            path[1],
            path[2],
            zero
        )?;
        println!(
            "r0 frame case={} prefix={} hits={hits} sky={sky} slopes={} map={map_hash:016x} output={output_hash:016x} baseline=exact",
            case.id,
            prefix.len(),
            kind[SLOPE]
        );
        for (e, cat) in cats.into_iter().enumerate() {
            let mut mat = [[MatStat::default(); 2]; 3];
            let mut split = [[[SplitStat::default(); POLICIES.len()]; 2]; 3];
            for (i, &p) in cat.primitives.iter().enumerate() {
                let class = cat.classes[i];
                let cuts = cat.topology[i];
                let audience = match catalog_pixel[e][i] {
                    None => 1,
                    Some(Hit { pixels: 0, .. }) => 2,
                    Some(_) => 3,
                };
                let k = usize::from(p.slope);
                let hit = catalog_pixel[e][i].unwrap_or_default();
                let demand = cuts.demand();
                let policies = [
                    demand,
                    cuts.shared[0],
                    cuts.shared[1],
                    cuts.shared[2],
                    cuts.shared[3],
                    cuts.cross_node,
                    cuts.point_only,
                    topology::union(demand, cuts.point_only),
                    cuts.forced_shared_cross,
                    cuts.forced_cross_closure,
                    cuts.forced_any_boundary,
                    topology::union(cuts.shared[0], cuts.shared[1]),
                    topology::union(cuts.shared[2], cuts.shared[3]),
                ];
                for s in 0..audience {
                    mat[s][k].add(class, &cuts, hit, p.slope);
                    for (policy, mask) in split[s][k].iter_mut().zip(policies) {
                        policy.add(mask, hit.pixels);
                    }
                }
            }
            for (s, stage) in STAGES.iter().enumerate() {
                for (k, name) in KINDS.iter().enumerate() {
                    let m = mat[s][k];
                    let np = m.prims.iter().sum::<u64>();
                    let pix = |v: u64| if s == 2 { v.to_string() } else { String::new() };
                    write!(
                        self.material,
                        "{},{:016x},{e},{},{stage},{name},{np},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        case.id,
                        case.hash,
                        cat.revision,
                        m.prims[0],
                        m.prims[1],
                        m.prims[2],
                        m.prims[3],
                        m.visits,
                        m.air,
                        m.zero,
                        pix(m.pixels.iter().sum()),
                        pix(m.pixels[0]),
                        pix(m.pixels[1]),
                        pix(m.pixels[2]),
                        pix(m.pixels[3]),
                        pix(m.path2[0]),
                        pix(m.path2[1]),
                        m.b,
                        m.b_without_t,
                        m.t_without_b
                    )?;
                    writeln!(
                        self.material,
                        ",{},{},{}",
                        m.non_full_axis_visits,
                        m.uniform_quad_with_non_full,
                        pix(m.uniform_quad_with_non_full_pixels)
                    )?;
                    let base = np * if k == QUAD { 2 } else { 1 };
                    for (p, spec) in POLICIES.iter().enumerate() {
                        let t = split[s][k][p];
                        let fan = t.sites + 2 * t.prims;
                        writeln!(
                            self.split,
                            "{},{e},{},{stage},{name},{spec},{np},{},{base},{},{},{},{},{},{},{fan},{}",
                            case.id,
                            cat.revision,
                            np * if k == QUAD { 4 } else { 3 },
                            t.prims,
                            t.edges,
                            t.sites,
                            t.sites,
                            base + t.sites,
                            pix(t.pixels),
                            base + fan
                        )?;
                    }
                }
            }
        }
        self.flush()
    }

    pub fn edit(
        &mut self,
        edit: &fixture::HullEdit,
        old: &Catalog,
        new: &Catalog,
        before: &ModelVersion,
        after: &ModelVersion,
    ) -> Result<()> {
        let mut delta = HashMap::new();
        for (i, w) in edit.writes.iter().enumerate() {
            let (first, last) = delta
                .entry(w.p)
                .or_insert_with(|| (before.symbol_at(w.p), before.symbol_at(w.p)));
            if *last != w.old {
                return Err(format!(
                    "377 tape inconsistent at {:?}: {last:?} != {:?}, before={first:?}",
                    w.p, w.old
                )
                .into());
            }
            *last = w.new;
            writeln!(
                self.edits_raw,
                "{i},{},{},{},{},{},{},{},{},{}",
                w.p.x,
                w.p.y,
                w.p.z,
                w.old.0,
                w.new.0,
                w.old.shape(),
                w.new.shape(),
                w.old.material(),
                w.new.material()
            )?;
        }
        if delta.iter().any(|(&at, &(_, s))| after.symbol_at(at) != s) {
            return Err("377 tape final symbol differs from its authority snapshot".into());
        }
        let pure = delta
            .iter()
            .filter(|(_, (a, b))| a != b && !a.is_air() && !b.is_air() && a.shape() == b.shape())
            .map(|(&at, &(_, b))| (at, b))
            .collect::<HashMap<_, _>>();
        let changed = delta
            .iter()
            .filter(|(_, (a, b))| a != b)
            .map(|(&p, &(_, b))| (p, b))
            .collect::<HashMap<_, _>>();
        let added = delta
            .values()
            .filter(|(a, b)| a.is_air() && !b.is_air())
            .count();
        let removed = delta
            .values()
            .filter(|(a, b)| !a.is_air() && b.is_air())
            .count();
        let reshaped = delta
            .values()
            .filter(|(a, b)| !a.is_air() && !b.is_air() && a.shape() != b.shape())
            .count();
        println!(
            "r0 edit delta raw={} unique={} changed={} pure_recolor={} adds={} removes={} shape_changes={} noops={}",
            edit.writes.len(),
            delta.len(),
            changed.len(),
            pure.len(),
            added,
            removed,
            reshaped,
            delta.len() - changed.len()
        );
        edit_rows(
            &mut self.edit,
            "377_net_pre",
            edit.writes.len(),
            old,
            before,
            &changed,
            false,
            None,
        )?;
        edit_rows(
            &mut self.edit,
            "377_net_post",
            edit.writes.len(),
            new,
            after,
            &changed,
            false,
            None,
        )?;
        edit_rows(
            &mut self.edit,
            "377_recolor_subset_on_old",
            edit.writes.len(),
            old,
            before,
            &pure,
            true,
            None,
        )?;
        // Counterfactual pure recolor at the original audit's exact panel probe;
        // both are occupied, and both use the same [Opaque;256] class table.
        for (label, model, catalog, pos) in [
            (
                "hypothetical_probe_source_pre",
                before,
                old,
                IVec3::new(-115, -16, 30),
            ),
            (
                "hypothetical_probe_source_post",
                after,
                new,
                IVec3::new(-115, -16, 29),
            ),
        ] {
            let s = model.symbol_at(pos);
            if s.is_air() {
                return Err("predeclared hypothetical recolor is air".into());
            }
            let new_material = if s.material() == 255 {
                1
            } else {
                s.material() + 1
            };
            edit_rows(
                &mut self.edit,
                label,
                1,
                catalog,
                model,
                &HashMap::from([(pos, Symbol::new(s.shape(), new_material))]),
                true,
                Some((pos, s.material(), new_material)),
            )?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        for w in [
            &mut self.material,
            &mut self.split,
            &mut self.checks,
            &mut self.version,
            &mut self.edit,
            &mut self.edits_raw,
        ] {
            w.flush()?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Hit {
    pixels: u32,
    path2: u32,
}

#[derive(Clone, Copy, Default)]
struct MatStat {
    prims: [u64; 4],
    pixels: [u64; 4],
    path2: [u64; 4],
    visits: u64,
    air: u64,
    zero: u64,
    b: u64,
    b_without_t: u64,
    t_without_b: u64,
    non_full_axis_visits: u64,
    uniform_quad_with_non_full: u64,
    uniform_quad_with_non_full_pixels: u64,
}

impl MatStat {
    fn add(&mut self, class: Class, cut: &topology::Cuts, hit: Hit, slope: bool) {
        let k = match class.material {
            Material::Uniform(_) => 0,
            Material::Mixed => 1,
            Material::Empty => 2,
            Material::PartialAir => 3,
        };
        self.prims[k] += 1;
        self.pixels[k] += u64::from(hit.pixels);
        self.path2[k] += u64::from(hit.path2);
        self.visits += u64::from(class.visits);
        self.air += u64::from(class.air);
        self.zero += u64::from(class.solid_zero);
        if !slope {
            self.non_full_axis_visits += u64::from(class.non_full_solid);
            if k == 0 && class.non_full_solid != 0 {
                self.uniform_quad_with_non_full += 1;
                self.uniform_quad_with_non_full_pixels += u64::from(hit.pixels);
            }
        }
        let b = cut.old_flags >> 4;
        let t = cut
            .demand()
            .into_iter()
            .enumerate()
            .fold(0u8, |acc, (i, m)| acc | (u8::from(m != 0) << i));
        self.b += u64::from(b.count_ones());
        self.b_without_t += u64::from((b & !t).count_ones());
        self.t_without_b += u64::from((t & !b).count_ones());
    }
}

#[derive(Clone, Copy, Default)]
struct SplitStat {
    prims: u64,
    edges: u64,
    sites: u64,
    pixels: u64,
}

impl SplitStat {
    fn add(&mut self, mask: [u8; 4], pixels: u32) {
        if mask == [0; 4] {
            return;
        }
        self.prims += 1;
        self.pixels += u64::from(pixels);
        self.edges += mask.iter().filter(|&&m| m != 0).count() as u64;
        self.sites += mask.iter().map(|m| u64::from(m.count_ones())).sum::<u64>();
    }
}

type EditStat = [u64; 7];

#[allow(clippy::too_many_arguments)]
fn edit_rows(
    w: &mut impl Write,
    name: &str,
    raw: usize,
    catalog: &Catalog,
    model: &ModelVersion,
    delta: &HashMap<IVec3, Symbol>,
    summarize: bool,
    example: Option<(IVec3, u8, u8)>,
) -> Result<()> {
    let mut totals = [EditStat::default(); 2];
    for (i, p) in catalog.primitives.iter().copied().enumerate() {
        if !mesh::cells(p).any(|at| delta.contains_key(&at)) {
            continue;
        }
        let t = &mut totals[usize::from(p.slope)];
        t[0] += 1;
        let before = catalog.classes[i].material;
        t[1] += u64::from(matches!(before, Material::Uniform(_)));
        t[2] += u64::from(before == Material::Mixed);
        if summarize {
            let after = Class::from_cells(mesh::cells(p).map(|at| {
                delta
                    .get(&at)
                    .copied()
                    .unwrap_or_else(|| model.symbol_at(at))
            }))
            .material;
            t[3] += u64::from(matches!(
                (before, after),
                (Material::Uniform(_), Material::Mixed)
            ));
            t[4] += u64::from(matches!(
                (before, after),
                (Material::Mixed, Material::Uniform(_))
            ));
            t[5] += u64::from(
                matches!((before, after), (Material::Uniform(a), Material::Uniform(b)) if a != b),
            );
            t[6] += u64::from(before != after);
        }
    }
    for (k, t) in totals.into_iter().enumerate() {
        let opts = |v: u64| {
            if summarize {
                v.to_string()
            } else {
                String::new()
            }
        };
        let cell = |f: fn(IVec3, u8, u8) -> i32| {
            example
                .map(|(p, a, b)| f(p, a, b).to_string())
                .unwrap_or_default()
        };
        writeln!(
            w,
            "{name},{},{raw},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            catalog.revision,
            delta.len(),
            KINDS[k],
            t[0],
            t[1],
            t[2],
            opts(t[3]),
            opts(t[4]),
            opts(t[5]),
            opts(t[6]),
            cell(|p, _, _| p.x),
            cell(|p, _, _| p.y),
            cell(|p, _, _| p.z),
            cell(|_, a, _| i32::from(a)),
            cell(|_, _, b| i32::from(b))
        )?;
    }
    Ok(())
}

fn hash(words: impl IntoIterator<Item = u32>) -> u64 {
    words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .fold(0xcbf29ce484222325, |a, b| {
            (a ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

fn frozen(case: &str) -> Option<[u64; 8]> {
    // Frozen audit-validated.log / static variant=B, before R0. Nothing here
    // is used as a numerator or as an input to the visibility/material census.
    Some(match case {
        "far" => [
            260196,
            2064645,
            41,
            398,
            5592,
            2058655,
            0x8f077bfd48742830,
            0x74d7debef9c64f99,
        ],
        "graze" => [
            20924,
            3686400,
            51869,
            0,
            0,
            3686400,
            0x9cb3db37d4429fce,
            0xf2570d4d092ae4ab,
        ],
        "cabin" => [
            132513,
            3686400,
            23536,
            0,
            0,
            3686400,
            0x7f240330c18d910e,
            0x137d02be7d4f0586,
        ],
        "hull-panel-old" => [
            12602,
            3686400,
            31126,
            0,
            0,
            3686400,
            0x151dea804785fac1,
            0xead1650068223d0a,
        ],
        "hull-panel-new" => [
            12587,
            3686400,
            75668,
            0,
            0,
            3686400,
            0x18039e9572bfb6e7,
            0x3bd93657d934b064,
        ],
        "turn" => [
            76200,
            3655027,
            129,
            0,
            0,
            3655027,
            0x97da516a35f96119,
            0xbd8159d41ef63a96,
        ],
        "island-runway" => [
            12280,
            3686400,
            0,
            0,
            2311050,
            1375350,
            0xa646129aac640577,
            0xc076f7bad306b589,
        ],
        "island-tower" => [
            98918,
            2693274,
            0,
            28989,
            1322771,
            1341514,
            0xa4a2c36926f2b275,
            0x1906af123a08a297,
        ],
        _ => return None,
    })
}
