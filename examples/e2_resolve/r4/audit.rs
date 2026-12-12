//! Independent readback gates. Nothing here uploads a mesh or fills a cache.

use super::{
    Result, require,
    tape::{self, Phase, View},
};
use glam::IVec3;
use std::collections::{BTreeMap, HashSet};
use voxel::{ModelVersion, SHAPE_FACES, Symbol};
use voxel_render::{
    gpu::{
        e2_m1::{EditRecord, Observation, Resident, Snapshot, StoreConfig},
        e2_resolve::{
            Camera, DrawList, FrameImage, KIND_SLOPE, ORDINAL, Primitive, SKY, decode_map,
            normal_code,
            r4::{self, Kind, shader},
        },
        tree64_pool::ProbePoint,
    },
    scene::METERS_PER_VOXEL,
};

const MICRO: u32 = 1 << 31;
const BAD: u32 = u32::MAX - 1;
const SHAPE_FAULT: u32 = 1 << 30;

fn cells(p: Primitive) -> impl ExactSizeIterator<Item = IVec3> {
    let (u, v, w, h) = p.quad().map_or((0, 1, 1, 1), |q| {
        let [_, u, v] = q.axes();
        (u, v, q.width, q.height)
    });
    (0..w * h).map(move |i| {
        let mut at = p.source();
        at[u] += i % w;
        at[v] += i / w;
        at
    })
}

fn primitives(s: &Snapshot) -> Result<Vec<Primitive>> {
    let mut result = Vec::new();
    for (&key, slot) in &s.slots {
        let dirs = slot
            .directions
            .iter()
            .enumerate()
            .flat_map(|(d, &n)| std::iter::repeat_n(Some(d as u32), usize::from(n)))
            .chain(std::iter::repeat_n(None, slot.slopes as usize));
        require(
            slot.directions
                .iter()
                .map(|&x| usize::from(x))
                .sum::<usize>()
                + slot.slopes as usize
                == slot.words.len(),
            format_args!("{key:?}: count differs from published word count"),
        )?;
        for (dir, &word) in dirs.zip(&slot.words) {
            let p = Primitive {
                entity: 0,
                node_cell: IVec3::from_array(key) * 16,
                word,
                slope: dir.is_none(),
                address: 0, // Published but not frame-indexed here.
                physical: slot.physical_id.checked_sub(1).ok_or("zero live slot")?,
            };
            require(
                dir.is_none_or(|d| d == (word >> 18) & 7) && p.normal().is_some(),
                format_args!("invalid direction run or template {p:?}"),
            )?;
            result.push(p);
        }
    }
    Ok(result)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Published {
    pub uniform_quad: u64,
    pub mixed_quad: u64,
    pub slope: u64,
    pub visits: u64,
    pub logical_loads: u64,
    pub mixed_stopped_after: BTreeMap<u8, u64>,
}

/// Check every source incidence via the live GPU root. Version, coordinate,
/// and full raw symbol are also checked against the independent CPU authority.
pub fn verify_published(
    resident: &Resident,
    snap: &Snapshot,
    authority: &ModelVersion,
) -> Result<Published> {
    let revision = authority.version();
    require(
        snap.revision == revision && resident.revision() == revision,
        "snapshot, GPU root, and CPU authority revisions differ",
    )?;
    let mut out = Published::default();
    let mut slope_cells = HashSet::new();
    for batch in primitives(snap)?.chunks(4096) {
        let request: Vec<_> = batch
            .iter()
            .copied()
            .flat_map(cells)
            .map(ProbePoint::tree)
            .collect();
        let tree = resident.tree();
        let values = tree.query(&tree.new_probe(&request)?)?;
        require(
            values.len() == request.len(),
            "GPU root query count differs",
        )?;
        let mut cursor = values.into_iter();
        for &p in batch {
            let mut raw = Vec::new();
            let kind = if p.slope { Kind::Slope } else { Kind::Quad };
            for at in cells(p) {
                let gpu = cursor.next().ok_or("short GPU root query")?;
                let cpu = authority.symbol_at(at);
                require(
                    gpu.revision() == revision && gpu.raw == u32::from(cpu.0),
                    format_args!("root rev={revision} at {at}: GPU {gpu:?}, CPU {cpu:?}"),
                )?;
                if let Some(q) = p.quad() {
                    require(
                        SHAPE_FACES[usize::from(cpu.shape())].axis_face_area(q.dir) == 1.0,
                        format_args!("{p:?} at {at} has no full source face: {cpu:?}"),
                    )?;
                }
                raw.push(gpu.raw as u16);
                out.visits += 1;
            }
            let material = r4::verify_tree_readback(p.word, kind, raw.iter().copied())
                .map_err(|e| format!("rev={revision} {p:?}: {e:?}"))?;
            // Logical WGSL loads, not physical traffic: the origin may be
            // hoisted and source reads may hit in cache. Shadow validation
            // above probes all cells even if production emit would stop early.
            if p.slope {
                out.logical_loads += u64::from(slope_cells.insert(p.source().to_array()));
            } else {
                let n = raw.len();
                let mut materials = raw.into_iter().map(|word| Symbol(word).material());
                let first = materials.next().ok_or("quad with no source incidence")?;
                let stopped = materials.position(|m| m != first).map(|i| i + 2);
                if let Some(visited) = stopped {
                    *out.mixed_stopped_after
                        .entry(u8::try_from(visited)?)
                        .or_default() += 1;
                }
                out.logical_loads += (1 + stopped.unwrap_or(n)) as u64; // origin + sources
            }
            match (kind, material) {
                (Kind::Quad, Some(_)) => out.uniform_quad += 1,
                (Kind::Quad, None) => out.mixed_quad += 1,
                (Kind::Slope, Some(_)) => out.slope += 1,
                (Kind::Slope, None) => return Err("slope did not produce a summary".into()),
            }
        }
        require(cursor.next().is_none(), "extra GPU root query result")?;
    }
    Ok(out)
}

pub fn same_geometry(a: &Snapshot, b: &Snapshot) -> Result<()> {
    require(a.slots.keys().eq(b.slots.keys()), "mesh keys changed")?;
    for (key, old) in &a.slots {
        let new = &b.slots[key];
        require(
            old.directions == new.directions
                && old.slopes == new.slopes
                && old.words.iter().copied().map(r4::geometry).eq(new
                    .words
                    .iter()
                    .copied()
                    .map(r4::geometry)),
            format_args!("low 23-bit ordered geometry changed at {key:?}"),
        )?;
    }
    Ok(())
}

fn panel(p: Primitive) -> bool {
    p.quad()
        .is_some_and(|q| q.dir == 4 && q.source == tape::BOARD && q.width == 8 && q.height == 8)
}

pub fn fixture_witness(publication: &Snapshot, phase: Phase) -> Result<()> {
    let slots = &publication.slots;
    require(
        slots.len() == 2
            && publication.usage.inline_slots == 1
            && publication.usage.live_blocks == 1
            && slots
                .get(&tape::INLINE_KEY)
                .is_some_and(|s| s.words.len() == 6)
            && slots
                .get(&tape::BOARD_KEY)
                .is_some_and(|s| s.words.len() > 8),
        "synthetic scene must actually allocate Inline and one MicroBlock",
    )?;
    let all = primitives(publication)?;
    let bottom: Vec<_> = all.iter().copied().filter(|&p| panel(p)).collect();
    require(
        bottom.len() == 1 && r4::summary(bottom[0].word) == phase.bottom_summary(),
        format_args!("{phase:?}: missing or stale 8×8 -Z quad that includes the ramp"),
    )?;
    let slopes: Vec<_> = all
        .iter()
        .filter(|p| p.slope && p.source() == tape::RAMP)
        .collect();
    require(
        !slopes.is_empty()
            && slopes
                .iter()
                .all(|p| r4::summary(p.word) == Some(phase.ramp_material())),
        format_args!("{phase:?}: missing or stale ramp triangle summaries"),
    )
}

pub struct Capture {
    pub list: DrawList,
    pub image: FrameImage,
}

impl From<r4::capture::Data> for Capture {
    fn from(data: r4::capture::Data) -> Self {
        Self {
            list: DrawList {
                header: data.header,
                entries: data.entries,
            },
            image: FrameImage {
                width: data.width,
                height: data.height,
                vis: data.vis,
                depth: data.depth,
                resolved: data.resolved,
                source: data.source,
            },
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Pixels {
    pub sky: u64,
    /// Route rows: quad hit, slope hit, missing summary, out-of-quad.
    /// Columns are baseline tree query depths 0/1/2, including shadow reads.
    pub route_and_path: [[u64; 3]; 4],
    pub panel_route_and_path: [[u64; 3]; 4],
    pub inline: u64,
    pub panel: u64,
    pub panel_spot: u64,
    pub panel_ramp: u64,
    pub ramp_slope: u64,
}

/// Identity-pose synthetic source oracle. Intersect the original plane with
/// the CPU f64 camera ray; do not use the candidate or B D32 to choose a cell.
fn source_cell(camera: Camera, p: Primitive, x: u32, y: u32) -> Result<IVec3> {
    let Some(q) = p.quad() else {
        return Ok(p.source());
    };
    let [a, u, v] = q.axes();
    let o = camera.eye / METERS_PER_VOXEL;
    let d = camera.ray(x, y);
    let t = (f64::from(q.source[a] + (q.dir & 1) as i32) - o[a]) / d[a];
    require(
        t.is_finite() && t > 0.0,
        "invalid synthetic independent ray hit",
    )?;
    let hit = o + t * d;
    let mut at = q.source;
    at[u] = (hit[u].floor() as i32).clamp(at[u], at[u] + q.width - 1);
    at[v] = (hit[v].floor() as i32).clamp(at[v], at[v] + q.height - 1);
    Ok(at)
}

fn expect_route(p: Primitive, at: IVec3) -> shader::Route {
    use shader::Route;
    if r4::summary(p.word).is_none() {
        return Route::NoSummary;
    }
    if let Some(q) = p.quad() {
        let [a, u, v] = q.axes();
        let d = at - q.source;
        if d[a] == 0 && (0..q.width).contains(&d[u]) && (0..q.height).contains(&d[v]) {
            Route::QuadFast
        } else {
            Route::OutsideQuad
        }
    } else {
        Route::SlopeFast
    }
}

fn verify_shadow(p: Primitive, detail: shader::Detail, authority: Symbol) -> Result<()> {
    let raw = Symbol(detail.raw);
    require(
        raw == authority && !raw.is_air(),
        format_args!("shadow symbol differs from authority: {raw:?} vs {authority:?}"),
    )?;
    if p.slope {
        let shape = ((p.word >> 12) & 31) as u8;
        require(
            raw.shape() == shape,
            format_args!(
                "shadow slope shape {} != PackedSlopeTri shape {shape} on {p:?}",
                raw.shape()
            ),
        )?;
    }
    if detail.route.fast() {
        require(
            r4::summary(p.word) == Some(raw.material()),
            format_args!(
                "fast summary {:?} != same-version raw {raw:?} on {p:?}",
                r4::summary(p.word)
            ),
        )?;
    }
    Ok(())
}

pub fn same_pixels(a: &Capture, b: &Capture) -> Result<()> {
    require(
        a.list == b.list
            && (a.image.width, a.image.height) == (b.image.width, b.image.height)
            && a.image.vis == b.image.vis
            && a.image.depth == b.image.depth
            && a.image.resolved == b.image.resolved,
        "frame table, visibility, D32 or output word changed",
    )
}

#[derive(Default)]
pub(crate) struct FrozenRoutes {
    /// Prefix geometry: uniform quad, mixed quad, slope.
    pub prefix: [u64; 3],
    /// Kind (quad/slope), actual route, original B path 0/1/2.
    pub route_path: [[[u64; 3]; 4]; 2],
    pub sky: u64,
}

/// Exact parity including source data, without conflating a fast result with
/// its diagnostic tree shadow. The shared f64 gate checks the common source
/// against the independent authority after this verifies actual RGBA words.
pub(crate) fn frozen_routes(
    b: &Capture,
    fast: &Capture,
    primitives: &[Primitive],
) -> Result<FrozenRoutes> {
    let g = &fast.image;
    let source = g.source.as_ref().ok_or("missing R4 audit texture")?;
    let base = b.image.source.as_ref().ok_or("missing B audit texture")?;
    let n = g.width as usize * g.height as usize;
    require(
        [
            g.vis.len(),
            g.depth.len(),
            g.resolved.len(),
            source.len(),
            base.len(),
        ] == [n; 5],
        "incomplete frozen readback",
    )?;
    let mut tally = FrozenRoutes::default();
    for &p in primitives {
        tally.prefix[if p.slope {
            2
        } else {
            usize::from(r4::summary(p.word).is_none())
        }] += 1;
    }
    for (i, (&id, (old, new))) in g.vis.iter().zip(base.iter().zip(source)).enumerate() {
        let out = g.resolved[i];
        if id == SKY {
            require(
                out == SKY && g.depth[i] == 0 && old == &[0; 4] && new == &[0; 4],
                format_args!("frozen sky overwritten at {i}"),
            )?;
            tally.sky += 1;
            continue;
        }
        require(
            out != BAD && out & SHAPE_FAULT == 0 && out & 255 != 0 && id & MICRO == 0,
            format_args!("frozen invalid/zero material at {i}: V={id:08x} out={out:08x}"),
        )?;
        let p = *primitives
            .get((id & ORDINAL) as usize)
            .ok_or("invalid frozen visibility ordinal")?;
        require(
            p.slope == (id & KIND_SLOPE != 0) && p.entity == (out >> 16 & 1),
            format_args!("wrong frozen winner kind/entity at {i}"),
        )?;
        let kind = if p.slope {
            shader::PixelKind::Slope
        } else {
            shader::PixelKind::Quad
        };
        let detail = shader::decode_detail(new[3], kind)
            .map_err(|e| format!("frozen pixel {i}: {e:?}"))?
            .ok_or("missing frozen hit route")?;
        let at = IVec3::new(new[0], new[1], new[2]);
        let raw = Symbol(old[3] as u16);
        verify_shadow(p, detail, raw).map_err(|e| format!("frozen pixel {i}: {e}"))?;
        require(
            old[..3] == new[..3]
                && old[3] as u32 == (new[3] as u32 & shader::BASE_DETAIL_MASK)
                && detail.route == expect_route(p, at)
                && (out & 255) == u32::from(raw.material()),
            format_args!(
                "frozen pixel {i}: B={old:?} R4={new:?} {detail:?} V={id:08x} out={out:08x}"
            ),
        )?;
        tally.route_path[usize::from(p.slope)][detail.route as usize - 1]
            [usize::from(detail.path)] += 1;
    }
    Ok(tally)
}

pub fn verify_pixels(
    view: View,
    configs: [StoreConfig; 2],
    snapshots: [&Snapshot; 2],
    authority: &ModelVersion,
    control: &Capture,
    fast: &Capture,
    production: &Capture,
) -> Result<Pixels> {
    same_pixels(control, fast)?;
    same_pixels(fast, production)?;
    require(
        production.image.source.is_none(),
        "production unexpectedly writes audit texture",
    )?;
    let camera = view.camera();
    let image = &fast.image;
    let base = control
        .image
        .source
        .as_ref()
        .ok_or("missing B audit texture")?;
    let candidate = image
        .source
        .as_ref()
        .ok_or("missing candidate audit texture")?;
    let n = camera.width as usize * camera.height as usize;
    require(
        (image.width, image.height) == (camera.width, camera.height)
            && [
                image.vis.len(),
                image.depth.len(),
                image.resolved.len(),
                base.len(),
                candidate.len(),
            ] == [n; 5],
        "incomplete image readback",
    )?;
    let visible = decode_map(configs, snapshots, &fast.list.header, &fast.list.entries)?;
    let mut out = Pixels::default();
    for i in 0..n {
        let id = image.vis[i];
        let got = image.resolved[i];
        let dst = candidate[i];
        let old = base[i];
        if id == SKY {
            require(
                got == SKY
                    && dst == [0; 4]
                    && old == [0; 4]
                    && shader::decode_detail(dst[3], shader::PixelKind::Sky) == Ok(None),
                format_args!("sky written with proof at pixel {i}"),
            )?;
            out.sky += 1;
            continue;
        }
        if got == BAD {
            require(
                dst == [0; 4]
                    && old == [0; 4]
                    && shader::decode_detail(dst[3], shader::PixelKind::Error) == Ok(None),
                format_args!("error written with proof at pixel {i}"),
            )?;
            return Err(format!("unexpected rejected visibility at pixel {i}").into());
        }
        let p = *visible
            .get((id & ORDINAL) as usize)
            .ok_or("bad visible ordinal")?;
        require(
            id & MICRO == 0 && p.slope == (id & KIND_SLOPE != 0) && p.entity == 0,
            format_args!("pixel {i}: inconsistent winner type/entity"),
        )?;
        let kind = if p.slope {
            shader::PixelKind::Slope
        } else {
            shader::PixelKind::Quad
        };
        let detail = shader::decode_detail(dst[3], kind)
            .map_err(|e| format!("pixel {i}: {e:?}"))?
            .ok_or("missing hit proof")?;
        let xy = [i as u32 % image.width, i as u32 / image.width];
        let at = source_cell(camera, p, xy[0], xy[1])?;
        let expected = authority.symbol_at(at);
        verify_shadow(p, detail, expected).map_err(|e| format!("pixel {xy:?} {p:?}: {e}"))?;
        let normal = p.normal().ok_or("bad primitive normal")?;
        let resolved = u32::from(expected.material()) | (u32::from(normal_code(normal)) << 8);
        require(
            old[..3] == at.to_array()
                && dst[..3] == at.to_array()
                && old[3] as u32 == (dst[3] as u32 & shader::BASE_DETAIL_MASK)
                && got & SHAPE_FAULT == 0
                && got == resolved
                && detail.route == expect_route(p, at),
            format_args!(
                "pixel {xy:?}: p={p:?} cell={at} expected={expected:?}/{resolved:#x}, B={old:?}, R4={dst:?}/{got:#x} {detail:?}"
            ),
        )?;
        out.route_and_path[detail.route as usize - 1][usize::from(detail.path)] += 1;
        out.inline += u64::from(p.source() == tape::INLINE && p.address & MICRO == 0);
        let is_panel = panel(p) && p.address & MICRO != 0;
        out.panel += u64::from(is_panel);
        if is_panel {
            out.panel_route_and_path[detail.route as usize - 1][usize::from(detail.path)] += 1;
        }
        out.panel_spot += u64::from(is_panel && at == tape::SPOT);
        out.panel_ramp += u64::from(is_panel && at == tape::RAMP);
        out.ramp_slope += u64::from(p.slope && at == tape::RAMP);
    }
    require(
        match view {
            View::Bottom => {
                out.panel > 0 && out.panel_spot > 0 && out.panel_ramp > 0 && out.inline > 0
            }
            View::Ramp => out.ramp_slope > 0,
        },
        format_args!("{view:?}: required visible witnesses not reached: {out:?}"),
    )?;
    Ok(out)
}

/// Fixed points from the R3 static defects, to inspect separately in the
/// frozen original eight cases. Their Y=-30 report is not B source truth.
pub fn r3_sites(case: &str) -> &'static [[u32; 2]] {
    match case {
        "far" => &[[1294, 725]],
        "graze" => &[[2386, 386], [577, 1124]],
        _ => &[],
    }
}

#[derive(Debug)]
pub struct SiteEvidence {
    pub pixel: [u32; 2],
    pub entity: u32,
    pub geometry: u32,
    pub independent_cell: IVec3,
    pub b_cell: IVec3,
    pub b_raw: u16,
    pub r4_route: shader::Route,
    pub b_path: u8,
    pub mixed_quad: bool,
    pub b_correct: bool,
}

/// The caller supplies the frozen fixture's independent f64 ownership
/// function (including rigid pose), not a D32 reconstruction or R3 UV. Call
/// with same-version root and publication evidence from `verify_published`.
pub fn verify_r3_sites(
    case: &str,
    configs: [StoreConfig; 2],
    snapshots: [&Snapshot; 2],
    sources: [&ModelVersion; 2],
    control: &Capture,
    candidate: &Capture,
    independent: impl Fn([u32; 2], Primitive) -> Result<IVec3>,
) -> Result<Vec<SiteEvidence>> {
    let sites = r3_sites(case);
    if sites.is_empty() {
        return Ok(Vec::new());
    }
    same_pixels(control, candidate)?;
    let b = control
        .image
        .source
        .as_ref()
        .ok_or("missing baseline diagnostic source")?;
    let r4 = candidate
        .image
        .source
        .as_ref()
        .ok_or("missing R4 diagnostic source")?;
    let frame = &candidate.image;
    let visible = decode_map(
        configs,
        snapshots,
        &candidate.list.header,
        &candidate.list.entries,
    )?;
    sites
        .iter()
        .map(|&xy| {
            require(
                xy[0] < frame.width && xy[1] < frame.height,
                "R3 site is outside the frozen frame",
            )?;
            let i = (xy[1] * frame.width + xy[0]) as usize;
            let id = *frame.vis.get(i).ok_or("short V at R3 site")?;
            require(
                id != SKY && id & MICRO == 0,
                format_args!("{case} {xy:?}: missing real R3-site winner"),
            )?;
            let p = *visible
                .get((id & ORDINAL) as usize)
                .ok_or("invalid R3 site ordinal")?;
            let independent_cell = independent(xy, p)?;
            let authority = sources[p.entity as usize];
            let expected = authority.symbol_at(independent_cell);
            let first = authority.symbol_at(p.source()).material();
            let mixed_quad =
                !p.slope && cells(p).any(|at| authority.symbol_at(at).material() != first);
            let old = *b.get(i).ok_or("short B source at R3 site")?;
            let now = *r4.get(i).ok_or("short R4 source at R3 site")?;
            let detail = shader::decode_detail(
                now[3],
                if p.slope {
                    shader::PixelKind::Slope
                } else {
                    shader::PixelKind::Quad
                },
            )
            .map_err(|e| format!("{case} {xy:?}: {e:?}"))?
            .ok_or("missing R4 route at R3 site")?;
            verify_shadow(p, detail, expected)?;
            let b_cell = IVec3::from_array([old[0], old[1], old[2]]);
            let b_raw = old[3] as u16;
            let normal = normal_code(p.normal().ok_or("invalid R3 site primitive normal")?);
            let expected_out =
                u32::from(expected.material()) | (u32::from(normal) << 8) | (p.entity << 16);
            let evidence = SiteEvidence {
                pixel: xy,
                entity: p.entity,
                geometry: r4::geometry(p.word),
                independent_cell,
                b_cell,
                b_raw,
                r4_route: detail.route,
                b_path: detail.path,
                mixed_quad,
                b_correct: b_cell == independent_cell
                    && b_raw == expected.0
                    && frame.resolved.get(i) == Some(&expected_out),
            };
            require(
                snapshots[p.entity as usize].revision == authority.version()
                    && evidence.b_correct
                    && old[..3] == now[..3]
                    && old[3] as u32 == (now[3] as u32 & shader::BASE_DETAIL_MASK)
                    && detail.route == expect_route(p, independent_cell)
                    && (detail.route == shader::Route::NoSummary) == mixed_quad,
                format_args!("{case} R3 site differs: {evidence:?}"),
            )?;
            Ok(evidence)
        })
        .collect()
}

fn expected(snap: &Snapshot, key: Option<&[i32; 3]>) -> Observation {
    let slot = key.and_then(|k| snap.slots.get(k).map(|s| (k, s)));
    Observation {
        tree_revision: snap.revision,
        mesh_revision: snap.revision,
        physical_id: slot.map_or(0, |(_, s)| s.physical_id),
        primitives: slot.map_or(0, |(_, s)| s.words.len() as u32),
        digest: slot.map_or(2166136261, |(&k, s)| s.checksum(k)),
    }
}

pub fn verify_receipt(
    edit: &EditRecord,
    logical_keys: &[[i32; 3]],
    before: &Snapshot,
    after: &Snapshot,
) -> Result<()> {
    let n = edit.audit_ids.len();
    require(
        n > 0
            && n == edit.old.len()
            && n == edit.after.len()
            && n == edit.dirty.node16.len()
            && edit.audit_ids.windows(2).all(|p| p[0] < p[1])
            && edit.revision == after.revision
            && edit.ticket.observed_done().is_some(),
        format_args!("incomplete or unconfirmed revision observation: {edit:?}"),
    )?;
    for ((&id, &old), &new) in edit.audit_ids.iter().zip(&edit.old).zip(&edit.after) {
        let key = logical_keys.get(id as usize);
        require(
            key.map_or(edit.faults != 0, |k| edit.dirty.node16.contains(k))
                && old == expected(before, key)
                && new == expected(after, key),
            format_args!(
                "joint GPU receipt id {id} {key:?} changed {old:?} to {new:?}, expected {:?} to {:?}",
                expected(before, key),
                expected(after, key)
            ),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_material_does_not_allow_wrong_slope_shape_or_stale_summary() {
        let shape = 2;
        let p = Primitive {
            entity: 0,
            node_cell: IVec3::ZERO,
            word: r4::with_summary(shape << 12, Some(0)),
            slope: true,
            address: 0,
            physical: 0,
        };
        let detail = |source: Symbol| shader::Detail {
            raw: source.0,
            path: 2,
            route: shader::Route::SlopeFast,
        };
        let wrong_shape = Symbol::new(3, 0);
        assert!(
            verify_shadow(p, detail(wrong_shape), wrong_shape)
                .unwrap_err()
                .to_string()
                .contains("slope shape")
        );
        let recolor = Symbol::new(shape as u8, 255);
        assert!(
            verify_shadow(p, detail(recolor), recolor)
                .unwrap_err()
                .to_string()
                .contains("fast summary")
        );
        let fresh = Symbol::new(shape as u8, 0);
        assert!(verify_shadow(p, detail(fresh), fresh).is_ok());
    }
}
