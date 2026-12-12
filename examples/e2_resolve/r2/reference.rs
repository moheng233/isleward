//! R0 is an independent count oracle, not input to the R2 edge schedule.
use crate::Result;
use std::{collections::HashMap, fs, path::Path};

pub(crate) const STAGES: [&str; 3] = ["published", "prefix", "winner"];
pub(crate) const KINDS: [&str; 2] = ["quad", "slope"];
pub(crate) const POLICIES: [&str; 3] = [
    "shared_demand",
    "force_cross8_closure",
    "force_any_boundary8",
];

const SPLIT_HEADER: &str = "case,entity,revision,stage,kind,policy,primitives,perimeter_edges,base_triangles,split_primitives,split_edges,interior_sites,extra_triangles,total_triangles,pixels_on_split_primitives,center_fan_extra_triangles,center_fan_total_triangles";
const FRAME_HEADER: &str = "case,fixture_hash,width,height,screen_pixels,sky_pixels,prefix_island,prefix_hull,prefix_total,draw_vertices,hit_total,hit_island,hit_hull,hit_quad,hit_slope,lookup0,lookup1,lookup2,solid_zero_pixels,frame_list_fnv64,vis_depth_resolve_fnv64";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub primitives: u64,
    pub perimeter_edges: u64,
    pub base: u64,
    pub split_primitives: u64,
    pub split_edges: u64,
    pub interior_sites: u64,
    pub total: u64,
    pub pixels_on_split: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Baseline {
    pub fixture_hash: u64,
    pub extent: [u64; 2],
    pub screen: u64,
    pub sky: u64,
    pub prefix: [u64; 3],
    pub draw_vertices: u64,
    pub hits: [u64; 3],
    pub hits_by_kind: [u64; 2],
    pub lookup: [u64; 3],
    pub zero_material: u64,
    pub frame_hash: u64,
    pub output_hash: u64,
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct RowKey {
    pub case: &'static str,
    pub entity: usize,
    pub revision: u64,
    pub stage: usize,
    pub kind: usize,
    pub policy: usize,
}

pub(crate) struct Reference {
    frames: HashMap<&'static str, Baseline>,
    split: HashMap<RowKey, Counts>,
}

fn csv_fields<const N: usize>(line: &str) -> Result<[&str; N]> {
    line.split(',')
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| format!("expected {N} unquoted columns in R0 row: {line}").into())
}

impl Reference {
    pub fn read(dir: &Path, cases: &[crate::fixture::Case]) -> Result<Self> {
        let cases: HashMap<_, _> = cases.iter().map(|c| (c.id, c)).collect();
        if cases.len() != 8 {
            return Err("expected the eight frozen E2 cases".into());
        }
        let mut out = Self {
            frames: HashMap::new(),
            split: HashMap::new(),
        };
        let path = dir.join("frame-audit.csv");
        let content = fs::read_to_string(&path)?;
        let mut rows = content.lines();
        if rows.next() != Some(FRAME_HEADER) {
            return Err(format!("not the expected R0 frame audit: {}", path.display()).into());
        }
        for line in rows {
            let [
                id,
                fh,
                w,
                h,
                pixels,
                sky,
                pi,
                ph,
                pt,
                vertices,
                hit,
                hi,
                hh,
                hq,
                hs,
                l0,
                l1,
                l2,
                zero,
                fh0,
                fh1,
            ] = csv_fields(line)?;
            let case = cases.get(id).ok_or("R0 frame is not a frozen case")?;
            let expected = Baseline {
                fixture_hash: u64::from_str_radix(fh, 16)?,
                extent: [w.parse()?, h.parse()?],
                screen: pixels.parse()?,
                sky: sky.parse()?,
                prefix: [pi.parse()?, ph.parse()?, pt.parse()?],
                draw_vertices: vertices.parse()?,
                hits: [hit.parse()?, hi.parse()?, hh.parse()?],
                hits_by_kind: [hq.parse()?, hs.parse()?],
                lookup: [l0.parse()?, l1.parse()?, l2.parse()?],
                zero_material: zero.parse()?,
                frame_hash: u64::from_str_radix(fh0, 16)?,
                output_hash: u64::from_str_radix(fh1, 16)?,
            };
            if expected.fixture_hash != case.hash
                || expected.extent != [case.camera.width.into(), case.camera.height.into()]
                || out.frames.insert(case.id, expected).is_some()
            {
                return Err(format!("duplicate or different R0 fixture: {line}").into());
            }
        }
        let path = dir.join("splits.csv");
        let content = fs::read_to_string(&path)?;
        let mut rows = content.lines();
        if rows.next() != Some(SPLIT_HEADER) {
            return Err(format!(
                "expected enhanced R0 (including closure), not {}",
                path.display()
            )
            .into());
        }
        for line in rows {
            let [
                id,
                entity,
                rev,
                stage,
                kind,
                policy,
                np,
                perimeter,
                base,
                split,
                edges,
                sites,
                extra,
                total,
                pix,
                _,
                _,
            ] = csv_fields(line)?;
            let Some(policy) = POLICIES.iter().position(|&s| s == policy) else {
                continue;
            };
            let case = cases.get(id).ok_or("R0 split is not a frozen case")?;
            let entity = entity.parse::<usize>()?;
            let revision = rev.parse::<u64>()?;
            let stage = STAGES
                .iter()
                .position(|&s| s == stage)
                .ok_or("unknown R0 stage")?;
            let kind = KINDS
                .iter()
                .position(|&s| s == kind)
                .ok_or("unknown R0 primitive kind")?;
            let counts = Counts {
                primitives: np.parse()?,
                perimeter_edges: perimeter.parse()?,
                base: base.parse()?,
                split_primitives: split.parse()?,
                split_edges: edges.parse()?,
                interior_sites: sites.parse()?,
                total: total.parse()?,
                pixels_on_split: if stage == 2 { Some(pix.parse()?) } else { None },
            };
            if case
                .snapshots
                .get(entity)
                .is_none_or(|s| s.version() != revision)
                || (stage != 2 && !pix.is_empty())
                || counts.total.checked_sub(counts.base) != Some(extra.parse()?)
                || counts.interior_sites != extra.parse()?
                || out
                    .split
                    .insert(
                        RowKey {
                            case: case.id,
                            entity,
                            revision,
                            stage,
                            kind,
                            policy,
                        },
                        counts,
                    )
                    .is_some()
            {
                return Err(format!("invalid or duplicate R0 row: {line}").into());
            }
        }
        if out.frames.len() != cases.len() || out.split.len() != cases.len() * 2 * 3 * 2 * 3 {
            return Err(
                "incomplete frame or enhanced split oracle; expected eight frozen cases".into(),
            );
        }
        Ok(out)
    }

    pub fn frame(&mut self, case: &'static str, actual: Baseline) -> Result<()> {
        let expected = self
            .frames
            .remove(case)
            .ok_or("missing frozen B frame oracle")?;
        if expected != actual {
            return Err(
                format!("B changed at {case}: expected={expected:?}, actual={actual:?}").into(),
            );
        }
        Ok(())
    }

    pub fn split(&mut self, key: RowKey, actual: Counts) -> Result<Counts> {
        let expected = self
            .split
            .remove(&key)
            .ok_or_else(|| format!("missing R0 row {key:?}"))?;
        if expected != actual {
            return Err(format!("R2 emission differs from independent R0 row {key:?}: expected={expected:?}, actual={actual:?}").into());
        }
        Ok(expected)
    }

    pub fn finish(self) -> Result<()> {
        if !self.frames.is_empty() || !self.split.is_empty() {
            return Err("unused R0 case/strategy rows".into());
        }
        Ok(())
    }
}
