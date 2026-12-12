//! Exact physical preparation proof, outside all performance intervals.
use super::{
    capture as parity, prepare, require_static,
    schedule::{Arm, CASES, Order},
};
use crate::{
    Result, audit,
    bench::ReworkMode,
    camera, fixture,
    r4::{
        self,
        frozen::{SceneLayout, capture, visit_scenes},
    },
};
use bootstarp_render::OffscreenDevice;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use voxel_render::gpu::{
    e2_m1::Engine,
    e2_resolve::{DrawList, Frame, Renderer, SparseDrawList},
};

const MAP: &str = "r6-static-map.le";
const STREAM: &str = "r6-static-sparse.le";
const HEADER: &str = "order,case_index,case,arm_id,arm,arm_position,map,sparse,map_fnv,image_fnv,v0,v1,compact_marker,raster_marker,out_marker";

fn map_words(list: &DrawList) -> impl Iterator<Item = u32> + '_ {
    list.header
        .into_iter()
        .chain(list.entries.iter().flatten().copied())
}

fn stream_words(list: &SparseDrawList) -> impl Iterator<Item = u32> + '_ {
    list.commands.iter().flatten().copied().chain(
        list.triangles()
            .map(|t| (t.ordinal << 4) | u32::from(t.local)),
    )
}

fn save_words(path: &Path, words: impl Iterator<Item = u32>) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for w in words {
        out.write_all(&w.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

pub(super) fn dump_stream(path: &Path, stream: &SparseDrawList) -> Result<()> {
    save_words(path, stream_words(stream))
}

fn read_words(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path)?;
    let (words, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(format!("malformed layout anchor: {}", path.display()).into());
    }
    Ok(words.iter().copied().map(u32::from_le_bytes).collect())
}

fn exact(label: &str, reference: &[u32], actual: impl Iterator<Item = u32>) -> Result<()> {
    let mut count = 0;
    for (i, got) in actual.enumerate() {
        if reference.get(i).copied() != Some(got) {
            return Err(format!(
                "{label} word {i}: static={:08x?} current={got:08x}",
                reference.get(i)
            )
            .into());
        }
        count = i + 1;
    }
    if count != reference.len() {
        return Err(format!("{label}: static {} words, current {count}", reference.len()).into());
    }
    Ok(())
}

pub(super) struct Anchor {
    map: Vec<u32>,
    stream: Vec<u32>,
}

impl Anchor {
    pub(super) fn save(folder: &Path, list: &DrawList, stream: &SparseDrawList) -> Result<()> {
        save_words(&folder.join(MAP), map_words(list))?;
        dump_stream(&folder.join(STREAM), stream)
    }

    pub(super) fn read(folder: &Path) -> Result<Self> {
        Ok(Self {
            map: read_words(&folder.join(MAP))?,
            stream: read_words(&folder.join(STREAM))?,
        })
    }

    fn check(
        &self,
        queue: &wgpu::Queue,
        frame: &Frame<'_>,
        list: &DrawList,
        arm: Arm,
        at: &Path,
    ) -> Result<()> {
        if let Err(err) = exact("physical DrawList", &self.map, map_words(list)) {
            save_words(&at.with_extension("actual-map.le"), map_words(list))?;
            return Err(format!("{}: {err}", at.display()).into());
        }
        match (arm.sparse(), frame.sparse_draw_list(queue)?) {
            (true, Some(stream)) => {
                if let Err(err) = exact(
                    "physical sparse commands/stream",
                    &self.stream,
                    stream_words(&stream),
                ) {
                    dump_stream(&at.with_extension("actual-sparse.le"), &stream)?;
                    return Err(format!("{}: {err}", at.display()).into());
                }
            }
            (false, None) => (),
            _ => return Err(format!("{}: unexpected sparse resources", at.display()).into()),
        }
        Ok(())
    }

    /// Compare the real calibrated/sampled frame after all bracketed windows.
    pub(super) fn check_frame(
        &self,
        queue: &wgpu::Queue,
        frame: &Frame<'_>,
        arm: Arm,
        at: &Path,
    ) -> Result<()> {
        self.check(queue, frame, &frame.draw_list(queue)?, arm, at)
    }
}

fn name(mode: ReworkMode, order: Order) -> String {
    let mode = match mode {
        ReworkMode::Timed => "timed",
        ReworkMode::Queryless => "queryless",
    };
    format!("layout-{mode}-{}", order.tag())
}

pub(super) fn require_receipt(dir: &Path, mode: ReworkMode, order: Order) -> Result<()> {
    let path = dir.join(format!("{}.csv", name(mode, order)));
    let text = fs::read_to_string(&path)?;
    let mut rows = text.lines();
    if rows.next() != Some(HEADER) {
        return Err("bad R6 layout receipt header".into());
    }
    for i in order.indices() {
        for (pos, arm) in order.arms(i).into_iter().enumerate() {
            let status = if arm.sparse() {
                "exact"
            } else {
                "not_applicable"
            };
            let prefix = format!(
                "{},{i},{},{},{},{pos},exact,{status},",
                order.tag(),
                CASES[i],
                arm as u8,
                arm.tag()
            );
            if !rows.next().is_some_and(|line| line.starts_with(&prefix)) {
                return Err(format!("incomplete R6 layout receipt: {}", path.display()).into());
            }
        }
    }
    if rows.next().is_some() {
        return Err("extra R6 layout rows".into());
    }
    Ok(())
}

fn markers(g: &OffscreenDevice, frame: &Frame<'_>) -> Result<[u32; 3]> {
    let mut words = [0; 3];
    for (i, value) in words.iter_mut().enumerate() {
        let mut e = g.device.create_command_encoder(&Default::default());
        match i {
            0 => frame.encode_compact_marker(&mut e, None),
            1 => frame.encode_raster_marker(&mut e, None),
            _ => frame.encode_marker(&mut e, None),
        }
        g.queue
            .submit([e.finish()])
            .ok_or("R6 layout marker submission failed")?;
        *value = frame.check_marker(&g.queue)?;
    }
    Ok(words)
}

pub(super) fn run(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    r: &Renderer,
    fixture: &fixture::Fixture,
    dir: &Path,
    order: Order,
    mode: ReworkMode,
) -> Result<()> {
    require_static(dir)?;
    let name = name(mode, order);
    let mut log = BufWriter::new(File::create_new(dir.join(format!("{name}.csv")))?);
    writeln!(log, "{HEADER}")?;
    visit_scenes(
        g,
        engines,
        r,
        fixture,
        &order.indices(),
        false,
        SceneLayout::R6Canonical,
        |i, raw, packed| {
            let id = raw.case.id;
            let folder = dir.join(id);
            let anchor = Anchor::read(&folder)?;
            let view = camera(raw.case.camera);
            let mut base = None;
            for (pos, arm) in order.arms(i).into_iter().enumerate() {
                let s = if arm.packed() { packed } else { raw };
                let f = prepare(s, view, arm, false)?;
                let got = capture(s, &f, false)?;
                let evidence = folder.join(format!("{name}-{}", arm.tag()));
                anchor.check(&g.queue, &f, &got.list, arm, &evidence)?;
                if arm == Arm::FixedRaw {
                    if let Err(err) = r4::golden::raw(id, &got) {
                        parity::dump(&evidence.with_extension("actual.frame.le"), &got)?;
                        return Err(err);
                    }
                }
                if let Some(base) = &base {
                    if let Err(err) = parity::core_equal(base, &got) {
                        parity::dump(&evidence.with_extension("first.frame.le"), base)?;
                        parity::dump(&evidence.with_extension("actual.frame.le"), &got)?;
                        return Err(err);
                    }
                }
                let map = audit::hash(got.list.entries.iter().flatten().copied());
                let image = audit::fimg(&got.image);
                let [v0, v1] = f.submitted_vertices(&g.queue)?;
                let [c, v, m] = markers(g, &f)?;
                let status = if arm.sparse() {
                    "exact"
                } else {
                    "not_applicable"
                };
                writeln!(
                    log,
                    "{},{i},{id},{},{},{pos},exact,{status},{map:016x},{image:016x},{v0},{v1},{c:08x},{v:08x},{m:08x}",
                    order.tag(),
                    arm as u8,
                    arm.tag()
                )?;
                log.flush()?;
                if base.is_none() {
                    base = Some(got);
                }
            }
            Ok(())
        },
    )?;
    println!("run end r6_layout=exact order={}", order.tag());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::exact;

    #[test]
    fn same_count_but_different_address_is_not_the_same_physical_map() {
        let expected = [0, 8, 0x80000001, 13];
        assert!(exact("map", &expected, expected.into_iter()).is_ok());
        let got = [0, 9, 0x80000001, 13];
        let e = exact("map", &expected, got.into_iter())
            .unwrap_err()
            .to_string();
        assert!(e.contains("word 1"));
        assert!(exact("map", &expected, got.into_iter().take(2)).is_err());
    }
}
