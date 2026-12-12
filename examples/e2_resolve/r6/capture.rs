//! The four-arm parity proof. The shared f64 audit sees the actual Raw tuple
//! only after every candidate's own readback and R4 routes have been checked.
use super::{hard, layout, prepare, schedule::Arm};
use crate::{Result, audit, r1, r4};
use bootstarp_render::scene::RigidPose;
use std::{
    cell::RefCell,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use voxel_render::gpu::{
    e2_m1::StoreConfig,
    e2_resolve::{
        Camera, Frame, FrameImage, Primitive, SKY, SparseDrawList, decode_map, r4 as summary,
    },
};

use r4::{
    audit::Capture,
    frozen::{PairedFrame, capture},
};

const CONFIG: [StoreConfig; 2] = [StoreConfig::ISLAND, StoreConfig::SHIP];
const HEADER: &str = "case,frame,arm,diag_repeats,prod_repeats,quads,slopes,skirts,v0,v1,frame_header,map_fnv,image_fnv,quad_fast,slope_fast,no_summary,outside_quad,sky,map_marker_words,v_marker_words,out_marker_words,sparse_marker_words";

pub(crate) struct AuditCase<'a> {
    packed: &'a audit::Scene<'a>,
    folder: PathBuf,
    slow: bool,
    frames: RefCell<BufWriter<File>>,
    hard: hard::Gate,
}

#[derive(Default)]
struct Counts {
    quads: u64,
    slopes: u64,
    skirts: u64,
    sparse_vertices: [u64; 2],
}

fn population(
    raw: &audit::Scene<'_>,
    packed: &audit::Scene<'_>,
    original: &[Primitive],
    candidate: &[Primitive],
) -> Result<Counts> {
    if original.len() != candidate.len() {
        return Err("different Raw/Summary prefix lengths".into());
    }
    let mut n = Counts::default();
    for (i, (&a, &b)) in original.iter().zip(candidate).enumerate() {
        let e = a.entity as usize;
        let flags = raw.edges[e].flags_at(a.address) >> 4;
        let packed_flags = packed.edges[b.entity as usize].flags_at(b.address) >> 4;
        if a.entity != b.entity
            || a.slope != b.slope
            || a.address != b.address
            || a.word != summary::geometry(b.word)
            || flags != packed_flags
        {
            return Err(format!(
                "R6 ordinal {i}: Raw={a:?}/B{flags:x} Summary={b:?}/B{packed_flags:x}"
            )
            .into());
        }
        if a.slope {
            n.slopes += 1;
            n.sparse_vertices[e] += 3;
        } else {
            n.quads += 1;
            n.skirts += u64::from(flags.count_ones());
            n.sparse_vertices[e] += 6 * (1 + u64::from(flags.count_ones()));
        }
    }
    Ok(n)
}

fn pixels<T: PartialEq + std::fmt::Debug>(
    want: &[T],
    got: &[T],
    width: u32,
    field: &str,
) -> Result<()> {
    if want.len() != got.len() {
        return Err(format!("{field}: lengths {} != {}", want.len(), got.len()).into());
    }
    if let Some((i, (a, b))) = want.iter().zip(got).enumerate().find(|(_, (a, b))| a != b) {
        let w = width as usize;
        return Err(format!(
            "{field} pixel=({},{}): Raw={a:?}, candidate={b:?}",
            i % w,
            i / w
        )
        .into());
    }
    Ok(())
}

pub(super) fn core_equal(want: &Capture, got: &Capture) -> Result<()> {
    if want.list.header != got.list.header {
        return Err(format!(
            "frame header {:?} != {:?}",
            want.list.header, got.list.header
        )
        .into());
    }
    if want.list.entries != got.list.entries {
        let first = want
            .list
            .entries
            .iter()
            .zip(&got.list.entries)
            .position(|(a, b)| a != b);
        return Err(format!(
            "frame entries differ: first ordinal={first:?}, lengths {} / {}",
            want.list.entries.len(),
            got.list.entries.len()
        )
        .into());
    }
    let (a, b) = (&want.image, &got.image);
    if (a.width, a.height) != (b.width, b.height) {
        return Err("R6 unequal image extents".into());
    }
    pixels(&a.vis, &b.vis, a.width, "V")?;
    pixels(&a.depth, &b.depth, a.width, "D32")?;
    pixels(&a.resolved, &b.resolved, a.width, "Resolve")
}

pub(super) fn dump(path: &Path, capture: &Capture) -> Result<()> {
    let mut w = BufWriter::new(File::create_new(path)?);
    let a = &capture.image;
    w.write_all(b"R6FIMG1\0")?;
    let head = [
        a.width,
        a.height,
        u32::try_from(capture.list.entries.len())?,
        u32::from(a.source.is_some()),
    ];
    for v in head
        .into_iter()
        .chain(capture.list.header)
        .chain(capture.list.entries.iter().flatten().copied())
        .chain(a.vis.iter().chain(&a.depth).chain(&a.resolved).copied())
        .chain(a.source.iter().flatten().flatten().map(|&v| v as u32))
    {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn hex_words(ws: &[u32]) -> String {
    ws.iter()
        .map(|w| format!("{w:08x}"))
        .collect::<Vec<_>>()
        .join(":")
}

struct MarkerWords {
    map: [u32; 3],
    vis: [u32; 4],
    out: [u32; 4],
    sparse: Option<[u32; 3]>,
}

impl MarkerWords {
    /// Export raw producer operands, not the GPU sink or a second shader.
    /// `review.py` independently evaluates the two marker WGSLs using these.
    fn from_production(a: &Capture, sparse: Option<[u32; 3]>) -> Result<Self> {
        let (w, h) = (a.image.width as usize, a.image.height as usize);
        let (x, y) = (w / 2, h / 2);
        if x + 8 >= w || y < 8 || a.image.vis.len() != w * h || a.image.resolved.len() != w * h {
            return Err("invalid R6 marker texture extent".into());
        }
        let coords = [
            (x, y),
            (x / 2, y / 2),
            (x + x / 2, y + y / 2),
            (x + 8, y - 8),
        ];
        let sample = |tex: &[u32]| coords.map(|(x, y)| tex[y * w + x]);
        let entries = &a.list.entries;
        Ok(Self {
            map: if entries.is_empty() {
                [0; 3]
            } else {
                [
                    entries[0][1],
                    entries[entries.len() / 2][1],
                    entries[entries.len() - 1][1],
                ]
            },
            vis: sample(&a.image.vis),
            out: sample(&a.image.resolved),
            sparse,
        })
    }

    fn cells(&self) -> String {
        format!(
            "{},{},{},{}",
            hex_words(&self.map),
            hex_words(&self.vis),
            hex_words(&self.out),
            self.sparse
                .as_ref()
                .map_or_else(|| "-".into(), |w| hex_words(w))
        )
    }
}

struct DrawEvidence {
    vertices: [u64; 2],
    /// `draw[9]`, `triangles[draw[9]/2]`, `triangles[draw[9]-1]`.
    /// The shader also consumes draw[0/4] (the validated vertex counts) and
    /// draw[8/10] (both validated zero by sparse_draw_list's reader).
    sparse_marker: Option<[u32; 3]>,
}

fn checked_draws(
    s: &audit::Scene<'_>,
    arm: Arm,
    f: &Frame<'_>,
    a: &Capture,
    counts: &Counts,
    sparse_raw: &mut Option<SparseDrawList>,
    evidence: &Path,
) -> Result<DrawEvidence> {
    let got = f.submitted_vertices(&s.g.queue)?; // includes sticky status
    let want = if arm.sparse() {
        counts.sparse_vertices
    } else {
        [a.list.header[1], a.list.header[5]].map(|n| u64::from(n) * 30)
    };
    let sparse_marker = match (arm.sparse(), f.sparse_draw_list(&s.g.queue)?) {
        (true, Some(draw)) => {
            let check = r1::verify_stream(s, &a.list, &draw);
            if check.is_err() || sparse_raw.as_ref().is_some_and(|b| b != &draw) || got != want {
                layout::dump_stream(&evidence.with_extension("actual.draw.le"), &draw)?;
                if let Some(base) = sparse_raw.as_ref() {
                    layout::dump_stream(&evidence.with_extension("first-raw.draw.le"), base)?;
                }
                check?;
                return Err(format!(
                    "R6 {} stream/draw mismatch: actual={got:?} expected={want:?}",
                    arm.tag()
                )
                .into());
            }
            let len = draw.triangles().len();
            let word = |i| -> Result<u32> {
                let t = draw
                    .triangles()
                    .nth(i)
                    .ok_or("missing triangle marker token")?;
                Ok((t.ordinal << 4) | u32::from(t.local))
            };
            let operands = if len == 0 {
                [0; 3]
            } else {
                [u32::try_from(len)?, word(len / 2)?, word(len - 1)?]
            };
            if sparse_raw.is_none() {
                if arm != Arm::SparseRaw {
                    return Err("R6 sparse continuum lacks a Raw control".into());
                }
                *sparse_raw = Some(draw);
            }
            Some(operands)
        }
        (false, None) if got == want && [a.list.header[0], a.list.header[4]] == [30; 2] => None,
        _ => {
            return Err(format!(
                "bad {} indirect state: actual={got:?} expected={want:?}",
                arm.tag()
            )
            .into());
        }
    };
    Ok(DrawEvidence {
        vertices: got,
        sparse_marker,
    })
}

impl<'a> AuditCase<'a> {
    pub(super) fn preflight(out: &Path, name: &str, slow: bool) -> Result<()> {
        let folder = out.join(name);
        if slow {
            if !fs::symlink_metadata(&folder)?.is_dir() {
                return Err(
                    format!("not an R6 static output directory: {}", folder.display()).into(),
                );
            }
            hard::require_empty_slow_outputs(&folder)
        } else {
            hard::require_absent(&folder)
        }
    }

    pub(super) fn new(packed: &'a audit::Scene<'a>, out: &Path, slow: bool) -> Result<Self> {
        let case = packed.case.id;
        let folder = out.join(case);
        if slow {
            Self::preflight(out, case, true)?;
        } else {
            fs::create_dir(&folder)?;
        }
        let phase = if slow { "slow" } else { "static" };
        let path = folder.join(format!("r6-{phase}-frames.csv"));
        let mut frames = BufWriter::new(File::create_new(path)?);
        writeln!(frames, "{HEADER}")?;
        let hard = hard::Gate::new(case, &folder, slow)?;
        Ok(Self {
            packed,
            folder,
            slow,
            frames: RefCell::new(frames),
            hard,
        })
    }

    /// `sweep` is None for the frozen static camera; this same method is
    /// called by the shared temporal driver at its actual camera per step.
    pub(crate) fn paired_frame(
        &self,
        raw: &audit::Scene<'_>,
        c: Camera,
        sweep: Option<u32>,
    ) -> Result<PairedFrame> {
        if self.slow != sweep.is_some() || raw.case.id != self.packed.case.id {
            return Err("R6 paired capture identity/phase mismatch".into());
        }
        let base_frame = prepare(raw, c, Arm::FixedRaw, true)?;
        let base = capture(raw, &base_frame, true)?;
        let case = raw.case.id;
        let frame_id = sweep.map_or_else(|| "static".into(), |i| i.to_string());
        let reps = if self.slow { 1 } else { 3 };
        let decode = |s: &audit::Scene<'_>| {
            decode_map(CONFIG, s.snap, &base.list.header, &base.list.entries)
        };
        let check_base = || -> Result<_> {
            if !self.slow {
                r4::golden::raw(case, &base)?;
            }
            let p0 = decode(raw)?;
            let p1 = decode(self.packed)?;
            let counts = population(raw, self.packed, &p0, &p1)?;
            Ok((p0, p1, counts))
        };
        let (p0, p1, counts) = match check_base() {
            Ok(ok) => ok,
            Err(err) => {
                dump(
                    &self
                        .folder
                        .join(format!("r6-{frame_id}-frozen-anchor.frame.le")),
                    &base,
                )?;
                return Err(format!("{case}/{frame_id} frozen draw anchor: {err}").into());
            }
        };
        let header = hex_words(&base.list.header);
        let map_fnv = audit::hash(base.list.entries.iter().flatten().copied());
        let image_fnv = audit::fimg(&base.image);
        let sky = base.image.vis.iter().filter(|&&v| v == SKY).count() as u64;
        let mut sparse_raw = None;
        let mut ref_routes: Option<Vec<u8>> = None;
        for arm in Arm::ALL {
            let s = if arm.packed() { self.packed } else { raw };
            let diagnostic = if arm == Arm::FixedRaw {
                None
            } else {
                Some(prepare(s, c, arm, true)?)
            };
            let f = diagnostic.as_ref().unwrap_or(&base_frame);
            let mut production = None;
            let mut bins = [0_u64; 4];
            for rep in 0..=reps {
                let prod = rep == reps;
                let prod_frame = if prod {
                    Some(prepare(s, c, arm, false)?)
                } else {
                    None
                };
                let drawn = prod_frame.as_ref().unwrap_or(f);
                let owned = if arm == Arm::FixedRaw && rep == 0 {
                    None
                } else {
                    Some(capture(s, drawn, !prod)?)
                };
                let a = owned.as_ref().unwrap_or(&base);
                let evidence = self
                    .folder
                    .join(format!("r6-{frame_id}-{}-{rep}", arm.tag()));
                let outcome = (|| -> Result<_> {
                    core_equal(&base, a)?;
                    if prod {
                        if a.image.source.is_some() {
                            return Err("production unexpectedly has sources".into());
                        }
                    } else if arm.packed() {
                        // Validate the actual high-byte route/shadow before any compare.
                        let tally = r4::audit::frozen_routes(&base, a, &p1)?;
                        let source = a.image.source.as_ref().ok_or("missing R4 source")?;
                        let route = |word: &[i32; 4]| (word[3] as u32 >> 24) as u8;
                        if let Some(raw_route) = &ref_routes {
                            if let Some(i) = raw_route
                                .iter()
                                .copied()
                                .zip(source.iter().map(route))
                                .position(|(x, y)| x != y)
                            {
                                let w = c.width as usize;
                                return Err(
                                    format!("R4 route changed at ({},{})", i % w, i / w).into()
                                );
                            }
                        } else {
                            ref_routes = Some(source.iter().map(route).collect());
                        }
                        if tally.sky != sky {
                            return Err("R6 candidate sky count drift".into());
                        }
                        if rep == 0 {
                            for by_kind in tally.route_path {
                                for (count, paths) in bins.iter_mut().zip(by_kind) {
                                    *count += paths.into_iter().sum::<u64>();
                                }
                            }
                        }
                    } else {
                        let x = base.image.source.as_deref().ok_or("missing Raw source")?;
                        let y = a
                            .image
                            .source
                            .as_deref()
                            .ok_or("missing candidate Raw source")?;
                        pixels(x, y, c.width, "source")?;
                    }
                    let got = checked_draws(s, arm, drawn, a, &counts, &mut sparse_raw, &evidence)?;
                    Ok(if prod {
                        Some((
                            got.vertices,
                            MarkerWords::from_production(a, got.sparse_marker)?,
                        ))
                    } else {
                        None
                    })
                })();
                match outcome {
                    Ok(Some(evidence)) => production = Some(evidence),
                    Ok(None) => (),
                    Err(err) => {
                        dump(&evidence.with_extension("raw.frame.le"), &base)?;
                        dump(&evidence.with_extension("actual.frame.le"), a)?;
                        return Err(format!(
                            "{case}/{frame_id}/{} repeat={rep} production={prod}: {err}",
                            arm.tag()
                        )
                        .into());
                    }
                }
            }
            let ([v0, v1], marker) = production.ok_or("no actual R6 production draws")?;
            let [qf, sf, no, outside] = bins;
            let Counts {
                quads,
                slopes,
                skirts,
                ..
            } = counts;
            let mut log = self.frames.borrow_mut();
            writeln!(
                log,
                "{case},{frame_id},{},{reps},1,{quads},{slopes},{skirts},{v0},{v1},{header},{map_fnv:016x},{image_fnv:016x},{qf},{sf},{no},{outside},{sky},{}",
                arm.tag(),
                marker.cells()
            )?;
            log.flush()?;
        }
        if !self.slow {
            let stream = sparse_raw
                .as_ref()
                .ok_or("missing sparse static layout anchor")?;
            layout::Anchor::save(&self.folder, &base.list, stream)?;
        }
        Ok(PairedFrame {
            list: base.list,
            image: base.image,
            primitives: p0,
        })
    }

    pub(super) fn finish_static(&self) -> Result<()> {
        self.hard.finish_static()
    }

    /// Called only from `audit::slow_cases` after flushing the original files.
    pub(crate) fn hard_step(
        &self,
        frame: u32,
        c: Camera,
        poses: [RigidPose; 2],
        p: &[Primitive],
        image: &FrameImage,
        check: &audit::Check,
        bad: usize,
    ) -> Result<()> {
        self.hard.slow_step(frame, c, poses, p, image, check, bad)
    }
}
