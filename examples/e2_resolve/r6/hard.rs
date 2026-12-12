//! Equality to the archived *failures*, not a waiver of the independent gate.
use super::schedule::CASES;
use crate::{Result, audit};
use bootstarp_render::scene::RigidPose;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use voxel_render::{
    gpu::e2_resolve::{Camera, FrameImage, ORDINAL, Primitive},
    scene::METERS_PER_VOXEL as M,
};

const ROOT: &str = "reports/e2-resolve-20261211/validated-images";
const ANCHORS: &str = "reports/e2-r6-20261212/frozen-b-slow-own.csv";
const OWN_HEADER: &str = "case,frame,x,y,v,d32,out,gx,gy,gz,source_w,fx,fy,fz";
const STATIC: [(&str, Option<usize>); 3] = [
    ("B-f64.csv", Some(0)),
    ("B-pinholes.csv", Some(0)),
    ("B-tuple.txt", None),
];
const SLOW: [(&str, Option<usize>); 5] = [
    ("slow-B-f64.csv", Some(0)),
    ("slow-B-pinholes.csv", Some(0)),
    ("slow-B-material-events.csv", Some(1)),
    ("slow-B-static-defect-tracks.csv", Some(2)),
    ("slow-B.csv", Some(0)),
];

pub(super) fn require_absent(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
        Ok(_) => Err(format!(
            "refuse to overwrite existing R6 evidence: {}",
            path.display()
        )
        .into()),
    }
}

pub(super) fn require_empty_slow_outputs(path: &Path) -> Result<()> {
    for (file, _) in SLOW {
        require_absent(&path.join(file))?;
    }
    Ok(())
}

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()).into())
}

struct Rows {
    header: Option<String>,
    body: Vec<(u32, String)>,
}

impl Rows {
    fn read(path: &Path, frame_column: Option<usize>) -> Result<Self> {
        let text = read(path)?;
        if !text.is_empty() && !text.ends_with('\n') {
            return Err(format!("partial frozen-check record: {}", path.display()).into());
        }
        let mut lines = text.split_terminator('\n');
        let header = if let Some(c) = frame_column {
            let header = lines.next().ok_or("missing record header")?;
            if header.split(',').nth(c) != Some("frame") {
                return Err(format!("bad frame header {}: {header}", path.display()).into());
            }
            Some(header.to_owned())
        } else {
            None
        };
        let body = lines
            .map(|line| {
                let frame = frame_column.map_or(Ok(0), |col| -> Result<u32> {
                    Ok(line
                        .split(',')
                        .nth(col)
                        .ok_or("missing frame cell")?
                        .parse()?)
                })?;
                if line.is_empty() || frame >= 17 {
                    return Err(
                        format!("invalid frozen-check row {}: {line}", path.display()).into(),
                    );
                }
                Ok((frame, line.to_owned()))
            })
            .collect::<Result<_>>()?;
        Ok(Self { header, body })
    }
}

fn delta(expected: &Rows, actual: &Rows, until: u32, out: &mut String) {
    if expected.header != actual.header {
        let _ = writeln!(
            out,
            "header expected={:?} actual={:?}",
            expected.header, actual.header
        );
    }
    let mut counts = BTreeMap::<&str, usize>::new();
    for (frame, row) in &expected.body {
        if *frame <= until {
            *counts.entry(row).or_default() += 1;
        }
    }
    for (frame, row) in &actual.body {
        match counts.get_mut(row.as_str()) {
            Some(n) if *n != 0 && *frame <= until => *n -= 1,
            _ => {
                let _ = writeln!(out, "new\t{row}");
            }
        }
    }
    for (row, n) in counts {
        for _ in 0..n {
            let _ = writeln!(out, "missing\t{row}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Own {
    frame: u32,
    xy: [u32; 2],
    v: u32,
    d32: u32,
    out: u32,
    gpu: [i32; 4],
    f64_cell: [i32; 3],
}

impl Own {
    fn row(self, case: &str) -> String {
        let Self {
            frame,
            xy: [x, y],
            v,
            d32,
            out,
            gpu: [gx, gy, gz, raw],
            f64_cell: [fx, fy, fz],
        } = self;
        format!(
            "{case},{frame},{x},{y},{v:08x},{d32:08x},{out:08x},{gx},{gy},{gz},{raw},{fx},{fy},{fz}"
        )
    }
}

fn anchors(case: &str) -> Result<Vec<Own>> {
    let source = read(Path::new(ANCHORS))?;
    let mut rows = source.lines();
    if rows.next() != Some(OWN_HEADER) {
        return Err("wrong archived B own-tuple header".into());
    }
    let mut stored = BTreeSet::new();
    let mut out = Vec::new();
    for row in rows {
        let f = row.split(',').collect::<Vec<_>>();
        if f.len() != 14 || !CASES.contains(&f[0]) {
            return Err(format!("invalid B own-tuple row: {row}").into());
        }
        let item = Own {
            frame: f[1].parse()?,
            xy: [f[2].parse()?, f[3].parse()?],
            v: u32::from_str_radix(f[4], 16)?,
            d32: u32::from_str_radix(f[5], 16)?,
            out: u32::from_str_radix(f[6], 16)?,
            gpu: [f[7].parse()?, f[8].parse()?, f[9].parse()?, f[10].parse()?],
            f64_cell: [f[11].parse()?, f[12].parse()?, f[13].parse()?],
        };
        if item.frame >= 17
            || item.xy[0] >= 2560
            || item.xy[1] >= 1440
            || item.f64_cell == item.gpu[..3]
            || !stored.insert((f[0], item.frame, item.xy))
        {
            return Err(format!("invalid/duplicate B own-tuple anchor: {row}").into());
        }
        if f[0] == case {
            out.push(item);
        }
    }
    if stored.len() != 10 {
        return Err(format!(
            "expected all 10 old B own-tuple anchors; got {}",
            stored.len()
        )
        .into());
    }
    out.sort_unstable();
    Ok(out)
}

fn measure_own(
    frame: u32,
    camera: Camera,
    poses: [RigidPose; 2],
    primitives: &[Primitive],
    image: &FrameImage,
    example: &str,
) -> Result<Own> {
    let (x, y) = example
        .split_whitespace()
        .next()
        .and_then(|t| t.strip_prefix("pixel="))
        .and_then(|t| t.split_once(','))
        .ok_or_else(|| format!("missing check coordinates: {example}"))?;
    let (x, y): (u32, u32) = (x.parse()?, y.parse()?);
    if x >= camera.width || y >= camera.height {
        return Err(format!("bad own-tuple coordinates: {example}").into());
    }
    let i = (y * camera.width + x) as usize;
    let v = image.vis[i];
    let p = *primitives
        .get((v & ORDINAL) as usize)
        .ok_or("own tuple: bad V")?;
    let pose = poses[p.entity as usize];
    let eye = pose.inverse_point(camera.eye) / M;
    let dir = pose.rotation().conjugate() * camera.ray(x, y) / M;
    let (cell, ..) = audit::source(p, eye, dir).ok_or("missing f64 own-tuple source")?;
    Ok(Own {
        frame,
        xy: [x, y],
        v,
        d32: image.depth[i],
        out: image.resolved[i],
        gpu: image
            .source
            .as_ref()
            .ok_or("missing raw diagnostic tuple")?[i],
        f64_cell: cell.to_array(),
    })
}

pub(super) struct Gate {
    frozen: PathBuf,
    out: PathBuf,
    case: &'static str,
    tables: Vec<(&'static str, Option<usize>, Rows)>,
    owns: Vec<Own>,
    own_log: Option<RefCell<BufWriter<File>>>,
}

impl Gate {
    pub(super) fn new(case: &'static str, out: &Path, slow: bool) -> Result<Self> {
        let frozen = Path::new(ROOT).join(case);
        let tables: &[(&'static str, Option<usize>)] = if slow { &SLOW } else { &STATIC };
        let tables = tables
            .iter()
            .map(|&(path, col)| Ok((path, col, Rows::read(&frozen.join(path), col)?)))
            .collect::<Result<Vec<_>>>()?;
        let owns = if slow { anchors(case)? } else { Vec::new() };
        let own_log = if slow {
            let mut log = BufWriter::new(File::create_new(out.join("r6-slow-own.csv"))?);
            writeln!(log, "{OWN_HEADER}")?;
            Some(RefCell::new(log))
        } else {
            None
        };
        Ok(Self {
            frozen,
            out: out.to_owned(),
            case,
            tables,
            owns,
            own_log,
        })
    }

    fn compare_prefix(&self, frame: u32, diff: &mut String) -> Result<()> {
        for (path, col, want) in &self.tables {
            let got = Rows::read(&self.out.join(path), *col)?;
            let mut part = String::new();
            delta(want, &got, frame, &mut part);
            if !part.is_empty() {
                writeln!(diff, "[{path}]")?;
                diff.push_str(&part);
            }
        }
        Ok(())
    }

    fn finish(&self, frame: u32, diff: String) -> Result<()> {
        if diff.is_empty() {
            return Ok(());
        }
        let phase = if self.own_log.is_some() {
            "slow"
        } else {
            "static"
        };
        let path = self.out.join(format!("r6-{phase}-frozen-mismatch.txt"));
        let mut w = BufWriter::new(File::create_new(&path)?);
        writeln!(w, "case={} phase={phase} frame={frame}", self.case)?;
        w.write_all(diff.as_bytes())?;
        w.flush()?;
        Err(format!("R6 frozen B point/tuple drift: {}", path.display()).into())
    }

    pub(super) fn finish_static(&self) -> Result<()> {
        let mut diff = String::new();
        self.compare_prefix(0, &mut diff)?;
        for name in [
            "B-pin-detail.txt",
            "B.png",
            "reference.png",
            "contour_mask.png",
        ] {
            if fs::read(self.frozen.join(name))? != fs::read(self.out.join(name))? {
                writeln!(diff, "changed bytes: {name}")?;
            }
        }
        self.finish(0, diff)
    }

    /// Call after flushing all five common slow outputs and before the next
    /// camera. The common f64 scan reports the actual errors, not a site probe.
    pub(super) fn slow_step(
        &self,
        frame: u32,
        camera: Camera,
        poses: [RigidPose; 2],
        p: &[Primitive],
        image: &FrameImage,
        check: &audit::Check,
        bad: usize,
    ) -> Result<()> {
        let mut diff = String::new();
        self.compare_prefix(frame, &mut diff)?;
        let want: Vec<_> = self
            .owns
            .iter()
            .copied()
            .filter(|x| x.frame == frame)
            .collect();
        if bad != want.len() || check.cell != bad || check.examples.len() != bad {
            writeln!(
                diff,
                "own failures={bad}, cell={}, recorded={}, frozen={}",
                check.cell,
                check.examples.len(),
                want.len()
            )?;
        }
        let mut got = Vec::with_capacity(check.examples.len());
        for row in &check.examples {
            match measure_own(frame, camera, poses, p, image, row) {
                Ok(witness) => got.push(witness),
                Err(err) => writeln!(diff, "unclassified own failure {row}: {err}")?,
            }
        }
        got.sort_unstable();
        let mut own = self
            .own_log
            .as_ref()
            .ok_or("not a slow hard gate")?
            .borrow_mut();
        for w in &got {
            writeln!(own, "{}", w.row(self.case))?;
        }
        own.flush()?;
        if got != want {
            for w in &want {
                writeln!(diff, "expected own\t{}", w.row(self.case))?;
            }
            for w in &got {
                writeln!(diff, "actual own\t{}", w.row(self.case))?;
            }
        }
        self.finish(frame, diff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(items: &[(u32, &str)]) -> Rows {
        Rows {
            header: Some("frame,x,y,tuple".into()),
            body: items.iter().map(|&(f, s)| (f, s.into())).collect(),
        }
    }

    #[test]
    fn same_count_and_coordinates_do_not_waive_tuple_drift() {
        let want = rows(&[(0, "0,17,4,b:1"), (0, "0,20,4,b:1"), (1, "1,42,5,b:7")]);
        let mut diff = String::new();
        delta(
            &want,
            &rows(&[(0, "0,20,4,b:1"), (0, "0,17,4,b:1")]),
            0,
            &mut diff,
        );
        assert!(diff.is_empty());
        delta(
            &want,
            &rows(&[(0, "0,20,4,b:2"), (0, "0,17,4,b:1")]),
            0,
            &mut diff,
        );
        assert!(diff.contains("new\t0,20,4,b:2\n"));
        assert!(diff.contains("missing\t0,20,4,b:1\n"));
    }

    #[test]
    fn cumulative_prefix_preserves_duplicate_failures() {
        let want = rows(&[(0, "0,1,2,b:3"), (0, "0,1,2,b:3"), (1, "1,0,0,b:2")]);
        let mut diff = String::new();
        delta(
            &want,
            &rows(&[(0, "0,1,2,b:3"), (1, "1,0,0,b:2")]),
            0,
            &mut diff,
        );
        assert_eq!(diff, "new\t1,0,0,b:2\nmissing\t0,1,2,b:3\n");
    }
}
