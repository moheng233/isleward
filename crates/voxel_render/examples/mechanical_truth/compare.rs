use std::{collections::BTreeMap, fs, path::{Path, PathBuf}};
use glam::DVec3;
use crate::Result;
use super::{Mtpxl, Rec, Tape, ViewBasis, depth_ok, depth_ulp};

#[derive(Clone, Debug, Default)]
struct Evidence {
    metric: f64,
    text: String,
}

#[derive(Clone, Debug, Default)]
struct Stats {
    n: u64,
    bad: u64,
    status: u64,
    entity: u64,
    voxel: u64,
    face: u64,
    material: u64,
    depth: u64,
    depth_n: u64,
    depth_nonzero: u64,
    positive: u64,
    negative: u64,
    abs_d32: Vec<f64>,
    abs_m: Vec<f64>,
    ulps: Vec<u32>,
    max_d32: Evidence,
    max_m: Evidence,
    max_ulp: Evidence,
}

impl Stats {
    fn observe(&mut self, kind: &str, delta: Option<(f64, f64, u32)>, evidence: &str) {
        self.n += 1;
        if kind != "ok" {
            self.bad += 1;
            match kind {
                "status" => self.status += 1,
                "entity" => self.entity += 1,
                "voxel" => self.voxel += 1,
                "face" => self.face += 1,
                "material" => self.material += 1,
                "depth" => self.depth += 1,
                _ => unreachable!("unknown comparison {kind}"),
            }
        }
        let Some((dd, dm, ulp)) = delta else { return; };
        self.depth_n += 1;
        self.depth_nonzero += u64::from(dd != 0.0);
        self.positive += u64::from(dd > 0.0);
        self.negative += u64::from(dd < 0.0);
        self.abs_d32.push(dd.abs());
        self.abs_m.push(dm.abs());
        self.ulps.push(ulp);
        for (metric, slot) in [(dd.abs(), &mut self.max_d32), (dm.abs(), &mut self.max_m), (f64::from(ulp), &mut self.max_ulp)] {
            if metric > slot.metric {
                *slot = Evidence { metric, text: format!("{evidence} delta_d32={dd:.17e} delta_m={dm:.17e} ulp={ulp}") };
            }
        }
    }

    fn merge(&mut self, other: &Stats) {
        self.n += other.n;
        self.bad += other.bad;
        self.status += other.status;
        self.entity += other.entity;
        self.voxel += other.voxel;
        self.face += other.face;
        self.material += other.material;
        self.depth += other.depth;
        self.depth_n += other.depth_n;
        self.depth_nonzero += other.depth_nonzero;
        self.positive += other.positive;
        self.negative += other.negative;
        self.abs_d32.extend_from_slice(&other.abs_d32);
        self.abs_m.extend_from_slice(&other.abs_m);
        self.ulps.extend_from_slice(&other.ulps);
        for (a, b) in [(&mut self.max_d32, &other.max_d32), (&mut self.max_m, &other.max_m), (&mut self.max_ulp, &other.max_ulp)] {
            if b.metric > a.metric { *a = b.clone(); }
        }
    }

    fn counts(&self) -> String {
        format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", self.n, self.bad, self.status, self.entity, self.voxel, self.face, self.material, self.depth)
    }

    fn diagnostics(&mut self) -> String {
        self.abs_d32.sort_by(f64::total_cmp);
        self.abs_m.sort_by(f64::total_cmp);
        self.ulps.sort_unstable();
        let p = |v: &[f64], q: f64| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * q).ceil() as usize] };
        let pu = |q: f64| if self.ulps.is_empty() { 0 } else { self.ulps[((self.ulps.len() - 1) as f64 * q).ceil() as usize] };
        [
            self.depth_n.to_string(), self.depth_nonzero.to_string(), self.positive.to_string(), self.negative.to_string(),
            format!("{:.9e}", p(&self.abs_d32, 0.5)), format!("{:.9e}", p(&self.abs_d32, 0.95)), format!("{:.9e}", p(&self.abs_d32, 0.99)),
            format!("{:.9e}", p(&self.abs_m, 0.5)), format!("{:.9e}", p(&self.abs_m, 0.95)), format!("{:.9e}", p(&self.abs_m, 0.99)),
            format!("{:.9e}", self.max_d32.metric), format!("{:.9e}", self.max_m.metric),
            pu(0.5).to_string(), pu(0.95).to_string(), pu(0.99).to_string(), format!("{:.9e}", self.max_ulp.metric),
            self.max_ulp.text.clone(), self.max_m.text.clone(),
        ].join("\t")
    }
}

const COUNTS_HEADER: &str = "n\tbad\tstatus\tentity\tvoxel\tface\tmaterial\tdepth";
const DIAG_HEADER: &str = "depth_n\tdepth_nonzero\tpositive\tnegative\tabs_d32_p50\tabs_d32_p95\tabs_d32_p99\tabs_m_p50\tabs_m_p95\tabs_m_p99\tmax_abs_d32\tmax_abs_m\tulp_p50\tulp_p95\tulp_p99\tmax_ulp\tmax_ulp_evidence\tmax_m_evidence";

fn identity(a: &Rec, b: &Rec) -> bool {
    (a.status != 0) == (b.status != 0) && (a.status == 0 ||
        (a.entity == b.entity && a.voxel == b.voxel && a.face == b.face && a.material == b.material && a.symbol == b.symbol))
}

fn cmp(a: &Rec, b: &Rec) -> &'static str {
    if (a.status != 0) != (b.status != 0) { return "status"; }
    if a.status == 0 { return "ok"; }
    if a.entity != b.entity { return "entity"; }
    if a.voxel != b.voxel { return "voxel"; }
    if a.face != b.face { return "face"; }
    if a.material != b.material || a.symbol != b.symbol { return "material"; }
    if !depth_ok(a.d32, b.d32) { return "depth"; }
    "ok"
}

fn projected_meters(view: &super::ViewRec, d32: f32) -> f64 {
    let d = f64::from(d32);
    if view.ortho_height != 0.0 {
        view.far - d * (view.far - view.near)
    } else {
        view.near * view.far / (view.near + d * (view.far - view.near))
    }
}

struct Sample<'a> {
    bits: u8,
    reason: &'a str,
    fields: Vec<&'a str>,
}

fn samples(text: &str) -> Result<BTreeMap<u32, Sample<'_>>> {
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.starts_with("x\t") && !l.is_empty()) {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 27 { return Err(format!("extra fields={} expected=27", fields.len()).into()); }
        let x = fields[0].parse::<u32>()?;
        let y = fields[1].parse::<u32>()?;
        let reason = fields[26];
        let mut bits = 0;
        if reason.contains("point") { bits |= super::AUDIT_POINT; }
        if reason.contains("contour") { bits |= super::AUDIT_CONTOUR; }
        if reason.contains("seed1pc") { bits |= super::AUDIT_SEED_1PC; }
        if bits == 0 { return Err(format!("unknown sampling reason {reason}").into()); }
        // Recompute the public mask rather than trusting the text's flag bits.
        let seed = super::audit_one_percent(x, y);
        assert_eq!(seed, bits & super::AUDIT_SEED_1PC != 0);
        out.insert(y * 1_000_000 + x, Sample { bits, reason, fields });
    }
    Ok(out)
}

fn raw_evidence(name: &str, tick: u32, view: u32, old: bool, x: u32, y: u32, revisions: &[u64], tr: &[u8], pr: &[u8]) -> String {
    format!("probe={name} tick={tick} view={view} old={old} xy={x},{y} revisions={revisions:?} truth_raw={tr:02x?} probe_raw={pr:02x?}")
}

fn depth_delta(t: &Rec, p: &Rec, view: &super::ViewRec, truth_m: f64) -> Option<(f64, f64, u32)> {
    if t.status == 0 || p.status == 0 || !identity(t, p) { return None; }
    let dd = f64::from(p.d32) - f64::from(t.d32);
    let dm = projected_meters(view, p.d32) - truth_m;
    Some((dd, dm, depth_ulp(t.d32, p.d32).unwrap_or(u32::MAX)))
}

fn f32_ulp_at(x: f64) -> f64 {
    let v = x.abs().max(1.0) as f32;
    let up = f32::from_bits(v.to_bits().saturating_add(1));
    f64::from(up - v)
}

fn local_hit_k(t: &Rec, truth_m: f64, edge_margin: f64, basis: &ViewBasis, x: u32, y: u32, frame: &super::FrameRec) -> Option<(f64, f64, glam::DVec3)> {
    if t.status == 0 { return None; }
    let pose = frame.poses[t.entity as usize];
    let (eye, dir) = basis.world_ray(x, y);
    let local = pose.inverse_point(eye + dir * truth_m) / crate::scene::METERS_PER_VOXEL;
    let scale = local.abs().max_element().max(1.0);
    let ulp = f32_ulp_at(scale);
    Some((edge_margin / ulp, ulp, local))
}

pub fn run(args: &[String]) -> Result<()> {
    let truth = PathBuf::from(super::opt(args, "--truth").ok_or("compare: --truth required")?);
    let tape = Tape::load(&PathBuf::from(super::opt(args, "--tape").unwrap_or_else(|| super::default_tape(&super::repo_root()).to_string_lossy().into_owned())))?;
    tape.validate()?;
    let probes = args.windows(3).filter(|w| w[0] == "--probe").map(|w| {
        let (name, dir) = w[1].split_once('=').ok_or("compare: --probe NAME=DIR")?;
        Ok((name.to_string(), PathBuf::from(dir)))
    }).collect::<Result<Vec<_>>>()?;
    if probes.len() != 2 { return Err("compare: exactly two probes required".into()); }
    let out = PathBuf::from(super::opt(args, "--out").ok_or("compare: --out required")?);
    fs::create_dir_all(&out)?;
    let mut totals: BTreeMap<String, Stats> = BTreeMap::new();
    let mut per_view = format!("probe\ttick\tview\told\trevisions\tpoint_n\tpoint_bad\tcontour_n\tcontour_bad\tseed_n\tseed_bad\t{COUNTS_HEADER}\t{DIAG_HEADER}\n");
    let mut failures = String::from("probe\ttick\tview\told\tx\ty\trevisions\treasons\tkind\ttruth_raw\tprobe_raw\ttruth_d32\tprobe_d32\tulp\tsigned_delta_d32\tsigned_delta_m\ttruth_t_m\tabs_normal_dot_ray\n");
    let mut identity_failures = String::from("probe\ttick\tview\told\tx\ty\trevisions\tkind\ttruth_identity\tprobe_identity\tflags\tflag_names\tedge_margin_vox\tgap_t\tpeer_same_as_probe\tvoxel_l1\tvoxel_chebyshev\tlocal_hit\tk_margin_over_f32_ulp\tf32_ulp\n");
    let mut cross_rows = String::from("tick\tview\told\trevisions\tn\tidentity_bad\tstatus\tentity\tvoxel\tface\tmaterial\tdepth_bad\tmax_abs_d32\tmax_ulp\tevidence\n");
    let mut cross_total = Stats::default();
    let mut files: Vec<PathBuf> = fs::read_dir(&probes[0].1)?.filter_map(|e| {
        let p = e.ok()?.path();
        (p.extension().is_some_and(|e| e == "bin")).then_some(p)
    }).collect();
    files.sort();
    if files.len() != 73 { return Err(format!("probe manifest: expected 73, found {}", files.len()).into()); }
    for path in &files {
        let stem = path.file_name().unwrap();
        if !probes[1].1.join(stem).is_file() || !truth.join(stem).is_file() {
            return Err(format!("manifest mismatch: {}", stem.to_string_lossy()).into());
        }
    }
    let manifest = files.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\n") + "\n";
    fs::write(out.join("manifest.tsv"), manifest)?;
    for path in files {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let reference = Mtpxl::load(&truth.join(path.file_name().unwrap()))?;
        let loaded = probes.iter().map(|(name, dir)| Ok((name.clone(), Mtpxl::load(&dir.join(format!("{stem}.bin")))?))).collect::<Result<Vec<_>>>()?;
        for (_, p) in &loaded {
            if (p.tick, p.view, p.width, p.height, p.flags) != (reference.tick, reference.view, reference.width, reference.height, reference.flags) {
                return Err(format!("header mismatch {stem}").into());
            }
        }
        let frame = tape.frame(reference.tick);
        let view = &frame.views[reference.view as usize];
        let basis = ViewBasis::new(view);
        let old = reference.flags & 2 != 0;
        let extra = fs::read_to_string(truth.join(format!("{stem}.extra.tsv")))?;
        let mask = samples(&extra)?;
        let mut per_probe: Vec<(Stats, [Stats; 3])> = (0..2).map(|_| (Stats::default(), [Stats::default(), Stats::default(), Stats::default()])).collect();
        let mut cross = Stats::default();
        for (key, sample) in &mask {
            let x = key % 1_000_000;
            let y = key / 1_000_000;
            let i = (y * reference.width + x) as usize;
            let t = reference.rec(i);
            assert_eq!((t.status, t.entity, t.face, t.material, t.symbol, t.voxel),
                (sample.fields[2].parse()?, sample.fields[3].parse()?, sample.fields[4].parse()?, sample.fields[5].parse()?, sample.fields[6].parse()?,
                [sample.fields[8].parse()?, sample.fields[9].parse()?, sample.fields[10].parse()?]),
                "extra/dense coordinate mismatch {stem} key={key} decoded={x},{y} text_xy={},{} index={i} raw={:02x?}", sample.fields[0], sample.fields[1], reference.raw(i));
            // Dense binary is the depth authority. extra's decimal D32 is diagnostic text;
            // don't treat its f64 parse as a second bit-exact truth channel.
            let truth_m = sample.fields[12].parse::<f64>()?;
            let normal = DVec3::new(sample.fields[13].parse()?, sample.fields[14].parse()?, sample.fields[15].parse()?);
            let (_, ray) = basis.world_ray(x, y);
            let cos = normal.dot(ray).abs() / normal.length() / ray.length();
            for (j, (name, p)) in loaded.iter().enumerate() {
                let p = p.rec(i);
                let kind = cmp(&t, &p);
                let delta = depth_delta(&t, &p, view, truth_m);
                let e = raw_evidence(name, reference.tick, reference.view, old, x, y, &frame.revisions, reference.raw(i), loaded[j].1.raw(i));
                let (union, classes) = &mut per_probe[j];
                union.observe(kind, delta, &e);
                for (c, flag) in classes.iter_mut().zip([super::AUDIT_POINT, super::AUDIT_CONTOUR, super::AUDIT_SEED_1PC]) {
                    if sample.bits & flag != 0 { c.observe(kind, None, &e); }
                }
                if kind != "ok" {
                    let (dd, dm, ulp) = delta.unwrap_or((0.0, 0.0, depth_ulp(t.d32, p.d32).unwrap_or(u32::MAX)));
                    failures.push_str(&format!("{name}\t{}\t{}\t{old}\t{x}\t{y}\t{:?}\t{}\t{kind}\t{:02x?}\t{:02x?}\t{:.17e}\t{:.17e}\t{ulp}\t{dd:.17e}\t{dm:.17e}\t{truth_m:.17e}\t{cos:.17e}\n", reference.tick, reference.view, frame.revisions, sample.reason, reference.raw(i), loaded[j].1.raw(i), t.d32, p.d32));
                }
                if kind != "ok" && kind != "depth" {
                    let peer = loaded[1-j].1.rec(i);
                    let l1 = (0..3).map(|a| i32::from(t.voxel[a]).abs_diff(i32::from(p.voxel[a]))).sum::<u32>();
                    let linf = (0..3).map(|a| i32::from(t.voxel[a]).abs_diff(i32::from(p.voxel[a]))).max().unwrap_or(0);
                    let flag_bits = sample.fields[18].split(':').next().unwrap_or("0");
                    let flag_names = sample.fields[18].split(':').nth(1).unwrap_or("");
                    let (k, ulp, local) = local_hit_k(&t, truth_m, sample.fields[16].parse()?, &basis, x, y, &frame).unwrap_or((f64::NAN,f64::NAN,DVec3::NAN));
                    identity_failures.push_str(&format!("{name}\t{}\t{}\t{old}\t{x}\t{y}\t{:?}\t{kind}\t{:?}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{l1}\t{linf}\t{local:.17?}\t{k:.9e}\t{ulp:.9e}\n",
                        reference.tick, reference.view, frame.revisions, t, p,
                        flag_bits, flag_names, sample.fields[16], sample.fields[17],
                        identity(&peer,&p)));
                }
            }
            let a = loaded[0].1.rec(i);
            let b = loaded[1].1.rec(i);
            let kind = cmp(&a, &b);
            let same = identity(&a, &b);
            let delta = if same && a.status != 0 { Some((f64::from(b.d32)-f64::from(a.d32), 0.0, depth_ulp(a.d32,b.d32).unwrap_or(u32::MAX))) } else { None };
            let e = raw_evidence("hdda->tightfix", reference.tick, reference.view, old, x, y, &frame.revisions, loaded[0].1.raw(i), loaded[1].1.raw(i));
            cross.observe(kind, delta, &e);
            if !same {
                cross_rows.push_str(&format!("{}\t{}\t{old}\t{:?}\t1\t1\t{}\t{}\t{}\t{}\t{}\t0\t0\t0\t{e}\n", reference.tick, reference.view, frame.revisions, u64::from(kind=="status"), u64::from(kind=="entity"), u64::from(kind=="voxel"), u64::from(kind=="face"), u64::from(kind=="material")));
            }
        }
        for (j, (name, _)) in loaded.iter().enumerate() {
            let (mut union, mut classes) = std::mem::take(&mut per_probe[j]);
            for (c, label) in classes.iter_mut().zip(["point", "contour", "seed1pc"]) {
                totals.entry(format!("{name}\t{label}")).or_default().merge(c);
            }
            for group in ["union", if reference.view == 0 { "main" } else { "csm" }, if old { "old" } else { "new" }] {
                totals.entry(format!("{name}\t{group}")).or_default().merge(&union);
            }
            per_view.push_str(&format!("{name}\t{}\t{}\t{old}\t{:?}\t", reference.tick, reference.view, frame.revisions));
            for c in &classes { per_view.push_str(&format!("{}\t{}\t", c.n, c.bad)); }
            per_view.push_str(&format!("{}\t{}\n", union.counts(), union.diagnostics()));
            println!("{name} {stem} union={} bad={}", union.n, union.bad);
        }
        cross_total.merge(&cross);
        cross_rows.push_str(&format!("# view_total\t{}\t{}\t{old}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9e}\t{}\t{}\n", reference.tick, reference.view, frame.revisions, cross.n, cross.status+cross.entity+cross.voxel+cross.face+cross.material, cross.status, cross.entity, cross.voxel, cross.face, cross.material, cross.depth, cross.max_d32.metric, cross.max_ulp.metric, cross.max_ulp.text));
    }
    let mut summary = format!("probe\tsampling\t{COUNTS_HEADER}\t{DIAG_HEADER}\n");
    for (key, mut s) in totals { summary.push_str(&format!("{}\t{}\t{}\n", key.replace('\t', "\t"), s.counts(), s.diagnostics())); }
    fs::write(out.join("summary.tsv"), &summary)?;
    fs::write(out.join("per-view.tsv"), per_view)?;
    fs::write(out.join("failures.tsv"), failures)?;
    fs::write(out.join("identity-failures.tsv"), identity_failures)?;
    fs::write(out.join("cross-frontend.tsv"), format!("{cross_rows}# TOTAL\thdda\ttightfix\tn/a\tn/a\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9e}\t{}\t{}\n", cross_total.n, cross_total.status+cross_total.entity+cross_total.voxel+cross_total.face+cross_total.material, cross_total.status, cross_total.entity, cross_total.voxel, cross_total.face, cross_total.material, cross_total.depth, cross_total.max_d32.metric, cross_total.max_ulp.metric, cross_total.max_ulp.text))?;
    print!("{summary}");
    Ok(())
}
