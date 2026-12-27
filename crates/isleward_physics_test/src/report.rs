use crate::{generated, statics::variation, world::Frame};
use glam::DVec3;
use isleward_physics::{
    DT,
    solver::{
        articulation::{GroupStep, Ship},
        audit::AttemptKind,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Display,
    fs::{self, File},
    io::{BufWriter, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant, SystemTime},
};

mod inventory;
pub(crate) mod replay;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Tier {
    Quick,
    Full,
    Stress,
    Soak,
}

pub(crate) struct Case {
    id: &'static str,
    params: String,
    tier: Tier,
    check: Box<dyn Fn(&mut Checks)>,
}

impl Case {
    fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        fs::write(path, format!("pvs-v1\t{}\t{}\n", self.id, self.params))
    }

    pub fn new(
        id: &'static str,
        params: impl Into<String>,
        tier: Tier,
        check: impl Fn(&mut Checks) + 'static,
    ) -> Self {
        Self {
            id,
            params: params.into(),
            tier,
            check: Box::new(check),
        }
    }

    pub(crate) fn execute(&self, trace: Option<(File, usize)>) -> Checks {
        self.evaluate(Checks {
            focus: trace.as_ref().map(|(_, tick)| *tick).unwrap_or(0),
            trace: trace.map(|(file, _)| BufWriter::new(file)),
            ..Checks::default()
        })
    }

    fn evaluate(&self, mut c: Checks) -> Checks {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| (self.check)(&mut c))) {
            let reason = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("panic");
            c.fail(format!("tick={} {reason}", c.tick));
        }
        if c.count == 0 && c.undecided.is_none() {
            c.fail("no checks executed".into());
        }
        c
    }
}

#[derive(Default)]
pub(crate) struct Checks {
    pub tick: usize,
    count: usize,
    first: Option<String>,
    pub first_rule: Option<&'static str>,
    pub stage: &'static str,
    first_site: Option<(&'static str, String)>,
    undecided: Option<String>,
    violations: BTreeSet<&'static str>,
    peaks: BTreeMap<&'static str, (f64, String)>,
    trace: Option<BufWriter<File>>,
    playback: Option<Vec<replay::ReplayFrame>>,
    focus: usize,
    solves: usize,
    capped: usize,
    sweeps: usize,
    normal_blocks: [usize; 2],
    transfers: [usize; 2],
    friction: [usize; 2],
    iterations: usize,
    max_residual: f64,
    penetration: f64,
    warm: usize,
}

impl Checks {
    pub fn undecided(&mut self, reason: impl Display) {
        if self.undecided.is_none() && self.first.is_none() && self.trace.is_none() {
            self.focus = self.tick;
        }
        self.undecided
            .get_or_insert_with(|| format!("tick={} {reason}", self.tick));
    }

    fn fail(&mut self, message: String) {
        if self.first.is_none() && self.trace.is_none() {
            self.focus = self.tick;
        }
        self.first.get_or_insert(message);
    }

    pub fn record(&mut self, frame: &Frame) {
        if let Some(frames) = &mut self.playback {
            replay::record(frames, self.tick, frame);
        }
        self.solves += frame.solves.len();
        self.capped += frame.solves.iter().filter(|s| !s.stopped_by_delta).count();
        self.sweeps += frame.stats.sweep_queries;
        for solve in &frame.solves {
            assert!(solve.last_delta_mps.is_finite() && solve.max_normal_error_mps.is_finite());
            self.iterations += solve.iterations;
            self.max_residual = self.max_residual.max(solve.max_normal_error_mps);
            self.warm += solve.warm_rows;
        }
        for sub in &frame.audit.substeps {
            for attempt in &sub.attempts {
                let counter = match attempt.kind {
                    AttemptKind::Normal => &mut self.normal_blocks,
                    AttemptKind::Transfer => &mut self.transfers,
                    AttemptKind::Friction { .. } => &mut self.friction,
                    _ => continue,
                };
                counter[usize::from(attempt.accepted)] += 1;
            }
            for row in &sub.rows {
                self.penetration = self.penetration.max(row.net.penetration);
            }
        }
        self.trace(frame);
    }

    pub fn record_group(&mut self, ships: &[Ship], step: &GroupStep) {
        for hit in &step.contacts {
            self.penetration = self.penetration.max(hit.penetration);
        }
        if self.playback.is_none() && self.trace.is_none() {
            return;
        }
        let bodies: Vec<_> = ships
            .iter()
            .flat_map(|s| std::iter::once(s.hull()).chain(s.members()))
            .cloned()
            .collect();
        self.trace(&(&bodies, step));
        if let Some(frames) = &mut self.playback {
            assert_eq!(frames.len(), self.tick);
            frames.push(replay::ReplayFrame {
                bodies,
                contacts: step.contacts.clone(),
            });
        }
    }

    fn trace(&mut self, frame: &impl std::fmt::Debug) {
        if let Some(trace) = &mut self.trace
            && (self.tick <= 1 || self.tick.abs_diff(self.focus) <= 2)
        {
            writeln!(trace, "tick={} {frame:?}", self.tick).unwrap();
        }
    }

    pub fn scalar(
        &mut self,
        name: &'static str,
        at: impl Display,
        actual: f64,
        expected: f64,
        budget: f64,
    ) {
        self.measure(name, at, (actual - expected).abs(), budget, || {
            format!("{actual:?} expected={expected:?}")
        });
    }

    pub fn vector(
        &mut self,
        name: &'static str,
        at: impl Display,
        actual: DVec3,
        expected: DVec3,
        budget: f64,
    ) {
        self.measure(name, at, (actual - expected).length(), budget, || {
            format!("{actual:?} expected={expected:?}")
        });
    }

    pub fn require(&mut self, name: &'static str, at: impl Display, condition: bool) {
        self.scalar(name, at, condition as u8 as f64, 1., 0.);
    }

    fn measure(
        &mut self,
        name: &'static str,
        at: impl Display,
        error: f64,
        budget: f64,
        detail: impl FnOnce() -> String,
    ) {
        assert!(budget >= 0. && budget.is_finite());
        self.count += 1;
        let failed = !error.is_finite() || error > budget;
        if failed {
            self.violations.insert(name);
        }
        let peak = self
            .peaks
            .get(name)
            .is_none_or(|p| error > p.0 || !error.is_finite());
        if !peak && (!failed || self.first.is_some()) {
            return;
        }
        let location = format!(
            "tick={} at={at} actual={} budget={budget:e}",
            self.tick,
            detail()
        );
        if failed {
            if self.first.is_none() {
                self.first_rule = Some(name);
                self.first_site = Some((self.stage, at.to_string()));
            }
            self.fail(format!("{name} error={error:e} {location}"));
        }
        if peak {
            self.peaks.insert(name, (error, location));
        }
    }

    pub(crate) fn failed_stage(&self) -> Option<&'static str> {
        self.first_site.as_ref().map(|s| s.0)
    }

    pub(crate) fn reproduces(&self, original: &Self) -> bool {
        self.first_rule.is_some()
            && self.first_rule == original.first_rule
            && self.first_site == original.first_site
    }

    #[cfg(test)]
    pub fn failed(&self) -> bool {
        self.first.is_some() || self.undecided.is_some()
    }
}

#[derive(Default)]
struct Filter {
    id: Option<String>,
    params: Vec<String>,
    tier: Option<Tier>,
    replay: Option<String>,
    seed: Option<u64>,
}

impl Filter {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut f = Self::default();
        while let Some(key) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {key}"))?;
            match key.as_str() {
                "--case" if f.id.is_none() => f.id = Some(value),
                "--param" => f.params.extend(value.split(',').map(str::to_owned)),
                "--tier" if f.tier.is_none() => {
                    f.tier = Some(match value.as_str() {
                        "quick" => Tier::Quick,
                        "full" => Tier::Full,
                        "stress" => Tier::Stress,
                        "soak" => Tier::Soak,
                        _ => return Err(format!("unknown tier: {value}")),
                    })
                }
                "--replay" if f.replay.is_none() => f.replay = Some(value),
                "--seed" if f.seed.is_none() => {
                    let seed = value.parse().map_err(|_| "seed must be u64")?;
                    f.seed = Some(seed);
                    f.params.push(format!("seed={seed}"));
                }
                _ => return Err(format!("invalid option: {key}")),
            }
        }
        if let Some(path) = &f.replay {
            if f.id.is_some() || !f.params.is_empty() || f.tier.is_some() {
                return Err("--replay must be used alone".into());
            }
            let (id, params) = replay::read(Path::new(path))?;
            f.id = Some(id);
            f.params = vec![params];
        }
        Ok(f)
    }

    fn matches(&self, case: &Case) -> bool {
        if self.id.as_ref().is_some_and(|id| id != case.id) {
            return false;
        }
        if self.replay.is_some() {
            return self.params[0] == case.params;
        }
        let tier = self
            .tier
            .unwrap_or(if self.id.is_some() || self.seed.is_some() {
                Tier::Full
            } else {
                Tier::Quick
            });
        let selected = case.tier == tier
            || (tier == Tier::Full && case.tier == Tier::Quick)
            || (self.seed.is_some() && self.tier.is_none() && case.id == variation::ID);
        selected
            && self
                .params
                .iter()
                .all(|p| case.params.split(',').any(|s| s == p && s.contains('=')))
    }
}

fn version(command: &str, args: &[&str]) -> String {
    Command::new(command)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into())
}

pub(crate) fn run(
    args: impl Iterator<Item = String>,
    mut cases: Vec<Case>,
    start: impl FnOnce(&Path, Duration),
) -> Result<bool, String> {
    let filter = Filter::parse(args)?;
    generated::register(&mut cases);
    inventory::validate(&cases)?;
    if filter.replay.is_some() {
        if let Some(case) =
            replay::generated_case(filter.id.as_deref().unwrap(), &filter.params[0])?
        {
            cases = vec![case];
        }
    } else if let Some(seed) = filter.seed {
        if filter.id.as_deref() == Some(variation::ID) {
            cases.retain(|c| c.id != variation::ID);
            cases.push(variation::Sample::new(seed).case());
        } else {
            cases.retain(|c| c.id != generated::ID && c.id != variation::ID);
            cases.push(generated::Sample::new(seed).case());
        }
    }
    let selected: Vec<_> = cases
        .into_iter()
        .filter(|case| filter.matches(case))
        .collect();
    if selected.is_empty() {
        return Err("no matching PVS cases".into());
    }
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/pvs")
        .join(format!("{nonce}-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let dir = dir.canonicalize().map_err(|e| e.to_string())?;
    let budget = inventory::publish(&dir, &selected).map_err(|e| e.to_string())?;
    println!(
        "PVS {} expected={} timeout_s={}",
        dir.display(),
        selected.len(),
        budget.as_secs()
    );
    let mut output = BufWriter::new(File::create(dir.join("results.tsv")).unwrap());
    let mut peaks = BufWriter::new(File::create(dir.join("metrics.tsv")).unwrap());
    writeln!(peaks, "id\tparams\tmetric\tfailed\tmax_error\tlocation").unwrap();
    let mut metadata = File::create(dir.join("run.txt")).unwrap();
    start(&dir, budget);
    writeln!(
        metadata,
        "pvs-v1 DT={DT:?} expected={} {}-{} debug_assertions={} timeout_s={} trace=initial,first-error±2\n{}\n{}\n{}",
        selected.len(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        cfg!(debug_assertions),
        budget.as_secs(),
        version("rustc", &["-Vv"]),
        version("git", &["rev-parse", "HEAD"]),
        version("git", &["status", "--porcelain"])
    )
    .unwrap();
    writeln!(
        output,
        "id\tparams\tstatus\tchecks\tcapped\tsolves\tsweeps\tblock_ok\tblock_rejected\twarm\tresidual_mps\tpenetration_m\tviolations\tfirst\ttransfer_ok\ttransfer_rejected\titerations\telapsed_us\tfriction_ok\tfriction_rejected"
    )
    .unwrap();
    let mut counts = [0usize; 3];
    let mut metric_count = 0;
    let mut by_case = BTreeMap::new();
    let mut totals = BTreeMap::new();
    for (i, case) in selected.iter().enumerate() {
        let start = Instant::now();
        let c = case.execute(None);
        let elapsed = start.elapsed().as_micros();
        let mut status = "pass";
        if let Some(first) = c.first.as_ref().or(c.undecided.as_ref()) {
            let input = dir.join(format!("{i}.pvs"));
            case.save(&input).unwrap();
            let rerun = case.execute(Some((
                File::create(dir.join(format!("{i}.trace"))).unwrap(),
                c.focus,
            )));
            rerun.trace.unwrap().flush().unwrap();
            let reproduce = format!(
                "cargo run --offline --locked --release -p isleward_physics_test -- --replay '{}'",
                input.display()
            );
            writeln!(metadata, "{i}: {reproduce}").unwrap();
            status = if rerun.first != c.first || rerun.undecided != c.undecided {
                "nonrepeatable"
            } else if c.first.is_some() {
                "fail"
            } else {
                "undecided"
            };
            if status == "fail"
                && matches!(case.id, generated::ID | variation::ID)
                && let Some(rule) = c.first_rule
            {
                let (minimal, attempts) = if case.id == variation::ID {
                    let original = variation::Sample::parse(&case.params)?;
                    let (small, attempts) = original.reduce(|s| s.reproduces(&c));
                    (small.case(), attempts)
                } else {
                    let original = generated::Sample::parse(&case.params)?;
                    let (small, attempts) =
                        original.reduce(|s| s.case().execute(None).reproduces(&c));
                    (small.case(), attempts)
                };
                if minimal.params != case.params {
                    let path = dir.join(format!("{i}.min.pvs"));
                    minimal.save(&path).unwrap();
                    let reduced = minimal.execute(None);
                    let check = minimal.execute(Some((
                        File::create(dir.join(format!("{i}.min.trace"))).unwrap(),
                        reduced.focus,
                    )));
                    if !check.reproduces(&c) || reduced.first != check.first {
                        status = "nonrepeatable";
                    }
                    check.trace.unwrap().flush().unwrap();
                    writeln!(
                        metadata,
                        "{i}: reduced {rule} attempts={attempts} params={} replay={}",
                        minimal.params,
                        path.display()
                    )
                    .unwrap();
                }
            }
            if counts[1] + counts[2] < 3 {
                eprintln!("{status} {} {} {first}\n{reproduce}", case.id, case.params);
            }
        }
        let index = match status {
            "pass" => 0,
            "undecided" => 2,
            _ => 1,
        };
        counts[index] += 1;
        by_case.entry(case.id).or_insert([0usize; 3])[index] += 1;
        for (key, (error, location)) in &c.peaks {
            metric_count += 1;
            let violation = c.violations.contains(key);
            writeln!(
                peaks,
                "{}\t{}\t{key}\t{violation}\t{error:e}\t{location}",
                case.id, case.params
            )
            .unwrap();
            let entry = totals.entry((case.id, *key)).or_insert((0, 0_f64));
            entry.0 += usize::from(violation);
            if !error.is_finite() || *error > entry.1 {
                entry.1 = *error;
            }
        }
        writeln!(
            output,
            "{}\t{}\t{status}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:e}\t{:e}\t{:?}\t{:?}\t{}\t{}\t{}\t{elapsed}\t{}\t{}",
            case.id,
            case.params,
            c.count,
            c.capped,
            c.solves,
            c.sweeps,
            c.normal_blocks[1],
            c.normal_blocks[0],
            c.warm,
            c.max_residual,
            c.penetration,
            c.violations,
            c.first.or(c.undecided),
            c.transfers[1], c.transfers[0], c.iterations, c.friction[1], c.friction[0]
        )
        .unwrap();
        output.flush().unwrap();
        peaks.flush().unwrap();
    }
    for (id, [pass, fail, undecided]) in by_case {
        println!("{id} passed={pass} failed={fail} undecided={undecided}");
    }
    for ((id, key), (count, max)) in totals {
        if count > 0
            || matches!(
                key,
                "v[m/s]" | "iso-v[m/s]" | "J[Ns]" | "iso-J[Ns]" | "p[kg.m/s]"
            )
        {
            println!("{id} {key} failed={count} max={max:e}");
        }
    }
    let n = selected.len();
    inventory::verify(&dir, &selected, metric_count)?;
    let [passed, failed, undecided] = counts;
    let ran = passed + failed + undecided;
    let summary = format!(
        "expected={n} ran={ran} passed={passed} failed={failed} undecided={undecided} skipped={} timed_out=0",
        n - ran
    );
    writeln!(metadata, "{summary}").unwrap();
    println!("{summary}");
    Ok(passed == n)
}
