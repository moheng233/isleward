use crate::world::Frame;
use glam::DVec3;
use isleward_physics::DT;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Display,
    fs::{self, File},
    io::{BufWriter, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    process::Command,
    time::SystemTime,
};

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

    fn execute(&self, trace: Option<File>) -> Checks {
        let mut c = Checks {
            trace: trace.map(BufWriter::new),
            ..Checks::default()
        };
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| (self.check)(&mut c))) {
            let reason = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("panic");
            c.fail(format!("tick={} {reason}", c.tick));
        }
        if c.count == 0 {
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
    violations: BTreeSet<&'static str>,
    peaks: BTreeMap<&'static str, (f64, String)>,
    trace: Option<BufWriter<File>>,
    solves: usize,
    capped: usize,
    sweeps: usize,
    normal_blocks: [usize; 2],
    max_residual: f64,
    penetration: f64,
    warm: usize,
}

impl Checks {
    fn fail(&mut self, message: String) {
        self.first.get_or_insert(message);
    }

    pub fn record(&mut self, frame: &Frame) {
        self.solves += frame.solves.len();
        self.capped += frame.solves.iter().filter(|s| !s.stopped_by_delta).count();
        self.sweeps += frame.stats.sweep_queries;
        for solve in &frame.solves {
            self.max_residual = self.max_residual.max(solve.max_normal_error_mps);
            self.warm += solve.warm_rows;
        }
        for sub in &frame.audit.substeps {
            for attempt in &sub.attempts {
                if attempt.kind == isleward_physics::solver::audit::AttemptKind::Normal {
                    self.normal_blocks[usize::from(attempt.accepted)] += 1;
                }
            }
            for row in &sub.rows {
                self.penetration = self.penetration.max(row.net.penetration);
            }
        }
        if let Some(trace) = &mut self.trace {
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
            self.fail(format!("{name} error={error:e} {location}"));
        }
        if peak {
            self.peaks.insert(name, (error, location));
        }
    }

    #[cfg(test)]
    pub fn failed(&self) -> bool {
        self.first.is_some()
    }
}

#[derive(Default)]
struct Filter {
    id: Option<String>,
    params: Vec<String>,
    tier: Option<Tier>,
    replay: Option<String>,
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
                "--seed" => f.params.push(format!("seed={value}")),
                _ => return Err(format!("invalid option: {key}")),
            }
        }
        if let Some(path) = &f.replay {
            if f.id.is_some() || !f.params.is_empty() || f.tier.is_some() {
                return Err("--replay must be used alone".into());
            }
            let input = fs::read_to_string(path).map_err(|e| e.to_string())?;
            let fields = input.trim_end_matches('\n').split('\t').collect::<Vec<_>>();
            let ["pvs-v1", id, params] = fields[..] else {
                return Err("invalid replay".into());
            };
            f.id = Some(id.to_owned());
            f.params = vec![params.to_owned()];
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
        let tier = self.tier.unwrap_or(if self.id.is_some() {
            Tier::Full
        } else {
            Tier::Quick
        });
        let selected = case.tier == tier || (tier == Tier::Full && case.tier == Tier::Quick);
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

pub(crate) fn run(args: impl Iterator<Item = String>, cases: Vec<Case>) -> Result<bool, String> {
    let filter = Filter::parse(args)?;
    let selected: Vec<_> = cases
        .into_iter()
        .filter(|case| filter.matches(case))
        .collect();
    if selected.is_empty() {
        return Err("no matching PVS cases".into());
    }
    let keys = selected
        .iter()
        .map(|case| (case.id, &case.params))
        .collect::<BTreeSet<_>>();
    if keys.len() != selected.len() {
        return Err("duplicate PVS case".into());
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
    println!("PVS {} expected={} ", dir.display(), selected.len());
    let mut output = BufWriter::new(File::create(dir.join("results.tsv")).unwrap());
    let mut peaks = BufWriter::new(File::create(dir.join("metrics.tsv")).unwrap());
    writeln!(peaks, "id\tparams\tmetric\tfailed\tmax_error\tlocation").unwrap();
    let mut metadata = File::create(dir.join("run.txt")).unwrap();
    writeln!(
        metadata,
        "pvs-v1 DT={DT:?} expected={} {}-{} debug_assertions={}\n{}\n{}\n{}",
        selected.len(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        cfg!(debug_assertions),
        version("rustc", &["-Vv"]),
        version("git", &["rev-parse", "HEAD"]),
        version("git", &["status", "--porcelain"])
    )
    .unwrap();
    writeln!(
        output,
        "id\tparams\tstatus\tchecks\tcapped\tsolves\tsweeps\tblock_ok\tblock_rejected\twarm\tresidual_mps\tpenetration_m\tviolations\tfirst"
    )
    .unwrap();
    let mut failed = 0;
    let mut by_case = BTreeMap::new();
    let mut totals = BTreeMap::new();
    for (i, case) in selected.iter().enumerate() {
        let c = case.execute(None);
        let status = if let Some(first) = &c.first {
            failed += 1;
            let input = dir.join(format!("{i}.pvs"));
            fs::write(&input, format!("pvs-v1\t{}\t{}\n", case.id, case.params)).unwrap();
            let rerun = case.execute(Some(File::create(dir.join(format!("{i}.trace"))).unwrap()));
            rerun.trace.unwrap().flush().unwrap();
            let reproduce = format!(
                "cargo run --offline --locked --release -p isleward_physics_test -- --replay '{}'",
                input.display()
            );
            writeln!(metadata, "{i}: {reproduce}").unwrap();
            if failed <= 3 {
                eprintln!("FAIL {} {} {first}\n{reproduce}", case.id, case.params);
            }
            if rerun.first == c.first {
                "fail"
            } else {
                "nonrepeatable"
            }
        } else {
            "pass"
        };
        let counts = by_case.entry(case.id).or_insert([0, 0]);
        counts[usize::from(c.first.is_some())] += 1;
        for (key, (error, location)) in &c.peaks {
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
            "{}\t{}\t{status}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:e}\t{:e}\t{:?}\t{:?}",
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
            c.first
        )
        .unwrap();
        output.flush().unwrap();
        peaks.flush().unwrap();
    }
    for (id, [pass, fail]) in by_case {
        println!("{id} passed={pass} failed={fail}");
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
    let summary = format!(
        "expected={n} ran={n} passed={} failed={failed} undecided=0 skipped=0 timed_out=0",
        n - failed
    );
    writeln!(metadata, "{summary}").unwrap();
    println!("{summary}");
    Ok(failed == 0)
}
