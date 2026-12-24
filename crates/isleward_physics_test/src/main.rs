use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    process::{self, ExitCode},
    sync::mpsc::{self, RecvTimeoutError},
    thread,
};

fn timeout(dir: &Path) -> std::io::Result<()> {
    let manifest = fs::read_to_string(dir.join("manifest.tsv"))?;
    let expected = manifest.lines().skip(1).count();
    let results = fs::read_to_string(dir.join("results.tsv"))?;
    let mut counts = [0; 3];
    for row in results
        .split_inclusive('\n')
        .skip(1)
        .filter(|line| line.ends_with('\n'))
    {
        counts[match row.trim_end_matches('\n').split('\t').nth(2) {
            Some("pass") => 0,
            Some("undecided") => 2,
            _ => 1,
        }] += 1;
    }
    let [passed, failed, undecided] = counts;
    let ran = passed + failed + undecided;
    let current = manifest.lines().nth(ran + 1).unwrap_or("finalization");
    let skipped = expected.saturating_sub(ran + 1);
    let summary = format!(
        "expected={expected} ran={ran} passed={passed} failed={failed} undecided={undecided} skipped={skipped} timed_out=1 current={current}"
    );
    eprintln!("{summary}");
    writeln!(
        OpenOptions::new().append(true).open(dir.join("run.txt"))?,
        "{summary}"
    )
}

fn main() -> ExitCode {
    let (stop, watch) = mpsc::channel::<()>();
    let result = isleward_physics_test::run(std::env::args().skip(1), |dir, budget| {
        let dir = dir.to_owned();
        thread::spawn(move || {
            if watch.recv_timeout(budget) == Err(RecvTimeoutError::Timeout) {
                if let Err(e) = timeout(&dir) {
                    eprintln!("timeout: incomplete PVS report: {e}");
                }
                process::exit(124);
            }
        });
    });
    drop(stop);
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}

#[test]
fn time_limit_preserves_completed_rows_and_names_the_interrupted_input() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../reports/pvs/timeout-{}", process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("manifest.tsv"), "header\na\nb\nc\nd\n").unwrap();
    fs::write(
        dir.join("results.tsv"),
        "header\na\t\tpass\nb\t\tfail\nc\t\tpa",
    )
    .unwrap();
    fs::write(dir.join("run.txt"), "").unwrap();
    timeout(&dir).unwrap();
    let summary = fs::read_to_string(dir.join("run.txt")).unwrap();
    assert_eq!(
        summary.trim(),
        "expected=4 ran=2 passed=1 failed=1 undecided=0 skipped=1 timed_out=1 current=c"
    );
}
