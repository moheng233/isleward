use super::{Case, Tier, results::HEADER};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Duration,
};

// 各档新增数量独立于注册循环；Full 执行时另含 Quick。
const REQUIRED: &[(&str, [usize; 4])] = &[
    ("PVS-BEAM-001", [1, 3, 0, 0]),
    ("PVS-BODY-001", [3, 0, 0, 0]),
    ("PVS-BRIDGE-001", [4, 10, 0, 0]),
    ("PVS-CCD-001", [13, 0, 0, 0]),
    ("PVS-CCD-002", [0, 2, 0, 0]),
    ("PVS-CHAIN-001", [4, 392, 0, 0]),
    ("PVS-CHAIN-002", [4, 0, 6, 0]),
    ("PVS-CHAIN-003", [0, 4, 0, 0]),
    ("PVS-CHAIN-004", [0, 24, 0, 0]),
    ("PVS-CHASE-001", [1, 11, 0, 0]),
    ("PVS-DECK-001", [4, 0, 0, 0]),
    ("PVS-DYNAMIC-001", [0, 10, 0, 0]),
    ("PVS-FREE-001", [1, 0, 0, 0]),
    ("PVS-FRICTION-001", [2, 0, 0, 0]),
    ("PVS-GEN-001", [2, 30, 0, 0]),
    ("PVS-GEN-002", [2, 16, 20, 0]),
    ("PVS-GEOMETRY-001", [1, 0, 0, 0]),
    ("PVS-GUARD-001", [0, 2, 0, 0]),
    ("PVS-IMPACT-001", [29, 0, 0, 0]),
    ("PVS-ISO-001", [6, 34, 0, 0]),
    ("PVS-ISO-002", [0, 4, 0, 0]),
    ("PVS-LAND-001", [0, 4, 20, 0]),
    ("PVS-LEDGER-001", [1, 1, 0, 0]),
    ("PVS-LOOP-001", [2, 2, 0, 0]),
    ("PVS-META-001", [0, 19, 0, 0]),
    ("PVS-ORIENT-001", [8, 138, 0, 0]),
    ("PVS-OVERHANG-001", [0, 1, 0, 0]),
    ("PVS-PAIR-001", [4, 5325, 0, 0]),
    ("PVS-PENDULUM-001", [2, 1, 1, 0]),
    ("PVS-RECOIL-001", [1, 11, 0, 0]),
    ("PVS-REFERENCE-001", [0, 8, 0, 0]),
    ("PVS-RELOAD-001", [0, 6, 4, 0]),
    ("PVS-RELOAD-002", [0, 7, 0, 0]),
    ("PVS-ROLL-001", [1, 7, 0, 0]),
    ("PVS-ROLLOFF-001", [0, 4, 0, 0]),
    ("PVS-ROLLOFF-002", [0, 1, 0, 0]),
    ("PVS-ROTATION-001", [2, 0, 0, 0]),
    ("PVS-SCALE-001", [0, 0, 9, 0]),
    ("PVS-SCALE-002", [0, 1, 2, 0]),
    ("PVS-SOAK-001", [0, 0, 0, 1]),
    ("PVS-SOAK-002", [0, 1, 0, 1]),
    ("PVS-STACK-001", [4, 7, 13, 0]),
    ("PVS-STAIR-001", [1, 19, 76, 0]),
    ("PVS-STAIR-002", [0, 8, 0, 0]),
    ("PVS-STAR-001", [3, 2, 0, 0]),
    ("PVS-SURFACE-001", [0, 5, 0, 0]),
    ("PVS-SURFACE-002", [0, 2, 0, 0]),
    ("PVS-SURFACE-003", [0, 4, 0, 0]),
    ("PVS-SURFACE-004", [0, 2, 0, 0]),
    ("PVS-TERRAIN-001", [2, 12, 0, 0]),
    ("PVS-TILT-001", [1, 8, 18, 0]),
    ("PVS-TOE-001", [1, 7, 0, 0]),
    ("PVS-TREE-001", [2, 0, 0, 0]),
];

pub(super) fn validate(cases: &[Case]) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    let mut groups = BTreeMap::new();
    for case in cases {
        if !seen.insert((case.id, &case.params)) {
            return Err(format!("duplicate {} {}", case.id, case.params));
        }
        groups.entry(case.id).or_insert([0; 4])[case.tier as usize] += 1;
    }
    for &(id, expected) in REQUIRED {
        let actual = groups.remove(id).unwrap_or_default();
        if actual != expected {
            return Err(format!(
                "{id} manifest expected={expected:?} actual={actual:?}"
            ));
        }
    }
    if !groups.is_empty() {
        return Err(format!("unlisted groups: {groups:?}"));
    }
    Ok(())
}

fn manifest(selected: &[Case]) -> String {
    let mut list = String::from("id\tparams\ttier\n");
    for c in selected {
        list.push_str(&format!("{}\t{}\t{:?}\n", c.id, c.params, c.tier));
    }
    list
}

pub(super) fn publish(dir: &Path, selected: &[Case]) -> std::io::Result<Duration> {
    fs::write(dir.join("manifest.tsv"), manifest(selected))?;
    let ceiling = match selected.iter().map(|c| c.tier).max().unwrap() {
        Tier::Quick => 120,
        Tier::Full | Tier::Stress => 1800,
        Tier::Soak => 8 * 3600,
    };
    Ok(Duration::from_secs(ceiling))
}

pub(super) fn verify(dir: &Path, selected: &[Case], metrics: usize) -> Result<(), String> {
    let read = |name: &str| fs::read_to_string(dir.join(name)).map_err(|e| format!("{name}: {e}"));
    let results = read("results.tsv")?;
    let peaks = read("metrics.tsv")?;
    let mut rows = results.lines();
    if read("manifest.tsv")? != manifest(selected)
        || !peaks.ends_with('\n')
        || peaks.lines().count() != metrics + 1
        || !results.ends_with('\n')
        || rows.next() != Some(HEADER)
        || rows.clone().count() != selected.len()
    {
        return Err("incomplete PVS report".into());
    }
    let width = HEADER.split('\t').count();
    for (i, (row, c)) in rows.zip(selected).enumerate() {
        let mut fields = row.split('\t');
        if fields.clone().count() != width {
            return Err(format!("incomplete result {i}"));
        }
        if fields.next() != Some(c.id) || fields.next() != Some(&c.params) {
            return Err(format!("result {i} differs from manifest"));
        }
        if fields.next() != Some("pass") {
            let input = read(&format!("{i}.pvs"))?;
            if input != format!("pvs-v1\t{}\t{}\n", c.id, c.params)
                || !dir.join(format!("{i}.trace")).is_file()
            {
                return Err(format!("incomplete failure {i}"));
            }
        }
    }
    Ok(())
}

#[test]
fn missing_and_duplicate_scenarios_are_errors() {
    let case = || Case::new("PVS-BODY-001", "", Tier::Quick, |_| {});
    assert!(validate(&[case()]).unwrap_err().contains("expected"));
    assert!(
        validate(&[case(), case()])
            .unwrap_err()
            .contains("duplicate")
    );
}

#[test]
fn interrupted_report_is_not_a_pass() {
    let cases = [Case::new("PVS-BODY-001", "", Tier::Quick, |_| {})];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../reports/pvs/incomplete-{}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    publish(&dir, &cases).unwrap();
    fs::write(dir.join("metrics.tsv"), "header\n").unwrap();
    let results = dir.join("results.tsv");
    let mut checks = super::Checks::default();
    checks.require("test", 0, true);
    let mut valid = format!("{HEADER}\n").into_bytes();
    checks
        .write_result(&mut valid, &cases[0], "pass", 0)
        .unwrap();
    fs::write(&results, &valid[..valid.len() - 1]).unwrap();
    assert!(verify(&dir, &cases, 0).is_err());
    fs::write(&results, format!("{HEADER}\nPVS-BODY-001\t\tpass\n")).unwrap();
    assert!(verify(&dir, &cases, 0).is_err());
    fs::write(&results, &valid).unwrap();
    verify(&dir, &cases, 0).unwrap();
    assert!(verify(&dir, &cases, 1).is_err());
    let mut failed = format!("{HEADER}\n").into_bytes();
    checks
        .write_result(&mut failed, &cases[0], "fail", 0)
        .unwrap();
    fs::write(&results, failed).unwrap();
    assert!(verify(&dir, &cases, 0).is_err());
}
