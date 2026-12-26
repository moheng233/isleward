use std::{fs, path::Path, process::Command};

#[test]
fn replay_starts_a_fresh_process_and_excludes_parameter_overrides() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../reports/pvs/cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("reduced.pvs");
    let path = file.to_str().unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_isleward_physics_test"))
            .args(args)
            .output()
            .unwrap()
    };
    let input = "PVS-GEN-001\tgen=1,seed=12,n=3,extras=0";
    fs::write(&file, format!("pvs-v1\t{input}\n")).unwrap();
    let result = run(&["--replay", path]);
    assert!(result.status.success(), "{:?}", result);
    let output = String::from_utf8(result.stdout).unwrap();
    assert!(output.contains("expected=1 ran=1 passed=1"));
    let report = output
        .strip_prefix("PVS ")
        .unwrap()
        .split_once(" expected=")
        .unwrap()
        .0;
    let results = fs::read_to_string(Path::new(report).join("results.tsv")).unwrap();
    assert!(
        results
            .lines()
            .nth(1)
            .unwrap()
            .starts_with(&format!("{input}\tpass\t"))
    );
    assert_eq!(
        run(&["--replay", path, "--seed", "12"]).status.code(),
        Some(2)
    );
    assert_eq!(run(&["--case", "PVS-MISSING"]).status.code(), Some(2));
    fs::write(&file, "pvs-v2\tPVS-GEN-001\tgen=1,seed=12,n=3,extras=0\n").unwrap();
    assert_eq!(run(&["--replay", path]).status.code(), Some(2));
    for (params, expected) in [
        ("gen=1,seed=2,mode=drop,keep=0", 0),
        ("gen=1,seed=1,mode=bridge,keep=0", 0),
        ("gen=1,seed=1,mode=bridge,keep=80", 2),
        ("gen=1,seed=1,mode=drop,keep=0", 2),
        ("gen=2,seed=2,mode=drop,keep=0", 2),
    ] {
        fs::write(&file, format!("pvs-v1\tPVS-GEN-002\t{params}\n")).unwrap();
        let result = run(&["--replay", path]);
        assert_eq!(result.status.code(), Some(expected), "{result:?}");
        let replay = isleward_physics_test::replay(&file);
        assert_eq!(replay.is_ok(), expected == 0);
        if let Ok(replay) = replay {
            assert_eq!(replay.failure, None);
            assert_eq!(replay.params, params);
            assert!(replay.frames[0].contacts.is_empty());
            if params.contains("mode=bridge") {
                assert_eq!(replay.frames.len(), 3606);
                let left = |i: usize| replay.frames[i].bodies.iter().any(|b| b.id == 1);
                assert!(left(3604) && !left(3605));
            } else {
                assert_eq!(replay.frames.len(), 4201);
                assert!(!replay.frames[6].contacts.is_empty());
            }
        }
    }
}
