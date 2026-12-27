use std::{fs, path::Path, process::Command};

const PRELOAD_TICKS: usize = 35 + 4;

#[test]
fn detached_pendulum_replay_keeps_the_post_links_and_impact_frames() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pendulum.pvs");
    let replay = isleward_physics_test::replay(&file).unwrap();
    assert_eq!(replay.failure, None);
    assert_eq!(replay.frames.len(), 601);
    for frame in &replay.frames {
        assert!(frame.bodies.iter().map(|b| b.id).eq([1, 2, 3, 4]));
        assert!(frame.bodies[0].prescribed);
        assert!(frame.bodies[1..].iter().all(|b| !b.prescribed));
    }
    let first = replay.frames.iter().position(|f| !f.contacts.is_empty());
    assert_eq!(first, Some(10));
    assert!(
        replay.frames[10]
            .contacts
            .iter()
            .all(|h| (h.first, h.second) == (1, 2))
    );
    assert!(
        replay
            .frames
            .iter()
            .any(|f| f.contacts.iter().any(|h| h.first == 1 && h.second > 2))
    );
}

#[test]
fn bearing_replays_include_load_changes_and_release_with_stable_ids() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for (file, initial, warmup) in [("beam.pvs", 2, 0), ("reload.pvs", 9, PRELOAD_TICKS)] {
        let replay = isleward_physics_test::replay(&fixtures.join(file)).unwrap();
        assert_eq!(replay.failure, None);
        let frames = replay.frames;
        assert_eq!(frames.len(), warmup + 4202);
        assert_eq!(frames[warmup].bodies.len(), initial);
        if warmup > 0 {
            assert!(frames[warmup].bodies[1..].iter().all(|b| b.sleeping));
            assert_eq!(frames[warmup + 1].bodies.len(), initial + 1);
            assert_eq!(
                frames.iter().position(|f| f
                    .contacts
                    .iter()
                    .any(|r| { (r.first == 10 || r.second == 10) && r.normal_impulse > 0. })),
                Some(warmup + 14)
            );
        }
        let settled = &frames[warmup + 4200];
        let released = &frames[warmup + 4201];
        assert!(!settled.contacts.is_empty() && released.contacts.is_empty());
        assert_eq!(settled.bodies[0].id, 1);
        assert_eq!(settled.bodies.len(), released.bodies.len() + 1);
        for (a, b) in settled.bodies[1..].iter().zip(&released.bodies) {
            assert_eq!(a.id, b.id);
            assert!(a.sleeping && !b.sleeping && b.linear.z < 0.);
        }
    }
}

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
                let last = PRELOAD_TICKS + 3600;
                assert_eq!(replay.frames.len(), last + 2);
                let left = |i: usize| replay.frames[i].bodies.iter().any(|b| b.id == 1);
                assert!(left(last) && !left(last + 1));
            } else {
                assert_eq!(replay.frames.len(), 4201);
                assert!(!replay.frames[6].contacts.is_empty());
            }
        }
    }
}
