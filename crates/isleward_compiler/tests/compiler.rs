use isleward_compiler::{
    Binding, ConfigType, ConfigValue, Diagnostic, ExportSpec, MechanismSpec, ParameterSpec,
    ParameterType, Position, Side, compile, compile_sources,
};

const EMPTY: MechanismSpec = MechanismSpec {
    name: "Idle",
    side: Side::Logic,
    parameters: &[],
    exports: &[],
    provides: &[],
    requires: &[],
    requests: &[],
};

const PORT: ExportSpec = ExportSpec {
    name: "port",
    ty: "Port",
    project_to_render: true,
};
const SEED: ParameterSpec = ParameterSpec {
    name: "seed",
    ty: ParameterType::Value(ConfigType::UInt),
};
const FROM_PRODUCER: ParameterSpec = ParameterSpec {
    name: "input",
    ty: ParameterType::Export {
        ty: "Port",
        mechanism: Some("Producer"),
    },
};
const FROM_ANY: ParameterSpec = ParameterSpec {
    name: "input",
    ty: ParameterType::Export {
        ty: "Port",
        mechanism: None,
    },
};
const TABLE: &[MechanismSpec] = &[
    EMPTY,
    MechanismSpec {
        name: "Producer",
        parameters: &[SEED],
        exports: &[PORT],
        provides: &["Signal"],
        ..EMPTY
    },
    MechanismSpec {
        name: "Hidden",
        exports: &[ExportSpec {
            project_to_render: false,
            ..PORT
        }],
        ..EMPTY
    },
    MechanismSpec {
        name: "Alternative",
        exports: &[PORT],
        ..EMPTY
    },
    MechanismSpec {
        name: "LogicReader",
        parameters: &[FROM_ANY],
        ..EMPTY
    },
    MechanismSpec {
        name: "Read",
        parameters: &[FROM_PRODUCER],
        requires: &["Signal"],
        requests: &["Inspect"],
        ..EMPTY
    },
    MechanismSpec {
        name: "InspectToo",
        requests: &["Inspect"],
        ..EMPTY
    },
    MechanismSpec {
        name: "NeedsSignal",
        requires: &["Signal"],
        ..EMPTY
    },
    MechanismSpec {
        name: "Show",
        side: Side::Render,
        parameters: &[
            FROM_ANY,
            ParameterSpec {
                name: "color",
                ty: ParameterType::Value(ConfigType::Color),
            },
        ],
        ..EMPTY
    },
    MechanismSpec {
        name: "Screen",
        side: Side::Render,
        exports: &[PORT],
        provides: &["Signal"],
        ..EMPTY
    },
];

fn fail(source: &str, reason: &str) -> Diagnostic {
    let diagnostic = compile_sources(&[("lib.isl", source)], TABLE).unwrap_err();
    assert!(
        diagnostic.message.contains(reason),
        "expected {reason:?}, got {diagnostic}"
    );
    diagnostic
}

#[test]
fn plans_forward_bindings_and_preserves_definition_identity() {
    let compiled = compile_sources(
        &[
            (
                "lib.isl",
                r#"
            export { Instrument as Gadget, Instrument as Second } from "./devices/instrument";
            export { Same as Gadget } from "./facade";
        "#,
            ),
            (
                "facade.isl",
                r#"export { Instrument as Same } from "./devices/instrument";"#,
            ),
            (
                "devices/instrument.isl",
                r#"
            import { Wrapper } from "../behavior";
            define Instrument: Part {
                use Read(input: source.signal);
                render { use Show(input: source.signal, color: tint); }
                use Wrapper(seed: seed) as source;
                config seed: UInt = 4294967295;
                config tall: Length = 4.8m;
                config thin: Length = 450mm;
                config yaw: Angle = -12deg;
                @project config tint: Color = #77ad42;
            }
            define NotForwarded: Part {}
        "#,
            ),
            (
                "behavior.isl",
                r#"
            internal behavior Wrapper(seed: UInt) {
                export source.port as signal;
                use Producer(seed: seed) as source;
            }
        "#,
            ),
        ],
        TABLE,
    )
    .unwrap();
    assert_eq!(
        compiled
            .definitions()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["Gadget", "Second"]
    );
    let gadget = compiled.definition("Gadget").unwrap();
    assert!(std::ptr::eq(gadget, compiled.definition("Second").unwrap()));
    assert_eq!(gadget.name, "Instrument");
    assert_eq!(gadget.config["seed"], ConfigValue::UInt(u32::MAX));
    assert_eq!(gadget.config["tall"], ConfigValue::Length(4800));
    assert_eq!(gadget.config["thin"], ConfigValue::Length(450));
    assert_eq!(gadget.config["yaw"], ConfigValue::Angle(-12));
    assert_eq!(
        gadget.config["tint"],
        ConfigValue::Color([0x77, 0xad, 0x42])
    );
    assert_eq!(gadget.config["tint"].ty(), ConfigType::Color);
    let reference = Binding::Export {
        use_index: 0,
        name: "port".into(),
    };
    assert_eq!(
        gadget
            .uses
            .iter()
            .map(|usage| usage.mechanism.as_str())
            .collect::<Vec<_>>(),
        ["Producer", "Read", "Show"]
    );
    assert_eq!(
        gadget.uses[0].arguments["seed"],
        Binding::Config("seed".into())
    );
    assert_eq!(gadget.uses[1].arguments["input"], reference);
    assert_eq!(gadget.uses[2].arguments["input"], reference);
    assert_eq!(
        gadget.uses[2].arguments["color"],
        Binding::Config("tint".into())
    );
    assert_eq!(gadget.uses[2].side, Side::Render);
}

#[test]
fn validates_exact_units_and_integer_ranges() {
    let ok = compile_sources(
        &[(
            "lib.isl",
            "define A: Part {
        config x: Length = 4294967.295m;
        config y: Length = 0.001000m;
        config z: Angle = -2147483648deg;
    }",
        )],
        TABLE,
    )
    .unwrap();
    let config = &ok.definition("A").unwrap().config;
    assert_eq!(config["x"], ConfigValue::Length(u32::MAX));
    assert_eq!(config["y"], ConfigValue::Length(1));
    assert_eq!(config["z"], ConfigValue::Angle(i32::MIN));
    assert_eq!(ConfigValue::parse_literal("0.001000m"), Some(config["y"]));
    for (ty, value) in [
        ("Length", "4294967.296m"),
        ("Length", "0.0001m"),
        ("Length", "4.1mm"),
        ("Length", "-1m"),
        ("Angle", "2147483648deg"),
        ("Angle", "2.5deg"),
        ("UInt", "4294967296"),
        ("Color", "#ff005"),
        ("Color", "#12345Z"),
    ] {
        assert_eq!(ConfigValue::parse_literal(value), None);
        fail(
            &format!("define A: Part {{ config field: {ty} = {value}; }}"),
            "invalid literal",
        );
    }
    fail(
        "define A: Part { config size: Length = 4; }",
        "expected Length, found UInt",
    );
}

#[test]
fn rejects_bad_names_and_argument_shapes_with_positions() {
    for (source, reason) in [
        (
            "define A: Part {} define A: Part {}",
            "duplicate declaration",
        ),
        (
            "define A: Part { config x: UInt = 1; config x: UInt = 2; }",
            "duplicate config",
        ),
        (
            "define A: Part { config x: UInt = 1; use Idle as x; }",
            "duplicate local binding",
        ),
        (
            "define A: Part { use Idle as x; use Idle as x; }",
            "duplicate local binding",
        ),
        ("define A: Part { use Missing; }", "unbound behavior"),
        ("define A: Part { use Producer; }", "missing argument seed"),
        (
            "define A: Part { use Producer(length: 1); }",
            "unknown argument length",
        ),
        (
            "define A: Part { use Producer(seed: 1, seed: 2); }",
            "duplicate argument seed",
        ),
        (
            "define A: Part { use Producer(seed: nope); }",
            "unbound value nope",
        ),
        (
            "define A: Part { use Producer(seed: 1m); }",
            "expected Value(UInt), found Length",
        ),
        (
            "define A: Part { use LogicReader(input: wrong.port); }",
            "unbound use alias wrong",
        ),
        (
            "define A: Part { use Idle as a; use LogicReader(input: a.privatePort); }",
            "a does not export privatePort",
        ),
        (
            "define A: Part { use B; } define B: Part {}",
            "B is not a behavior",
        ),
    ] {
        fail(source, reason);
    }
    let diagnostic = fail(
        "define A: Part {\n  use Producer(seed: absent);\n}",
        "unbound value absent",
    );
    assert_eq!(
        diagnostic.position,
        Position {
            line: 2,
            column: 22
        }
    );
    assert_eq!(diagnostic.file.to_str(), Some("lib.isl"));
}

#[test]
fn rejects_projection_and_origin_laundering_through_wrappers() {
    for (source, reason) in [
        (
            "define A: Part { use Alternative as a; use Read(input: a.port); }",
            "expected export from Producer",
        ),
        (
            "behavior Wrap() { use Alternative as a; export a.port as p; }
          define A: Part { use Wrap as a; use Read(input: a.p); }",
            "expected export from Producer",
        ),
        (
            "define A: Part { use LogicReader(input: a.port); render { use Screen as a; } }",
            "logic cannot read a render export",
        ),
        ("define A: Part { use Screen; }", "is Render, not Logic"),
        (
            "define A: Part { render { use Idle; } }",
            "is Logic, not Render",
        ),
        (
            "define A: Part { use Hidden as a; render { use Show(input: a.port, color: #ffffff); } }",
            "logic export is not projected",
        ),
        (
            "behavior Wrap() { use Hidden as a; export a.port as p; }
          define A: Part { use Wrap as a; render { use Show(input: a.p, color: #ffffff); } }",
            "logic export is not projected",
        ),
        (
            "define A: Part { use Alternative as a; config tint: Color = #ffffff;
          render { use Show(input: a.port, color: tint); } }",
            "config is not projected to render",
        ),
        (
            "behavior Wrap(tint: Color) { export tint as color; }
          define A: Part { use Alternative as a; config tint: Color = #ffffff;
          use Wrap(tint: tint) as b; render { use Show(input: a.port, color: b.color); } }",
            "config is not projected to render",
        ),
    ] {
        fail(source, reason);
    }
}

#[test]
fn checks_contract_uniqueness_only_at_matching_host_and_side() {
    let compiled = compile_sources(
        &[(
            "lib.isl",
            "define A: Part {
        use Idle; use Idle; use Producer(seed: 1) as p; use NeedsSignal; use NeedsSignal;
        use Read(input: p.port); render { use Screen; }
    }",
        )],
        TABLE,
    )
    .unwrap();
    assert_eq!(compiled.definition("A").unwrap().uses.len(), 7);
    fail(
        "define A: Part { use NeedsSignal; render { use Screen; } }",
        "unmet Logic capability requirement Signal",
    );
    let error = fail(
        "define A: Part { use Producer(seed: 1) as a; use Producer(seed: 2) as b; }",
        "duplicate public capability Signal",
    );
    assert!(error.message.contains("a (earlier at"));
    assert!(error.message.contains("and b"));
    fail(
        "define A: Part { use Producer(seed: 1) as p; use Read(input: p.port); use InspectToo; }",
        "duplicate request handler Inspect",
    );
}

#[test]
fn rejects_cycles_and_bounds_acyclic_expansion() {
    fail(
        "define A: Part { use LogicReader(input: b.port) as a; use LogicReader(input: a.port) as b; }",
        "cyclic use dependency",
    );
    fail(
        "behavior A() { use B; } behavior B() { use A; }",
        "recursive behavior",
    );
    fail("behavior A() { use LogicReader(input: b.asPort) as a; use B(input: c.asPort) as b; use B(input: b.asPort) as c; }
          behavior B(input: Port) { export input as asPort; }", "cyclic use dependency");
    let mut source = "behavior B0() { use Idle; }\n".to_owned();
    for i in 1..=14 {
        source.push_str(&format!(
            "behavior B{i}() {{ use B{}; use B{}; }}\n",
            i - 1,
            i - 1
        ));
    }
    source.push_str("define A: Part { use B14; }");
    fail(&source, "composition expansion budget exceeded");
}

#[test]
fn rejects_module_leaks_and_out_of_root_paths() {
    for (source, reason) in [
        (r#"export { A } from "../a";"#, "escapes the package root"),
        (
            r#"export { A } from "./x/../../a";"#,
            "escapes the package root",
        ),
        (r#"import { A } from "a";"#, "relative module path"),
        (r#"export { A } from "./missing";"#, "module does not exist"),
        (r#"export { A } from "./lib";"#, "cyclic module forwarding"),
    ] {
        fail(source, reason);
    }
    for (source, detail, reason) in [
        (
            r#"export { A } from "./a";"#,
            "internal define A: Part {}",
            "cannot publicly forward internal",
        ),
        (
            r#"import { A } from "./a";"#,
            "private define A: Part {}",
            "is not visible",
        ),
        (
            r#"export { A } from "./a";"#,
            r#"import { A } from "./b";"#,
            "is not visible",
        ),
        (
            r#"export { A } from "./a";"#,
            r#"export { A } from "./b";"#,
            "is not visible",
        ),
    ] {
        let error = compile_sources(
            &[
                ("lib.isl", source),
                ("a.isl", detail),
                ("b.isl", "private define A: Part {}"),
            ],
            TABLE,
        )
        .unwrap_err();
        assert!(error.message.contains(reason), "{error}");
        if detail.starts_with("export") {
            assert_eq!(error.file.to_str(), Some("a.isl"));
        }
    }
    let error = compile_sources(
        &[
            (
                "lib.isl",
                r#"export { A as Alias } from "./a"; export { B as Alias } from "./b";"#,
            ),
            ("a.isl", "define A: Part {}"),
            ("b.isl", "define B: Part {}"),
        ],
        TABLE,
    )
    .unwrap_err();
    assert!(
        error.message.contains("conflicting forwarded declarations"),
        "{error}"
    );
}

#[test]
fn module_imports_are_lexical_and_do_not_publish_implicitly() {
    let content = compile_sources(&[
        ("lib.isl", r#"import { Helper, Other } from "./helper";
          define A: Part { use Helper; } private behavior Local() { use Screen; }"#),
        ("helper.isl", "behavior Helper() { use Local; } private behavior Local() { use Idle; } define Other: Part {}"),
    ], TABLE).unwrap();
    assert!(content.definition("Other").is_none());
    assert_eq!(content.definition("A").unwrap().uses[0].mechanism, "Idle");
    let error = compile_sources(
        &[
            (
                "lib.isl",
                r#"export { A } from "./a"; behavior Helper() { use Idle; }"#,
            ),
            ("a.isl", "define A: Part { use Helper; }"),
        ],
        TABLE,
    )
    .unwrap_err();
    assert!(error.message.contains("unbound behavior Helper"), "{error}");
}

#[test]
fn loads_directory_and_checks_symlink_boundary() {
    use std::{fs, path::PathBuf};

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            if fs::canonicalize(&self.0)
                .as_ref()
                .is_ok_and(|path| path == &self.0)
            {
                fs::remove_dir_all(&self.0).unwrap();
            }
        }
    }
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(&scratch).unwrap();
    let scratch = fs::canonicalize(scratch)
        .unwrap()
        .join(format!("frontend-{}", std::process::id()));
    fs::create_dir(&scratch).unwrap();
    let scratch = Scratch(scratch);
    let root = scratch.0.join("package");
    fs::create_dir(&root).unwrap();
    fs::write(root.join("lib.isl"), r#"export { A } from "./part";"#).unwrap();
    fs::write(root.join("part.isl"), "define A: Part { use Idle; }").unwrap();
    assert!(compile(&root, TABLE).unwrap().definition("A").is_some());

    #[cfg(unix)]
    {
        let external = scratch.0.join("outside.isl");
        fs::write(&external, "define External: Part {}").unwrap();
        std::os::unix::fs::symlink(external, root.join("escape.isl")).unwrap();
        fs::write(
            root.join("lib.isl"),
            r#"export { External } from "./escape";"#,
        )
        .unwrap();
        let diagnostic = compile(&root, TABLE).unwrap_err();
        assert!(
            diagnostic.message.contains("escapes the package root"),
            "{diagnostic}"
        );
        assert_eq!(diagnostic.file, root.join("lib.isl"));
    }
}
