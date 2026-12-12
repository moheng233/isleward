use super::{protocol, shader};
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn checked(text: &str, names: &[&str]) -> naga::Module {
    let module =
        naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    let actual = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(actual, names);
    module
}

#[test]
fn classification_has_production_and_audit_entries_and_only_class_bindings() {
    let classifier = shader::classifier_source();
    let module = checked(
        &classifier,
        &[
            "prepare",
            "prepare_audit",
            "count",
            "count_audit",
            "prefix",
            "scatter",
            "arm",
        ],
    );
    assert_eq!(
        module
            .global_variables
            .iter()
            .filter(|(_, g)| matches!(g.space, naga::AddressSpace::Storage { .. }))
            .count(),
        4
    );
    assert_eq!(classifier.matches("textureLoad(r5_vis").count(), 1);
    assert!(classifier.contains("r5_frame[R5_BATCH_STATUS] |= fault;"));
    let prefix = module
        .entry_points
        .iter()
        .find(|e| e.name == "prefix")
        .unwrap();
    assert_eq!(prefix.workgroup_size, [protocol::MAX_ENTITIES, 1, 1]);
}

#[test]
fn derived_cull_and_b_paths_validate_for_both_trailer_offsets() {
    for reserve_r1 in [false, true] {
        let cull = shader::cull_source(shader::B_CULL, reserve_r1).unwrap();
        checked(&cull, &["count", "emit", "r5_init", "r5_prefix", "r5_seal"]);
        assert!(cull.contains("if i != R5_BATCH_STATUS"));
        assert!(cull.contains("frame[R5_BATCH_STATUS] |= R5_FAULT_CULL;"));
        let raster = shader::raster_source(shader::B_RASTER, reserve_r1).unwrap();
        checked(&raster, &["vs_main", "vs_sparse", "fs_main"]);
        let resolve = shader::resolve_source(shader::B_RESOLVE, reserve_r1).unwrap();
        let module = checked(&resolve, &["resolve", "audit", "r5_jobs", "r5_jobs_audit"]);
        assert_eq!(
            module
                .global_variables
                .iter()
                .filter(|(_, g)| matches!(g.space, naga::AddressSpace::Storage { .. }))
                .count(),
            8
        );
        for (a, b) in [
            ("fn symbol_at(", "fn decode_xyz("),
            ("fn wide_add(", "struct Sample {"),
        ] {
            let original = shader::B_RESOLVE
                .split_once(a)
                .unwrap()
                .1
                .split_once(b)
                .unwrap()
                .0;
            let derived = resolve.split_once(a).unwrap().1.split_once(b).unwrap().0;
            assert_eq!(derived, original);
        }
    }
}

#[test]
fn source_drift_is_rejected_instead_of_silently_using_b_pair() {
    let extra = format!("{}\n{}", shader::B_RESOLVE, shader::B_RESOLVE);
    assert_eq!(
        shader::resolve_source(&extra, false),
        Err(protocol::Error::Layout("B Resolve owner filter"))
    );
    assert!(
        shader::cull_source(
            &shader::B_CULL.replace("fn emit_word(", "fn new_emit_word("),
            false
        )
        .is_err()
    );
    assert!(
        shader::raster_source(&shader::B_RASTER.replace("frame[1]", "frame[4]"), false).is_err()
    );
}

#[test]
fn diagnostic_stage_consumers_parse() {
    checked(
        include_str!("marker.wgsl"),
        &["compact_marker", "class_marker"],
    );
}

#[test]
fn prefix_initializes_every_scan_lane_before_first_shared_read() {
    use naga::{AddressSpace, ArraySize, Barrier, Binding, BuiltIn, Expression, Statement, TypeInner};
    let src = shader::classifier_source();
    let module = naga::front::wgsl::parse_str(&src).unwrap();
    let shared = module.global_variables.iter().filter_map(|(_, v)| {
        (v.space == AddressSpace::WorkGroup).then_some(v.name.as_deref())
    }).collect::<Vec<_>>();
    assert_eq!(shared, [Some("r5_scan")], "new workgroup storage requires an explicit initialization proof");
    let (scan, array) = module.global_variables.iter().find(|(_, v)| v.name.as_deref() == Some("r5_scan")).unwrap();
    assert_eq!(array.space, AddressSpace::WorkGroup);
    let TypeInner::Array { size: ArraySize::Constant(n), .. } = module.types[array.ty].inner else { panic!("R5 scan needs a static array") };
    let prefix = module.entry_points.iter().find(|x| x.name == "prefix").unwrap();
    assert_eq!(prefix.workgroup_size, [n.get(), 1, 1]);
    assert_eq!(n.get(), protocol::MAX_ENTITIES);
    let f = &prefix.function;
    assert_eq!(f.arguments.len(), 1);
    assert_eq!(f.arguments[0].binding, Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)));
    // Helpers cannot indirectly read the scan array before the first barrier.
    assert!(module.functions.iter().all(|(_, f)| f.expressions.iter().all(|(_, e)| !matches!(e, Expression::GlobalVariable(h) if *h == scan))));
    let points_at_scan = |at| match f.expressions[at] {
        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => matches!(f.expressions[base], Expression::GlobalVariable(h) if h == scan),
        Expression::GlobalVariable(h) => h == scan,
        _ => false,
    };
    fn early(s: &Statement, bad_expr: &impl Fn(naga::Handle<Expression>) -> bool) -> bool {
        let any = |block: &naga::Block| block.iter().any(|sub| early(sub, bad_expr));
        match s {
            Statement::Emit(xs) => xs.clone().any(bad_expr),
            Statement::Block(a) => any(a),
            Statement::If { accept, reject, .. } => any(accept) || any(reject),
            Statement::Switch { cases, .. } => cases.iter().any(|c| any(&c.body)),
            Statement::Loop { body, continuing, .. } => any(body) || any(continuing),
            Statement::ControlBarrier(_) | Statement::Return { .. } | Statement::Kill => true,
            _ => false,
        }
    }
    let mut initialized = false;
    let mut first_barrier = false;
    for stmt in f.body.iter() {
        if let Statement::ControlBarrier(b) = stmt {
            assert!(b.contains(Barrier::WORK_GROUP));
            first_barrier = true;
            break;
        }
        assert!(!early(stmt, &|at| matches!(f.expressions[at], Expression::Load { pointer } if points_at_scan(pointer))), "shared read, early return, or conditional barrier before definite initialization");
        if let Statement::Store { pointer, .. } = stmt && points_at_scan(*pointer) {
            let Expression::Access { index, .. } = f.expressions[*pointer] else { panic!("one shared store per lane") };
            assert!(matches!(f.expressions[index], Expression::FunctionArgument(0)));
            assert!(!initialized);
            initialized = true;
        }
    }
    assert!(initialized && first_barrier, "the scan array has no unconditional lane-indexed initialization");
}
