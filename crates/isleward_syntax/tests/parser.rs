use isleward_syntax::{Body, Expr, Position, Visibility, parse};
use std::path::Path;

#[test]
fn parses_comments_trailing_commas_and_layout() {
    let file = Path::new("example.isl");
    let source = r#"// Example
        import { Upstream as Alias, } from "../sibling";
        private define Sample: Part {
            @project config tint: Color = #1133aa;
            use Logic(seed: -2deg,) as shape;
            render { use Visual(input: shape.geometry); }
        }
    "#;
    let module = parse(file, source).unwrap();
    assert!(!module.links[0].export);
    assert_eq!(module.links[0].path.text, "../sibling");
    assert_eq!(module.links[0].names[0].exposed().text, "Alias");
    let declaration = &module.declarations[0];
    assert_eq!(declaration.visibility, Visibility::Private);
    let Body::Definition { configs, uses } = &declaration.body else {
        panic!()
    };
    assert!(configs[0].project);
    assert!(!uses[0].render);
    assert!(uses[1].render);
    assert!(matches!(&uses[0].arguments[0].1, Expr::Literal(value) if value.text == "-2deg"));
    assert!(
        matches!(&uses[1].arguments[0].1, Expr::Member(base, member) if base.text == "shape" && member.text == "geometry")
    );
}

#[test]
fn diagnoses_truncation_unknown_syntax_and_multiple_render_blocks() {
    let file = Path::new("broken.isl");
    for source in [
        "define A: Part {",
        "define A: Part { config x: UInt 42; }",
        "define A: Part { render {} render {} }",
        "define A: Material {}",
        "behavior A() { export; }",
        "import {} from \"./example\";",
        "import { B } from \"./broken;",
    ] {
        assert!(parse(file, source).is_err(), "{source}");
    }
    let error = parse(file, "// 中文注释\r\ndefine A: Part {\n  $\n}").unwrap_err();
    assert_eq!(error.file, file);
    assert_eq!(error.position, Position { line: 3, column: 3 });
    assert!(error.message.contains("unexpected character"));
}
