//! 只改变格边界时间的维护：首次真正步进才初始化，后续只重算已跨过的轴。
//! 使用与原版完全相同的 `(integer_plane-origin)/dir`，不使用可能积累舍入差的 t+=delta。
fn patch(s: String, needle: &str, insert: &str) -> String {
    assert_eq!(s.matches(needle).count(), 1, "frozen DDA changed: {needle}");
    s.replacen(needle, insert, 1)
}

pub fn shader(input: &str) -> String {
    let s = patch(
        input.to_string(),
        "    for (var i=0u; i<10u; i++) {",
        r#"    var times=vec3f(BIG); var deriv_x=vec3f(0.); var deriv_y=vec3f(0.); var last_axis=0u;
    for (var i=0u; i<10u; i++) {"#,
    );
    let s = patch(
        s,
        "        var axis=0u; var next=BIG; var nx=0.; var ny=0.;",
        r#"        if i==0u {
            for (var a=0u; a<3u; a++) { if step[a]!=0 {
                times[a]=(f32(v[a]+i32(step[a]>0))-o[a])/r.d[a];
                deriv_x[a]=-r.rx[a]/r.d[a]; deriv_y[a]=-r.ry[a]/r.d[a];
            } }
        } else {
            times[last_axis]=(f32(v[last_axis]+i32(step[last_axis]>0))-o[last_axis])/r.d[last_axis];
        }
        var axis=0u; var next=BIG; var nx=0.; var ny=0.;"#,
    );
    let s = patch(
        s,
        "let crossing=(f32(v[a]+i32(step[a]>0))-o[a])/r.d[a];",
        "let crossing=times[a];",
    );
    let s = patch(
        s,
        "let tx=-r.rx[a]/r.d[a]; let ty=-r.ry[a]/r.d[a];",
        "let tx=deriv_x[a]; let ty=deriv_y[a];",
    );
    patch(
        s,
        "        v[axis]+=step[axis];",
        "        last_axis=axis; v[axis]+=step[axis];",
    )
}
