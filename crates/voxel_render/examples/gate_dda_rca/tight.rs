//! RCA 对照：只收紧投影盒，原来的 `box`、近平面选择、片元求交及所有附件保持不变。
//! 从混合 Brick 的 64 位占用掩码计算三个轴上的非空范围。均质代理不缩小。

pub fn shader(original: &str) -> String {
    const LINE: &str = "let clip=f.clip * vec4f(base+vec3f(corner*edge),1.);";
    assert_eq!(original.matches(LINE).count(), 1, "frozen proxy VS changed");
    original.replacen(
        LINE,
        r#"var offset=vec3f(corner*edge);
    let leaf_bounds=node(id);
    if edge==4 && leaf_bounds.w==2u {
        // 每半字含一层 z 的 4×4 位，四个 y 行各占一 nibble。
        let xy=leaf_bounds.x|leaf_bounds.y; let layer=(xy|(xy>>16u))&65535u;
        let x=(layer|(layer>>4u)|(layer>>8u)|(layer>>12u))&15u;
        let y=select(0u,1u,(layer&15u)!=0u)|select(0u,2u,(layer&240u)!=0u)|
              select(0u,4u,(layer&3840u)!=0u)|select(0u,8u,(layer&61440u)!=0u);
        let z=select(0u,1u,(leaf_bounds.x&65535u)!=0u)|select(0u,2u,(leaf_bounds.x>>16u)!=0u)|
              select(0u,4u,(leaf_bounds.y&65535u)!=0u)|select(0u,8u,(leaf_bounds.y>>16u)!=0u);
        let masks=vec3u(x,y,z);
        let low=max(vec3f(0.),vec3f(firstTrailingBit(masks))-vec3f(0.03125));
        let high=min(vec3f(4.),vec3f(vec3u(32u)-countLeadingZeros(masks))+vec3f(0.03125));
        offset=select(low,high,corner!=vec3i(0));
    }
    let clip=f.clip * vec4f(base+offset,1.);"#,
        1,
    )
}
