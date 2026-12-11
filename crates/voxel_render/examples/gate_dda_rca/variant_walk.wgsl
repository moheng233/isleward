fn trace_shape(origin: vec3f, ray: Ray, cell: vec3i, edge: i32, symbol: u32) -> Hit {
    // 调试几何：每个非空气 payload 是完整闭 cube，不读邻居，不评估斜面/角。
    // 枚举三轴区间，不枚举六个面的形状约束；精确交线/交点平局按 X/Y/Z。
    let extent=f32(edge);
    var lo=-BIG; var hi=BIG; var lo_axis=0u; var hi_axis=0u;
    for (var a=0u; a<3u; a++) {
        let d=ray.d[a]; let o=origin[a];
        if d==0. {
            if o<0. || o>extent { return miss(); }
        } else {
            let t0=-o/d; let t1=(extent-o)/d;
            let enter=min(t0,t1); let leave=max(t0,t1);
            if enter>lo { lo=enter; lo_axis=a; }
            if leave<hi { hi=leave; hi_axis=a; }
        }
    }
    if lo>hi || hi<f.right.w || hi==BIG { return miss(); }
    // 若近平面已在 cube 内，报真实出面而非伪造近平面命中（也不做实体内部遮挡）。
    let exiting=lo<f.right.w;
    let t=select(lo,hi,exiting); let axis=select(lo_axis,hi_axis,exiting);
    let positive=(ray.d[axis]<0.)!=exiting;
    var n=vec3f(0.); n[axis]=select(-1.,1.,positive);
    var owner=cell;
    if edge>1 {
        // Uniform 叶跨多格：ID 仍指实际表层体素，不以整块原点假装命中。
        let p=origin+t*ray.d;
        let dx=ray.rx-ray.d*(ray.rx[axis]/ray.d[axis]);
        let dy=ray.ry-ray.d*(ray.ry[axis]/ray.d[axis]);
        var v=vec3i(unit_cell(p.x,dx.x,dy.x),unit_cell(p.y,dx.y,dy.y),unit_cell(p.z,dx.z,dy.z));
        v[axis]=select(0,edge-1,positive);
        owner+=clamp(v,vec3i(0),vec3i(edge-1));
    }
    return Hit(t,n,owner,symbol);
}
