fn trace_full(origin: vec3f, ray: Ray, cell: vec3i, edge: i32, symbol: u32) -> Hit {
    // 仅对 Full：每轴至多一个平面满足原条件 -dot(n,d)>0，仍按 X、Y、Z 顺序。
    // 保留原比较/齐次边界归属，不用 slab 的 min/max 或 epsilon 替换产品求交。
    let extent=f32(edge);
    var best=miss();
    for (var axis=0u; axis<3u; axis++) {
        let positive=ray.d[axis]<0.;
        var plane=vec4f(0.);
        plane[axis]=select(-1.,1.,positive); plane.w=select(0.,-extent,positive);
        let n=plane.xyz;
        let den=-dot(n,ray.d);
        if den<=0. { continue; }
        let num=dot(plane,vec4f(origin,1.));
        let t=num/den;
        if t<f.right.w || t>=best.t { continue; }
        var p=origin*den+num*ray.d;
        let dx=ray.rx*den+ray.d*dot(n,ray.rx);
        let dy=ray.ry*den+ray.d*dot(n,ray.ry);
        p[axis]=select(0.,extent*den,positive);
        var valid=true;
        for (var a=0u; a<3u; a++) {
            if a==axis { continue; }
            valid = valid && nonnegative(p[a],dx[a],dy[a]) && nonnegative(extent*den-p[a],-dx[a],-dy[a]);
        }
        if !valid { continue; }
        // Full 自身 covers 必真。保留 Uniform 的表层 owner、实体内部和平面部分遮挡。
        var v=vec3i(unit_cell(p.x/den,dx.x,dy.x),unit_cell(p.y/den,dx.y,dy.y),unit_cell(p.z/den,dx.z,dy.z));
        v[axis]=select(0,edge-1,positive);
        v=clamp(v,vec3i(0),vec3i(edge-1));
        let owner=cell+v;
        let adj=symbol_at(owner+vec3i(n));
        if (adj&31u)==1u { continue; }
        if adj!=0u && covers(height(adj&31u),vec4f(p-(vec3f(v)+n)*den,den),dx,dy) { continue; }
        best=Hit(t,n,owner,symbol);
    }
    return best;
}
