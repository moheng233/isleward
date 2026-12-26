// Inset corners use the nearer of two wedges.
struct Hit { t:f32, far:f32, n:vec3f }
fn clip(h:Hit,p:vec3f,v:vec3f,n:vec3f)->Hit {
    let f=dot(p-vec3f(0.5),n);
    let k=dot(v,n);
    var s=h;
    if abs(k)<0.000001 {if f>0.0 {s.far=-1.0;}}
    else if k>0.0 {s.far=min(h.far,-f/k);}
    else if -f/k>h.t {s.t=-f/k;s.n=normalize(n);}
    return s;
}
fn shape_hit(p:vec3f,dir:vec3f,id:u32)->Hit {
    let v=select(dir,vec3f(1e-7),abs(dir)<vec3f(1e-7));
    let a=-p/v;
    let b=(1.0-p)/v;
    let near=min(a,b);let far=max(a,b);
    let t=max(max(near.x,near.y),near.z);
    var h=Hit(t,min(min(far.x,far.y),far.z),-sign(v)*select(vec3f(0),vec3f(1),near==vec3f(t)));
    if id==0u {return Hit(1.,0.,vec3f(0.));}
    let x=PLANES[2u*id];
    if x.w==CUBE {return h;}
    let hx=clip(h,p,v,x.xyz);
    if x.w==RAMP {return hx;}
    let y=PLANES[2u*id+1u].xyz;
    if x.w==OUTER {return clip(hx,p,v,y);}
    let hy=clip(h,p,v,y);
    if hx.far<=hx.t || (hy.far>hy.t && hy.t<hx.t) {return hy;}
    return hx;
}

fn voxel_sample(p:vec3f,h:Hit,eye:vec3f,du:vec3f,dv:vec3f,slot:u32)->vec3f {
    let m=materials[slot];
    // Project the pixel footprint onto the hit plane, not across silhouette edges.
    let slope=h.n/dot(eye,h.n);
    let dx=du-eye*dot(du,slope);
    let dy=dv-eye*dot(dv,slope);
    // A 1.5 m swatch keeps board widths comparable across tile periods.
    let size=12.;
    let s=SurfaceInput(surface_uv(p-eye*h.t,h.n)*size,
        surface_uv(dx,h.n)*size,surface_uv(dy,h.n)*size,eye);
    let key=max(0.,dot(h.n,normalize(vec3f(0.,-0.48,1.))));
    let light=0.49+0.65*(key+m.sheen);
    return mix(eval_extended(s,m),vec3f(1.),surface_sheen(s,m,h.n))*light;
}
