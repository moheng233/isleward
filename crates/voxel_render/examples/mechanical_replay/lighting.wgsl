struct Params { inv:mat4x4f, lights:array<mat4x4f,3>, eye:vec4f, forward:vec4f, sun:vec4f, splits:vec4f };
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var albedo:texture_2d<f32>;
@group(0) @binding(2) var norm:texture_2d<f32>;
@group(0) @binding(3) var geom_z:texture_depth_2d;
@group(0) @binding(4) var csm:texture_depth_2d_array;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    return vec4f(array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.))[i],0.,1.);
}
@fragment fn fs(@builtin(position) pos:vec4f)->@location(0) vec4f {
    let px=vec2i(pos.xy); let z=textureLoad(geom_z,px,0);
    if z<=0. {return vec4f(.055,.07,.09,0.);}
    let ndc=pos.xy / vec2f(textureDimensions(geom_z)) * vec2f(2.,-2.) + vec2f(-1.,1.);
    let q=p.inv*vec4f(ndc,z,1.); let world=q.xyz/q.w;
    let distance=dot(world-p.eye.xyz,p.forward.xyz);
    let k=u32(distance>p.splits.x)+u32(distance>p.splits.y);
    let s=p.lights[k]*vec4f(world,1.); let l=s.xyz/s.w;
    let dims=vec2i(textureDimensions(csm)); let uv=l.xy*vec2f(.5,-.5)+.5;
    let normal=normalize(textureLoad(norm,px,0).xyz); let lambert=max(dot(normal,p.sun.xyz),0.);
    let bias=.00024+.00035*(1.-lambert); var shadow=0u;
    if all(uv>=vec2f(0.)) && all(uv<vec2f(1.)) && l.z>0. && l.z<=1. {
        let texel=vec2i(floor(uv*vec2f(dims)-.5));
        for(var j=0;j<2;j++){for(var i=0;i<2;i++){
            let stored=textureLoad(csm,clamp(texel+vec2i(i,j),vec2i(0),dims-1),i32(k),0);
            shadow+=u32(stored>l.z+bias);
        }}
    }
    // Alpha is an auditable selection/visibility tag (not blended); RGB consumes actual shadow tests.
    let base=textureLoad(albedo,px,0).rgb; let light=.27+.73*lambert*(1.-.25*f32(shadow));
    return vec4f(base*light,f32(1u+5u*k+shadow)/255.);
}
