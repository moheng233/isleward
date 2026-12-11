// 诊断专用：与树 VS 相同的 36 角点/相机相对投影。实际几何不由这个 pass 输出。
struct Frame { clip:mat4x4f, anchor:vec4i, eye_frac:vec4f };
@group(0) @binding(0) var<uniform> f:Frame;
@group(0) @binding(1) var<storage,read> boxes:array<vec4i>;
struct V { @builtin(position) p:vec4f, @location(0) @interpolate(flat) id:vec4i,
           @location(1) @interpolate(flat) n:vec3f };
@vertex fn vs(@builtin(vertex_index) v:u32, @builtin(instance_index) i:u32)->V {
    let b=boxes[i]; let face=v/6u; let axis=face/2u;
    let uv=array<vec2i,6>(vec2i(0,0),vec2i(1,0),vec2i(1,1),vec2i(0,0),vec2i(1,1),vec2i(0,1))[v%6u];
    let positive=(face&1u)!=0u; var corner=vec3i(0); corner[axis]=i32(positive);
    corner[(axis+1u)%3u]=select(uv.y,uv.x,positive); corner[(axis+2u)%3u]=select(uv.x,uv.y,positive);
    let base=vec3f(b.xyz-f.anchor.xyz)-f.eye_frac.xyz;
    var n=vec3f(0.); n[axis]=select(-1.,1.,positive);
    return V(f.clip*vec4f(base+vec3f(corner*4),1.),vec4i(b.xyz,0x10000|(b.w<<8u)|i32(face)),n);
}
struct O { @location(0) id:vec4i, @location(1) n:vec4f };
@fragment fn fs(v:V)->O {return O(v.id,vec4f(v.n,0.));}
