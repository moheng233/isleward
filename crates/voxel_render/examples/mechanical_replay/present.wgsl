@group(0) @binding(0) var src:texture_2d<f32>;
struct Vertex { @builtin(position) pos:vec4f, @location(0) uv:vec2f };
@vertex fn vs(@builtin(vertex_index) i:u32)->Vertex {
  let v=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.))[i];return Vertex(vec4f(v,0.,1.),v*vec2f(.5,-.5)+.5);
}
@fragment fn fs(i:Vertex)->@location(0) vec4f {
  let size=vec2i(textureDimensions(src));let c=textureLoad(src,clamp(vec2i(i.uv*vec2f(size)),vec2i(0),size-1),0);return vec4f(c.rgb,1.);
}
