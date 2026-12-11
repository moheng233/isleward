// Both brackets execute the same real result consumer. The result is written
// to a storage sink and checked outside the timed interval.
@group(0) @binding(0) var resolved: texture_2d<u32>;
@group(0) @binding(1) var<storage,read_write> sink: array<u32>;

@compute @workgroup_size(1) fn end_marker() {
    let d = textureDimensions(resolved);
    let p = vec2<i32>(d / vec2<u32>(2u));
    sink[0] = textureLoad(resolved,p,0).x ^ textureLoad(resolved,p/2,0).x
           ^ textureLoad(resolved,p+p/2,0).x ^ textureLoad(resolved,p+vec2<i32>(8,-8),0).x;
}
