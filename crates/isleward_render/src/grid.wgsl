struct Grid {
    @builtin(position) pos: vec4f,
    @location(0) offset: vec2f,
    @location(1) @interpolate(flat) style: vec3f,
}

const GRID_RADIUS = 16.;

@vertex fn grid_vs(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Grid {
    let plane = items[j];
    let offset = (quad_uv(i) * 2. - 1.) * GRID_RADIUS;
    var p = plane.a + plane.b * offset.x + plane.c * offset.y;
    p.z *= 1.00002; // Tolerate coplanar depth rounding without moving the lattice.
    return Grid(p, offset, plane.d.xyz);
}

fn grid_stroke(cell: vec2f, pixel: vec2f, period: f32, radius: f32) -> vec2f {
    let distance = abs(fract(cell / period + 0.5) - 0.5) * period / pixel;
    let visible = 1. - smoothstep(0.13, 0.32, max(pixel.x, pixel.y) / period);
    let d = min(distance.x, distance.y);
    let line = 1. - smoothstep(radius - 0.55, radius + 0.55, d);
    let rim = 1. - smoothstep(radius + 0.25, radius + 1.25, d);
    return vec2f(line, rim) * visible;
}

@fragment fn grid_fs(g: Grid) -> @location(0) vec4f {
    let dx = dpdx(g.offset);
    let dy = dpdy(g.offset);
    let pixel = max(sqrt(dx * dx + dy * dy), vec2f(0.00001));
    let cell = g.offset + g.style.xy;
    let minor = grid_stroke(cell, pixel, 1., 0.47 * g.style.z);
    let metre = grid_stroke(cell, pixel, 8., 0.78 * g.style.z);
    let stroke = max(minor * 0.35, metre * 0.55);
    let fade = 1. - smoothstep(4., GRID_RADIUS, length(g.offset));
    let ink = 0.58 * (stroke.y - stroke.x);
    let alpha = stroke.x + ink;
    let color = mix(vec3f(0.004, 0.022, 0.037), vec3f(0.32, 0.85, 1.), stroke.x / max(alpha, 0.00001));
    return vec4f(color, alpha * fade);
}
