struct Varying {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(linear) pixel: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
    @location(2) @interpolate(flat) style: vec3f,
}

@vertex fn vs(@builtin(vertex_index) i: u32,
    @location(0) a: vec4f, @location(1) b: vec4f, @location(2) c: vec4f,
    @location(3) color: vec4f, @location(4) params: vec4f) -> Varying {
    let kind = params.x;
    let width = params.y;
    let scale = params.zw;
    if kind == 0. {
        let tri = array<vec4f, 6>(a, b, c, a, a, a);
        return Varying(tri[i], vec2f(0.), color, vec3f(0.));
    }
    let q = array<vec2f,6>(vec2f(0,-1), vec2f(1,-1), vec2f(1,1), vec2f(0,-1), vec2f(1,1), vec2f(0,1))[i];
    var p = a;
    var coord = vec2f(q.x*2.-1.,q.y) * (width*0.5+1.);
    var offset = coord;
    var len = 0.;
    if kind < 4. {
        let delta = (b.xy/b.w - a.xy/a.w) / scale;
        len = length(delta);
        let dir = delta / max(len, 0.00001);
        let extent = select(width*0.5, width*2.1, kind == 3.) + 1.;
        coord = vec2f(q.x*len, q.y*extent);
        offset = vec2f(-dir.y,dir.x)*coord.y;
        p = select(a,b,q.x>0.);
    }
    let pos = vec4f(p.xy+p.w*offset*scale,min(p.z*1.00002,p.w),p.w);
    return Varying(pos,coord,color,vec3f(kind,width,len));
}

fn shade(v: Varying, occluded: bool) -> vec4f {
    let kind = u32(v.style.x);
    let width = v.style.y;
    let p = v.pixel;
    var rgb = v.color.rgb;
    var alpha = v.color.a;
    if kind >= 4u {
        let radius = width*0.5;
        let d = select(length(p),abs(p.x)+abs(p.y),kind == 7u);
        alpha *= 1.-smoothstep(radius-0.6,radius+0.6,d);
        let ink = vec3f(0.007,0.012,0.018);
        if kind == 4u {
            if (p.x*p.y < 0. && d < radius-2.5) || d > radius-1.3 { rgb = ink; }
        } else if kind == 6u {
            alpha *= smoothstep(radius-2.5,radius-1.3,d);
        } else if d > radius-1.3 { rgb = ink; }
    } else if kind != 0u {
        let len = v.style.z;
        if (kind == 2u || occluded) && fract(p.x/10.) > 0.57 { discard; }
        var r = width*0.5;
        if kind == 3u && len-p.x < min(5.*width,0.45*len) {
            r = 2.1*width*(len-p.x)/max(0.001,min(5.*width,0.45*len));
        }
        alpha *= 1.-smoothstep(r-0.65,r+0.65,abs(p.y));
    }
    if occluded {
        rgb *= select(0.54,0.82,kind >= 4u);
        alpha *= select(0.64,0.92,kind >= 4u);
    }
    return vec4f(rgb,alpha);
}

@fragment fn visible(v: Varying) -> @location(0) vec4f {return shade(v,false);}
@fragment fn hidden(v: Varying) -> @location(0) vec4f {return shade(v,true);}
