        let max_cell = vec2<u32>((packed >> 12u) & 7u, (packed >> 15u) & 7u);
        if any(uv > max_cell) { return Sample(BAD,vec4<i32>(0),true); }
        cell[u] += i32(uv.x);
        cell[v] += i32(uv.y);
