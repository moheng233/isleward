@group(0) @binding(0) var<storage, read> gs_words: array<u32>;
@group(0) @binding(1) var<storage, read> gs_origins: array<vec4i>;
@group(0) @binding(2) var<storage, read_write> gs_halo: array<u32>;

const GS_CLASS_START: u32 = 4u;
const GS_DIRECTORY_START: u32 = GS_CLASS_START + 256u;
const GS_DENSE: u32 = 1u << 31u;
const GS_PAYLOAD_WORDS: u32 = 32u;
// GATHER_WGSL 把该未驻留句柄转换为非法 halo 格，编译器据此拒绝整批。
const GS_MISSING: u32 = ~0u;

fn gs_chunk_from_origin(origin: vec4i) -> vec3i {
    let bits = bitcast<u32>(origin.w);
    let octant = (vec3u(bits) >> vec3u(0u, 1u, 2u)) & vec3u(1u);
    return origin.xyz / vec3i(8) + vec3i(octant);
}

fn gs_chunk(index: u32) -> vec3i {
    return gs_chunk_from_origin(gs_origins[index]);
}

fn gs_brick(index: u32, coord: vec3i) -> u32 {
    let len = arrayLength(&gs_words);
    if len < GS_DIRECTORY_START {
        return GS_MISSING;
    }
    let dims = vec3u(gs_words[0], gs_words[1], gs_words[2]);
    let count = gs_words[3];
    if any(dims < vec3u(4u)) || any(dims > vec3u(34u, 34u, 18u)) {
        return GS_MISSING;
    }
    if count != dims.x * dims.y * dims.z || count > len - GS_DIRECTORY_START {
        return GS_MISSING;
    }
    let origin = gs_origins[index];
    let first = bitcast<u32>(origin.w) >> 3u;
    if first >= count || any((origin.xyz & vec3i(15)) != vec3i(0)) {
        return GS_MISSING;
    }
    let yz = first / dims.x;
    let base = vec3i(vec3u(first % dims.x, yz % dims.y, yz / dims.y));
    // 只做 Brick4 坐标差；最负 Chunk8 的负侧由目录提供已知空气，不计算越界体素坐标。
    let rel = coord - 2 * gs_chunk_from_origin(origin);
    let grid = base + rel;
    // 逐轴检查，不能让行尾/层尾越界借由线性寻址折回到其它块。
    if any(grid < vec3i(0)) || any(grid >= vec3i(dims)) {
        return GS_MISSING;
    }
    let at = u32(grid.x) + dims.x * (u32(grid.y) + dims.y * u32(grid.z));
    let handle = gs_words[GS_DIRECTORY_START + at];
    if handle == GS_MISSING {
        return GS_MISSING;
    }
    if (handle & GS_DENSE) == 0u {
        // 非稠密句柄仅有原始 u16 Symbol；其它位不能静默截断。
        return select(handle, GS_MISSING, handle > GS_RAW_MASK);
    }
    let offset = handle & ~GS_DENSE;
    let payload_start = GS_DIRECTORY_START + count;
    if offset < payload_start || offset > len - GS_PAYLOAD_WORDS ||
       (offset - payload_start) % GS_PAYLOAD_WORDS != 0u {
        return GS_MISSING;
    }
    return handle;
}

fn gs_cell(handle: u32, local: vec3u) -> u32 {
    // 每个 lane 在 gs_brick 已检查整个 Brick4；共享循环只给 [0,4) 的局部坐标。
    var symbol = handle;
    if (handle & GS_DENSE) != 0u {
        let cell = local.x + 4u * local.y + 16u * local.z;
        let word = gs_words[(handle & ~GS_DENSE) + (cell >> 1u)];
        symbol = (word >> ((cell & 1u) * 16u)) & GS_RAW_MASK;
    }
    let material = (symbol & GS_MATERIAL_MASK) >> GS_SYMBOL_SHIFT;
    let class_word = gs_words[GS_CLASS_START + material];
    return select(symbol | class_word, GS_MISSING, (class_word & GS_RAW_MASK) != 0u);
}
