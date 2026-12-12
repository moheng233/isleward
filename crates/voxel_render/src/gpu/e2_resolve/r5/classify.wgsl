// Constants are emitted from protocol.rs. All bindings here are class-only;
// jobs/records are the tail of the same frame buffer read by B Resolve.
struct R5Config {
    frame_info: vec4<u32>, // width, height, entity count, ordinal capacity
    options: vec4<u32>, // legacy trailer words, job capacity, max groups, reserved
}

@group(0) @binding(0) var<storage, read_write> r5_frame: array<u32>;
@group(0) @binding(1) var<storage, read_write> r5_keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> r5_buckets: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> r5_args: array<u32>;
@group(0) @binding(4) var<uniform> r5_cfg: R5Config;
@group(0) @binding(5) var r5_vis: texture_2d<u32>;
@group(0) @binding(6) var r5_output: texture_storage_2d<r32uint, write>;
@group(1) @binding(0) var r5_source: texture_storage_2d<rgba32sint, write>;

fn r5_ceil(n: u32, d: u32) -> u32 { return n / d + u32(n % d != 0u); }
fn r5_extent() -> vec2<u32> { return r5_cfg.frame_info.xy; }
fn r5_n() -> u32 { return r5_cfg.frame_info.z; }
fn r5_pixels() -> u32 { return r5_extent().x * r5_extent().y; }
fn r5_base() -> u32 { return R5_MAP_WORDS + 2u * r5_cfg.frame_info.w + r5_cfg.options.x; }
fn r5_record(e: u32) -> u32 { return r5_base() + R5_CLASS_HEAD + R5_ENTITY_WORDS * e; }
fn r5_jobs_base() -> u32 { return r5_record(r5_n()); }
fn r5_counts_len() -> u32 { return R5_STRIPES * r5_n(); }
fn r5_count_word(b: u32) -> u32 { return R5_SCRATCH_HEAD + b; }
fn r5_bucket_word(b: u32) -> u32 { return R5_SCRATCH_HEAD + r5_counts_len() + b; }

fn r5_header_fits() -> bool {
    let cap = r5_cfg.frame_info.w;
    let trailer = r5_cfg.options.x;
    if cap == 0u || cap > R5_ORDINAL || (trailer != 0u && trailer != R5_R1_TAIL) { return false; }
    let base = r5_base();
    let len = arrayLength(&r5_frame);
    return base <= len && R5_CLASS_HEAD <= len - base;
}

fn r5_evaluate_grid(count: u32) -> vec3<u32> {
    let limit = r5_cfg.options.z;
    if limit == 0u || count > R5_MAX_PIXELS { return vec3<u32>(0u); }
    if count == 0u { return vec3<u32>(0u, 1u, 1u); }
    let groups = r5_ceil(count, R5_LANES);
    let x = min(groups, limit);
    let y = r5_ceil(groups, x);
    if y > limit { return vec3<u32>(0u); }
    // count <= 2^24 bounds x <= 2^18 and x*y < 2 * ceil(count / 64).
    return vec3<u32>(x, y, 1u);
}

fn r5_shape_ok() -> bool {
    let wh = r5_extent();
    if !r5_header_fits() || any(wh == vec2<u32>(0u)) || wh.x > R5_MAX_PIXELS / wh.y
       || r5_n() == 0u || r5_n() > R5_MAX_ENTITIES || r5_cfg.options.w != 0u {
        return false;
    }
    let p = r5_pixels();
    let job_cap = r5_cfg.options.y;
    let limit = r5_cfg.options.z;
    return job_cap <= p && r5_evaluate_grid(job_cap).z != 0u
        && r5_ceil(wh.x, R5_TILE) <= limit && r5_ceil(wh.y, R5_TILE) <= limit
        && arrayLength(&r5_frame) == r5_jobs_base() + job_cap
        && arrayLength(&r5_keys) == p
        && arrayLength(&r5_buckets) == R5_SCRATCH_HEAD + 2u * r5_counts_len()
        && arrayLength(&r5_args) == R5_INDIRECT_WORDS * r5_n();
}

fn r5_fail(bit: u32) {
    if arrayLength(&r5_buckets) > 0u { atomicOr(&r5_buckets[0], bit); }
}

fn r5_faults() -> u32 {
    if arrayLength(&r5_buckets) == 0u { return R5_FAULT_ABI; }
    return atomicLoad(&r5_buckets[0]);
}

fn r5_run_state() -> u32 {
    if !r5_header_fits() { return 0u; }
    return r5_frame[r5_base() + R5_CLASS_RUN];
}

fn r5_prepare(source_ok: bool) {
    if r5_header_fits() {
        r5_frame[r5_base() + R5_CLASS_STATUS] = R5_UNARMED;
        r5_frame[r5_base() + R5_CLASS_RUN] = 0u;
        r5_frame[r5_base() + R5_CLASS_TOTAL] = 0u;
    }
    if !r5_shape_ok() || !source_ok || any(textureDimensions(r5_vis) != r5_extent())
       || any(textureDimensions(r5_output) != r5_extent()) {
        r5_fail(R5_FAULT_ABI);
        return;
    }
    let base = r5_base();
    let live = r5_frame[R5_CULL_TOTAL];
    if r5_frame[R5_CULL_STATUS] != 0u || live > r5_cfg.frame_info.w || r5_frame[R5_CULL_NEXT] != r5_n()
       || r5_frame[base + R5_CLASS_ENTITIES] != r5_n()
       || r5_frame[base + R5_CLASS_JOB_CAP] != r5_cfg.options.y {
        r5_fail(R5_FAULT_RANGE);
        return;
    }
    var prior = 0u;
    for (var e = 0u; e < r5_n(); e++) {
        let end = r5_frame[r5_record(e)];
        if end < prior || end > live {
            r5_fail(R5_FAULT_RANGE);
            return;
        }
        prior = end;
    }
    if prior != live {
        r5_fail(R5_FAULT_RANGE);
        return;
    }
    r5_frame[base + R5_CLASS_RUN] = 1u;
}

@compute @workgroup_size(1)
fn prepare() { r5_prepare(true); }

@compute @workgroup_size(1)
fn prepare_audit() { r5_prepare(all(textureDimensions(r5_source) == r5_extent())); }

fn r5_find_owner(ordinal: u32) -> u32 {
    var lo = 0u;
    var hi = r5_n();
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if r5_frame[r5_record(mid)] <= ordinal { lo = mid + 1u; }
        else { hi = mid; }
    }
    return lo;
}

fn r5_bucket(xy: vec2<u32>, e: u32) -> u32 {
    let tile = xy / vec2<u32>(R5_TILE);
    let stripe = (tile.x + tile.y * r5_ceil(r5_extent().x, R5_TILE)) % R5_STRIPES;
    return stripe * r5_n() + e;
}

// Count is the only full-screen load of the raster visibility attachment.
// Returns true only for actual sky, which has no job and is written here.
fn r5_count(xy: vec2<u32>) -> bool {
    let wh = r5_extent();
    if any(xy >= wh) || r5_run_state() != 1u { return false; }
    let linear = xy.y * wh.x + xy.x;
    let id = textureLoad(r5_vis, vec2<i32>(xy), 0).x;
    if id == R5_SKY {
        r5_keys[linear] = R5_KEY_INVALID;
        return true;
    }
    let ordinal = id & R5_ORDINAL;
    if (id & R5_FRONTEND) != 0u || ordinal >= r5_frame[R5_CULL_TOTAL] {
        r5_keys[linear] = R5_KEY_INVALID;
        r5_fail(R5_FAULT_VIS);
        return false;
    }
    let e = r5_find_owner(ordinal);
    if e >= r5_n() {
        r5_keys[linear] = R5_KEY_INVALID;
        r5_fail(R5_FAULT_RANGE);
        return false;
    }
    let ticket = atomicAdd(&r5_buckets[r5_count_word(r5_bucket(xy, e))], 1u);
    if ticket >= R5_MAX_PIXELS {
        r5_keys[linear] = R5_KEY_INVALID;
        r5_fail(R5_FAULT_CAPACITY);
        return false;
    }
    r5_keys[linear] = (e << 24u) | ticket;
    return false;
}

@compute @workgroup_size(R5_TILE, R5_TILE)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    if r5_count(id.xy) { textureStore(r5_output, vec2<i32>(id.xy), vec4<u32>(R5_SKY)); }
}

@compute @workgroup_size(R5_TILE, R5_TILE)
fn count_audit(@builtin(global_invocation_id) id: vec3<u32>) {
    if r5_count(id.xy) {
        textureStore(r5_output, vec2<i32>(id.xy), vec4<u32>(R5_SKY));
        textureStore(r5_source, vec2<i32>(id.xy), vec4<i32>(0));
    }
}

var<workgroup> r5_scan: array<u32, R5_MAX_ENTITIES>;

// One workgroup. Each lane first scans stripes for one entity. The second
// scan avoids u32 wrap on corrupted sums by saturating at one beyond P.
@compute @workgroup_size(R5_MAX_ENTITIES)
fn prefix(@builtin(local_invocation_index) e: u32) {
    let run = r5_run_state() == 1u;
    let p = r5_pixels();
    var n = 0u;
    if run && e < r5_n() {
        for (var s = 0u; s < R5_STRIPES; s++) {
            let b = s * r5_n() + e;
            let size = atomicLoad(&r5_buckets[r5_count_word(b)]);
            atomicStore(&r5_buckets[r5_bucket_word(b)], n);
            if size > p - n { r5_fail(R5_FAULT_CAPACITY); }
            else { n += size; }
        }
    }
    // All 128 invocations initialize their slot, even if run is false.
    // The host disables redundant backend auto-initialization for this entry.
    r5_scan[e] = n;
    workgroupBarrier();
    for (var step = 1u; step < R5_MAX_ENTITIES; step *= 2u) {
        var addend = 0u;
        let here = r5_scan[e];
        if e >= step { addend = r5_scan[e - step]; }
        workgroupBarrier();
        r5_scan[e] = min(here + addend, p + 1u);
        workgroupBarrier();
    }
    let total = r5_scan[R5_MAX_ENTITIES - 1u];
    let fits = total <= r5_cfg.options.y;
    if run && fits && e < r5_n() {
        let at = r5_record(e);
        r5_frame[at + 1u] = r5_scan[e] - n;
        r5_frame[at + 2u] = n;
    }
    storageBarrier();
    if e == 0u && run {
        if !fits { r5_fail(R5_FAULT_CAPACITY); }
        if fits && r5_faults() == 0u {
            r5_frame[r5_base() + R5_CLASS_TOTAL] = total;
            r5_frame[r5_base() + R5_CLASS_RUN] = 2u;
        } else {
            r5_frame[r5_base() + R5_CLASS_RUN] = 0u;
        }
    }
}

@compute @workgroup_size(R5_TILE, R5_TILE)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let xy = id.xy;
    let wh = r5_extent();
    if any(xy >= wh) || r5_run_state() != 2u { return; }
    let linear = xy.y * wh.x + xy.x;
    let key = r5_keys[linear];
    if (key & R5_KEY_INVALID) != 0u { return; }
    let e = key >> 24u;
    let ticket = key & R5_TICKET_MASK;
    if e >= r5_n() { r5_fail(R5_FAULT_SCATTER); return; }
    let b = r5_bucket(xy, e);
    let bucket = atomicLoad(&r5_buckets[r5_bucket_word(b)]);
    let count_in_bucket = atomicLoad(&r5_buckets[r5_count_word(b)]);
    let at = r5_record(e);
    let base = r5_frame[at + 1u];
    let n = r5_frame[at + 2u];
    let total = r5_frame[r5_base() + R5_CLASS_TOTAL];
    if total > r5_cfg.options.y || base > total || n > total - base
       || bucket > n || count_in_bucket > n - bucket || ticket >= count_in_bucket {
        r5_fail(R5_FAULT_SCATTER);
        return;
    }
    r5_frame[r5_jobs_base() + base + bucket + ticket] = linear;
}

// One lane owns the release decision, so a bad command cannot coexist with
// any armed command. No indirect argument from the previous frame survives.
@compute @workgroup_size(1)
fn arm() {
    var fault = r5_faults();
    if fault == 0u {
        if !r5_shape_ok() || r5_run_state() != 2u {
            fault = R5_FAULT_ABI;
        } else {
            for (var e = 0u; e < r5_n(); e++) {
                let n = r5_frame[r5_record(e) + 2u];
                if n > r5_cfg.options.y || r5_evaluate_grid(n).z == 0u {
                    fault = R5_FAULT_INDIRECT;
                }
            }
        }
    }
    if r5_header_fits() {
        r5_frame[r5_base() + R5_CLASS_STATUS] = fault;
        if fault != 0u { r5_frame[r5_base() + R5_CLASS_TOTAL] = 0u; }
    }
    if fault != 0u && arrayLength(&r5_frame) > R5_BATCH_STATUS {
        r5_frame[R5_BATCH_STATUS] |= fault;
    }
    let commands = min(min(r5_n(), R5_MAX_ENTITIES), arrayLength(&r5_args) / R5_INDIRECT_WORDS);
    for (var e = 0u; e < commands; e++) {
        var grid = vec3<u32>(0u, 1u, 1u);
        if fault == 0u { grid = r5_evaluate_grid(r5_frame[r5_record(e) + 2u]); }
        let at = R5_INDIRECT_WORDS * e;
        r5_args[at] = grid.x;
        r5_args[at + 1u] = grid.y;
        r5_args[at + 2u] = grid.z;
        r5_args[at + 3u] = 0u;
    }
}
