// E2 M1 persistent Node16 store. Dispatch in order: reserve -> write_slots
// -> publish_slots. Only reclaim consumes the old slot IDs of an H-safe Ticket.
// The host submits logical IDs in ascending order; reserve checks this before
// publish. Physical IDs remain disjoint across live/retired/free state.

// Identical to chunk8_mesh::Chunk. The last element is the batch total.
struct Chunk {
    quads: u32,
    slopes: u32,
    quad_base: u32,
    slope_base: u32,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}

@group(0) @binding(0) var<storage, read_write> arena: array<u32>;
@group(0) @binding(1) var<storage, read_write> micro: array<u32>;
@group(0) @binding(2) var<storage, read_write> tx: array<u32>;
@group(0) @binding(3) var<storage, read> chunks: array<Chunk>;
@group(0) @binding(4) var<storage, read> final_quads: array<u32>;
@group(0) @binding(5) var<storage, read> final_slopes: array<u32>;
@group(0) @binding(6) var<storage, read> gathered: array<u32>;
@group(0) @binding(7) var<storage, read_write> seal: array<u32>;

const HEADER: u32 = 16u;
const SLOT_WORDS: u32 = 20u;
const BLOCK_WORDS: u32 = 64u;
const ITEM_WORDS: u32 = 12u;
const INLINE_WORDS: u32 = 8u;
const HALO_WORDS: u32 = 1001u;
const CHILDREN: u32 = 8u;
const QUAD_RUNS: u32 = 6u * CHILDREN;
const RUNS: u32 = QUAD_RUNS + CHILDREN;
const CAPACITY: u32 = 0x80000000u;
const INVARIANT: u32 = 0x40000000u;

struct Layout {
    free_slots: u32,
    free_blocks: u32,
    next_block: u32,
    slots: u32,
}

fn arena_offsets() -> Layout {
    let free_slots = HEADER + arena[0];
    let free_blocks = free_slots + arena[1];
    let next_block = free_blocks + arena[2];
    return Layout(free_slots, free_blocks, next_block, next_block + arena[2]);
}

fn item_base(p: u32) -> u32 {
    return HEADER + p * ITEM_WORDS;
}

fn record_base(n_chunks: u32, p: u32) -> u32 {
    // Gather appends a record for every Chunk8; use the first octant's copy.
    return n_chunks * HALO_WORDS + p * CHILDREN * 4u;
}

fn fits(first: u32, count: u32, size: u32) -> bool {
    return first <= size && count <= size - first;
}

fn clear_receipt(status: u32) {
    tx[6] = status;
    tx[7] = 0u;
    tx[8] = 0u;
    tx[9] = 0u;
}

fn reject(status: u32) {
    clear_receipt(status);
    if tx[1] == 1u {
        for (var i = 0u; i < 4u; i++) { seal[i] = tx[2u + i]; }
    }
    seal[6] = status;
}

@compute @workgroup_size(1)
fn reserve() {
    // The M0 scatter failure (including a stale predecessor) owns its receipt;
    // its actual root can differ from the tx's old-root snapshot.
    let scatter_faults = seal[6];
    if scatter_faults != 0u {
        clear_receipt(scatter_faults);
        return;
    }

    let arena_words = arrayLength(&arena);
    let items = tx[0];
    let chunk_words_per_item = CHILDREN * (HALO_WORDS + 4u);
    if arena_words < HEADER || arrayLength(&tx) < HEADER || tx[1] > 1u ||
       items > (arrayLength(&tx) - HEADER) / ITEM_WORDS ||
       items > arrayLength(&gathered) / chunk_words_per_item {
        reject(INVARIANT);
        return;
    }
    let n_chunks = items * CHILDREN;
    if arrayLength(&chunks) != n_chunks + 1u {
        reject(INVARIANT);
        return;
    }
    let totals = chunks[n_chunks];
    // Mesh ② raises the sentinel fault on final quad/slope capacity overflow.
    if totals.faults != 0u {
        reject(CAPACITY);
        return;
    }
    if totals.quads > arrayLength(&final_quads) || totals.slopes > arrayLength(&final_slopes) {
        reject(INVARIANT);
        return;
    }

    let logical_cap = arena[0];
    let slot_cap = arena[1];
    let block_cap = arena[2];
    let free_slot_count = arena[3];
    let free_block_count = arena[4];
    let live_count = arena[7];
    if logical_cap > arena_words - HEADER || free_slot_count > slot_cap ||
       free_block_count > block_cap || live_count > min(logical_cap, slot_cap - free_slot_count) ||
       block_cap > arrayLength(&micro) / BLOCK_WORDS {
        reject(INVARIANT);
        return;
    }
    let rest = arena_words - HEADER - logical_cap;
    if slot_cap > rest / (1u + SLOT_WORDS) ||
       block_cap > (rest - slot_cap * (1u + SLOT_WORDS)) / 2u {
        reject(INVARIANT);
        return;
    }
    let offsets = arena_offsets();

    var slot_top = free_slot_count;
    var block_top = free_block_count;
    var retired = 0u;
    var fresh = 0u;
    var exhausted = false;
    var quad_cursor = 0u;
    var slope_cursor = 0u;
    var previous_id = 0u;
    for (var p = 0u; p < items; p++) {
        let item = item_base(p);
        let logical_id = tx[item];
        if logical_id >= logical_cap || (p != 0u && logical_id <= previous_id) {
            reject(INVARIANT);
            return;
        }
        previous_id = logical_id;
        let old_slot = arena[HEADER + logical_id];
        if old_slot > slot_cap {
            reject(INVARIANT);
            return;
        }
        if old_slot != 0u {
            let old = offsets.slots + (old_slot - 1u) * SLOT_WORDS;
            if arena[old] != tx[item + 1u] || arena[old + 1u] != tx[item + 2u] ||
               arena[old + 2u] != tx[item + 3u] {
                reject(INVARIANT);
                return;
            }
            retired++;
        }

        let start_quad = quad_cursor;
        let start_slope = slope_cursor;
        for (var child = 0u; child < CHILDREN; child++) {
            let m = chunks[p * CHILDREN + child];
            // Fixed producer bounds: 48 axis slices of 64 cells, and at most
            // 32 triangles per slope mask for each of the 512 interior cells.
            // They also bound Node16 direction counts to less than 65536.
            if m.faults != 0u || m.quads > 3072u || m.slopes > 16384u ||
               m.quad_base != quad_cursor || m.slope_base != slope_cursor ||
               !fits(quad_cursor, m.quads, totals.quads) || !fits(slope_cursor, m.slopes, totals.slopes) {
                reject(INVARIANT);
                return;
            }
            quad_cursor += m.quads;
            slope_cursor += m.slopes;
        }
        let q = quad_cursor - start_quad;
        let s = slope_cursor - start_slope;
        let count = q + s;
        let record = record_base(n_chunks, p);
        let present = (gathered[record] | gathered[record + 1u] |
                       gathered[record + 2u] | gathered[record + 3u]) != 0u;
        if !present && count != 0u {
            reject(INVARIANT);
            return;
        }

        var new_slot = 0u;
        var needed = 0u;
        if present {
            fresh++;
            if slot_top == 0u {
                exhausted = true;
            } else {
                slot_top--;
                new_slot = arena[offsets.free_slots + slot_top];
                if new_slot == 0u || new_slot > slot_cap || new_slot == old_slot {
                    reject(INVARIANT);
                    return;
                }
            }
            if count > INLINE_WORDS { needed = (count + BLOCK_WORDS - 1u) / BLOCK_WORDS; }
        }
        if needed > block_top {
            exhausted = true;
        } else {
            block_top -= needed;
            for (var i = 0u; i < needed; i++) {
                let id = arena[offsets.free_blocks + block_top + i];
                if id == 0u || id > block_cap {
                    reject(INVARIANT);
                    return;
                }
            }
        }
        // This plan is scratch until the WHOLE batch is admitted.
        tx[item + 4u] = old_slot;
        tx[item + 5u] = new_slot;
        tx[item + 6u] = block_top;
        tx[item + 7u] = needed;
        tx[item + 8u] = q;
        tx[item + 9u] = s;
    }
    if quad_cursor != totals.quads || slope_cursor != totals.slopes || retired > live_count {
        reject(INVARIANT);
        return;
    }
    let survivors = live_count - retired;
    if fresh > logical_cap - survivors {
        reject(INVARIANT);
        return;
    }
    if exhausted {
        reject(CAPACITY);
        return;
    }

    tx[6] = 0u;
    tx[7] = free_slot_count - slot_top;
    tx[8] = free_block_count - block_top;
    tx[9] = retired;
    arena[3] = slot_top;
    arena[4] = block_top;
    arena[7] = survivors + fresh;
}

fn quad_bound(m: Chunk, dir: u32) -> u32 {
    var lo = 0u;
    var hi = m.quads;
    while lo < hi {
        let mid = lo + (hi - lo) / 2u;
        if ((final_quads[m.quad_base + mid] >> 18u) & 7u) < dir { lo = mid + 1u; }
        else { hi = mid; }
    }
    return lo;
}

// Run order: dir-major/octant-minor quads, then one slope run per octant.
// Each run is represented by its source base, length and inclusive prefix end.
var<workgroup> run_input: array<vec2<u32>, RUNS>;
var<workgroup> run_end: array<u32, RUNS>;

@compute @workgroup_size(BLOCK_WORDS)
fn write_slots(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(num_workgroups) grid: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let p = group.x + group.y * grid.x;
    let item = item_base(p);
    var slot_id = 0u;
    if tx[6] == 0u && p < tx[0] { slot_id = tx[item + 5u]; }
    // Both barriers are unconditional (the enable flag comes from storage).
    // Disabled workgroups never read workgroup storage.
    if slot_id != 0u && lane < RUNS {
        let m = chunks[p * CHILDREN + lane % CHILDREN];
        if lane < QUAD_RUNS {
            let dir = lane / CHILDREN;
            var begin = 0u;
            var end = m.quads;
            if dir != 0u { begin = quad_bound(m, dir); }
            if dir != 5u { end = quad_bound(m, dir + 1u); }
            run_input[lane] = vec2<u32>(m.quad_base + begin, end - begin);
        } else {
            run_input[lane] = vec2<u32>(m.slope_base, m.slopes);
        }
    }
    workgroupBarrier();

    if slot_id != 0u && lane == 0u {
        var end = 0u;
        for (var r = 0u; r < RUNS; r++) {
            end += run_input[r].y;
            run_end[r] = end;
        }
        let offsets = arena_offsets();
        let slot = offsets.slots + (slot_id - 1u) * SLOT_WORDS;
        let record = record_base(tx[0] * CHILDREN, p);
        for (var i = 0u; i < 3u; i++) { arena[slot + i] = tx[item + 1u + i]; }
        for (var i = 0u; i < 4u; i++) { arena[slot + 3u + i] = gathered[record + i]; }
        var head = 0u;
        if tx[item + 7u] != 0u { head = arena[offsets.free_blocks + tx[item + 6u]]; }
        arena[slot + 7u] = head;
        var prior = 0u;
        for (var pair = 0u; pair < 3u; pair++) {
            let left = run_end[(pair * 2u + 1u) * CHILDREN - 1u];
            let right = run_end[(pair * 2u + 2u) * CHILDREN - 1u];
            arena[slot + 8u + pair] = (left - prior) | ((right - left) << 16u);
            prior = right;
        }
        arena[slot + 11u] = tx[item + 9u];
    }
    workgroupBarrier();
    if slot_id == 0u { return; }

    let offsets = arena_offsets();
    let slot = offsets.slots + (slot_id - 1u) * SLOT_WORDS;
    let blocks = tx[item + 7u];
    let count = tx[item + 8u] + tx[item + 9u];
    let stack = offsets.free_blocks + tx[item + 6u];
    var run = 0u;
    var run_start = 0u;

    // In the spill path, lane k writes word k of each MicroBlock. Run cursors
    // advance monotonically per lane, including over zero-length segments.
    let stripes = max(1u, blocks);
    for (var stripe = 0u; stripe < stripes; stripe++) {
        let index = stripe * BLOCK_WORDS + lane;
        var word = 0u;
        if index < count {
            while index >= run_end[run] {
                run_start = run_end[run];
                run++;
            }
            let src = run_input[run].x + (index - run_start);
            if run < QUAD_RUNS { word = final_quads[src]; }
            else { word = final_slopes[src]; }
        }
        if blocks == 0u {
            if lane < INLINE_WORDS { arena[slot + 12u + lane] = word; }
        } else {
            let id = arena[stack + stripe];
            micro[(id - 1u) * BLOCK_WORDS + lane] = word;
            if lane == 0u {
                var next = 0u;
                if stripe + 1u < blocks { next = arena[stack + stripe + 1u]; }
                arena[offsets.next_block + id - 1u] = next;
            }
            if stripe == 0u && lane < INLINE_WORDS { arena[slot + 12u + lane] = 0u; }
        }
    }
}

@compute @workgroup_size(1)
fn publish_slots(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    if tx[6] != 0u { return; }
    let p = group.x + group.y * grid.x;
    if p < tx[0] {
        let item = item_base(p);
        arena[HEADER + tx[item]] = tx[item + 5u];
    }
    if p == 0u && tx[1] == 1u {
        arena[5] = seal[2];
        arena[6] = seal[3];
    }
}

@compute @workgroup_size(1)
fn reclaim() {
    if tx[6] != 0u || tx[9] == 0u { return; }
    let offsets = arena_offsets();
    var slot_top = arena[3];
    var block_top = arena[4];
    for (var p = 0u; p < tx[0]; p++) {
        let old_slot = tx[item_base(p) + 4u];
        if old_slot == 0u { continue; }
        let slot = offsets.slots + (old_slot - 1u) * SLOT_WORDS;
        var id = arena[slot + 7u];
        // Exact Ticket ownership means neither this slot nor its MicroBlocks
        // have been reused since retirement. Push in item/head-to-tail order.
        while id != 0u {
            arena[offsets.free_blocks + block_top] = id;
            block_top++;
            id = arena[offsets.next_block + id - 1u];
        }
        arena[offsets.free_slots + slot_top] = old_slot;
        slot_top++;
    }
    arena[3] = slot_top;
    arena[4] = block_top;
}
