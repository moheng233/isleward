// Real readers of the installed (not candidate) tree revision and mesh.
@group(0) @binding(0) var<storage, read> arena: array<u32>;
@group(0) @binding(1) var<storage, read> micro: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<u32>;
@group(0) @binding(3) var<storage, read> logical_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;

fn step(h: u32, x: u32) -> u32 { return (h ^ x) * 16777619u; }

@compute @workgroup_size(64)
fn observe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&logical_ids) { return; }
    let at = 8u*i;
    let key = logical_ids[i];
    let l = arena[0u];
    let s = arena[1u];
    let b = arena[2u];
    let next = 16u+l+s+b;
    let pbase = next+b;
    var sid = 0u;
    if key < l { sid = arena[16u+key]; }
    var checksum = 2166136261u;
    var total = 0u;
    var valid = u32(key < l);
    if sid != 0u && sid <= s {
        let p = pbase+(sid-1u)*20u;
        for (var j=0u; j<3u; j++) { checksum = step(checksum,arena[p+j]); }
        for (var j=8u; j<11u; j++) {
            let x = arena[p+j];
            checksum = step(checksum,x);
            total += (x & 65535u)+(x>>16u);
        }
        total += arena[p+11u];
        checksum = step(checksum,arena[p+11u]);
        var id = arena[p+7u];
        if id == 0u {
            if total > 8u { valid = 0u; }
            for (var j=0u; j<min(total,8u); j++) { checksum = step(checksum,arena[p+12u+j]); }
        } else {
            var left = total;
            for (var cycle=0u; left != 0u && cycle < b; cycle++) {
                if id == 0u || id > b { valid = 0u; break; }
                let n = min(left,64u);
                for (var j=0u; j<n; j++) { checksum = step(checksum,micro[(id-1u)*64u+j]); }
                left -= n;
                id = arena[next+id-1u];
            }
            if id != 0u || left != 0u { valid = 0u; }
        }
    } else if sid != 0u { valid = 0u; }
    output[at] = nodes[2u];
    output[at+1u] = nodes[3u];
    output[at+2u] = arena[5u];
    output[at+3u] = arena[6u];
    output[at+4u] = sid;
    output[at+5u] = total;
    output[at+6u] = checksum;
    output[at+7u] = valid;
}
