//! The frozen B control from the delivered R3 static audit, not R3's UV
//! results. These constants keep this case check independent of generated
//! R4 files and usable without retaining the whole previous audit tree.

use super::{Result, audit::Capture, require};
use crate::audit;
use bootstarp_render::scene::RigidPose;
use voxel_render::{
    gpu::e2_resolve::{Camera, FrameImage, ORDINAL, Primitive},
    scene::METERS_PER_VOXEL as M,
};

// reports/e2-r3-20261212/r3-audit.log:17,26,35,43,55,66,74,82
fn hashes(case: &str) -> Option<[u64; 2]> {
    Some(match case {
        "far" => [0x8f077bfd48742830, 0x74d7debef9c64f99],
        "graze" => [0x9cb3db37d4429fce, 0xf2570d4d092ae4ab],
        "cabin" => [0x7f240330c18d910e, 0x137d02be7d4f0586],
        "hull-panel-old" => [0x151dea804785fac1, 0xead1650068223d0a],
        "hull-panel-new" => [0x18039e9572bfb6e7, 0x3bd93657d934b064],
        "turn" => [0x97da516a35f96119, 0xbd8159d41ef63a96],
        "island-runway" => [0xa646129aac640577, 0xc076f7bad306b589],
        "island-tower" => [0xa4a2c36926f2b275, 0x1906af123a08a297],
        _ => return None,
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Site {
    xy: [u32; 2],
    v: u32,
    d32: u32,
    resolved: u32,
    source: [i32; 4],
    f64_cell: [i32; 3],
}

// reports/e2-r3-20261212/images/{far,cabin}/pair.csv: b_cell_wrong=true.
// Other columns, including R3's result, are not a correctness authority.
const FAR: [Site; 1] = [Site {
    xy: [2189, 696],
    v: 0x00036c65,
    d32: 0x38443d12,
    resolved: 0x00000514,
    source: [1310, -50, 14, 131713],
    f64_cell: [1310, -51, 14],
}];

const CABIN: [Site; 6] = [
    Site {
        xy: [142, 284],
        v: 0x0001f7bb,
        d32: 0x3bd3e6c2,
        resolved: 0x00010202,
        source: [0, 28, 12, 131137],
        f64_cell: [0, 28, 11],
    },
    Site {
        xy: [2367, 328],
        v: 0x0001f615,
        d32: 0x3bd213a5,
        resolved: 0x00010302,
        source: [0, -28, 11, 131137],
        f64_cell: [0, -28, 10],
    },
    Site {
        xy: [2342, 337],
        v: 0x0001f615,
        d32: 0x3bcd35ed,
        resolved: 0x00010302,
        source: [1, -28, 11, 131137],
        f64_cell: [1, -28, 10],
    },
    Site {
        xy: [842, 552],
        v: 0x0001fd69,
        d32: 0x3b210842,
        resolved: 0x00010202,
        source: [49, 28, 12, 131137],
        f64_cell: [49, 28, 11],
    },
    Site {
        xy: [142, 609],
        v: 0x0001f7b6,
        d32: 0x3bd3e6c2,
        resolved: 0x00010202,
        source: [0, 28, 4, 131137],
        f64_cell: [0, 28, 3],
    },
    Site {
        xy: [1492, 694],
        v: 0x0001f6a8,
        d32: 0x3bb887c0,
        resolved: 0x00010304,
        source: [4, -7, 2, 131201],
        f64_cell: [4, -7, 1],
    },
];

pub(super) fn raw(case: &str, got: &Capture) -> Result<()> {
    let expected = hashes(case).ok_or("unknown frozen B case")?;
    let actual = [
        audit::hash(got.list.entries.iter().flatten().copied()),
        audit::fimg(&got.image),
    ];
    require(
        actual == expected,
        format_args!("{case}: frozen B map/image {actual:016x?} != {expected:016x?}"),
    )?;
    println!(
        "r4 frozen_b_raw case={case} map={:016x} image={:016x} same_as_delivery=pass",
        actual[0], actual[1]
    );
    Ok(())
}

pub(crate) fn check(
    case: &str,
    c: Camera,
    poses: [RigidPose; 2],
    map: &[Primitive],
    image: &FrameImage,
    check: &audit::Check,
    bad: usize,
) -> Result<()> {
    let sites: &[Site] = match case {
        "far" => &FAR,
        "cabin" => &CABIN,
        _ => &[],
    };
    require(
        bad == sites.len() && check.cell == sites.len(),
        format_args!(
            "{case}: unexpected absolute tuple failures: {check:?} (expected {} frozen cell-only)",
            sites.len()
        ),
    )?;
    let source = image
        .source
        .as_ref()
        .ok_or("missing original source texels")?;
    for expected in sites {
        let [x, y] = expected.xy;
        let i = (y * c.width + x) as usize;
        let v = image.vis[i];
        let p = map
            .get((v & ORDINAL) as usize)
            .ok_or("bad originally failing winner")?;
        let pose = poses[p.entity as usize];
        let f = audit::source(
            *p,
            pose.inverse_point(c.eye) / M,
            pose.rotation().conjugate() * c.ray(x, y) / M,
        )
        .ok_or("missing f64 source at a known B difference")?;
        let actual = Site {
            xy: [x, y],
            v,
            d32: image.depth[i],
            resolved: image.resolved[i],
            source: source[i],
            f64_cell: f.0.to_array(),
        };
        require(
            &actual == expected && actual.source[..3] != actual.f64_cell,
            format_args!(
                "{case}: a known B source difference moved or changed: {actual:?} != {expected:?}"
            ),
        )?;
        println!(
            "r4 inherited_b_tuple case={case} xy={},{} v={:08x} d32={:08x} out={:08x} source={:?} f64={:?}",
            x, y, actual.v, actual.d32, actual.resolved, actual.source, actual.f64_cell
        );
    }
    Ok(())
}
