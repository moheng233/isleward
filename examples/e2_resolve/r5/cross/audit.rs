//! Bitwise parity to both old geometry branches and all four cross arms.
use super::{Arm, Result};
use crate::r5::audit::{equal_images, options};
use bootstarp_render::OffscreenDevice;
use std::io::Write;
use voxel_render::gpu::e2_resolve::{
    Camera, DrawList, Expansion, FrameImage, FrameOptions, RasterSubmission, Renderer,
    SparseDrawList,
    r5::runner::{
        Instance,
        cross::{Audited, Program},
    },
};

pub const HEADER: &str = "fixture,arm,ord0,ord1,foreground,vertices0,vertices1,triangles,compact_digest,raster_digest,material_digest,frame_bytes";

/// Built independently from full readbacks, not from the sink or the hot reader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reference {
    pub ordinals: [u32; 2],
    pub foreground: u32,
    pub vertices: [u32; 2],
    pub triangles: u32,
    pub compact: u32,
    pub raster: u32,
    pub material: u32,
    pub bytes: u64,
}

fn four(img: &FrameImage, pixels: &[u32]) -> Result<u32> {
    let [x, y] = [img.width / 2, img.height / 2];
    if x + 8 >= img.width || y < 8 {
        return Err("R5 cross marker stencil outside fixture".into());
    }
    let pts = [
        [x, y],
        [x / 2, y / 2],
        [x + x / 2, y + y / 2],
        [x + 8, y - 8],
    ];
    Ok(pts
        .into_iter()
        .map(|[u, v]| pixels[(v * img.width + u) as usize])
        .fold(0, |a, b| a ^ b))
}

impl Reference {
    fn from(a: &Audited, bytes: u64) -> Result<Self> {
        let [first, total] = <[u32; 2]>::try_from(a.directory.ends.ends())?;
        let map = &a.directory.entries;
        let n = total as usize;
        let (vertices, triangles, compact) = if let Some(s) = &a.triangles {
            let t = s.triangles();
            let len = t.len();
            let mut compact = first.wrapping_mul(31).wrapping_add(total.wrapping_mul(17));
            if n != 0 {
                compact ^= map[0][1] ^ map[n / 2][1] ^ map[n - 1][1];
            }
            let v = s.commands.map(|c| c[0]);
            compact ^= v[0] ^ v[1];
            if len != 0 {
                let token = |t: voxel_render::gpu::e2_resolve::RasterTriangle| {
                    (t.ordinal << 4) | u32::from(t.local)
                };
                compact ^= token(s.triangles().last().ok_or("R5 cross sparse tail")?)
                    ^ token(
                        s.triangles()
                            .nth(len / 2)
                            .ok_or("R5 cross sparse midpoint")?,
                    );
            }
            (v, u32::try_from(len)?, compact)
        } else {
            let mut compact = total;
            if n != 0 {
                compact ^= map[0][0] ^ map[n / 2][n % 2] ^ map[n - 1][1];
            }
            (
                [
                    first
                        .checked_mul(30)
                        .ok_or("R5 cross fixed draw-0 vertex total overflow")?,
                    (total - first)
                        .checked_mul(30)
                        .ok_or("R5 cross fixed draw-1 vertex total overflow")?,
                ],
                0,
                compact,
            )
        };
        Ok(Self {
            ordinals: [first, total],
            foreground: u32::try_from(a.foreground)?,
            vertices,
            triangles,
            compact,
            raster: four(&a.image, &a.image.vis)?,
            material: four(&a.image, &a.image.resolved)?,
            bytes,
        })
    }

    fn write(self, key: &str, arm: Arm, out: &mut dyn Write) -> Result<()> {
        writeln!(
            out,
            "{key},{},{},{},{},{},{},{},{},{},{},{}",
            arm.tag(),
            self.ordinals[0],
            self.ordinals[1],
            self.foreground,
            self.vertices[0],
            self.vertices[1],
            self.triangles,
            self.compact,
            self.raster,
            self.material,
            self.bytes
        )?;
        Ok(())
    }
}

struct Old {
    map: DrawList,
    image: FrameImage,
    triangles: Option<SparseDrawList>,
}

fn old(
    g: &OffscreenDevice,
    r: &Renderer,
    c: Camera,
    x: [Instance<'_>; 2],
    sparse: bool,
) -> Result<Old> {
    let [(ar, ae), (br, be)] = [x[0].legacy_parts()?, x[1].legacy_parts()?];
    let f = r.prepare_with_options(
        c,
        [ar, br],
        x.map(|v| v.pose()),
        [ae, be],
        FrameOptions {
            expansion: Expansion::B,
            diagnostic: true,
            submission: if sparse {
                RasterSubmission::Sparse
            } else {
                RasterSubmission::Fixed
            },
        },
    )?;
    crate::render(g, &f)?;
    Ok(Old {
        map: f.draw_list(&g.queue)?,
        image: f.read(&g.queue)?,
        triangles: f.sparse_draw_list(&g.queue)?,
    })
}

pub fn case(
    g: &OffscreenDevice,
    r: &Renderer,
    p: &Program<'_>,
    c: Camera,
    x: [Instance<'_>; 2],
    key: &str,
    arms: [Arm; 4],
    expected_empty: Option<[bool; 2]>,
    production: bool,
    references: &mut dyn Write,
    diagnostic: &mut dyn Write,
) -> Result<()> {
    let fixed = old(g, r, c, x, false)?;
    let sparse = old(g, r, c, x, true)?;
    equal_images(
        &format!("{key} old fixed vs old sparse"),
        &fixed.image,
        &sparse.image,
        true,
        diagnostic,
    )?;
    if fixed.map != sparse.map || fixed.triangles.is_some() || sparse.triangles.is_none() {
        return Err(format!("R5 cross {key}: legacy map or sparse list inconsistent").into());
    }
    let ends = [fixed.map.header[1], fixed.map.header[9]];
    if expected_empty.is_some_and(|w| w != [ends[0] == 0, ends[0] == ends[1]]) {
        return Err(format!("R5 cross {key}: wrong actual empty-side geometry {ends:?}").into());
    }
    writeln!(
        diagnostic,
        "old,{key},ordinals={ends:?},map_words={},triangles={},P={},T={}",
        fixed.map.entries.len() * 2,
        sparse
            .triangles
            .as_ref()
            .ok_or("R5 cross no old sparse")?
            .triangles()
            .len(),
        u64::from(c.width) * u64::from(c.height),
        u64::from(c.width.div_ceil(8)) * u64::from(c.height.div_ceil(8))
    )?;
    for (position, arm) in arms.into_iter().enumerate() {
        let f = p.prepare(c, &x, arm, options(position as u64 + 1, arm.mode(), true))?;
        let a = f.audit(&g.queue)?;
        let expected = if arm.sparse() { &sparse } else { &fixed };
        if a.directory.ends.ends() != ends
            || a.directory.entries != expected.map.entries
            || a.triangles != expected.triangles
        {
            writeln!(
                diagnostic,
                "stream_mismatch,{key},{},old_ends={ends:?},actual={:?},expected_map={},actual_map={}",
                arm.tag(),
                a.directory.ends.ends(),
                expected.map.entries.len(),
                a.directory.entries.len()
            )?;
            diagnostic.flush()?;
            return Err(format!(
                "R5 cross {key}/{} mismatched map, ordered triangle stream or actual draw commands",
                arm.tag()
            )
            .into());
        }
        equal_images(
            &format!("{key}/{} vs legacy and fixed reference", arm.tag()),
            &expected.image,
            &a.image,
            true,
            diagnostic,
        )?;
        let bytes = if production {
            drop(f);
            let prod = p.prepare(c, &x, arm, options(position as u64 + 1, arm.mode(), false))?;
            let b = prod.audit(&g.queue)?;
            if b.image.source.is_some() || b.directory != a.directory || b.triangles != a.triangles
            {
                return Err(format!(
                    "R5 cross {key}/{} production geometry or source ABI differs",
                    arm.tag()
                )
                .into());
            }
            equal_images(
                &format!("{key}/{} production vs diagnostic", arm.tag()),
                &a.image,
                &b.image,
                false,
                diagnostic,
            )?;
            prod.allocated_bytes()
        } else {
            f.allocated_bytes()
        };
        Reference::from(&a, bytes)?.write(key, arm, references)?;
        writeln!(
            diagnostic,
            "exact,{key},{},p={},v_diff=0,d32_diff=0,m_diff=0,source_diff=0,map_diff=0,tokens_match=true",
            arm.tag(),
            position
        )?;
    }
    references.flush()?;
    diagnostic.flush()?;
    Ok(())
}
