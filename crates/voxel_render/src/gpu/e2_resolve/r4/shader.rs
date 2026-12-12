//! Checked source for the single-factor B/Q46 material-summary Resolve.

pub use crate::gpu::chunk8_mesh::material_summary::SourceDrift;
use crate::gpu::chunk8_mesh::material_summary::{abi_wgsl, replace_once as replace};

pub const BASE_DETAIL_MASK: u32 = 0x00ff_ffff;
const ROUTE_SHIFT: u32 = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Route {
    QuadFast = 1,
    SlopeFast = 2,
    NoSummary = 3,
    OutsideQuad = 4,
}

impl Route {
    pub const fn fast(self) -> bool {
        matches!(self, Self::QuadFast | Self::SlopeFast)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelKind {
    Sky,
    Error,
    Quad,
    Slope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Detail {
    pub raw: u16,
    pub path: u8,
    pub route: Route,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailError {
    MarkedNonSurface(u32),
    InvalidRoute(u8),
    InvalidPath(u8),
    RouteKindMismatch { kind: PixelKind, route: Route },
}

/// `source.w` is copied as i32, but its subfields are unsigned. Validate the
/// candidate route and the preserved B tree path BEFORE masking to compare.
pub fn decode_detail(bits: i32, kind: PixelKind) -> Result<Option<Detail>, DetailError> {
    let bits = bits as u32;
    if matches!(kind, PixelKind::Sky | PixelKind::Error) {
        return if bits == 0 {
            Ok(None)
        } else {
            Err(DetailError::MarkedNonSurface(bits))
        };
    }
    let tag = (bits >> ROUTE_SHIFT) as u8;
    let route = match tag {
        n if n == Route::QuadFast as u8 => Route::QuadFast,
        n if n == Route::SlopeFast as u8 => Route::SlopeFast,
        n if n == Route::NoSummary as u8 => Route::NoSummary,
        n if n == Route::OutsideQuad as u8 => Route::OutsideQuad,
        n => return Err(DetailError::InvalidRoute(n)),
    };
    let path = (bits >> 16) as u8;
    if path > 2 {
        return Err(DetailError::InvalidPath(path));
    }
    if matches!(
        (kind, route),
        (PixelKind::Quad, Route::SlopeFast)
            | (PixelKind::Slope, Route::QuadFast | Route::OutsideQuad)
    ) {
        return Err(DetailError::RouteKindMismatch { kind, route });
    }
    Ok(Some(Detail {
        raw: bits as u16,
        path,
        route,
    }))
}

const LOOKUP: &str = r#"    let query = symbol_at(slot, cell);
    let s = query.x;
    let shape_fault = slope && (s & 31u) != shape;
    let out = ((s >> 5u) & 255u) | (normal << 8u) | (params.info.z << 16u) | (u32(shape_fault) << 30u);
    return Sample(out,vec4<i32>(node_origin + cell,i32(s | (query.y << 16u))),true);"#;

/// Candidate on B visibility/D32: leave all reconstruction untouched. Only
/// the post-cell lookup is changed. The raw/packed-control arm keeps `base`
/// byte for byte, not this function with a runtime flag.
pub fn resolve_q46(base: &str) -> Result<String, SourceDrift> {
    let out = replace(
        base,
        "resolve_at signature",
        "fn resolve_at(ix: vec2<u32>) -> Sample {",
        "fn resolve_at(ix: vec2<u32>, r4_audit: bool) -> Sample {",
    )?;
    let out = replace(
        &out,
        "post-Q46 symbol query",
        LOOKUP,
        include_str!("resolve_lookup.wgsl").trim_end(),
    )?;
    let out = replace(
        &out,
        "production call",
        "    let p = resolve_at(i.xy);\n    if p.save { textureStore(resolved",
        "    let p = resolve_at(i.xy, false);\n    if p.save { textureStore(resolved",
    )?;
    let out = replace(
        &out,
        "diagnostic call",
        "    let p = resolve_at(i.xy);\n    if p.save {\n        textureStore(resolved",
        "    let p = resolve_at(i.xy, true);\n    if p.save {\n        textureStore(resolved",
    )?;
    let abi = abi_wgsl();
    Ok(format!(
        "{out}\n{abi}\nconst R4_ROUTE_SHIFT: u32 = {ROUTE_SHIFT}u;\n\
         const R4_QUAD_FAST: u32 = {}u;\nconst R4_SLOPE_FAST: u32 = {}u;\n\
         const R4_NO_SUMMARY: u32 = {}u;\nconst R4_OUTSIDE_QUAD: u32 = {}u;\n",
        Route::QuadFast as u8,
        Route::SlopeFast as u8,
        Route::NoSummary as u8,
        Route::OutsideQuad as u8,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::chunk8_mesh::material_summary::{EMIT_OVERRIDE, mesh_emit};

    const BASE_MESH: &str = include_str!("../../chunk8_mesh/mesh.wgsl");
    const BASE_RESOLVE: &str = include_str!("../resolve.wgsl");

    fn bindings(source: &str) -> Vec<(u32, u32)> {
        let m = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let mut bindings: Vec<_> = m
            .global_variables
            .iter()
            .filter_map(|(_, g)| g.binding.as_ref().map(|b| (b.group, b.binding)))
            .collect();
        bindings.sort_unstable();
        bindings
    }

    #[test]
    fn generated_sources_validate_with_unchanged_bindings_and_geometry_path() {
        let mesh = mesh_emit(BASE_MESH).unwrap();
        let resolve = resolve_q46(BASE_RESOLVE).unwrap();
        assert_eq!(bindings(BASE_MESH), bindings(&mesh));
        assert_eq!(bindings(BASE_RESOLVE), bindings(&resolve));
        assert!(mesh.contains(&format!("override {EMIT_OVERRIDE}: bool = false;")));
        assert!(mesh.contains("input[chunk * HALO_STRIDE + 1u + at]"));

        let geometry = |source: &'static str| {
            let start = source.find("    var cell = decode_xyz(packed);").unwrap();
            let end = source
                .find("    let query = symbol_at(slot, cell);")
                .unwrap();
            &source[start..end]
        };
        assert!(resolve.contains(geometry(BASE_RESOLVE)));
        assert!(resolve.contains("resolve_at(i.xy, false)"));
        assert!(resolve.contains("resolve_at(i.xy, true)"));
    }

    #[test]
    fn composer_rejects_missing_or_duplicate_resolve_anchors() {
        let missing = resolve_q46(&BASE_RESOLVE.replace(LOOKUP, "")).unwrap_err();
        assert_eq!(missing.anchor, "post-Q46 symbol query");
        assert_eq!(missing.matches, 0);
        let doubled = resolve_q46(&format!("{BASE_RESOLVE}\n{LOOKUP}")).unwrap_err();
        assert_eq!(doubled.anchor, "post-Q46 symbol query");
        assert_eq!(doubled.matches, 2);
    }

    #[test]
    fn diagnostic_w_does_not_mask_invalid_tags_or_baseline_path() {
        let bits = |raw: u16, path: u8, route: u8| {
            (u32::from(raw) | (u32::from(path) << 16) | (u32::from(route) << ROUTE_SHIFT)) as i32
        };
        assert_eq!(decode_detail(0, PixelKind::Sky), Ok(None));
        assert_eq!(decode_detail(0, PixelKind::Error), Ok(None));
        assert!(matches!(
            decode_detail(1, PixelKind::Error),
            Err(DetailError::MarkedNonSurface(1))
        ));
        assert!(matches!(
            decode_detail(1, PixelKind::Quad),
            Err(DetailError::InvalidRoute(0))
        ));
        assert!(matches!(
            decode_detail(bits(1, 0, 255), PixelKind::Quad),
            Err(DetailError::InvalidRoute(255))
        ));
        assert!(matches!(
            decode_detail(bits(1, 3, Route::QuadFast as u8), PixelKind::Quad),
            Err(DetailError::InvalidPath(3))
        ));
        assert!(matches!(
            decode_detail(bits(1, 0, Route::OutsideQuad as u8), PixelKind::Slope),
            Err(DetailError::RouteKindMismatch { .. })
        ));
        assert_eq!(
            decode_detail(bits(8162, 2, Route::SlopeFast as u8), PixelKind::Slope),
            Ok(Some(Detail {
                raw: 8162,
                path: 2,
                route: Route::SlopeFast
            }))
        );
    }
}
