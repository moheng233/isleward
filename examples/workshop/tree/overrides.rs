use super::TreeConfig;
use crate::part::PartId;

pub(super) fn configure(mut base: TreeConfig, overrides: &[String]) -> Result<TreeConfig, String> {
    // 批量解析在字段校验之前，保留 CLI 的错误优先级。
    let fields = overrides
        .iter()
        .map(|pair| {
            let (key, literal) = pair.split_once('=').ok_or("expected --set name=value")?;
            let value =
                Literal::parse(literal).ok_or_else(|| format!("invalid config literal {pair}"))?;
            Ok::<_, String>((key, value))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let id = PartId::Oak.name();
    for (i, &(key, value)) in fields.iter().enumerate() {
        if fields[..i].iter().any(|(previous, _)| *previous == key) {
            return Err(format!("{id}: duplicate override {key}"));
        }
        use Literal::*;
        let expected = |ty| Err(format!("{id}: expected {ty} for {key}"));
        match (key, value) {
            ("seed", UInt(value)) => base.seed = value,
            ("height", Length(value)) => base.height_mm = value,
            ("crownWidth", Length(value)) => base.crown_width_mm = value,
            ("trunkDiameter", Length(value)) => base.trunk_diameter_mm = value,
            ("yaw", Angle(value)) => base.yaw_deg = value,
            ("foliage", Color(value)) => base.foliage = value,
            ("bark", Color(value)) => base.bark = value,
            ("seed", _) => return expected("UInt"),
            ("height" | "crownWidth" | "trunkDiameter", _) => return expected("Length"),
            ("yaw", _) => return expected("Angle"),
            ("foliage" | "bark", _) => return expected("Color"),
            _ => return Err(format!("{id}: unknown config {key}")),
        }
    }
    base.validate()?;
    Ok(base)
}

#[derive(Clone, Copy)]
enum Literal {
    UInt(u32),
    Length(u32),
    Angle(i32),
    Color([u8; 3]),
}

impl Literal {
    fn parse(text: &str) -> Option<Self> {
        if let Some(color) = text.strip_prefix('#') {
            if color.len() != 6 || !color.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return None;
            }
            let [_, r, g, b] = u32::from_str_radix(color, 16).ok()?.to_be_bytes();
            return Some(Self::Color([r, g, b]));
        }
        if let Some(degrees) = text.strip_suffix("deg") {
            let (sign, magnitude) = degrees.strip_prefix('-').map_or((1, degrees), |n| (-1, n));
            let angle = sign * i64::from(decimal(magnitude, 0)?);
            return Some(Self::Angle(angle.try_into().ok()?));
        }
        if let Some(mm) = text.strip_suffix("mm") {
            return Some(Self::Length(decimal(mm, 0)?));
        }
        if let Some(m) = text.strip_suffix('m') {
            return Some(Self::Length(decimal(m, 3)?));
        }
        Some(Self::UInt(unsigned(text)?))
    }
}

fn unsigned(text: &str) -> Option<u32> {
    if !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn decimal(text: &str, precision: u32) -> Option<u32> {
    let scale = 10u32.pow(precision);
    let Some((whole, fraction)) = text.split_once('.') else {
        return unsigned(text)?.checked_mul(scale);
    };
    if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let fraction = fraction.trim_end_matches('0');
    let pad = precision.checked_sub(fraction.len().try_into().ok()?)?;
    let subunit = if fraction.is_empty() {
        0
    } else {
        unsigned(fraction)? * 10u32.pow(pad)
    };
    unsigned(whole)?.checked_mul(scale)?.checked_add(subunit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::part::PartType;

    fn defaults() -> TreeConfig {
        PartType::native(PartId::Oak)
            .definition()
            .default_tree_config()
            .unwrap()
    }

    fn apply(base: TreeConfig, pairs: &[&str]) -> Result<TreeConfig, String> {
        configure(
            base,
            &pairs.iter().map(|pair| (*pair).into()).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn overrides_only_the_named_field() {
        let base = defaults();
        assert_eq!(apply(base, &[]), Ok(base));
        for (pair, expected) in [
            (
                "seed=4294967295",
                TreeConfig {
                    seed: u32::MAX,
                    ..base
                },
            ),
            (
                "height=6.012000m",
                TreeConfig {
                    height_mm: 6012,
                    ..base
                },
            ),
            (
                "crownWidth=3600.0mm",
                TreeConfig {
                    crown_width_mm: 3600,
                    ..base
                },
            ),
            (
                "trunkDiameter=0.375m",
                TreeConfig {
                    trunk_diameter_mm: 375,
                    ..base
                },
            ),
            (
                "yaw=-2147483648.00deg",
                TreeConfig {
                    yaw_deg: i32::MIN,
                    ..base
                },
            ),
            (
                "foliage=#0aBC00",
                TreeConfig {
                    foliage: [10, 188, 0],
                    ..base
                },
            ),
            (
                "bark=#abcdef",
                TreeConfig {
                    bark: [171, 205, 239],
                    ..base
                },
            ),
        ] {
            assert_eq!(apply(base, &[pair]), Ok(expected), "{pair}");
        }
        assert_eq!(defaults(), base);
    }

    #[test]
    fn rejects_invalid_literals_before_field_validation() {
        let base = defaults();
        for pair in [
            "seed=4294967296",
            "seed=+1",
            "seed= 1",
            "seed=",
            "seed=1=2",
            "height=4294967.296m",
            "height=4294968m",
            "height=4294967296mm",
            "height=-2m",
            "height=1.5001m",
            "height=1500.01mm",
            "height=2.m",
            "height=.2m",
            "yaw=2147483648deg",
            "yaw=-2147483649deg",
            "yaw=1.5deg",
            "foliage=#12345",
            "bark=#12345z",
        ] {
            assert_eq!(
                apply(base, &["unknown=1", pair]),
                Err(format!("invalid config literal {pair}"))
            );
        }
        assert_eq!(
            apply(base, &["unknown=1", "seed"]),
            Err("expected --set name=value".into())
        );
    }

    #[test]
    fn distinguishes_unknown_wrong_type_and_repeat() {
        let base = defaults();
        let id = PartId::Oak.name();
        for (pairs, diagnostic) in [
            (&["nope=1m"][..], "unknown config nope"),
            (&["seed=1m"], "expected UInt for seed"),
            (&["height=4000"], "expected Length for height"),
            (&["yaw=15mm"], "expected Angle for yaw"),
            (&["bark=-12deg"], "expected Color for bark"),
            (
                &["seed=1", "yaw=2deg", "seed=1m"],
                "duplicate override seed",
            ),
            (&["seed=1m", "seed=1"], "expected UInt for seed"),
        ] {
            assert_eq!(apply(base, pairs), Err(format!("{id}: {diagnostic}")));
        }
        assert_eq!(
            apply(base, &["seed=1", "seed=oops"]),
            Err("invalid config literal seed=oops".into())
        );
    }

    #[test]
    fn validates_final_geometry_at_inclusive_boundaries() {
        let base = defaults();
        for (pairs, expected) in [
            (
                ["height=1.500m", "crownWidth=1000mm", "trunkDiameter=100mm"],
                TreeConfig {
                    height_mm: 1500,
                    crown_width_mm: 1000,
                    trunk_diameter_mm: 100,
                    ..base
                },
            ),
            (
                ["height=18m", "crownWidth=16m", "trunkDiameter=2m"],
                TreeConfig {
                    height_mm: 18000,
                    crown_width_mm: 16000,
                    trunk_diameter_mm: 2000,
                    ..base
                },
            ),
            (
                ["height=1.5m", "crownWidth=1.2m", "trunkDiameter=300mm"],
                TreeConfig {
                    height_mm: 1500,
                    crown_width_mm: 1200,
                    trunk_diameter_mm: 300,
                    ..base
                },
            ),
        ] {
            assert_eq!(apply(base, &pairs), Ok(expected));
        }
        let trunk = "trunkDiameter must be 100..=2000 mm and fit crownWidth/4 and height/5";
        for (pairs, diagnostic) in [
            (&["height=1499mm"][..], "height must be in 1500..=18000 mm"),
            (
                &["height=4294967.295m"],
                "height must be in 1500..=18000 mm",
            ),
            (
                &["crownWidth=16.001m"],
                "crownWidth must be in 1000..=16000 mm",
            ),
            (&["trunkDiameter=99mm"], trunk),
            (&["height=1800mm", "trunkDiameter=400mm"], trunk),
            (&["crownWidth=1500mm", "trunkDiameter=400mm"], trunk),
        ] {
            assert_eq!(apply(base, pairs), Err(diagnostic.into()));
        }
    }
}
