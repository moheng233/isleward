use crate::{ConfigType, ConfigValue};

impl ConfigType {
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "UInt" => Self::UInt,
            "Length" => Self::Length,
            "Angle" => Self::Angle,
            "Color" => Self::Color,
            _ => return None,
        })
    }
}

pub(crate) fn literal(text: &str) -> Option<ConfigValue> {
    if let Some(color) = text.strip_prefix('#') {
        if color.len() != 6 || !color.bytes().all(|digit| digit.is_ascii_hexdigit()) {
            return None;
        }
        let rgb = u32::from_str_radix(color, 16).ok()?.to_be_bytes();
        return Some(ConfigValue::Color([rgb[1], rgb[2], rgb[3]]));
    }
    if let Some(degrees) = text.strip_suffix("deg") {
        let (negative, degrees) = degrees
            .strip_prefix('-')
            .map_or((false, degrees), |n| (true, n));
        let magnitude = i64::from(decimal(degrees, 0)?);
        let angle = if negative { -magnitude } else { magnitude };
        return Some(ConfigValue::Angle(angle.try_into().ok()?));
    }
    if let Some(mm) = text.strip_suffix("mm") {
        return Some(ConfigValue::Length(decimal(mm, 0)?));
    }
    if let Some(m) = text.strip_suffix('m') {
        return Some(ConfigValue::Length(decimal(m, 3)?));
    }
    Some(ConfigValue::UInt(unsigned(text)?))
}

fn unsigned(text: &str) -> Option<u32> {
    if !text.bytes().all(|digit| digit.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn decimal(text: &str, precision: u32) -> Option<u32> {
    let multiplier = 10u32.pow(precision);
    let Some((whole, fraction)) = text.split_once('.') else {
        return unsigned(text)?.checked_mul(multiplier);
    };
    if fraction.is_empty() || !fraction.bytes().all(|digit| digit.is_ascii_digit()) {
        return None;
    }
    let fraction = fraction.trim_end_matches('0');
    let pad = precision.checked_sub(fraction.len().try_into().ok()?)?;
    let subunit = if fraction.is_empty() {
        0
    } else {
        unsigned(fraction)? * 10u32.pow(pad)
    };
    unsigned(whole)?
        .checked_mul(multiplier)?
        .checked_add(subunit)
}
