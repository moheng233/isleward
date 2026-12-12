//! Material encoding of M1 resident geometry. Check it before allocations,
//! command encoding, or any attempt to advance a published revision.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaterialMode {
    #[default]
    Raw,
    Summary,
}

pub const EDIT_MISMATCH: &str = "R4 Engine/Resident material summary mode mismatch";
pub const RESOLVE_MISMATCH: &str = "R4 packed-fast requires summary-enabled residents";

pub fn check_edit(resident: MaterialMode, engine: MaterialMode) -> Result<(), &'static str> {
    if resident == engine {
        Ok(())
    } else {
        Err(EDIT_MISMATCH)
    }
}

/// Raw B and packed-control both use B's original tree resolve, so only the
/// fast arm must reject raw storage. Even an empty bound entity is checked.
pub fn check_resolve(packed_fast: bool, residents: [MaterialMode; 2]) -> Result<(), &'static str> {
    if packed_fast && residents.contains(&MaterialMode::Raw) {
        Err(RESOLVE_MISMATCH)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{MaterialMode::*, *};

    #[test]
    fn edit_modes_match_before_transaction_in_both_directions() {
        assert_eq!(check_edit(Raw, Raw), Ok(()));
        assert_eq!(check_edit(Summary, Summary), Ok(()));
        assert_eq!(check_edit(Raw, Summary), Err(EDIT_MISMATCH));
        assert_eq!(check_edit(Summary, Raw), Err(EDIT_MISMATCH));
    }

    #[test]
    fn packed_fast_checks_both_residents_including_an_empty_one() {
        for modes in [
            [Raw, Raw],
            [Raw, Summary],
            [Summary, Raw],
            [Summary, Summary],
        ] {
            assert_eq!(check_resolve(false, modes), Ok(()));
            assert_eq!(
                check_resolve(true, modes),
                modes
                    .iter()
                    .all(|m| *m == Summary)
                    .then_some(())
                    .ok_or(RESOLVE_MISMATCH)
            );
        }
    }
}
