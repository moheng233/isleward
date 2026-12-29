use super::*;

#[test]
fn touching_pair_uses_the_incident_speed() {
    let center = Hit {
        patch: Patch::Face,
        kg: [100., 100.],
        vx: [3., 0.],
        tangent: 0.,
        gap: 0.,
        arm: 0.,
        half_y: 0.5,
        fixed_a: false,
        origin: ZERO,
    };
    for h in [
        Hit {
            vx: [-1., 1.],
            ..center
        },
        Hit {
            vx: [2., 2.],
            ..center
        },
        center,
    ] {
        let mut c = Checks::default();
        h.run(&mut c);
        assert!(!c.failed(), "vx={:?}: {:?}", h.vx, c.first_rule);
    }
}

#[test]
fn simultaneous_deck_landings_keep_the_incident_speed() {
    let mut c = Checks::default();
    deck(&mut c, false, [3., 3.], 2.);
    assert!(!c.failed(), "{:?}", c.first_rule);
}

#[test]
fn head_on_impact_keeps_the_incident_speed() {
    let mut c = Checks::default();
    Hit {
        patch: Patch::Face,
        kg: [100., 100.],
        vx: [3., 0.],
        tangent: 0.,
        gap: 0.,
        arm: 0.,
        half_y: 0.5,
        fixed_a: false,
        origin: ZERO,
    }
    .run(&mut c);
    assert!(!c.failed(), "{:?}", c.first_rule);
}
