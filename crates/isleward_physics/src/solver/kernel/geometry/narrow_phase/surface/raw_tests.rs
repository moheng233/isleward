use super::*;

#[test]
fn raw_comparison_checks_every_clipped_point_but_ignores_impulses() {
    let mut scratch = Scratch::default();
    let mut m = ContactManifold::new();
    m.local_n1 = Vector::Z;
    for i in 0..8 {
        m.points.push(Contact::new(
            Vector::X * i as f64,
            Vector::Y * i as f64,
            PackedFeatureId::UNKNOWN,
            PackedFeatureId::UNKNOWN,
            0.,
        ));
    }
    scratch.capture_raw(std::slice::from_ref(&m));
    m.points[0].data.impulse = 1.;
    assert!(scratch.same_points(&m));
    for i in 0..m.points.len() {
        let mut other = m.clone();
        other.points[i].local_p1.x = other.points[i].local_p1.x.next_up();
        assert!(!scratch.same_points(&other));
        other = m.clone();
        other.points[i].local_p2.y = other.points[i].local_p2.y.next_up();
        assert!(!scratch.same_points(&other));
        other = m.clone();
        other.points[i].dist = -0.;
        assert!(!scratch.same_points(&other));
    }
    m.points.swap(0, 7);
    assert!(!scratch.same_points(&m));
    m.points.swap(0, 7);
    m.local_n1 = -Vector::Z;
    assert!(!scratch.same_points(&m));
    m.local_n1 = Vector::Z;
    assert!(scratch.same_points(&m));
    scratch.capture_raw(&[m.clone(), m.clone()]);
    assert!(!scratch.same_points(&m));
    scratch.capture_raw(std::slice::from_ref(&m));
    m.points.pop();
    assert!(!scratch.same_points(&m));
}
