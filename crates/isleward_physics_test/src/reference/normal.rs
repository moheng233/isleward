use super::{Block, Result};
use glam::DVec3;

const MAX_ROWS: usize = 15;
const DEGENERATE: &str = "rank-deficient normal system; impulse split unresolved";
const MULTIPLE: &str = "multiple admissible impulse splits";
const CONDITION: &str = "ill-conditioned normal system";
const BUDGET: &str = "normal row budget exceeded";

#[derive(Clone, Copy, Debug)]
pub(super) struct Face {
    pub a: usize,
    pub b: usize,
    pub n: DVec3,
    pub point: DVec3,
    pub half: DVec3,
}

pub(super) fn entry(d: DVec3, v: DVec3, h: DVec3, dt: f64) -> Result<Option<f64>> {
    let mut enter = f64::NEG_INFINITY;
    let mut exit = dt;
    for k in 0..3 {
        if v[k] == 0. {
            if d[k].abs() > h[k] {
                return Ok(None);
            }
            continue;
        }
        let t1 = (-h[k] - d[k]) / v[k];
        let t2 = (h[k] - d[k]) / v[k];
        enter = enter.max(t1.min(t2));
        exit = exit.min(t1.max(t2));
    }
    if d.abs().cmplt(h).all() {
        return Err("initial penetration");
    }
    Ok((enter >= 0. && enter <= exit).then_some(enter))
}

pub(super) fn impact(boxes: &[Block], dt: f64) -> Result<(f64, Vec<Face>)> {
    if !(2..=16).contains(&boxes.len()) {
        return Err("body count outside 2..16");
    }
    let mut time = f64::INFINITY;
    for (i, a) in boxes.iter().enumerate() {
        for b in &boxes[i + 1..] {
            if let Some(t) = entry(b.p - a.p, b.v - a.v, a.h + b.h, dt)? {
                time = time.min(t);
            }
        }
    }
    if !time.is_finite() {
        return Err("no closing event in tick");
    }
    let mut faces = Vec::new();
    for (i, a) in boxes.iter().enumerate() {
        for (j, b) in boxes.iter().enumerate().skip(i + 1) {
            let x = a.p + a.v * time;
            let y = b.p + b.v * time;
            let sep = (y - x).abs() - (a.h + b.h);
            if sep.max_element() > 1e-12 {
                continue;
            }
            let mut axes = (0..3).filter(|&k| sep[k].abs() <= 1e-12);
            let k = axes.next().ok_or("overlap at event")?;
            if axes.next().is_some() {
                return Err("edge or corner contact");
            }
            let mut n = DVec3::ZERO;
            n[k] = (y[k] - x[k]).signum();
            let lo = (x - a.h).max(y - b.h);
            let hi = (x + a.h).min(y + b.h);
            let point = (lo + hi) * 0.5;
            for (body, center) in [(a, x), (b, y)] {
                if !body.fixed && (center - point).cross(n).length() > 1e-12 {
                    return Err("off-center impact needs angular Jacobian");
                }
            }
            faces.push(Face {
                a: i,
                b: j,
                n,
                point,
                half: (hi - lo) * 0.5,
            });
        }
    }
    if faces.is_empty() {
        return Err("unresolved event geometry");
    }
    Ok((time, faces))
}

type Matrix = Vec<Vec<f64>>;

fn norm(a: &Matrix) -> f64 {
    a.iter()
        .map(|r| r.iter().map(|x| x.abs()).sum())
        .fold(0., f64::max)
}

pub(super) fn inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.len();
    let mut m = a.clone();
    let mut inv = vec![vec![0.; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.;
    }
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))
            .unwrap();
        m.swap(k, p);
        inv.swap(k, p);
        let d = m[k][k];
        if d == 0. {
            return Err(DEGENERATE);
        }
        for j in 0..n {
            m[k][j] /= d;
            inv[k][j] /= d;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let f = m[i][k];
            for j in 0..n {
                m[i][j] -= f * m[k][j];
                inv[i][j] -= f * inv[k][j];
            }
        }
    }
    let condition = norm(a) * norm(&inv);
    if !condition.is_finite() || condition * f64::EPSILON > 1e-10 {
        return Err(CONDITION);
    }
    Ok(inv)
}

pub(super) fn residual_ok(lambda: &[f64], w: &[f64]) -> bool {
    lambda.len() == w.len()
        && lambda
            .iter()
            .zip(w)
            .all(|(&j, &speed)| j.is_finite() && speed.is_finite() && j >= 0. && speed >= -1e-11)
        && lambda
            .iter()
            .zip(w)
            .map(|(j, speed)| (j * speed).abs())
            .sum::<f64>()
            <= 1e-9
}

fn lcp(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = b.len();
    if n > MAX_ROWS {
        return Err(BUDGET);
    }
    for i in 0..n {
        if b[i] < 0. && a[i][i] > 0. && (0..i).any(|j| a[i] == a[j] && b[i] == b[j]) {
            // A duplicate is only proof of nonuniqueness if it carries load.
            let impulse = -b[i] / a[i][i];
            let mut trial = vec![0.; n];
            trial[i] = impulse;
            let w: Vec<_> = (0..n).map(|k| b[k] + a[k][i] * impulse).collect();
            if residual_ok(&trial, &w) {
                return Err(MULTIPLE);
            }
        }
    }
    // A nonsingular Gram matrix is positive definite, so a feasible solution is unique.
    let full = inverse(a)?;
    for mask in (0..1usize << n).rev() {
        let set: Vec<_> = (0..n).filter(|&k| mask & (1 << k) != 0).collect();
        let reduced;
        let inv = if set.len() == n {
            &full
        } else {
            reduced = inverse(
                &set.iter()
                    .map(|&i| set.iter().map(|&j| a[i][j]).collect())
                    .collect(),
            )?;
            &reduced
        };
        let mut lambda = vec![0.; n];
        for (&i, row) in set.iter().zip(inv) {
            lambda[i] = row.iter().zip(&set).map(|(&x, &j)| -x * b[j]).sum();
        }
        let w: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(row, &v)| row.iter().zip(&lambda).fold(v, |s, (x, j)| s + x * j))
            .collect();
        if residual_ok(&lambda, &w) {
            return Ok(lambda);
        }
    }
    Err("no certified active set")
}

pub(super) fn solve(boxes: &[Block], faces: &[Face]) -> Result<Vec<f64>> {
    if faces.len() > MAX_ROWS {
        return Err(BUDGET);
    }
    let mut jac = vec![vec![DVec3::ZERO; boxes.len()]; faces.len()];
    for (row, f) in jac.iter_mut().zip(faces) {
        row[f.a] = -f.n;
        row[f.b] = f.n;
    }
    let a = jac
        .iter()
        .map(|r| {
            jac.iter()
                .map(|s| {
                    boxes
                        .iter()
                        .enumerate()
                        .map(|(i, x)| r[i].dot(s[i]) * x.inv_mass())
                        .sum()
                })
                .collect()
        })
        .collect();
    let b: Vec<_> = jac
        .iter()
        .map(|r| boxes.iter().enumerate().map(|(i, x)| r[i].dot(x.v)).sum())
        .collect();
    lcp(&a, &b)
}

#[test]
fn classify_unresolved_systems() {
    let repeated = vec![vec![1.; 2]; 2];
    assert_eq!(lcp(&repeated, &[-1.; 2]), Err(MULTIPLE));
    assert_eq!(lcp(&repeated, &[0.; 2]), Err(DEGENERATE));
    assert_eq!(
        lcp(&vec![vec![1., 0.], vec![0., 1e-12]], &[-1.; 2]),
        Err(CONDITION)
    );
    assert_eq!(lcp(&vec![vec![0.; 16]; 16], &[0.; 16]), Err(BUDGET));
}
