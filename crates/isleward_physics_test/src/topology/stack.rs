use super::*;
use crate::statics::SLEEP_WARMUP;

pub(super) fn register(out: &mut Vec<Case>) {
    let mut add = |shape, n, top, mode, tier| {
        out.push(Case::new(
            "PVS-STACK-001",
            format!("shape={shape},n={n},top={top},mode={mode}"),
            tier,
            move |c| stack(c, shape, n, top, mode),
        ));
    };
    add("column", 2, 1., "withdraw", Tier::Quick);
    add("column", 4, 100., "rest", Tier::Quick);
    add("column", 4, 1., "drop", Tier::Full);
    add("column", 4, 1., "coast", Tier::Full);
    for n in [4, 8, 16, 32, 64, 128, 256] {
        add(
            "column",
            n,
            1.,
            "rest",
            if n <= 16 { Tier::Full } else { Tier::Stress },
        );
    }
    for top in [1_000., 10_000.] {
        add("column", 4, top, "rest", Tier::Stress);
    }
    for shape in ["pyramid", "grid", "pile"] {
        for n in [4, 8, 16, 32] {
            if shape == "pile" && n > 16 {
                continue;
            }
            let tier = match (shape, n) {
                ("pyramid" | "grid", 4) => Tier::Quick,
                ("pile", 4) | ("grid", 8) => Tier::Full,
                _ => Tier::Stress,
            };
            add(shape, n, 1., "rest", tier);
        }
    }
}

fn stack(c: &mut Checks, shape: &str, n: usize, top: f64, mode: &str) {
    let drift = if mode == "coast" { 30. * X } else { O };
    let (gap, speed) = if mode == "drop" {
        (1. / 64., 3.)
    } else {
        (0., 0.)
    };
    let (nx, ny, nz) = match shape {
        "column" => (1, 1, n),
        "pyramid" => (n, 1, n),
        "grid" => (n, n, 1),
        "pile" => (n, n, n),
        _ => unreachable!(),
    };
    let floor = DVec3::new(nx as f64, ny as f64, 0.25);
    let mut bodies = vec![fixed(cuboid(1, floor, 0., -0.25 * Z, drift))];
    let mut level = vec![0];
    let mut mass = vec![0.; nz];
    for (k, layer) in mass.iter_mut().enumerate() {
        let columns = if shape == "pyramid" { nx - k } else { nx };
        let kg = 100. * if k + 1 == nz { top } else { 1. };
        *layer = (columns * ny) as f64 * kg;
        for i in 0..columns {
            for j in 0..ny {
                let x = i as f64 - (columns - 1) as f64 * 0.5;
                let y = j as f64 - (ny - 1) as f64 * 0.5;
                let p = DVec3::new(x, y, k as f64 + 0.5 + gap);
                bodies.push(weighted(cube(
                    bodies.len() as u64 + 1,
                    kg,
                    p,
                    drift - speed * Z,
                )));
                level.push(k + 1);
            }
        }
    }
    let start: Vec<_> = bodies.iter().map(Body::center).collect();
    let ticks = match mode {
        "coast" => 3600,
        "withdraw" => SLEEP_WARMUP + 2,
        _ => 1,
    };
    let mut world = World::default();
    for tick in 0..ticks {
        let f = world.step(c, &mut bodies);
        let shift = tick as f64 * DT * drift;
        for (i, b) in f.after.iter().enumerate().skip(1) {
            translate(c, b, start[i] + shift - gap * Z, drift);
            if (mode == "coast" && tick > 0) || (mode == "withdraw" && tick >= SLEEP_WARMUP) {
                c.require("asleep", b.id, b.sleeping);
            }
        }
        // 同层接触可以用摩擦分担竖直载荷，只有穿过整个水平截面的合冲量由上部质量唯一确定。
        let mut cuts = vec![Load::default(); nz];
        let mut floor_time = None;
        for row in &f.contacts {
            let (a, b) = pair(row);
            let i = a as usize - 1;
            let j = b as usize - 1;
            let k = level[i];
            let adjacent =
                level[j] <= k + 1 && (i == 0 || (start[j] - start[i]).abs().max_element() <= 1.);
            c.require("adjacent", format_args!("{a}:{b}"), adjacent);
            c.scalar("penetration[m]", b, row.penetration.max(0.), 0., 1e-8);
            if k == 0 {
                floor_time.get_or_insert(row.time);
            }
            if level[j] > k {
                cuts[k].add(row, b, shift + row.time * drift);
            }
        }
        let dv = speed + G * DT;
        c.scalar(
            "floor-first-J[s]",
            1,
            floor_time.unwrap_or(f64::NAN),
            landing_time(gap, speed, G),
            1e-8 / dv + 1e-13,
        );
        let mut supported = 0.;
        for k in (0..nz).rev() {
            supported += mass[k];
            cuts[k].check(c, k + 1, supported, O, dv);
        }
    }
    if mode != "withdraw" {
        return;
    }
    bodies.remove(0);
    let released = world.step(c, &mut bodies);
    c.require("no-inherited-load", "column", released.contacts.is_empty());
    for b in &released.after {
        accelerate(c, b, start[b.id as usize - 1], -G * Z);
        c.require("awake", b.id, !b.sleeping);
    }
}
