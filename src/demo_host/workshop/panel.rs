//! Virtual canvas shared by picking and drawing; physical pointer coordinates.
use super::super::overlay::Item;
use super::*;
type Color = [f32; 4];
const INK: Color = [0.009, 0.021, 0.039, 0.96];
const TILE: Color = [0.027, 0.055, 0.083, 1.];
const HOVER: Color = [0.075, 0.155, 0.20, 1.];
const TEAL: Color = [0.08, 0.85, 0.79, 1.];
const WHITE: Color = [0.91, 0.96, 1., 1.];
const MUTED: Color = [0.44, 0.61, 0.70, 1.];
const CORAL: Color = [1., 0.28, 0.12, 1.];
const BLACK: Color = [0.003, 0.009, 0.014, 0.73];
const NAMES: [&str; 3] = ["HAND", "BUILD", "REMOVE"];

struct Canvas {
    w: f32,
    h: f32,
    items: Vec<Item>,
}
impl Canvas {
    fn new(c: &Camera) -> Self {
        let (w, h) = (c.width as f32, c.height as f32);
        let scale = (w / 1120.).min(h / 720.);
        Self {
            w: w / scale,
            h: h / scale,
            items: vec![],
        }
    }
    fn rect(&mut self, r: [f32; 4], color: Color, radius: f32) {
        let [x, y, w, h] = r;
        self.items.push([
            [
                2. * x / self.w - 1.,
                1. - 2. * y / self.h,
                2. * w / self.w,
                -2. * h / self.h,
            ],
            color,
            [0., w, h, radius],
            [0.; 4],
        ]);
    }
    fn icon(&mut self, x: f32, y: f32, size: f32, shape: usize, rgb: [f32; 3]) {
        self.rect([x, y, size, size], [rgb[0], rgb[1], rgb[2], 1.], 0.);
        self.items.last_mut().unwrap()[2][0] = (shape + 1) as f32;
    }
    fn text(&mut self, x: f32, y: f32, s: f32, color: Color, message: &str) {
        for (i, ch) in message.bytes().enumerate() {
            let mask = glyph(ch);
            for row in 0..7 {
                let bits = (mask >> (5 * (6 - row))) & 31;
                let mut start = 0;
                while start < 5 {
                    if bits & (16 >> start) == 0 {
                        start += 1;
                        continue;
                    }
                    let mut end = start + 1;
                    while end < 5 && bits & (16 >> end) != 0 {
                        end += 1;
                    }
                    self.rect(
                        [
                            x + (6 * i + start) as f32 * s,
                            y + row as f32 * s,
                            (end - start) as f32 * s,
                            s,
                        ],
                        color,
                        0.,
                    );
                    start = end;
                }
            }
        }
    }
    fn center(&mut self, y: f32, s: f32, color: Color, text: &str) {
        self.text(
            self.w * 0.5 - (text.len() * 3) as f32 * s,
            y,
            s,
            color,
            text,
        );
    }
}

// Five bits per scanline. No host fonts, atlas uploads or per-glyph bindings.
fn glyph(ch: u8) -> u64 {
    let rows = match ch {
        b'A' => [14, 17, 17, 31, 17, 17, 17],
        b'B' => [30, 17, 17, 30, 17, 17, 30],
        b'C' => [15, 16, 16, 16, 16, 16, 15],
        b'D' => [30, 17, 17, 17, 17, 17, 30],
        b'E' => [31, 16, 16, 30, 16, 16, 31],
        b'F' => [31, 16, 16, 30, 16, 16, 16],
        b'G' => [15, 16, 16, 23, 17, 17, 15],
        b'H' => [17, 17, 17, 31, 17, 17, 17],
        b'I' => [31, 4, 4, 4, 4, 4, 31],
        b'J' => [7, 2, 2, 2, 2, 18, 12],
        b'K' => [17, 18, 20, 24, 20, 18, 17],
        b'L' => [16, 16, 16, 16, 16, 16, 31],
        b'M' => [17, 27, 21, 21, 17, 17, 17],
        b'N' => [17, 25, 25, 21, 19, 19, 17],
        b'O' => [14, 17, 17, 17, 17, 17, 14],
        b'P' => [30, 17, 17, 30, 16, 16, 16],
        b'Q' => [14, 17, 17, 17, 21, 18, 13],
        b'R' => [30, 17, 17, 30, 20, 18, 17],
        b'S' => [15, 16, 16, 14, 1, 1, 30],
        b'T' => [31, 4, 4, 4, 4, 4, 4],
        b'U' => [17, 17, 17, 17, 17, 17, 14],
        b'V' => [17, 17, 17, 17, 17, 10, 4],
        b'W' => [17, 17, 17, 21, 21, 21, 10],
        b'X' => [17, 17, 10, 4, 10, 17, 17],
        b'Y' => [17, 17, 10, 4, 4, 4, 4],
        b'Z' => [31, 1, 2, 4, 8, 16, 31],
        b'0' => [14, 17, 19, 21, 25, 17, 14],
        b'1' => [4, 12, 4, 4, 4, 4, 14],
        b'2' => [14, 17, 1, 2, 4, 8, 31],
        b'3' => [30, 1, 1, 14, 1, 1, 30],
        b'4' => [2, 6, 10, 18, 31, 2, 2],
        b'5' => [31, 16, 16, 30, 1, 1, 30],
        b'6' => [14, 16, 16, 30, 17, 17, 14],
        b'7' => [31, 1, 2, 4, 8, 8, 8],
        b'8' => [14, 17, 17, 14, 17, 17, 14],
        b'9' => [14, 17, 17, 15, 1, 1, 14],
        b'-' => [0, 0, 0, 31, 0, 0, 0],
        b'+' => [0, 4, 4, 31, 4, 4, 0],
        b'/' => [1, 1, 2, 4, 8, 16, 16],
        b':' => [0, 4, 4, 0, 4, 4, 0],
        b'.' => [0, 0, 0, 0, 0, 6, 6],
        _ => [0; 7],
    };
    rows.into_iter().fold(0, |a, b| (a << 5) | b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    Material(usize),
    Shape(usize),
}
fn choices() -> impl Iterator<Item = (Choice, [f32; 4])> {
    let mat =
        (0..MATERIALS.len()).map(|i| (Choice::Material(i), [30. + i as f32 * 56., 103., 48., 56.]));
    let shapes = (0..25).map(|i| {
        let mut r = [30., 231., 100., 100.];
        if i > 0 {
            r = [
                194. + ((i - 1) % 8) as f32 * 70.,
                224. + ((i - 1) / 8) as f32 * 80.,
                62.,
                68.,
            ];
        }
        (Choice::Shape(i), r)
    });
    mat.chain(shapes)
}
fn hover(h: &Workshop, c: &Canvas) -> Option<Choice> {
    let x = h.mouse[0] * c.w / h.camera.width as f32 - (c.w - 780.) / 2.;
    let y = h.mouse[1] * c.h / h.camera.height as f32 - (c.h - 540.) / 2.;
    choices()
        .find(|(_, [u, v, w, h])| (*u..*u + *w).contains(&x) && (*v..*v + *h).contains(&y))
        .map(|p| p.0)
}
pub(super) fn click(h: &mut Workshop) {
    match hover(h, &Canvas::new(&h.camera)) {
        Some(Choice::Material(i)) => h.brush.material = i,
        Some(Choice::Shape(i)) => h.brush.shape = i,
        None => {}
    }
}
pub(super) fn check_clicks(h: &mut Workshop, ctx: &mut Context) -> GameResult {
    let c = Canvas::new(&h.camera);
    for (choice, [u, v, w, a]) in choices() {
        let x = ((c.w - 780.) * 0.5 + u + w * 0.5) * h.camera.width as f32 / c.w;
        let y = ((c.h - 540.) * 0.5 + v + a * 0.5) * h.camera.height as f32 / c.h;
        h.mouse_motion_event(ctx, x, y, 0., 0.)?;
        assert_eq!(hover(h, &c), Some(choice));
        h.mouse_button_down_event(ctx, MouseButton::Left, x, y)?;
        match choice {
            Choice::Shape(i) => assert_eq!(h.brush.shape, i),
            Choice::Material(i) => assert_eq!(h.brush.material, i),
        }
    }
    Ok(())
}
fn shape_name(i: usize) -> String {
    if i == 0 {
        return "CUBE".into();
    }
    let code = i - 1;
    let name = ["RAMP", "OUTER", "INNER"][code / 8];
    let facing = if code & 4 == 0 { "UP" } else { "DOWN" };
    let side = if code < 8 {
        ["+X", "-X", "+Y", "-Y"][code % 4]
    } else {
        ["+X +Y", "-X +Y", "+X -Y", "-X -Y"][code % 4]
    };
    format!("{name} {facing} {side}")
}

fn library(c: &mut Canvas, h: &Workshop) {
    let x = (c.w - 780.) / 2.;
    let y = (c.h - 540.) / 2.;
    let b = &h.brush;
    let over = hover(h, c);
    let mat = if let Some(Choice::Material(i)) = over {
        i
    } else {
        b.material
    };
    let shape = if let Some(Choice::Shape(i)) = over {
        i
    } else {
        b.shape
    };
    c.rect([0., 0., c.w, c.h], [0.005, 0.015, 0.035, 0.51], 0.);
    c.rect([x, y + 7., 780., 540.], BLACK, 18.);
    c.rect([x, y, 780., 540.], INK, 18.);
    c.rect([x + 30., y + 26., 5., 23.], TEAL, 2.);
    c.text(x + 50., y + 27., 3., WHITE, "BUILD LIBRARY");
    c.text(x + 532., y + 31., 1.8, MUTED, "RELEASE TAB TO CLOSE");
    c.text(x + 30., y + 77., 1.9, TEAL, "01  MATERIAL");
    c.text(x + 219., y + 77., 1.9, WHITE, MATERIALS[mat].1);
    c.text(x + 30., y + 188., 1.9, TEAL, "02  SHAPE");
    c.text(x + 219., y + 188., 1.9, WHITE, &shape_name(shape));
    for (choice, [u, v, w, a]) in choices() {
        let l = x + u;
        let t = y + v;
        let selected = match choice {
            Choice::Material(i) => b.material == i,
            Choice::Shape(i) => b.shape == i,
        };
        if selected {
            c.rect([l - 2., t - 2., w + 4., a + 4.], TEAL, 9.);
        }
        c.rect(
            [l, t, w, a],
            if over == Some(choice) { HOVER } else { TILE },
            7.,
        );
        match choice {
            Choice::Material(i) => c.rect(
                [l + 5., t + 5., w - 10., a - 10.],
                [MATERIALS[i].2[0], MATERIALS[i].2[1], MATERIALS[i].2[2], 1.],
                4.,
            ),
            Choice::Shape(i) => c.icon(l + 2., t + (a - w) / 2. + 2., w - 4., i, MATERIALS[mat].2),
        }
    }
    c.text(x + 59., y + 346., 1.8, MUTED, "CUBE");
    for (i, title) in ["RAMP", "OUT", "IN"].iter().enumerate() {
        c.text(x + 146., y + 253. + 80. * i as f32, 1.6, MUTED, title);
    }
    c.rect([x + 30., y + 475., 720., 1.], HOVER, 0.);
    c.text(x + 30., y + 500., 1.7, MUTED, "CLICK TO SELECT");
    c.text(x + 255., y + 500., 1.7, WHITE, "UP   /   1 - 4");
    c.text(x + 545., y + 500., 1.7, WHITE, "DOWN   /   5 - 8");
}

pub(super) fn layout(h: &Workshop, preview: Option<Region>) -> Vec<Item> {
    let mut c = Canvas::new(&h.camera);
    let x = c.w / 2.;
    let y = c.h / 2.;
    let b = &h.brush;
    if h.menu {
        library(&mut c, h);
        return c.items;
    }
    let accent = if b.tool == Tool::Remove { CORAL } else { TEAL };
    let active = h.agenda.active().count();
    c.rect([22., 22., 235., 40.], INK, 7.);
    c.rect([35., 35., 5., 14.], accent, 2.);
    c.text(50., 36., 1.9, WHITE, "ISLEWARD");
    c.text(155., 36., 1.65, TEAL, "WORKSHOP");
    if active > 0 {
        c.rect([22., 68., 235., 32.], INK, 6.);
        c.text(36., 78., 1.65, TEAL, &format!("ORDERS  {active}"));
    }
    if h.captured {
        for (size, color) in [(3.5, BLACK), (1.5, WHITE)] {
            for d in [-1., 1.] {
                c.rect([x - 3.5 + d * 8., y - size / 2., 7., size], color, 0.);
                c.rect([x - size / 2., y - 3.5 + d * 8., size, 7.], color, 0.);
            }
        }
        c.rect([x - 1., y - 1., 2., 2.], WHITE, 0.);
        let message = if let Some(r) = preview.filter(|_| b.held(h.tick)) {
            let s = r.size();
            Some(if r.volume() > brush::MAX_CELLS {
                "TOO LARGE".into()
            } else {
                format!("{} X {} X {}", s.x, s.y, s.z)
            })
        } else if b.held(h.tick) {
            Some("OUT OF RANGE".into())
        } else {
            h.notice
                .filter(|(t, _)| *t > h.tick)
                .map(|(_, s)| s.to_owned())
        };
        if let Some(s) = message {
            let w = 12. * s.len() as f32 + 22.;
            c.rect([x - w / 2., c.h - 152., w, 30.], INK, 5.);
            c.center(c.h - 144., 2., WHITE, &s);
        }
    } else {
        c.rect([x - 219., y - 38., 438., 76.], INK, 10.);
        c.center(y - 21., 2.4, TEAL, "CLICK TO FLY");
        c.center(
            y + 9.,
            1.65,
            WHITE,
            "WASD MOVE  SPACE UP  CTRL DOWN  SHIFT FAST",
        );
    }
    let bar = c.h - 78.;
    let help = match b.tool {
        Tool::Hand => "WHEEL TOOLS  O AO  L WIRE  R HOME  ESC FREE",
        Tool::Place if b.plane == Plane::Volume => "HOLD RMB + WHEEL  HEIGHT     TAB  LIBRARY",
        Tool::Place => "RMB  PLACE     HOLD  BOX     TAB  LIBRARY",
        Tool::Remove if b.plane == Plane::Volume => "HOLD RMB + WHEEL  HEIGHT     V  MODE",
        Tool::Remove => "RMB  REMOVE     HOLD  BOX     V  MODE",
    };
    c.rect([x - 219., bar - 36., 438., 28.], INK, 6.);
    c.center(bar - 28., 1.65, MUTED, help);
    c.rect([x - 219., bar, 438., 54.], INK, 10.);
    for (i, title) in NAMES.iter().enumerate() {
        let left = x - 212. + i as f32 * 144.;
        let selected = i == b.tool as usize;
        c.rect(
            [left, bar + 6., 136., 42.],
            if selected { accent } else { TILE },
            6.,
        );
        let tint = if selected { INK } else { MUTED };
        if i == 1 {
            c.icon(left + 7., bar + 8., 38., b.shape, MATERIALS[b.material].2);
        } else {
            c.text(
                left + 18.,
                bar + 19.,
                2.2,
                tint,
                if i == 0 { "/" } else { "-" },
            );
        }
        c.text(left + 48., bar + 20., 2., tint, title);
    }
    if b.tool != Tool::Hand {
        c.rect([c.w - 224., 22., 202., 40.], INK, 7.);
        c.text(c.w - 209., 36., 1.9, accent, "V");
        c.text(
            c.w - 179.,
            36.,
            1.9,
            WHITE,
            match b.plane {
                Plane::Floor => "HORIZONTAL",
                Plane::Wall => "VERTICAL",
                Plane::Volume => "VOLUME",
            },
        );
        if b.tool == Tool::Place {
            c.rect([c.w - 224., 68., 202., 55.], INK, 7.);
            c.text(c.w - 209., 78., 1.65, MUTED, MATERIALS[b.material].1);
            c.text(c.w - 209., 100., 1.65, WHITE, &shape_name(b.shape));
        }
    }
    c.items
}
