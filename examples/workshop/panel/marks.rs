use super::{Message, style::*};
use bootstarp_ui::{
    iced::{
        self, Color, Fill, Point, Rectangle, Theme, mouse,
        widget::canvas::{self, Canvas, Path, Stroke},
    },
    iced_wgpu::Renderer,
};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Icon {
    Island,
    Hand,
    Cube,
    Magnet,
    Weld,
    Mouse,
    Check,
    Pulse,
    Target,
}

#[derive(Clone, Copy, PartialEq)]
struct Symbol(Icon, Color);

impl Icon {
    pub(super) fn draw<'a>(self, size: f32, tint: Color) -> View<'a> {
        Canvas::new(Symbol(self, tint))
            .width(size)
            .height(size)
            .into()
    }
}

type Frame = canvas::Frame<Renderer>;

fn stroke(color: Color, width: f32) -> Stroke<'static> {
    Stroke::default()
        .with_color(color)
        .with_width(width)
        .with_line_cap(canvas::LineCap::Round)
        .with_line_join(canvas::LineJoin::Round)
}

fn path(points: &[(f32, f32)]) -> Path {
    Path::new(|p| {
        p.move_to(Point::new(points[0].0, points[0].1));
        for &(x, y) in &points[1..] {
            p.line_to(Point::new(x, y));
        }
    })
}

impl canvas::Program<Message, Theme, Renderer> for Symbol {
    type State = (std::cell::Cell<Option<Self>>, canvas::Cache<Renderer>);

    fn draw(
        &self,
        (old, cache): &Self::State,
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        if old.replace(Some(*self)) != Some(*self) {
            cache.clear();
        }
        vec![cache.draw(renderer, bounds.size(), |frame| {
            frame.scale(bounds.width / 24.);
            self.paint(frame);
        })]
    }
}

impl Symbol {
    fn paint(self, f: &mut Frame) {
        let Self(icon, tint) = self;
        let line = &mut |pts: &[(f32, f32)]| f.stroke(&path(pts), stroke(tint, 1.75));
        match icon {
            Icon::Island => {
                f.fill(&path(&[(1., 7.), (12., 1.), (23., 7.), (12., 13.)]), tint);
                f.fill(
                    &path(&[(1., 9.), (11., 14.5), (11., 23.), (3., 17.5)]),
                    tint.scale_alpha(0.86),
                );
                f.fill(
                    &path(&[(23., 9.), (13., 14.5), (13., 23.), (21., 17.5)]),
                    tint.scale_alpha(0.54),
                );
            }
            Icon::Cube => {
                line(&[
                    (2., 7.),
                    (12., 1.5),
                    (22., 7.),
                    (22., 17.),
                    (12., 22.5),
                    (2., 17.),
                    (2., 7.),
                    (12., 12.5),
                    (22., 7.),
                ]);
                line(&[(12., 12.5), (12., 22.5)]);
            }
            Icon::Hand => {
                line(&[(7., 13.), (7., 5.), (8.6, 3.7), (10.3, 5.), (10.3, 11.)]);
                line(&[
                    (10.3, 6.),
                    (10.3, 2.8),
                    (12., 1.6),
                    (13.7, 2.8),
                    (13.7, 11.),
                ]);
                line(&[(13.7, 6.), (15.4, 4.), (17., 5.), (17., 12.)]);
                line(&[
                    (17., 9.),
                    (19., 7.5),
                    (20.5, 9.),
                    (20.5, 16.),
                    (17., 22.),
                    (9., 22.),
                    (2., 13.),
                    (2.5, 11.5),
                    (4., 11.),
                    (7., 13.5),
                ]);
            }
            Icon::Magnet => {
                line(&[
                    (4., 8.),
                    (4., 3.),
                    (9., 3.),
                    (9., 13.),
                    (10., 15.),
                    (12., 16.),
                    (14., 15.),
                    (15., 13.),
                    (15., 3.),
                    (20., 3.),
                    (20., 13.),
                    (19., 17.),
                    (16., 20.),
                    (12., 21.),
                    (8., 20.),
                    (5., 17.),
                    (4., 13.),
                    (4., 8.),
                    (9., 8.),
                ]);
                line(&[(15., 8.), (20., 8.)]);
            }
            Icon::Weld => {
                line(&[(2., 18.), (9., 11.), (13., 15.), (6., 22.), (2., 18.)]);
                line(&[(10., 12.), (14., 8.), (16., 10.), (12., 14.)]);
                line(&[(16., 5.), (16., 2.)]);
                line(&[(19., 7.), (22., 4.)]);
                line(&[(19., 10.), (22., 10.)]);
            }
            Icon::Mouse => {
                let outline = Path::new(|p| {
                    p.rounded_rectangle(Point::new(5., 1.5), iced::Size::new(14., 21.), 7.into())
                });
                f.stroke(&outline, stroke(tint, 1.8));
                f.fill(
                    &path(&[(7., 9.), (7., 7.), (8., 4.8), (11., 3.5), (11., 9.)]),
                    tint,
                );
            }
            Icon::Check => line(&[(4., 12.), (10., 18.), (20., 6.)]),
            Icon::Pulse => line(&[
                (1., 13.),
                (6., 13.),
                (9., 4.),
                (14., 20.),
                (17., 11.),
                (23., 11.),
            ]),
            Icon::Target => {
                f.stroke(&Path::circle(Point::new(12., 12.), 7.5), stroke(tint, 1.6));
                f.fill(&Path::circle(Point::new(12., 12.), 2.4), tint);
                for a in [2., 22.] {
                    f.stroke(
                        &Path::line(Point::new(a, 12.), Point::new(12. + (a - 12.) * 0.6, 12.)),
                        stroke(tint, 1.6),
                    );
                    f.stroke(
                        &Path::line(Point::new(12., a), Point::new(12., 12. + (a - 12.) * 0.6)),
                        stroke(tint, 1.6),
                    );
                }
            }
        }
    }
}

pub(super) fn flight_sight<'a>(sight: Option<super::helm::Sight>) -> View<'a> {
    match sight {
        Some(s) => Canvas::new(s).width(Fill).height(Fill).into(),
        None => iced::widget::space().width(Fill).height(Fill).into(),
    }
}

impl canvas::Program<Message, Theme, Renderer> for super::helm::Sight {
    type State = ();

    fn draw(
        &self,
        _: &(),
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut f = Frame::new(renderer, bounds.size());
        let point = |[x, y]: [f32; 2]| Point::new(bounds.width * x, bounds.height * y);
        let mut mark = |p: Path, tint| {
            f.stroke(&p, stroke(DARK.scale_alpha(0.76), 3.8));
            f.stroke(&p, stroke(tint, 1.65));
        };
        let origin = point(self.nose);
        let (x, y) = (origin.x, origin.y);
        if let Some([u, v]) = self.horizon {
            let tick = |r: f32, h: f32| (x + u * r + v * h, y + v * r - u * h);
            for d in [-1., 1.] {
                mark(
                    path(&[tick(d * 48., 0.), tick(d * 76., 0.), tick(d * 76., 5.)]),
                    BEAM,
                );
                mark(path(&[tick(d * 82., 0.), tick(d * 88., 0.)]), BEAM);
            }
        }
        for d in [-1., 1.] {
            mark(
                path(&[(x + 15. * d, y + 4.), (x + 20. * d, y), (x + 32. * d, y)]),
                WHITE,
            );
        }
        if let Some(course) = self.course {
            let pos = point(course);
            let (u, v) = (pos.x, pos.y);
            mark(Path::circle(pos, 6.), MINT);
            mark(path(&[(u, v - 6.), (u, v - 11.)]), MINT);
            for d in [-1., 1.] {
                mark(path(&[(u + d * 6., v), (u + d * 11., v)]), MINT);
            }
        }
        let [dx, dy] = self.stick;
        let length = dx.hypot(dy);
        if length > 0.035 {
            let radius = 16. + length * 88.;
            let along = |r| Point::new(x + dx * r / length, y + dy * r / length);
            if radius > 26. {
                mark(
                    Path::line(along(16.), along(radius - 8.)),
                    AMBER.scale_alpha(0.8),
                );
            }
            mark(Path::circle(along(radius), 4.), AMBER);
        }
        vec![f.into_geometry()]
    }
}

pub(super) struct Reticle {
    pub(super) removing: bool,
    pub(super) lock: Option<(Color, bool)>,
    pub(super) anchor: Option<[f32; 2]>,
}

impl Reticle {
    pub(super) fn view<'a>(self) -> View<'a> {
        Canvas::new(self).width(Fill).height(Fill).into()
    }
}

impl canvas::Program<Message, Theme, Renderer> for Reticle {
    type State = ();
    fn draw(
        &self,
        _: &(),
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut f = Frame::new(renderer, bounds.size());
        let (w, h) = (bounds.width, bounds.height);
        let (x, y) = (w / 2., h / 2.);
        if let Some([u, v]) = self.anchor {
            let a = Point::new(w * u, h * v);
            let curve = Path::new(|p| {
                p.move_to(a);
                p.quadratic_curve_to(
                    Point::new((a.x + w * 0.82) * 0.5, (a.y + h * 1.3) * 0.5),
                    Point::new(w * 0.82, h * 1.03),
                );
            });
            f.stroke(&curve, stroke(BEAM.scale_alpha(0.30), 7.));
            f.stroke(&curve, stroke(BEAM, 2.));
            f.fill(&Path::circle(a, 5.), DARK);
            f.fill(&Path::circle(a, 3.), BEAM);
        }
        let mut mark = |pts: &[(f32, f32)], tint| {
            let p = path(pts);
            f.stroke(&p, stroke(DARK.scale_alpha(0.8), 3.8));
            f.stroke(&p, stroke(tint, 1.8));
        };
        for sx in [-1., 1.] {
            mark(
                &[(x + sx * 5., y), (x + sx * 11., y)],
                if self.removing { CORAL } else { WHITE },
            );
            if !self.removing {
                mark(&[(x, y + sx * 5.), (x, y + sx * 11.)], WHITE);
            }
            if let Some((color, held)) = self.lock {
                let r = if held { 17. } else { 23. };
                for sy in [-1., 1.] {
                    let (a, b) = (x + sx * r, y + sy * r);
                    mark(&[(a - sx * 8., b), (a, b), (a, b - sy * 8.)], color);
                }
            }
        }
        f.fill(&Path::circle(Point::new(x, y), 1.4), WHITE);
        vec![f.into_geometry()]
    }
}
