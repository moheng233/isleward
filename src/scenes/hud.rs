use isleward_render::{
    Camera,
    hud::{Item, Kind, Line, Text},
};
use voxel::Shape;

pub type Color = [f32; 4];
pub const INK: Color = [0.009, 0.021, 0.039, 0.96];
pub const TILE: Color = [0.027, 0.055, 0.083, 1.];
pub const TEAL: Color = [0.08, 0.85, 0.79, 1.];
pub const WHITE: Color = [0.91, 0.96, 1., 1.];
pub const MUTED: Color = [0.44, 0.61, 0.70, 1.];
pub const HAND_HELP: &str = "滚轮切换工具   O 环境光遮蔽   L 线框   R 复位   Esc 释放鼠标";

pub fn text() -> Text {
    Text::new(
        include_bytes!("../../assets/fonts/NotoSansSC-Hud.ttf").to_vec(),
        "Noto Sans SC",
        "zh-CN",
    )
}

#[derive(Clone, Copy, PartialEq)]
pub struct Viewport {
    pub w: f32,
    pub h: f32,
    pub scale: f32,
}

impl Viewport {
    pub fn new(camera: &Camera) -> Self {
        let (w, h) = (camera.width as f32, camera.height as f32);
        let scale = (w / 1120.).min(h / 720.);
        Self {
            w: w / scale,
            h: h / scale,
            scale,
        }
    }
}

pub struct Canvas<'a> {
    pub view: Viewport,
    items: &'a mut Vec<Item>,
    text: &'a mut Text,
}

impl<'a> Canvas<'a> {
    pub fn new(view: Viewport, items: &'a mut Vec<Item>, text: &'a mut Text) -> Self {
        Self { view, items, text }
    }

    pub fn rect(&mut self, rect: [f32; 4], color: Color, radius: f32) {
        self.items.push(Item {
            rect,
            color,
            kind: Kind::Rect { radius },
        });
    }

    pub fn icon(&mut self, x: f32, y: f32, size: f32, shape: Shape, rgb: [f32; 3]) {
        self.items.push(Item {
            rect: [x, y, size, size],
            color: [rgb[0], rgb[1], rgb[2], 1.],
            kind: Kind::Icon(shape),
        });
    }

    pub fn material_icon(&mut self, x: f32, y: f32, size: f32, shape: Shape, slot: u8) {
        self.items.push(Item {
            rect: [x, y, size, size],
            color: [1.; 4],
            kind: Kind::MaterialIcon { shape, slot },
        });
    }

    fn line(&mut self, left: f32, center_y: f32, color: Color, line: Line) {
        line.append(self.items, left, center_y, color);
    }

    pub fn text(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x, y, color, line);
    }

    pub fn center(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x - line.width / 2., y, color, line);
    }

    pub fn right(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x - line.width, y, color, line);
    }

    pub fn banner(&mut self, y: f32, min_width: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        let w = min_width.max(line.width + 30.);
        self.rect([(self.view.w - w) / 2., y - 16., w, 32.], INK, 6.);
        self.line((self.view.w - line.width) / 2., y, color, line);
    }
}

pub fn title(c: &mut Canvas, accent: Color, active: usize, order_top: f32) {
    mode_title(c, accent, active, order_top, "自由建造");
}

pub fn mode_title(c: &mut Canvas, accent: Color, active: usize, order_top: f32, mode: &str) {
    c.rect([22., 22., 235., 40.], INK, 7.);
    c.rect([35., 34., 5., 16.], accent, 2.);
    c.text(50., 42., 19., WHITE, "体素工坊");
    c.text(158., 42., 16., TEAL, mode);
    if active > 0 {
        c.rect([22., order_top, 235., 32.], INK, 6.);
        c.text(
            36.,
            order_top + 16.,
            16.,
            TEAL,
            &format!("进行中的订单  {active}"),
        );
    }
}

pub fn flight_hint(c: &mut Canvas) {
    let x = c.view.w / 2.;
    let y = c.view.h / 2.;
    c.rect([x - 219., y - 40., 438., 80.], INK, 10.);
    c.center(x, y - 15., 20., TEAL, "单击左键操控自由相机");
    c.center(
        x,
        y + 15.,
        16.,
        WHITE,
        "WASD 移动    空格 上升    Ctrl 下降    Shift 加速",
    );
}

pub fn tool_strip(
    c: &mut Canvas,
    help: &str,
    selected: usize,
    count: usize,
    placement: impl Into<Option<(Shape, u8)>>,
    accent: Color,
) {
    const TOOLS: [(&str, &str); 4] = [("/", "空手"), ("B", "建造"), ("Q", "重力枪"), ("E", "焊枪")];
    let placement = placement.into();
    let x = c.view.w / 2.;
    let bar = c.view.h - 78.;
    let width = count as f32 * 144. + 6.;
    c.banner(bar - 24., width, 15., MUTED, help);
    c.rect([x - width / 2., bar, width, 54.], INK, 10.);
    for (i, &(key, title)) in TOOLS[..count].iter().enumerate() {
        let left = x - width / 2. + 7. + i as f32 * 144.;
        let selected = i == selected;
        c.rect(
            [left, bar + 6., 136., 42.],
            if selected { accent } else { TILE },
            6.,
        );
        let tint = if selected { INK } else { MUTED };
        if i == 1
            && let Some((shape, slot)) = placement
        {
            c.material_icon(left + 6., bar + 8., 38., shape, slot);
            c.center(left + 57., bar + 27., 17., tint, key);
            c.center(left + 97., bar + 27., 18., tint, title);
        } else {
            c.center(left + 37., bar + 27., 22., tint, key);
            c.center(left + 86., bar + 27., 18., tint, title);
        }
    }
}
