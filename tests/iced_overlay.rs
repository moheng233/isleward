use bootstarp_render::{GraphicsOptions, OffscreenDevice, wgpu, winit};
use iced::advanced::widget::{Tree, Widget};
use iced::advanced::{Layout, layout, mouse, renderer};
use iced::widget::{container, text};
use iced::{Color, Element, Event, Font, Pixels, Point, Rectangle, Size, Theme};
use iced_nodegraph::{
    GraphStyle, Indexed, NodeGraph, PinDirection, PinRef, PinSide, edge, node, node_pin,
};
use iced_wgpu::core::{Shell, clipboard};
use iced_wgpu::graphics::Viewport;
use iced_wgpu::{Engine, Renderer};
use isleward::ui::{iced, iced_nodegraph, iced_wgpu, iced_winit};
use winit::{dpi::PhysicalSize, event::WindowEvent, keyboard::ModifiersState};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 320;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

#[test]
fn graph_overlays_host_texture_and_captures_input() {
    let event = iced_winit::conversion::window_event(
        WindowEvent::Resized(PhysicalSize::new(WIDTH, HEIGHT)),
        2.0,
        ModifiersState::empty(),
    );
    let viewport = Viewport::with_physical_size(Size::new(WIDTH, HEIGHT), 2.0);
    let size = viewport.logical_size();
    assert_eq!(
        event,
        Some(Event::Window(iced::window::Event::Resized(size)))
    );

    let OffscreenDevice {
        device,
        queue,
        adapter_info,
    } = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let engine = Engine::from_device(
        device.clone(),
        queue.clone(),
        FORMAT,
        None,
        iced_wgpu::graphics::Shell::headless(),
    );
    let mut renderer = Renderer::new(engine, Font::default(), Pixels(16.0));
    let bounds = Rectangle::new(Point::ORIGIN, size);
    let mut graph: NodeGraph<'_, Indexed, Vec<usize>, Theme, Renderer> = NodeGraph::default()
        .width(size.width)
        .height(size.height)
        .camera(Point::ORIGIN, 1.0)
        .graph_style(|_| GraphStyle {
            background_color: Color::TRANSPARENT,
            tiling: None,
        })
        .on_select(std::convert::identity);
    for (id, x, label, side, direction) in [
        (0, 32.0, "Input", PinSide::Right, PinDirection::Output),
        (1, 216.0, "Output", PinSide::Left, PinDirection::Input),
    ] {
        let body = container(text(label)).width(72).height(40);
        let pin = node_pin(side, 0usize, body).direction(direction);
        graph = graph.push_node(node(id, Point::new(x, 60.0), Element::from(pin)));
    }
    let mut graph = graph.push_edge(edge((), PinRef::new(0, 0), PinRef::new(1, 0)));
    let mut tree = Tree::new(&graph as &dyn Widget<_, _, _>);
    let layout = graph.layout(&mut tree, &renderer, &layout::Limits::new(Size::ZERO, size));
    let layout = Layout::new(&layout);
    let point = Point::new(64.0, 80.0);
    let cursor = mouse::Cursor::Available(point);
    let mut messages = Vec::new();
    for event in [
        mouse::Event::CursorMoved { position: point },
        mouse::Event::ButtonPressed(mouse::Button::Left),
    ] {
        let mut shell = Shell::new(&mut messages);
        graph.update(
            &mut tree,
            &Event::Mouse(event),
            layout,
            cursor,
            &renderer,
            &mut clipboard::Null,
            &mut shell,
            &bounds,
        );
        if matches!(event, mouse::Event::ButtonPressed(_)) {
            assert!(shell.is_event_captured());
        }
    }
    assert_eq!(messages, [vec![0]]);
    graph.draw(
        &tree,
        &mut renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        cursor,
        &bounds,
    );

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("host"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let background = [53, 35, 22, 255];
    let pixels = (WIDTH * HEIGHT) as usize;
    let stride = wgpu::TexelCopyBufferLayout {
        bytes_per_row: Some(WIDTH * 4),
        ..Default::default()
    };
    queue.write_texture(
        texture.as_image_copy(),
        &background.repeat(pixels),
        stride,
        texture.size(),
    );
    let view = texture.create_view(&Default::default());
    renderer
        .present(None, FORMAT, &view, &viewport)
        .expect("原生队列提交失败");
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (pixels * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut commands = device.create_command_encoder(&Default::default());
    commands.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: stride,
        },
        texture.size(),
    );
    let submission_index = queue.submit([commands.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(std::time::Duration::from_secs(15)),
        })
        .unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let rows = data.as_chunks::<4>().0.as_chunks::<{ WIDTH as usize }>().0;
    assert!(rows[0].iter().all(|p| p == &background));
    for x in [128, 320, 504] {
        assert!(
            rows.iter().any(|row| row[x] != background),
            "第 {x} 列没有图形"
        );
    }
    println!("{:?}: 已验证宿主纹理、节点选择与连线", adapter_info.backend);
}
