use super::{Id, Model, Orbit, Picture, batch, shader, wgpu};
use crate::texture::Blitter;
use bootstarp_render::model::{ModelId, ModelInstance};
use std::{
    collections::{HashMap, VecDeque},
    sync::Mutex,
};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    source: ModelId,
    size: wgpu::Extent3d,
    orbit: [u64; 2],
    isolated: Option<Id>,
}

impl Key {
    fn bytes(&self) -> u64 {
        u64::from(self.size.width) * u64::from(self.size.height) * 4
    }
}

struct Image {
    color: wgpu::TextureView,
    binding: wgpu::BindGroup,
}

struct Tile {
    image: Image,
    camera: Option<ModelInstance>,
    used: bool,
}

struct Request {
    id: Id,
    key: Key,
    model: Model,
    orbit: Orbit,
}

#[derive(Default)]
struct Recent {
    images: VecDeque<(Key, Image, u64)>,
    bytes: u64,
    frame: u64,
}

impl Recent {
    const MAX_BYTES: u64 = 12 << 20;
    const MAX_IMAGES: usize = 32;
    const MAX_AGE: u64 = 120;

    fn store(&mut self, key: Key, image: Image) {
        if key.isolated.is_some() || key.bytes() > Self::MAX_BYTES {
            return;
        }
        self.bytes += key.bytes();
        self.images.push_back((key, image, self.frame));
    }

    fn trim(&mut self) {
        self.frame += 1;
        while let Some((key, _, last)) = self.images.front() {
            if self.frame - last <= Self::MAX_AGE
                && self.bytes <= Self::MAX_BYTES
                && self.images.len() <= Self::MAX_IMAGES
            {
                break;
            }
            self.bytes -= key.bytes();
            self.images.pop_front();
        }
    }

    fn take(&mut self, key: &Key) -> Option<Image> {
        let index = self.images.iter().position(|(k, _, _)| k == key)?;
        self.bytes -= key.bytes();
        self.images.remove(index).map(|(_, image, _)| image)
    }
}

#[derive(Default)]
struct Cache {
    previous: HashMap<Id, Key>,
    tiles: HashMap<Key, Tile>,
    recent: Recent,
    requests: Vec<Request>,
    targets: batch::Targets,
}

pub(super) struct Pipeline {
    blitter: Blitter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    browser: bool,
    pictures: HashMap<Id, Key>,
    cache: Mutex<Cache>,
}

impl shader::Pipeline for Pipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self {
            blitter: Blitter::new(
                device,
                format,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
            device: device.clone(),
            queue: queue.clone(),
            browser: device.adapter_info().backend == wgpu::Backend::BrowserWebGpu,
            pictures: HashMap::new(),
            cache: Mutex::default(),
        }
    }

    fn trim(&mut self) {
        let cache = self.cache.get_mut().unwrap();
        cache.requests.clear();
        cache.targets.trim();
        if self.pictures.is_empty() {
            cache.tiles.clear();
            cache.recent = Recent::default();
        } else {
            for (key, tile) in cache
                .tiles
                .extract_if(|_, tile| !std::mem::take(&mut tile.used))
            {
                cache.recent.store(key, tile.image);
            }
            cache.recent.trim();
        }
        std::mem::swap(&mut cache.previous, &mut self.pictures);
        self.pictures.clear();
    }
}

impl Pipeline {
    pub(super) fn prepare(&mut self, picture: &Picture, size: wgpu::Extent3d) {
        let key = Key {
            source: picture.model.id(),
            size,
            orbit: [
                picture.orbit.azimuth.to_bits(),
                picture.orbit.elevation.to_bits(),
            ],
            isolated: (!picture.model.is_instanced()).then(|| picture.id.clone()),
        };
        self.pictures.insert(picture.id.clone(), key.clone());
        let cache = self.cache.get_mut().unwrap();
        if let Some(tile) = cache.tiles.get_mut(&key) {
            tile.used = true;
        } else if let Some(image) = cache.recent.take(&key) {
            cache.tiles.insert(
                key,
                Tile {
                    image,
                    camera: None,
                    used: true,
                },
            );
        } else {
            cache.requests.push(Request {
                id: picture.id.clone(),
                key,
                model: picture.model.clone(),
                orbit: picture.orbit,
            });
        }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, id: &Id) {
        let mut cache = self.cache.lock().unwrap();
        // iced 在合成前已登记所有层，至此才能确定哪些图片仍被其他控件引用。
        if !cache.requests.is_empty() {
            cache.flush(self);
        }
        if let Some(tile) = self.pictures.get(id).and_then(|key| cache.tiles.get(key)) {
            self.blitter.draw(pass, &tile.image.binding);
        }
    }

    fn image(&self, size: wgpu::Extent3d) -> Image {
        let color = batch::attachment(
            &self.device,
            size,
            Model::COLOR,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let binding = self.blitter.bind(&self.device, &color);
        Image { color, binding }
    }

    fn submit(&self, encoder: wgpu::CommandEncoder) -> bool {
        // 浏览器 WebGPU 即使提交成功也不返回可等待的索引。
        self.queue.submit([encoder.finish()]).is_some() || self.browser
    }
}

impl Cache {
    fn reserve(&mut self, pipeline: &Pipeline, request: &Request, same_layout: bool) -> bool {
        let key = &request.key;
        if self.tiles.contains_key(key) {
            return false;
        }
        // 同页更换材质或视角时复用附件，翻页时则给旧图一个短暂的复用窗口。
        let old = self
            .previous
            .get(&request.id)
            .filter(|old| old.size == key.size && (same_layout || old.source == key.source))
            .filter(|old| self.tiles.get(*old).is_some_and(|tile| !tile.used));
        let mut tile = match old {
            Some(old) => {
                let mut tile = self.tiles.remove(old).unwrap();
                if old.source != key.source {
                    tile.camera = None;
                }
                tile
            }
            None => Tile {
                image: pipeline.image(key.size),
                camera: None,
                used: true,
            },
        };
        tile.used = true;
        tile.camera.get_or_insert_with(|| request.model.instance());
        self.tiles.insert(key.clone(), tile);
        true
    }

    fn flush(&mut self, pipeline: &Pipeline) {
        let mut work = std::mem::take(&mut self.requests);
        let same_layout = pipeline.pictures.len() == self.previous.len()
            && self
                .previous
                .keys()
                .all(|id| pipeline.pictures.contains_key(id));
        work.retain(|request| self.reserve(pipeline, request, same_layout));
        let device = &pipeline.device;
        let mut shared = None;
        let mut draws = Vec::new();
        let mut failed = Vec::new();
        for group in work.chunk_by(|a, b| {
            a.key.size == b.key.size && a.key.isolated.is_none() && b.key.isolated.is_none()
        }) {
            let key = &group[0].key;
            let mut direct = None;
            let encoder = if key.isolated.is_some() {
                &mut direct
            } else {
                &mut shared
            }
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            for request in group {
                let tile = &self.tiles[&request.key];
                draws.push(batch::Draw {
                    camera: tile.camera.as_ref().unwrap(),
                    orbit: request.orbit,
                    color: &tile.image.color,
                });
            }
            self.targets
                .encode(device, &pipeline.queue, encoder, key.size, &draws);
            draws.clear();
            if let Some(encoder) = direct
                && !pipeline.submit(encoder)
            {
                failed.push(key);
            }
        }
        if let Some(encoder) = shared
            && !pipeline.submit(encoder)
        {
            failed.extend(
                work.iter()
                    .map(|r| &r.key)
                    .filter(|key| key.isolated.is_none()),
            );
        }
        for key in failed {
            self.tiles.remove(key);
        }
        work.clear();
        self.requests = work;
    }
}
