use std::collections::BTreeSet;

use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use voxel::{ModelVersion, Symbol, shape::SHAPE_COUNT, surface_ir::codec::RenderClass};

use crate::scene::{BuildConfig, InterfaceRule};

pub(super) const BRANCH: u32 = 0;
pub(super) const UNIFORM: u32 = 1;
pub(super) const BRICK: u32 = 2;
const SECTOR: i32 = 256;
const _: () = assert!(voxel::BLOCK_SIZE == 32);

/// Node 包含有符号根目录与节点；Brick 只计混合砖占用载荷；Proxy 独立计账。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaBytes {
    pub node: u64,
    pub brick: u64,
    pub proxy: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaKind {
    Node,
    Brick,
    Proxy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeError {
    Capacity {
        arena: ArenaKind,
        required: u64,
        limit: u64,
    },
    DeviceLimit {
        requested: u64,
        limit: u64,
    },
    InvalidArenaSize,
    UnsupportedConfig,
    UnsupportedSymbol {
        position: [i32; 3],
        raw: u16,
    },
    CoordinateRange,
    InvalidCamera,
    TargetSize,
}

pub(super) fn admit(arena: ArenaKind, required: u64, limit: u64) -> Result<(), TreeError> {
    if required > limit {
        Err(TreeError::Capacity {
            arena,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageStats {
    pub revision: u64,
    pub material_revision: u64,
    pub sectors: u32,
    pub branch_nodes: u32,
    pub uniform_nodes: u32,
    pub mixed_bricks: u32,
    pub bytes: ArenaBytes,
}

// GPU ABI：Sector = (signed sector.xyz, root node id)；节点 = 两个掩码字、
// child_base/均质符号/混合载荷首 word、kind。每个子表正好 popcount(mask) 项。
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(super) struct Node {
    pub lo: u32,
    pub hi: u32,
    pub base: u32,
    pub kind: u32,
}

impl Node {
    fn new(mask: u64, base: u32, kind: u32) -> Self {
        Self {
            lo: mask as u32,
            hi: (mask >> 32) as u32,
            base,
            kind,
        }
    }

    pub(super) fn mask(self) -> u64 {
        u64::from(self.lo) | (u64::from(self.hi) << 32)
    }
}

pub struct TreeImage {
    pub(super) roots: Vec<[i32; 4]>,
    pub(super) nodes: Vec<Node>,
    pub(super) bricks: Vec<u32>,
    // (root directory index, three low-to-high 6-bit child ordinals).
    pub(super) proxies: Vec<[u32; 2]>,
    stats: ImageStats,
}

fn xyz(index: u32) -> IVec3 {
    IVec3::new(
        (index & 3) as i32,
        ((index >> 2) & 3) as i32,
        (index >> 4) as i32,
    )
}

fn sector_origin(sector: [i32; 3]) -> Result<IVec3, TreeError> {
    // Multiplication itself must not wrap; axis contact queries may step one
    // voxel outside either end of the sector. Other signed sectors are rejected.
    let p = IVec3::from_array(sector).as_i64vec3() * i64::from(SECTOR);
    if p.min_element() <= i64::from(i32::MIN) || p.max_element() > i64::from(i32::MAX - SECTOR) {
        return Err(TreeError::CoordinateRange);
    }
    Ok(p.as_ivec3())
}

impl TreeImage {
    /// 只消费发布快照；既不调用 MeshCell，也不创建另一份可编辑的树模型。
    pub fn compile(
        source: &ModelVersion,
        config: &BuildConfig,
        cap: ArenaBytes,
    ) -> Result<Self, TreeError> {
        if config.validate().is_err()
            || config.materials.interface != InterfaceRule::OpaqueShapeCoverage
        {
            return Err(TreeError::UnsupportedConfig);
        }
        let mut sectors = BTreeSet::new();
        let mut checked = Ok(());
        source.for_each_block(|block, _| {
            if checked.is_ok() && sectors.insert((block >> 3u32).to_array()) {
                // A nonempty sector needs both a directory entry and a root node.
                checked = admit(ArenaKind::Node, sectors.len() as u64 * 32, cap.node);
            }
        });
        checked?;
        let mut image = Self {
            roots: Vec::with_capacity(sectors.len()),
            nodes: Vec::new(),
            bricks: Vec::new(),
            proxies: Vec::new(),
            stats: ImageStats {
                revision: source.version(),
                material_revision: config.material_geometry_revision,
                sectors: u32::try_from(sectors.len()).map_err(|_| TreeError::CoordinateRange)?,
                ..Default::default()
            },
        };
        let directory_bytes = sectors.len() as u64 * 16;
        let mut compiler = Compiler {
            source,
            config,
            cap,
            directory_bytes,
            image: &mut image,
        };
        for sector in sectors {
            let origin = sector_origin(sector)?;
            let root = compiler
                .subtree(origin, SECTOR)?
                .expect("nonempty source sector");
            let root_id = compiler.append_nodes(&[root])?;
            compiler
                .image
                .roots
                .push([sector[0], sector[1], sector[2], root_id.cast_signed()]);
        }
        for root in 0..image.roots.len() {
            image.visit_proxy(
                root as u32,
                image.roots[root][3].cast_unsigned(),
                0,
                0,
                cap.proxy,
            )?;
        }
        image.stats.bytes = ArenaBytes {
            node: directory_bytes + image.nodes.len() as u64 * 16,
            brick: image.bricks.len() as u64 * 4,
            proxy: image.proxies.len() as u64 * 8,
        };
        Ok(image)
    }

    pub fn stats(&self) -> ImageStats {
        self.stats
    }

    fn visit_proxy(
        &mut self,
        root: u32,
        id: u32,
        path: u32,
        shift: u32,
        limit: u64,
    ) -> Result<(), TreeError> {
        let n = self.nodes[id as usize];
        if n.kind == BRANCH {
            self.stats.branch_nodes += 1;
            let mut mask = n.mask();
            let mut child = n.base;
            while mask != 0 {
                let slot = mask.trailing_zeros();
                self.visit_proxy(root, child, path | (slot << shift), shift + 6, limit)?;
                mask &= mask - 1;
                child += 1;
            }
        } else {
            admit(ArenaKind::Proxy, (self.proxies.len() as u64 + 1) * 8, limit)?;
            if n.kind == UNIFORM {
                self.stats.uniform_nodes += 1;
            } else {
                self.stats.mixed_bricks += 1;
            }
            self.proxies.push([root, path]);
        }
        Ok(())
    }
}

struct Compiler<'a> {
    source: &'a ModelVersion,
    config: &'a BuildConfig,
    image: &'a mut TreeImage,
    cap: ArenaBytes,
    directory_bytes: u64,
}

impl Compiler<'_> {
    fn append_nodes(&mut self, entries: &[Node]) -> Result<u32, TreeError> {
        let base = u32::try_from(self.image.nodes.len()).map_err(|_| TreeError::CoordinateRange)?;
        let end = base
            .checked_add(entries.len() as u32)
            .ok_or(TreeError::CoordinateRange)?;
        admit(
            ArenaKind::Node,
            self.directory_bytes + u64::from(end) * 16,
            self.cap.node,
        )?;
        self.image.nodes.extend_from_slice(entries);
        Ok(base)
    }

    fn subtree(&mut self, origin: IVec3, edge: i32) -> Result<Option<Node>, TreeError> {
        if edge == 4 {
            return self.brick(origin);
        }
        let block = origin >> 5;
        let blocks = (edge / 32).max(1);
        let any = (0..blocks).any(|z| {
            (0..blocks).any(|y| {
                (0..blocks).any(|x| {
                    self.source
                        .block_slot(block + IVec3::new(x, y, z))
                        .is_some_and(|slot| !slot.is_empty())
                })
            })
        });
        if !any {
            return Ok(None);
        }
        let mut mask = 0u64;
        let mut children = [Node::default(); 64];
        let mut count = 0;
        for i in 0..64 {
            if let Some(child) = self.subtree(origin + xyz(i) * (edge / 4), edge / 4)? {
                mask |= 1 << i;
                children[count] = child;
                count += 1;
            }
        }
        if mask == 0 {
            return Ok(None);
        }
        if mask == u64::MAX
            && children
                .iter()
                .all(|c| c.kind == UNIFORM && c.base == children[0].base)
        {
            // Uniform replies have no previously allocated descendants to roll back.
            return Ok(Some(children[0]));
        }
        Ok(Some(Node::new(
            mask,
            self.append_nodes(&children[..count])?,
            BRANCH,
        )))
    }

    fn brick(&mut self, origin: IVec3) -> Result<Option<Node>, TreeError> {
        let Some(slot) = self.source.block_slot(origin >> 5) else {
            return Ok(None);
        };
        let local = origin & IVec3::splat(31);
        let mut words = [0u32; 64];
        let mut mask = 0u64;
        let mut count = 0;
        for i in 0..64 {
            let p = xyz(i);
            let s = slot.read(local + p);
            if s.is_air() {
                continue;
            }
            if s.shape() == 0
                || usize::from(s.shape()) >= SHAPE_COUNT
                || s.0 & !(Symbol::MATERIAL_MASK | Symbol::SHAPE_MASK) != 0
                || self.config.materials.classes[usize::from(s.material())] != RenderClass::Opaque
            {
                return Err(TreeError::UnsupportedSymbol {
                    position: (origin + p).to_array(),
                    raw: s.0,
                });
            }
            mask |= 1 << i;
            words[count] = u32::from(s.0);
            count += 1;
        }
        if count == 0 {
            return Ok(None);
        }
        if count == 64 && words[0] & 31 == 1 && words.iter().all(|&s| s == words[0]) {
            return Ok(Some(Node::new(u64::MAX, words[0], UNIFORM)));
        }
        let base =
            u32::try_from(self.image.bricks.len()).map_err(|_| TreeError::CoordinateRange)?;
        let end = base
            .checked_add(count as u32)
            .ok_or(TreeError::CoordinateRange)?;
        admit(ArenaKind::Brick, u64::from(end) * 4, self.cap.brick)?;
        self.image.bricks.extend_from_slice(&words[..count]);
        Ok(Some(Node::new(mask, base, BRICK)))
    }
}
