use std::{fmt, hint::black_box, time::Instant};

use voxel::VoxelModel;
use voxel_render::{
    gpu::tree64::{ImageStats, TreeImage},
    scene::BuildConfig,
};

use super::{Backend, Clocks, Measurement, Start, fixture::CAP};

#[derive(Default)]
pub(super) struct Tree(Option<TreeImage>);

pub(super) struct Detail(ImageStats);

impl fmt::Display for Detail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.0;
        let proxies = s.uniform_nodes + s.mixed_bricks;
        write!(
            f,
            "method=whole_snapshot sectors={} branch_nodes={} uniform_nodes={} mixed_bricks={} \
            nodes={} proxies={proxies} node_bytes={} brick_bytes={} proxy_bytes={} native_bytes={}",
            s.sectors,
            s.branch_nodes,
            s.uniform_nodes,
            s.mixed_bricks,
            s.branch_nodes + proxies,
            s.bytes.node,
            s.bytes.brick,
            s.bytes.proxy,
            s.bytes.node + s.bytes.brick + s.bytes.proxy
        )
    }
}

impl Backend for Tree {
    const NAME: &'static str = "tree";
    type Detail = Detail;

    fn prepare(
        &mut self,
        model: &VoxelModel,
        from: Option<u64>,
        start: Start,
    ) -> Measurement<Detail> {
        let snapshot = model.snapshot();
        let captured = Instant::now();
        // 编辑亦全量；当前原型没有 CPU 增量、CoW 树计划或 GPU 安装替身。
        let image = TreeImage::compile(black_box(&snapshot), &BuildConfig::default(), CAP).unwrap();
        black_box(&image);
        let built = Instant::now(); // CPU 镜像在这里已完整可用。
        let previous = self.0.replace(image);
        let prev_revision = previous.as_ref().map(|old| old.stats().revision);
        drop((previous, snapshot));
        let released = Instant::now();

        assert_eq!(prev_revision, from);
        let stats = self.0.as_ref().unwrap().stats();
        assert_eq!(stats.revision, model.version());
        let proxies = u64::from(stats.uniform_nodes) + u64::from(stats.mixed_bricks);
        assert!(proxies > 0 && stats.branch_nodes > 0 && stats.bytes.brick > 0);
        assert_eq!(stats.bytes.proxy, proxies * 8);
        assert_eq!(
            stats.bytes.node,
            (u64::from(stats.sectors) + u64::from(stats.branch_nodes) + proxies) * 16
        );
        Measurement {
            clocks: Clocks {
                start,
                captured,
                localized: captured,
                planned: captured,
                built,
                ready: built,
                released,
            },
            detail: Detail(stats),
        }
    }

    fn check_open_against(&self, full_open: &Self) {
        // 独立编译同一快照，核对所有公开镜像统计；不是 GPU 像素等价证明。
        assert_eq!(
            self.0.as_ref().unwrap().stats(),
            full_open.0.as_ref().unwrap().stats()
        );
    }
}
