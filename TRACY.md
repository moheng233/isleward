# Isleward · Tracy CPU / GPU 采集

`tracy` 是可选 Cargo 特性。普通构建不链接 Tracy，不执行曲线参数，不分配 Tracy 查询集。启用时使用 `tracy-client 0.19.1` / `tracy-client-sys 0.31.0`，请配套 [Tracy 0.15.0](https://github.com/wolfpld/tracy/releases/tag/v0.15.0)。只允许本机 IPv4 连接，按需采集。无需把第三方代码或轨迹放进源码树。

## 自己操作时看实时轨迹

```sh
# macOS：使用原生 Metal，不开启独立 GS0 查询协议
unset BOOTSTARP_GPU_BACKEND BOOTSTARP_GPU_TIMESTAMPS
cargo run --locked --release --features tracy --example workshop
```

在另一个终端运行 `tracy-profiler`，连接 `127.0.0.1:8086`。如端口已占用，启动游戏前设置 `TRACY_PORT=18086`，Profiler 指定相同端口。每个游戏进程同时只连接一个采集端，不要同时运行 CLI 和 GUI 采集。正常退出程序前不要强制结束进程。无采集器时不等连接；想覆盖启动可设置 `ISLEWARD_TRACY_WAIT=1`，最多等 15 秒，超时继续运行。

试着用 O 切换 SSAO，再框选放置、拆除一片体素。对照 `Workshop.EditRequest`、`Workshop.PlanEdit`、`Workshop.Authority`，以及 `Workshop authority revision` / `Workshop published revision` 两条曲线。后者是主机已发布状态，不是显示器扫描输出。可用 `ISLEWARD_TRACY_GPU=0` 在创建设备前显式关闭 Tracy GPU 计时，只录 CPU。

## 一条命令生成离线轨迹

以下脚本需要 Python 3、`lsof`、Cargo 和 `tracy-capture`（也可用 `TRACY_CAPTURE` 指定可执行文件）。在仓库根目录运行，指定**不存在**的输出文件。脚本独立选择本机端口，确认监听者 PID 后才连接。交互模式需正常关闭游戏窗口才会保存。没有 `lsof` 时可直接使用上面的实时方式。

```sh
# 手动操作，正常关窗结束
python3 scripts/record-tracy.py target/manual.tracy workshop

# 自动走实际窗口，完成一次放置和一次拆除
python3 scripts/record-tracy.py target/window.tracy workshop --window-check

# 工坊同材质凹槽 AO 开关对照，截图目录也必须是新目录
python3 scripts/record-tracy.py target/ao.tracy workshop --capture-ao target/tracy-ao-images

# 百艇编辑、GPU Gate 与后台生成真实大岛；离屏没有 Acquire / Present
python3 scripts/record-tracy.py target/fleet.tracy d1_demo --gs0 --fleet 100 --offscreen --gpu-gate --load-island

tracy-profiler target/window.tracy
tracy-csvexport target/fleet.tracy > target/fleet-cpu.csv
tracy-csvexport -g target/fleet.tracy > target/fleet-gpu.csv
tracy-csvexport -u -p target/fleet.tracy > target/fleet-events.csv
```

## 怎么读

| 位置 | 含义 |
|---|---|
| `Host.Update` / `Host.Draw` / `Surface.Acquire` / `Surface.Present` | 窗口回调、等待可用表面与呈现调用。`Present` 返回不代表屏幕点亮。离屏用宿主逻辑帧标记，窗口按事件循环更新帧标记。 |
| `Workshop.*` / `GS0.*` / `D1.*` | 编辑、模拟、准备、绘制编码与主机提交。按调用树查看包含关系，不能把父区间和子区间累加。 |
| `game-worker-*`、`Task.Logic/Render/Background` | 既有任务池任务体，不含排队时间。后台岛屿另分 `Island.Generate`、可选 `Island.Restore` 和 `Island.Plan`。 |
| `Compile.Pack`、`Compile.EncodeWave`、`Compile.EncodeCompact`、`Compile.Submit`、`Compile.Wait` | CPU 输入打包、命令编码、提交、显式等待。等待可能包含队列前序工作，不等于对应 compute shader 耗时。 |
| `GPU.Gather`、`GPU.MeshCountToEmit`、`GPU.Compact`、`GPU.Select` | 紧凑输入邻域装配、计数开始至发射结束的设备区间、几何压紧、前台选版。只在实际执行对应阶段时出现。 |
| `GPU.GBuffer`、`GPU.SSAO`、`GPU.LightingAO`、`GPU.Resolve`、`GPU.Overlay`、`GPU.Blit` | 设备渲染区间。所有体素入口默认经过 SSAO 和 LightingAO，显式关闭 AO 时才走 Resolve。工坊与 GS0 共用叠加器；无叠加内容的 GS0 帧不发 Overlay。Blit 只在有额外拷屏绘制时出现。 |
| Plots | 几何字节、驻留块、每帧重编块和等待次数、SSAO 开关、编辑格数和版本等按宿主上报。`GPU render span ms (readback)` / `GPU compute batch span ms (readback)` 是同一完整批次最晚结束减最早开始，横坐标是回读时刻，不是原始帧。 |

## 计量边界与安全退化

- wgpu `TIMESTAMP_QUERY` 和队列周期给出真实设备时长。**不使用 CPU 编码时间替代 GPU 计时**。没有可用时间戳时只有 CPU。macOS Vulkan 路径不启用 Tracy GPU 查询（MoltenVK 已知崩溃）；不要强制设置 `BOOTSTARP_GPU_TIMESTAMPS=1`。已有 GS0 专用校准协议占用绘制时间戳时优先，不会被 Tracy 覆盖。
- 同一队列共用首批有效末戳与提交完成回调的近似锚点。CPU 对齐有回调延迟及漂移；Tracy GPU 区间在回读时上报，关联的 CPU 起止不代表原始命令编码。不要用跨时钟差值推算队列延迟、输入延迟或扫描输出。Metal 使用具名轨道（绑定没有 Metal 枚举）。
- Metal 的独立计算编码器、顶点阶段与片元阶段可以重叠。每批按真实时间排序，同类重叠事件分到 `#1`、`#2` 等轨道；这不是多条物理队列。**各 Pass 时长不能相加当作帧耗时**。绘制跨度不含独立计算提交、未打点拷贝或系统合成。
- 每个生产者最多 8 组查询槽，每组最多 97 对时间戳，同一阶段最多 12 条轨道。提交完成后搭后续命令解析、异步映射，按序回收；正常帧不为采集等待。退出时才限时排空。`pending` 是尚未回收的批次，`dropped` 是无槽丢批，`invalid` 是时间戳、映射或上报失败等被拒区间，`emitted` 是已发出的区间。检查 stderr 汇总和 CSV 是否一致，非零丢失不得按零耗时统计。
- 采集会改变运行成本，特别是 GPU 时间戳和回读。正式性能结论仍需同负载无采集对照；启动、暖机、抓帧和收尾单列。百艇回放的 541 个 `GS0.Frame` 另有一次暖机绘制，不能按 Profiler 全进程 Frame 集计数直接判断漏帧。

参考：[Tracy 官方手册](https://github.com/wolfpld/tracy/blob/v0.15.0/manual/tracy.tex) · [Rust 绑定与协议版本](https://github.com/nagisa/rust_tracy_client) · [Bevy 的 wgpu 时间戳接入](https://docs.rs/bevy_render/0.19.0/src/bevy_render/diagnostic/tracy_gpu.rs.html) · [GPU 事件排序讨论](https://github.com/bevyengine/bevy/pull/18490)。
