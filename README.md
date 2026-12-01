# Render Lab

基于 Rust 2024 与 Vulkan 1.4 的实验性实时渲染、物理与角色动画引擎（Windows x64）。引擎采用 **ECS 世界模拟 / 增量快照提取与 RDG 编译 / Vulkan RHI 多队列录制** 三阶段流水线，支持 Reverse-Z 可见性缓冲、层级网格簇与稀疏体素细节、通用虚拟阴影图（VSM）、ReSTIR DI + GI-1.2 屏幕预追踪与世界辐射度缓存、GPU 发丝 XPBD，以及对齐虚幻引擎 Mover 2.0 与 UAF（AnimNext）的角色运动与姿态虚拟机。

## 环境要求

- **操作系统与工具链**：Windows x64，Rust 2024（使用仓库锁定的 `Cargo.lock`），C++ 构建工具。
- **图形接口**：Vulkan 1.4 驱动与 Vulkan SDK（构建期通过 `glslangValidator` 或 `glslc` 编译着色器并追踪头文件与宏指纹），需支持 `VK_EXT_descriptor_heap`、`VK_EXT_mesh_shader`、`VK_KHR_acceleration_structure` 与 `VK_KHR_ray_query`。
- **可选组件**：硬件光线追踪管线（`VK_KHR_ray_tracing_pipeline`，用于硬件光线检视）、NVIDIA NGX SDK（设置 `NGX_SDK_ROOT` 启用 DLSS / DLAA）、FFmpeg（用于 MP4 / GIF 录制导出）。

## 快速开始

```powershell
# 打开默认交互窗口（也可追加 --experiment <预设名>）
cargo run --release --locked

# 打开双角色障碍与接触实验（含不同手腕拓扑重定向、弹簧踏板与控制台触碰）
cargo run --release --locked -- --experiment silver-contact-duo

# 打开城市街区 GI-1.2 场景（含流式建筑立面、行道树簇、动态角色 VSM 阴影与 RVO 人群避障）
cargo run --release --locked -- --experiment city-gi

# 打开旗舰全特性边界探测场景（高精度 Cluster LOD 建筑/雕塑、体素化植被、160 名多动作 NPC、物理滑道与双层流式加载）
cargo run --release --locked -- --experiment citadel

# 离线导出固定步长 PNG 或视频序列（支持 --npcs N 调整人群规模）
cargo run --release --locked -- --experiment citadel --npcs 160 --record target/citadel.mp4 --duration 6 --fps 30
```

## 交互控制与调试入口

- **相机导航**：`Tab` 切换 `Orbit`（左键旋转、中键平移、滚轮缩放）与 `FreeFly`（右键观察、`WASD` 水平移动、`Q/E/Space` 升降、`Shift` 加速、`Ctrl` 减速、滚轮调节飞行速度）。
- **受控实体与角色移动**：`IJKL` 在当前相机参考系下驱动受控刚体或角色移动；控制台支持 `drive SIDE FORWARD [camera] [orient|strafe]`、`control [ENTITY]`、`interp [on|off|status]`（高刷固定子步渲染插值）与 `simlod`（三级角色仿真 LOD）。
- **面板与控制台**：在底部控制台输入 `help` 查看全部命令，或运行 `rdg`、`stats`、`schedule profile on`、`memory`、`timeline FILE.json` 检视渲染图、调度批次、显存与 GPU 时间线。

## 文档导航

- [文档总览](docs/README.md) · [实验预设与控制台目录](docs/experiment-catalog.md) · [开发与验证规范](CONTRIBUTING.md)
- **架构设计**：[三线程与模块边界](docs/architecture/README.md) · [ECS 世界与多频时钟](docs/architecture/world-runtime.md) · [Mover、UAF 动画与物理协同](docs/architecture/character-motion.md) · [增量提取与子步插值](docs/architecture/extraction.md) · [RDG 与 Vulkan RHI](docs/architecture/render-graph.md) · [三级流式驻留](docs/architecture/entity-resource-streaming.md)
- **核心算法**：[Mover、UAF 虚拟机与共享物理](docs/algorithms/animation-physics.md) · [可见性缓冲、ReSTIR 与 GI-1.2](docs/algorithms/visibility-lighting.md) · [通用虚拟阴影图](docs/algorithms/virtual-shadow-maps.md) · [混合簇与体素光栅](docs/algorithms/cluster-voxels.md) · [流式虚拟资源](docs/algorithms/virtual-resources.md) · [GPU 发丝模拟](docs/algorithms/hair-simulation.md)
- **场景专题与对照**：[Citadel 边界压测与引擎诊断](docs/citadel-benchmark.md) · [城市漫游与 GI-1.2](docs/city-tour.md) · [流式森林与人群巡逻](docs/forest-library.md) · [与 Unreal Engine 5.8 架构对照](docs/unreal/README.md) · [资产与许可署名](assets/README.md)
