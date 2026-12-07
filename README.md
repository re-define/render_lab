# Render Lab

Render Lab 是 Windows x64 上基于 Rust 2024 和 Vulkan 1.4 的渲染实验框架。世界与模拟发布快照，渲染线程将快照构成渲染图，RHI 线程准备设备资源并提交。窗口、离线截图和无读回基准共用这条渲染路径。[线程与模块边界](docs/architecture/README.md) · [渲染图与设备端](docs/architecture/render-graph.md)

## 构建与启动

安装 Rust MSVC 工具链、C++ 构建工具、带有 `slangc` 的 Vulkan SDK，以及支持项目所需描述符堆、网格着色器、缓冲设备地址、时间线信号量、动态渲染和 synchronization2 的驱动。所有着色器统一使用 Slang（`.slang`）存放在 `shaders/` 分类目录下，可通过 `SLANGC` 指定着色器编译器路径。NGX、DirectStorage 与硬件光追按构建配置和设备能力启用。[构建入口](build.rs) · [Slang / 模块接口 / GPU 粒子架构](docs/architecture/slang-modules-particles.md) · [设备选择](src/rhi/device.rs)

```powershell
cargo build --release --locked
target/release/render-lab.exe --list-experiments
target/release/render-lab.exe --experiment mistwood --tour
```

无参数启动内置 demo。Mistwood 首次运行会在本机烘焙森林数据。窗口控制台的 `help` 列出当前命令，截图使用 GPU 读回，录像需要 FFmpeg。默认巡游 36 秒，可从同一条路线独立测量帧间隔。[森林运行与实测](docs/mistwood.md) · [CLI](src/cli.rs) · [录像](src/recording.rs)

## 场景与测量

| 目标 | 入口 |
| --- | --- |
| 观察森林三角簇与体素切换、风动、8 名巡逻角色及地形碰撞 | [Mistwood](docs/mistwood.md) · [渲染流程](docs/scenes/mistwood-pipeline.md) |
| 测试区域驻留、实体跨格与浮动原点 | [Highlands 与大世界架构](docs/architecture/seamless-large-world.md) · [渲染流程](docs/scenes/highlands-pipeline.md) |
| 组合角色蒙皮、瀑布、直接光、间接光与阴影 | [Citadel 基准](docs/citadel-benchmark.md) · [渲染流程](docs/scenes/citadel-pipeline.md) |
| 查找各场景完整渲染流程对比与全部预设入口 | [全场景渲染流程总览](docs/scenes/README.md) · [实验目录](docs/experiment-catalog.md) |

## 开发与文件

模块默认值位于 `config`，场景选择、可覆盖项和单位见配置文档。实现变更按模块边界接入，并核对相应的测试与说明。[配置](docs/configuration.md) · [贡献规范](CONTRIBUTING.md) · [文档索引](docs/README.md)

`assets` 保存分发的资产与署名。`captures` 保存实验结果。`target/debug` 属于 Cargo 调试构建，可通过 `cargo clean --profile dev` 回收。部分可选基准将外部扫描源、烘焙数据和工具保存在 `target` 下，清理整个目录前应按场景核对重建步骤。[资产清单](assets/README.md) · [森林资产处理](assets/environments/mistwood/README.md) · [可选 PBR 基准重建](captures/pbr-vegetation-audit/replay.md)
