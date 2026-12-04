# Render Lab

Render Lab 是 Windows x64 上的 Rust 2024 与 Vulkan 1.4 渲染实验框架。CLI、窗口和离线捕获共用一个世界、模拟调度器和渲染图。Citadel 在同一帧组合区域流送、植被簇、角色蒙皮、瀑布、直接光、间接光和角色阴影。[帧入口](src/engine.rs) · [场景入口](src/experiments/citadel.rs)

Highlands 用一条 60 秒路线验证原生分区流送、角色跨格和浮动原点。引擎与实验模块的职责、已测帧时间及当前限制见[大世界架构](docs/architecture/seamless-large-world.md)。

森林大世界可从 [雾溪森林](docs/mistwood.md) 启动，支持窗口巡游、固定路线录制和巡逻人口覆盖。

## 构建与运行

准备 Rust MSVC 工具链、C++ 构建工具、提供 `glslc` 的 Vulkan SDK 和 Vulkan 1.4 驱动。设备选择要求描述符堆、网格着色器、设备缓冲地址、时间线信号量、动态渲染和 synchronization2。硬件光追、簇级加速结构按设备能力选择。构建器接受 `GLSLC` 路径；可选 NGX 和 DirectStorage 集成分别读取 `RENDER_LAB_NGX_SDK`、`RENDER_LAB_DSTORAGE_SDK`。[构建脚本](build.rs) · [设备选择](src/rhi/device.rs)

```powershell
cargo run --release --locked -- --list-experiments
cargo run --release --locked -- --experiment citadel
cargo run --release --locked -- --experiment highlands --tour --size 1280x720
cargo run --release --locked -- --experiment citadel --npcs 16 --size 640x360 --warmup 8 --capture target/citadel.png
```

无参数时打开演示世界。窗口可切换 Orbit / FreeFly 相机，控制台输入 `help` 查看命令。PNG 截图走 GPU 读回路径，MP4 录制需要 FFmpeg。[CLI](src/cli.rs) · [窗口](src/ui.rs) · [录制](src/recording.rs)

## 开发入口

| 任务 | 入口 |
| --- | --- |
| 调整模块默认参数、运行自己的配置 | [配置文件与优先级](docs/configuration.md) |
| 查找场景或公开命令 | [实验目录](docs/experiment-catalog.md) |
| 了解世界、动画、Mover、物理与帧图如何连接 | [架构总览](docs/architecture/README.md) |
| 查看 Citadel 性能数据与复现方式 | [Citadel 测量](docs/citadel-benchmark.md) |
| 修改代码、文档和测试 | [贡献规范](CONTRIBUTING.md) · [文档索引](docs/README.md) |
| 查询模型、动作和纹理来源 | [资产与署名](assets/README.md) |
