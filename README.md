# Render Lab

Render Lab 是一个用 Rust 编写的 Windows x64 / Vulkan 1.4 实验引擎。同一个 ECS 世界可以驱动角色运动、物理模拟和多个视图。主线程提交场景快照，渲染线程构建 RDG，RHI 线程录制并提交 GPU 工作。窗口通过交换链显示，离屏运行可输出截图、录像与逐帧计数。[架构图与一帧的数据流](docs/architecture/README.md)

## 启动引擎

安装 x64 MSVC Rust 工具链和 Vulkan SDK，把 `glslc` 加入 PATH，或用 `GLSLC` 指定编译器。设备需支持 Vulkan 1.4、`VK_EXT_descriptor_heap`、mesh shader、缓冲设备地址、时间线信号量、动态渲染和同步 2。引擎分别检测 KHR 光追管线、内联 ray query 与 NV 簇加速结构。DLSS/DLAA 还需要构建时配置 NGX SDK，并通过运行时能力检测。[构建脚本](build.rs) · [设备选择](src/rhi/device.rs)

在仓库根目录列出实验并启动森林窗口。

```powershell
cargo run --release --locked -- --list-experiments
cargo run --release --locked -- --experiment forest-library --npcs 8
```

森林窗口按 **R** 播放预设路线，**WASD** 移动，按住**鼠标右键**转向，**F** 重新取景。按 **Enter** 或 **/** 打开控制台。`help` 列出命令，`schedule` 查看系统调度，`rdg` 切换渲染图面板。[完整实验目录](docs/experiment-catalog.md) · [控制台实现](src/console.rs)

## 运行实验与复现测量

| 研究问题 | 入口 | 结果与说明 |
| --- | --- | --- |
| 高精度植被、建筑簇和分页立面在城市远近景如何切换？ | `city`、`city-gi` 窗口与 `city_tour` 离屏回放 | [三分钟实录、街区与行人](docs/city-tour.md) · [同机位直接光、单跳与双跳](docs/city-tour.md#城市的漫反射-gi) |
| 林道上增加角色会怎样影响场景提取？ | `forest-library` 窗口与 `world_residency` 离屏回放 | [录像、人数对照和提取 P95](docs/forest-patrol.md) |
| 怎样确认体素细页、精细贴图和阴影页都参与了最终画面？ | `world_residency` 的 `library-paging` 模式 | [逐帧指标与页包](docs/forest-library.md) |
| 根运动、物理支撑和接触 IK 怎样配合？ | `silver-contact` 和 `movement` | [角色子步协议](docs/architecture/character-motion.md) |
| 岩柱森林里的光照与队列耗时来自哪里？ | `forest-karst` 窗口基准 | [GPU 跨度、队列和窗口帧间隔](docs/architecture/performance.md) |

```powershell
cargo run --release --locked --example world_residency -- library-bench target/forest-64 420 1920 1.25 64
cargo run --release --locked -- --experiment movement --capture target/movement.png --size 640x360
cargo run --release --locked -- --experiment silver-contact --record target/contact.mp4 --fps 30 --duration 5
cargo run --release --locked -- --experiment forest-karst --benchmark 240
```

录像需要 PATH 中的 FFmpeg，也可用 `RENDER_LAB_FFMPEG` 指定。森林回放用固定世界步长并读回完成帧；窗口吞吐取自相邻帧的退役时刻。[文档索引](docs/README.md) · [开发与验证](CONTRIBUTING.md) · [资产库与许可](assets/README.md)
