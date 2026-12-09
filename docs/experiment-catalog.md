# 预设与运行入口

运行 `cargo run --release --locked -- --list-experiments` 列出可直接新建的实验。预设名由同一个注册表提供给 CLI 和文档一致性测试。[预设实现](../src/presets.rs)

| 预设 | 场景内容 | 详细渲染流程 |
| --- | --- | --- |
| `citadel` | 地形、遗迹、森林、水体、NPC、物理竞技场与组合光照。可用 `--npcs 0` 单独观察环境开销。[性能基准](citadel-benchmark.md) | [Citadel 渲染流程](scenes/citadel-pipeline.md) |
| `highlands` | 翠岭朝圣道。默认主轴长 8,192 米，每个道路格配置 14 名行人，相机视觉半径 864 米，预取外延 192 米。沿线组合簇级几何、体素植被、太阳虚拟阴影、运动角色和物理场景。[场景参数](../config/highlands.json) · [驻留与巡游测量](architecture/seamless-large-world.md) | [Highlands 渲染流程](scenes/highlands-pipeline.md) |
| `windward-reach` | [潮汐港穿越验收](windward-reach.md)。12.288 × 1.056 公里海岸、3,072 名居民、分区港村与体素树冠。镜头先看巡检员越过 1,024 米分区边界，再沿港口往返约 4.1 公里。 | [Windward Reach 渲染流程](scenes/windward-reach-pipeline.md) |
| `mistwood` | [雾溪森林](mistwood.md)。3.072 × 3.072 公里，混交林、河谷、林下草丛、巡逻角色、地形碰撞及远景树冠。支持 `--npcs 0..32` 和 `--tour`。 | [Mistwood 渲染流程](scenes/mistwood-pipeline.md) |
| `solstice` | 至日柱廊中庭。同屏综合验证全部 7 类物理光源、程序天空硬件 Cubemap IBL、NVIDIA RTXDI 2-ray ReSTIR DI + GI-1.2 多反弹色溢 + 独立 NRD ReLAX 降噪、UE5 风格 48 B 统一 `BonePose` 骨骼风动林木与 GPU 粒子（纯解耦 `engine.lighting.*` 装配）。[场景实现](../src/experiments/solstice.rs) | [全实验渲染总览](scenes/README.md) |
| `motion-gym` | 动画、物理与 Mover 综合训练场。1 m 标尺白盒场地集成独立 `lab-physics` 物理线程 + 零 `unsafe` 三缓冲交换、离主线程 UAF 并行求值与 Direct-to-Extract 渲染直通、通用 Motion Warping（0.65 / 0.95 / 1.20 m 障碍物翻越 Vault & 1.10 / 1.55 / 2.05 m 高台攀爬 Mantle + 净空检测）、Coyote/缓冲跳跃、`0.25g` 低重力区与刚体/弹簧/转盘交互及 3D 调试线框叠加；支持 `--npcs 0..128` 压测多线程扩展性。[场景实现](../src/experiments/motion_gym.rs) | [全实验渲染总览](scenes/README.md) |

全部场景的横向对比与共享核心 RDG 骨架见[全实验场景渲染流程总览](scenes/README.md)。

```powershell
cargo run --release --locked -- --experiment citadel --npcs 16
cargo run --release --locked -- --scene path/to/world.json
cargo run --release --locked -- --experiment clusters --scene path/to/asset.glb
```

省略预设且没有输入文件时会打开内置 demo。普通文件入口支持保存的 JSON 世界及导入器支持的模型，`clusters` 为文件场景准备簇层级。人口覆盖作用在新建 Citadel 或 Mistwood 时。运行中可通过控制台命令 `open <preset|path>`（或 `open preload <target>`、`regions`、`rebase`）在后台无缝预热并切换大地图，无需重启进程。录制与基准的参数、采样方式和输出见对应示例。[Citadel](citadel-benchmark.md)
