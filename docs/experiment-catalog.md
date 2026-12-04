# 预设与运行入口

运行 `cargo run --release --locked -- --list-experiments` 列出可直接新建的实验。预设名由同一个注册表提供给 CLI 和文档一致性测试。[预设实现](../src/presets.rs)

| 预设 | 场景内容 |
| --- | --- |
| `citadel` | 地形、遗迹、森林、水体、NPC、物理竞技场与组合光照。可用 `--npcs 0` 单独观察环境开销。 |
| `highlands` | 翠岭朝圣道。默认主轴长 8,192 米，每个道路格配置 14 名行人，相机视觉半径 864 米，预取外延 192 米。沿线组合簇级几何、体素植被、太阳虚拟阴影、运动角色和物理场景。[场景参数](../config/highlands.json) · [驻留与巡游测量](architecture/seamless-large-world.md) |
| `city` | 程序化街区、立面分页、行人巡逻与镜头路线。 |
| `windward-reach` | [潮汐港穿越验收](windward-reach.md)。12.288 × 1.056 公里海岸、3,072 名居民、分区港村与体素树冠。镜头先看巡检员越过 1,024 米分区边界，再沿港口往返约 4.1 公里。 |
| `city-gi` | 在 City 场景上启用 GI。 |
| `forest-library` | 大范围森林、区域驻留和细节页，可用 `--npcs N` 指定建场人口。 |
| `mistwood` | [雾溪森林](mistwood.md)。3.072 × 3.072 公里，混交林、河谷、林下草丛、巡逻角色、地形碰撞及远景树冠。支持 `--npcs 0..32` 和 `--tour`。 |
| `silver-contact-duo` | 双角色动画、Mover 与接触反馈。 |
| `hair` | 可切换引导线和发束显示的动态发丝。 |
| `destruction` | 碎片几何、程序化播放与消融材质。 |
| `texture` | 同一场景下比较原始与神经纹理材质。 |
| `gaussian` | 查看内置或自选 G2T 数据的纹理求值。 |

```powershell
cargo run --release --locked -- --experiment citadel --npcs 16
cargo run --release --locked -- --scene path/to/world.json
cargo run --release --locked -- --experiment clusters --scene path/to/asset.glb
cargo run --release --locked -- --experiment melbourne --scene target/melbourne-cbd-depth10
cargo run --release --locked -- --experiment gaussian --scene assets/gaussian/FloorTiles.g2t
```

Melbourne 通过 `--scene` 指定已烘焙的测绘目录。下载、坐标转换和烘焙步骤见[城市测绘场景](melbourne-cbd.md)。

省略预设且没有输入文件时会打开内置 demo。普通文件入口支持保存的 JSON 世界及导入器支持的模型，`clusters` 为文件场景准备簇层级。人口覆盖作用在新建 Citadel、Forest Library 或 Mistwood 时。运行中可通过控制台命令 `open <preset|path>`（或 `open preload <target>`、`regions`、`rebase`）在后台无缝预热并切换大地图，无需重启进程。录制与基准的参数、采样方式和输出见对应示例。[Citadel](citadel-benchmark.md) · [City](city-tour.md) · [Forest Library](forest-library.md)
