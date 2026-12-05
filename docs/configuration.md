# 模块配置

在项目内运行时，可直接编辑下表中的 JSON，再重启进程。部署时可把文件放在可执行文件旁的 `config/`。要让不同测量使用独立参数，在启动进程前设置 `RENDER_LAB_CONFIG_DIR`。路径选择与文件解析集中在[加载器](../src/config.rs)。

1. 若设置了 `RENDER_LAB_CONFIG_DIR`，使用该目录。无效的目录会报错。
2. 否则，优先使用可执行文件旁的 `config/`；没有该目录时，使用构建时项目根目录下的 `config/`。
3. 在选中的目录中找不到某个模块文件时，该模块使用编译时内置的同名文件。已存在的文件若读取或解析失败会报错。覆盖时复制整份模块文件，再修改所需字段。

| 模块文件 | 参数及作用范围 |
| --- | --- |
| [engine.json](../config/engine.json) | 自动选择 worker 数的上下限、RHI 等待帧与空闲流送轮询时间（毫秒）。显式的 `RENDER_LAB_WORKERS` 可覆盖自动选择。 |
| [rhi.json](../config/rhi.json) | 持久缓冲和最优布局图像使用独立 TLSF 池，标准块 `persistent_heap_mib` 默认 128 MiB，小资源可以使用较小的块。跨帧槽缓冲堆每块默认 128 MiB，图像堆每块默认 16 MiB，由 `transient_heap_mib` 和 `transient_image_heap_mib` 指定。空块保留 `standby_submissions` 次提交，默认 120；达到内存压力水位时提前回收。 |
| [woodland.json](../config/woodland.json) | Woodland 专题的树木、分块与细节页流送配置。 |
| [silver-motion.json](../config/silver-motion.json) | Silver 角色实验的运动参数。 |
| [citadel.json](../config/citadel.json) | 新建 Citadel 的人口、巡游时长、层开关、灯光、GI、植被、VSM 基础尺度、区域视距与簇页预算。`--npcs` 可单次覆盖人口。 |
| [outline.json](../config/outline.json) | 普通物体描边与视图选择的宽度、相对深度阈值及几何偏置。角色场景还可提供自己的风格设置。 |
| [streaming.json](../config/streaming.json) | `regions` 管理视距、接触预取、区域任务并发和 CPU 暂存额度。`rows_per_tick` 和 `row_budget_ms` 限制单次驻留更新的实体切换工作。`shared` 与场景页设置共同限制 GPU 页读取、复制、阴影更新和常驻量。`texture_pages` 单独限制照片瓦片的请求、上传、在途和物理页数，每页 64 KiB。 |
| [melbourne-cbd.json](../config/melbourne-cbd.json) | 测绘城市加载器直接按工作目录路径 `config/melbourne-cbd.json` 读取此文件（不经过 `RENDER_LAB_CONFIG_DIR`），并将其原始字节随测绘输入一并参与烘焙目录哈希计算。可设置视觉范围（米）、太阳及场景组件。[加载器](../src/experiments/melbourne.rs) |
| [mistwood.json](../config/mistwood.json) | 雾溪森林的世界范围、密度、人口、视觉与预取距离。`visual_sector_size_m` 选择 256 或 512 米的视觉加载包。默认 `native_canopy_only` 让全视距树冠使用原型簇和体素；区域代理对照模式使用交接带宽 `handoff_m`。`foliage_error_px` 控制叶冠像素误差，`leaf_transmission` 控制叶片漫透射（0–1）。可用 `scan_tree_model` 指向已处理的三部件树木 GLB。另可设置风和巡游时长。 |
| [highlands.json](../config/highlands.json) | Highlands 的世界原点、格数、放置和地形扇区大小、开场细化上限、视距、路上居民密度、太阳阴影与簇页预算。 |
| [windward-reach.json](../config/windward-reach.json) | 潮汐堤道的世界原点、格数、可视与预取距离、行走速度以及镜头和信标的周期。 |
| [windward-shadows.json](../config/windward-shadows.json) | 区域太阳阴影的最细页宽和单网格投影轮廓的三角形目标数。每帧可更新的页数受 streaming.json 的阴影预算约束。 |
| [windward-residents.json](../config/windward-residents.json) | 巡检员起点、巡逻范围、步速和步幅，货箱的位置和质量，以及沿线每个格的居民人数、人行带中心、速度区间和巡游半径。烘焙目录按生效的居民参数与原型内容选择。 |
| [cluster_lod.json](../config/cluster_lod.json) | `shadow_page_budget` 指定单帧光追几何可选择的 CLAS 页数上限，默认 163,840，最小为 1。场景可在 Cluster LOD 设置实体写入 `lab.cluster_lod.shadow_page_budget` 覆盖。GPU 同时受实际缓存槽和构建暂存容量约束。 |
| [animation.json](../config/animation.json) | 动画模拟 LOD 开关及距离、Silver 的加速/制动/转向响应率，以及惯性过渡的衰减率与时长。距离以米计，响应率以每秒计。 |
| [movement.json](../config/movement.json) | 平面角色和普通刚体各固定时钟的默认频率（`fixed_step_hz`）与单帧最大子步数（`max_fixed_steps`），新角色的质量、跳跃冲量、台阶高度、可走表面的最小法线 Y 分量、牵引/空中控制、人群邻居搜索半径，以及角色和线性刚体各自的接触摩擦。 |
| [physics.json](../config/physics.json) | 默认重力、胶囊尺寸、肢体求解子步频率与迭代数、弹簧质量、刚度、阻尼和行程。场景中已显式赋值的物体可以拥有自己的参数。 |
| [skinned_lod.json](../config/skinned_lod.json) | 蒙皮几何 LOD 的屏幕投影跨度阈值（像素）、光线几何参与距离（世界单位）。场景组件 `render.skinned_lod` 可覆盖。 |
| [toon.json](../config/toon.json) | 新角色场景的描边模式与宽度（像素）、光向角（度）、明暗阈值，以及图像边缘深度阈值和几何描边深度偏移。Citadel 建场时会关闭角色默认的 image 模式。 |
| [hair.json](../config/hair.json) | 新建发丝场景的风、刚度和头部运动开关。运行中可用 `hair` 命令调整。 |
| [audio.json](../config/audio.json) | 引擎启动时使用的最大并发声部与初始总音量，音量范围为 0 到 1。 |
| [capture.json](../config/capture.json) | CLI 离线截图与录制的默认宽高、预热帧数、帧率、时长及第二视图偏航角，显式 CLI 参数优先。 |

## 在 PowerShell 中做一次独立对照

以下命令在项目根目录执行。示例只覆盖建场人口，其他模块使用该构建的内置默认值。

```powershell
$configDir = New-Item -ItemType Directory -Force target/config-16-npcs
$settings = Get-Content -Raw config/citadel.json | ConvertFrom-Json
$settings.default_npcs = 16
[System.IO.File]::WriteAllText((Join-Path $configDir.FullName 'citadel.json'), ($settings | ConvertTo-Json -Depth 16))
$env:RENDER_LAB_CONFIG_DIR = $configDir.FullName
cargo run --release --locked -- --experiment citadel
Remove-Item Env:RENDER_LAB_CONFIG_DIR
```

模块文件提供默认值。已经保存在世界中的字段随世界恢复，部分旧组件缺失的字段按各自迁移规则补全。场景组件、实际启动命令或运行期控制台命令都可能改变最终生效值。几何资产的坐标和时间线、页包布局、着色器绑定以及历史存档兼容值按各自格式维护。[存档与时钟](architecture/world-runtime.md) · [代码与文档规范](../CONTRIBUTING.md)
