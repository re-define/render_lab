# 雾溪森林 · Mistwood Creek

`mistwood` 是一个可直接运行的连续森林世界。默认范围为 3,072 × 3,072 米，由 12 × 12 个 256 米分区构成，每个分区包含 8 × 8 个 32 米格。随仓库分发扫描树、地表贴图和共用原型；首次启动在本机烘焙植被归档和区域数据。缓存目录由 `RENDER_LAB_ASSET_CACHE` 指定。[预设](../src/experiments/mistwood.rs) · [配置](../config/mistwood.json)

![雾溪森林的林下、溪岸、冠层和返回河谷机位](../captures/mistwood/mistwood-views.jpg)

## 运行与观察

```powershell
cargo run --release --locked -- --experiment mistwood --tour
cargo run --release --locked -- --experiment mistwood --npcs 0 --capture clearing.png --size 1280x720 --warmup 120
cargo run --release --locked -- --experiment mistwood --record mistwood.mp4 --tour --duration 36 --fps 30 --size 1280x720 --frame-log forest.jsonl
```

默认巡游约 36 秒，从林下步道出发，靠近溪岸，再升过冠层，最后返回河谷。默认生成 8 名使用动作匹配与 Mover 的巡逻角色，`--npcs` 支持 0 至 32。固定步长录像依赖 FFmpeg，可通过 PATH 或 `RENDER_LAB_FFMPEG` 指定。日志含 GPU 时间、各线程阶段、流送和角色格坐标，编码帧率由录制参数给定。[运行入口](../src/presets.rs) · [角色模拟](../src/experiments/motion/silver/contact/population.rs)

## 林分、地形与分区边界

- 根据河岸距离、地形、林窗和步道净空布置树木。高地以云杉为主，谷地以扫描阔叶树为主，辅以现有的宽冠树。林下另布置蕨类、成片莎草、扫描树桩和岩块。格坐标与种子决定局部布局，加载次序不会改变树的位置。[群落布置](../src/experiments/mistwood/districts.rs)
- 每个区域烘焙静态放置、树干碰撞、视觉网格及树冠代理。近处使用引擎通用区域簇绑定和有预算的几何分页，叶冠混合三角形及体素。远景从各树种真实叶片的空间分布拟合成组枝冠，带上所属格坐标；细节就绪后，树冠代理与详细簇在可视半径内侧 32 米带内按互补的像素覆盖交接；缺失格保留代理。共享原型、渲染策略和驻留算法分别归资产、渲染与流送模块管理。[植物资产](../src/experiments/mistwood/flora.rs) · [树冠生成](../src/experiments/mistwood/crowns.rs) · [区域接口](../src/scene/regions.rs)
- 地表网格与区域碰撞高度场共用 4 米采样及相同的三角形对角线。步道、林下植物与巡游相机沿该表面采样。中央 600 米河段沿用 GPU 水面变形与屏幕空间反射，外围使用按分区裁切的溪水带。两端共享河道中心线、宽度和水位。[地形与水带](../src/experiments/mistwood/terrain.rs) · [动态水面](../src/experiments/effects/river.rs)
- 默认近区视觉半径 112 米，预取外延 48 米，远景半径 880 米。世界密度、人口、风和叶冠像素阈值可在场景配置中调整。仓库测试覆盖负坐标区块接缝、动态与静态河段的边界、多个真实烘焙分区及其体素植物原型。[场景配置](../config/mistwood.json) · [回归测试](../src/experiments/mistwood.rs)

## 巡游实测

默认烘焙生成 133,551 株树，其中云杉 80,929 株、扫描阔叶树 51,460 株、宽冠树 1,162 株。另有 49,404 株蕨类和 153,612 块莎草，每块含 16 丛。538,553 个分区放置条目包含同一株树的不同几何部件及地形碰撞，树木按树干计数。

Ryzen 7 9700X、RTX 5070、Release，1280 × 720，默认 8 名巡逻角色。轨迹长度 1,357 米，经过 9 个视觉分区，8 名角色中有 3 名换过所属 32 米格。36 秒录像共 1,080 帧。日志全程加载失败页数为 0，从第 61 帧开始，未就绪视觉分区计数在每个采样帧均为 0。场景冷启动需要等待首批区块到达。

排除开头 60 帧后，GPU 中位数为 2.90 ms，P95 为 3.57 ms，P99 为 6.58 ms，最大值为 31.24 ms，5 帧超过 16.67 ms。该轮为含输出读回的固定步长录制，同机另有构建任务，不能据此确定交互窗口能够稳定 60 帧。[测量摘要](../captures/mistwood/run-summary.json)

### 为何整片树叶会突然变形

原先区域实例的混合 LOD 遮罩由当帧绘制序号播种。相邻格加入实例表就可能改变已在镜头里的树的序号，使相机附近的叶片重新选择覆盖像素。同时，区域 HLOD 按 32 米格硬切，最多由 16 个八面体枝冠构成的远景树会在一帧里换成带空隙、纹理和风的详细树冠。两种变化都能在页读取正常时发生。[区域实例](../shaders/cluster_tables.comp) · [远景树冠](../src/experiments/mistwood/crowns.rs)

现在区域遮罩由所属世界格生成，浮动原点平移仍沿用同一图案。详细几何和远景代理在 `handoff_m` 宽的带内占用互补的屏幕样本；默认在格包围盒距镜头 112 到 80 米之间完成交接。流送报告格缺失时，代理保留完整覆盖。树冠的远景几何仍是近似，停在过渡带可以看出屏幕门采样。[像素覆盖](../shaders/regional_handoff.glsl) · [HLOD 绘制](../shaders/plain.mesh)

固定步道镜头、关闭风和后处理，8 名 NPC 以零步长驻留。对每个设置预热 224 帧，只将可视半径从 108.058 米调至 108.258 米，跨过镜头前方一个林格的边界。1280 × 720 画面里，任一 RGB 通道变化至少 32/255 的像素，原遮罩加硬切为 **15,283**；单独固定遮罩为 **1,246**；固定遮罩再加 32 米交接带为 **49**。该指标衡量固定镜头处的突变，不衡量运动时的全部闪烁。可运行 `cargo run --release --locked --example mistwood_handoff` 复测当前两种交接设置，结果默认写入 `target/mistwood-handoff`。[对照数据](../captures/mistwood/nanite-occlusion.json)

![相机不动时三种树冠交接的局部对照](../captures/mistwood/handoff-comparison.jpg)

### 两阶段体素遮挡复测

沿用上述 36 秒路线，每轮 1,080 帧，统计第 61 帧起的 1,020 帧。普通光栅测 GPU 时间，独立 compare 轮读取 DDA 次数。为分开判断收益，中间对照只改遮挡管线，保留原遮罩和硬切。[GPU 计数与每轮统计](../captures/mistwood/nanite-occlusion.json) · [UE 源码与本地实现](algorithms/cluster-voxels.md)

| 同路线配置 | 整簇复查淘汰的体素簇 | 砖像素 DDA 求交 | 普通模式 GPU P50 | 普通模式 GPU P95 |
| --- | ---: | ---: | ---: | ---: |
| 改造前 | 1,033 | 823,737,867 | 2.93 / 3.03 ms | 3.67 / 3.60 ms |
| 只改首轮体素深度和深度分桶 | 1,293 | 654,956,021 | 3.16 ms | 3.75 ms |
| 新遮挡管线、稳定遮罩与 32 米交接带 | 1,317 | 593,817,067 | 3.13 / 3.10 ms | 3.64 / 3.81 ms |

新默认配置约有 241 万个体素簇进入整簇遮挡判定，只有约 0.055% 被整体剔除。提前使用已命中的砖像素深度省下了部分求交；分桶、调度和交接带也消耗 GPU 时间。普通模式的两轮 P95 未表现出一致下降。两轮分别有 0 和 5 个 GPU 帧超过 16.67 ms。这是含读回的固定步长巡游，不能据此保证交互窗口稳定 60 帧。

### 改造前的遮挡基线（a289421）

在 RTX 5070 上用相同的 720p 路线、8 名 NPC 和 2.8 px 植被误差另录一轮。用下面的命令可以读取按遮挡来源拆分的计数。全程 1,080 帧，前 60 帧排除，每个比例按余下 1,020 帧的计数总和计算。一个砖覆盖一个像素产生一个候选，多个砖覆盖同一像素会重复计数。[计数定义](algorithms/cluster-voxels.md) · [总量与分段记录](../captures/mistwood/voxel-overlap.json)

```powershell
cargo run --release --locked -- --experiment mistwood --command "vegetation raster compare" --record overlap.mp4 --tour --duration 36 --fps 30 --size 1280x720 --frame-log overlap.jsonl
```

| LOD 筛选后，砖块像素候选的去向 | 次数 | 占 2,314,698,191 个候选 |
| --- | ---: | ---: |
| 原有不透明三角深度足以遮挡 | 954,313,258 | 41.23% |
| 另一实例的体素挡住 | 294,905,368 | 12.74% |
| 同一实例的其他簇挡住 | 124,065,928 | 5.36% |
| 同簇内的体素挡住 | 117,675,770 | 5.08% |
| 进入 DDA 求交 | 823,737,867 | 35.59% |

其他集群的体素额外省去 418,971,296 次求交，占 LOD 筛选后候选的 18.10%。同一实例可以是树冠等渲染部件，一株植物也可以有多个实例。整个路线中，Hi-Z 复查淘汰 1,033 个体素簇，2,406,088 个体素簇仍发出了砖块任务；整簇遮挡剔除率为 0.043%。这些是跨帧累计的工作项，不能换算为 GPU 时间降幅。普通模式的 GPU 时间见上节。

## 参考与资产

Epic 的 Electric Dreams 使用地形规则、程序化群落与手工组合构建环境，官方 4 × 4 公里样例地图注明关闭流送。《巫师 4》引擎演示展示了密集植被与快速几何流送。雾溪森林使用项目自身的区域系统；几何、布置、路线和测量来自本项目。[Electric Dreams](https://dev.epicgames.com/documentation/unreal-engine/electric-dreams-environment-in-unreal-engine) · [Epic 演示介绍](https://www.unrealengine.com/news/all-the-big-news-and-announcements-from-the-state-of-unreal-2025)

扫描树源数据约 206 万三角形。分发的紧凑版保留树枝、叶冠和树干三种表面，共 117,998 三角形，包含基色、切线空间法线和 ARM 纹理。地区实例共享派生几何。地表使用 Forest Floor 的 1K 基色和 ARM 图。署名、下载源和重新处理方法见[资产说明](../assets/environments/mistwood/README.md)。

## 范围

近处动态树叶、远景枝冠代理、局部地形碰撞和巡逻角色可在同一段巡游观察。地形按 4 米采样，区域外围的水面采用静态近似。树种来自少数复用原型，远处不会保留逐叶细节。本场景的观测值只适用于所列设备、质量设置和路线。
