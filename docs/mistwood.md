# 雾溪森林 · Mistwood Creek

`mistwood` 是一个可直接运行的连续森林世界。默认范围为 3,072 × 3,072 米，由 12 × 12 个 256 米分区构成，每个分区包含 8 × 8 个 32 米格。随仓库分发扫描树、地表贴图和共用原型；首次启动在本机烘焙植被归档和区域数据。缓存目录由 `RENDER_LAB_ASSET_CACHE` 指定。[预设](../src/experiments/mistwood.rs) · [配置](../config/mistwood.json)

![雾溪森林的林下、溪岸、冠层和返回河谷机位](../captures/mistwood/mistwood-views.jpg)

## 运行与观察

```powershell
cargo run --release --locked -- --experiment mistwood --tour
cargo run --release --locked -- --experiment mistwood --npcs 0 --capture clearing.png --size 1280x720 --warmup 120
cargo run --release --locked -- --experiment mistwood --record mistwood.mp4 --tour --duration 36 --fps 60 --size 2560x1440 --frame-log forest.jsonl
cargo run --release --locked --example windward_pacing -- --mistwood --gpu-only forest-pacing.jsonl 36 60
```

默认巡游约 36 秒，从林下步道出发，靠近溪岸，再升过冠层，最后返回河谷。默认生成 8 名使用动作匹配与 Mover 的巡逻角色，`--npcs` 支持 0 至 32。固定步长录像依赖 FFmpeg，可通过 PATH 或 `RENDER_LAB_FFMPEG` 指定。日志含 GPU 时间、各线程阶段、流送和角色格坐标，编码帧率由录制参数给定。[运行入口](../src/presets.rs) · [角色模拟](../src/experiments/motion/silver/contact/population.rs)

## 林分、地形与分区边界

- 根据河岸距离、地形、林窗和步道净空布置树木。高地以云杉为主，谷地以扫描阔叶树为主，辅以现有的宽冠树。林下另布置蕨类、成片莎草、扫描树桩和岩块。格坐标与种子决定局部布局，加载次序不会改变树的位置。[群落布置](../src/experiments/mistwood/districts.rs)
- 每个区域烘焙静态放置、树干碰撞和地表视觉网格。默认在整个树木可视范围内共享原型三角簇与体素，按预算读取细层。区域代理对照模式会额外烘焙带所属格坐标的分块树冠，在 32 米交接带内与近处详细树冠使用互补覆盖。共享原型、渲染策略和驻留算法分别归资产、渲染与流送模块管理。[植物资产](../src/experiments/mistwood/flora.rs) · [树冠生成](../src/experiments/mistwood/crowns.rs) · [区域接口](../src/scene/regions.rs)
- 地表网格与区域碰撞高度场共用 4 米采样及相同的三角形对角线。步道、林下植物与巡游相机沿该表面采样。中央 600 米河段沿用 GPU 水面变形与屏幕空间反射，外围使用按分区裁切的溪水带。两端共享河道中心线、宽度和水位。[地形与水带](../src/experiments/mistwood/terrain.rs) · [动态水面](../src/experiments/effects/river.rs)
- 原生植被与地形视觉半径均为 880 米，植被放置的预取外延为 48 米。世界密度、人口、风和叶冠像素阈值可在场景配置中调整。仓库测试覆盖负坐标区块接缝、动态与静态河段的边界、多个真实烘焙分区及其体素植物原型。[场景配置](../config/mistwood.json) · [回归测试](../src/experiments/mistwood.rs)

## 默认森林的帧间隔

RTX 5070，Release 构建，8 名 NPC，880 米原生植被视距，2.8 像素植被误差，TAA。急转测试在原地先转至 +90°，第 12 秒切至 −120°。急转窗口取目标时刻 720–743；整段急转的统计排除前 4 秒。巡游沿同一条 36 秒路线，排除前 1 秒。帧间隔取相邻帧在引擎端完成的墙钟时间。下表使用三线程、无窗口呈现、无像素读回。完成帧数包含启动段。[测试程序](../examples/windward_pacing.rs) · [逐轮统计与队列对照](../captures/mistwood/turn-and-tour-pacing.json)

| 场景 | 改前记录 | 改后独立复测 |
| --- | ---: | ---: |
| 1620 × 895 急转窗口最慢完成间隔 | 原始捕获 187.50 ms，旧程序复跑 31.23 ms | 18.97 / 18.45 / 29.75 / 17.90 ms |
| 急转窗口 RHI 准备峰值 | 原始捕获 162.53 ms | 1.55 / 1.52 / 1.37 / 1.61 ms |
| 2560 × 1440 巡游完成帧数 / 2,160 | 2,053 / 2,062 | 2,132 / 2,132 / 2,134 |
| 巡游完成间隔 P95 | 23.74 / 25.55 ms | 22.46 / 22.62 / 21.99 ms |
| 巡游最慢完成间隔 | 317.50 / 336.94 ms | 36.01 / 34.28 / 29.97 ms |
| 巡游超过 33.33 ms 的间隔 | 14 / 12 | 1 / 1 / 0 |
| 巡游 RHI 记录的设备本地分配峰值 | 4,659 / 4,823 MiB | 2,045 / 2,044 / 2,046 MiB |

四轮急转窗口的五个主要簇列表分配次数和同步释放时间都为零。历史颜色与深度绑定耗时上界为 0.006 ms。另跑一次 1620 × 895 窗口呈现，急转窗口最慢 19.66 ms。三轮巡游均无视觉分区缺口或失败页，GPU span P95 为 15.16 / 15.57 / 14.31 ms。最后一轮巡游的帧间隔 P99 为 25.09 ms。帧间隔 P95 仍超过 60 Hz 的 16.67 ms 预算。

- 渲染端按区域批次的最近可能距离和已驻留组的投影误差计算列表上界。屏外批次提供物理容量提示。RHI 可在预算内预留空间，描述符和间接命令按可见工作量设置。[簇列表](../src/render/geometry/clusters/gpu.rs) · [区域边界](../src/render/geometry/clusters/gpu/regions.rs)
- RHI 轮换已退役帧槽。大型工作缓冲可跨过一次生产者缺席，预算压力下可回收。急转时 TAA 的颜色、深度和标签复用原存储，着色器检查 GPU 历史代次。[帧槽](../src/rhi/slot.rs) · [TAA](../shaders/post/taa.slang)
- 相同资源改动下，旧队列估计器的巡游 P95 为 29.77 / 29.83 ms。强制单队列对照得到 22.21 ms。当前自动选择把驱动提交额外批次的实测成本计入预计收益，仍支持显式队列设置。[队列成本估计](../src/rhi/queues.rs)

复测急转时打开逐资源计时。巡游时关闭该选项，保留主线程和 GPU pass 统计。

```powershell
$env:RENDER_LAB_PROFILE_MAIN = '1'
$env:RENDER_LAB_PROFILE_PASSES = '1'
$env:RENDER_LAB_PROFILE_RESOURCES = '1'
cargo run --release --locked --example windward_pacing -- --mistwood --gpu-only --turn target/forest-turn.jsonl 16 60 1620x895
Remove-Item Env:RENDER_LAB_PROFILE_RESOURCES
cargo run --release --locked --example windward_pacing -- --mistwood --gpu-only target/forest-tour.jsonl 36 60 2560x1440
```

## 体素出现的条件

只有烘出了体素替代层的植物部件才有这条路径。烘焙时比较三角简化误差、体素尺度、覆盖和砖块容量；同一原型可以包含三角簇和体素簇。运行时每簇用世界误差乘以焦距（像素），除以镜头到包围球近侧的距离，得到屏幕投影误差。默认阈值为 2.8 px，细化权重在 2.30–3.30 px 间平滑变化。已驻留的细层可接替粗层；细页未到时，粗层继续覆盖。叶片的单个体素在屏幕上的宽度没有 2.8 px 的硬上限。控制台 `vegetation view paths` 以蓝色标记实际命中的体素、橙色标记参加调试着色的三角形，`vegetation view beauty` 恢复材质。[细化权重](../shaders/geometry/cluster.slang) · [驻留判断](../shaders/geometry/cluster_cull.slang) · [路径着色](../shaders/materials/resolve.slang)

在相同的 4K 镜头、零风、160 帧预热下，完整 Island Tree 01 的自动模式发出 29,732 个植物体素簇与 43,336 个植物三角簇。切换 `vegetation triangles` 后体素簇为 0、植物三角簇为 1,502,543。前景叶冠在自动模式下可见方块，纯三角模式能够分辨细枝和叶缘。这一强制模式还会收紧三角细节误差，适合做外观对照。[两种表示与调试着色](../captures/mistwood/foliage-path-comparison.png)

## 植被画质与参考场景

核对 Epic 的 UE 5.7 分支（提交 `0bcfaffa`）及 UE 5.8.4 源码，`UHLODBuilderInstancing` 将源组件交给实例批处理器，`UHLODBuilderMeshSimplify` 用源组件包围范围和最近可见距离估算代理占屏大小，再创建代理网格。子系统随源格显隐切换 HLOD，对要求预热的对象可提前请求 Nanite 和虚拟纹理资源。Nanite Foliage 另有资产内层级，构建时在子簇的简化误差和体素尺度之间取舍，运行时按视图投影选择簇。分区大小和叶片细节分别由这两层控制。[Epic HLOD Layers](https://dev.epicgames.com/documentation/unreal-engine/world-partition-hierarchical-level-of-detail-in-unreal-engine) · [UE 5.7 代理生成](https://github.com/EpicGames/UnrealEngine/blob/0bcfaffa52e9557258dbd388835ac7668fe864a4/Engine/Plugins/Editor/WorldPartitionHLODUtilities/Source/Private/WorldPartition/HLOD/Builders/HLODBuilderMeshSimplify.cpp#L76-L111) · [UE 5.7 体素选择](https://github.com/EpicGames/UnrealEngine/blob/0bcfaffa52e9557258dbd388835ac7668fe864a4/Engine/Source/Developer/NaniteBuilder/Private/ClusterDAG.cpp#L1004-L1040) · [Epic Nanite Foliage](https://dev.epicgames.com/documentation/unreal-engine/nanite-foliage)

雾溪的扫描树保留 117,998 个三角形，云杉和宽冠树使用程序化原型和固定基色；树叶使用 PBR 材质。`leaf_transmission` 控制叶片、蕨与草的薄片漫透射，默认 0.35；原型三角面和体素表面都走同一材质。直接透射使用反侧光照余弦，环境漫反射按透射比例在正反面之间分配，树干与地面保持零透射。区域 VSM 使用简化轮廓，场景雾按观察距离混色。要呈现秋季阔叶林，还需要可见的单叶与枝组、连续草层、树冠透光投影和贴地受光雾。[扫描资产](../assets/environments/mistwood/README.md) · [PBR 直接光](../shaders/materials/pbr_scene_impl.slang) · [区域阴影](../src/render/lighting/shadows/regional.rs) · [距离雾](../shaders/lighting/ibl/vegetation_sky.slang)

## 参考与资产

Epic 的 Electric Dreams 使用地形规则、程序化群落与手工组合构建环境，官方 4 × 4 公里样例地图注明关闭流送。《巫师 4》引擎演示展示了密集植被与快速几何流送。雾溪森林使用项目自身的区域系统；几何、布置、路线和测量来自本项目。[Electric Dreams](https://dev.epicgames.com/documentation/unreal-engine/electric-dreams-environment-in-unreal-engine) · [Epic 演示介绍](https://www.unrealengine.com/news/all-the-big-news-and-announcements-from-the-state-of-unreal-2025)

扫描树源数据约 206 万三角形。分发的紧凑版保留树枝、叶冠和树干三种表面，共 117,998 三角形，包含基色、切线空间法线和 ARM 纹理。地区实例共享派生几何。地表使用 Forest Floor 的 1K 基色和 ARM 图。署名、下载源和重新处理方法见[资产说明](../assets/environments/mistwood/README.md)。

## 范围

原生三角簇与体素树冠、局部地形碰撞和巡逻角色可在同一段巡游观察。地形按 4 米采样，区域外围的水面采用静态近似。树种来自少数复用原型，远处不会保留逐叶细节。本场景的观测值只适用于所列设备、质量设置和路线。

区域代理交接、不同分区尺寸、体素遮挡及两种完整扫描树的历史实验见[历史对照实验](mistwood-benchmarks.md)。
