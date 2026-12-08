# 三角簇、体素砖与屏幕误差

三角簇、加权蒙皮簇、`4×4×4` 稀疏体素砖如何与普通网格、区域 HLOD、水面共享同一份 64 位可见性缓冲、`ShadeItem[]` 表面表及 `surfaceTriangle(...)` 重建链路（以及与 VSM/半透明的接缝），详见[多几何统一管线](../architecture/unified-geometry.md)。

## 蒙皮三角形接入虚拟几何

`cargo run --release --example cook_skinned_scene -- INPUT.gltf OUTPUT_DIRECTORY` 导入角色，给使用骨骼的不可变网格分别生成 `.clod`、可选的 `.pages/.index` 和保留原有实例、骨架、材质及动作绑定的 `scene.json`。多名角色可以引用同一几何资产。程序内可直接调用 `archive::cook_skinned_world`。[预处理入口](../../src/render/geometry/clusters/archive.rs) · [命令行示例](../../examples/cook_skinned_scene.rs)

1. 离线阶段在绑定姿势上生成簇 DAG。简化器比较归一化权重，锁定跨骨骼影响集合的边界顶点及各关节的轴向极值（对加权角色与木质树干/枝干网格均启用 `skin_attributes` 接缝锁定）。常驻层和细节页都携带位置、法线、UV 和骨骼权重；同时为每个簇烘焙仅引用骨骼的最大局部振幅上界，配合运行期逐角色/逐物种最大骨骼位移收紧簇级包围球，消除保守全角色包围球膨胀。
2. **全引擎统一 48 字节 `BonePose`（`float3x4`）骨骼 ABI**（参考 UE5 Nanite Skeletons）：普通预蒙皮（[skin.rs](../../src/render/geometry/skin.rs) / [skin.slang](../../shaders/geometry/skin.slang)）、Nanite 角色集群骨骼（[skeleton.rs](../../src/render/geometry/clusters/gpu/skeleton.rs)）与 Nanite 植被骨骼风动（[plants.slang](../../shaders/geometry/plants.slang)）共用完全一致的 48 B 对象空间行主序 `float3x4` 骨骼姿态格式。植被摒弃 WPO 与逐实例调色板，采用按物种去重的 **32 相位循环风动骨骼库**（树干与树冠若共享同一 `PlantBone` 骨架自动去重共用 1 份切片，整片森林显存开销仅 $O(\text{species})$），并以每视图双缓冲（`Wind pose bank A/B`）实现零拷贝上一帧历史姿态交换。
3. 统一的 `cluster.mesh`（无独立 `cluster_plant.mesh` 变体）对选中簇执行统一线性混合蒙皮（含逆转置法线矩阵），可见性缓冲保存实例、簇和三角形 ID。着色从同一页经 [surface.slang](../../shaders/materials/surface.slang) 恢复表面，运动向量经 [surface_motion.slang](../../shaders/geometry/surface_motion.slang) 使用同一三角形和上一帧 48 B 骨骼姿态重建前一位置。[GPU 姿态](../../src/render/geometry/clusters/gpu/skeleton.rs) · [普通预蒙皮](../../src/render/geometry/skin.rs) · [风动骨骼库](../../shaders/geometry/plants.slang) · [着色](../../shaders/materials/surface.slang) · [运动向量](../../shaders/geometry/surface_motion.slang)

共享页池按预算上传 GPU 三角形细页。读取归档时 CPU 仍保留完整源网格，供回退绘制、阴影及源拓扑查询使用。glTF 导入读取 `JOINTS_0/WEIGHTS_0`。动态 morph 网格沿用动画模块的可写表面，透明覆盖和需要原始拓扑的描边沿用现有绘制路径。

簇层级允许同一个资产在不同实例和视图中选择不同细节。植物还可在适合的内部区域用稀疏体素表示。节点保存边界、误差、替换关系及绘制载荷引用；骨骼风变形和保守边界影响实际可见性。[层级准备](../../src/render/geometry/clusters.rs) · [混合层级](../../src/render/geometry/clusters/bvh/voxels.rs)

## 离线构建

构建器收集子级三角与既有体素，对候选父区域估算三角简化误差、体素尺寸和覆盖差异，使父级误差不小于子级下界。有限射线采样得到候选表面的 UV、法线、覆盖和骨骼信息，最后只保留有效体素。每个 4×4×4 砖用 64 位占用掩码表示 64 个单元，属性另存。芯片侧 DDA 使用相同的坐标和位顺序，该布局与烘焙格式必须同步。[子级收集](../../src/render/geometry/clusters/bvh/voxels/children.rs) · [采样](../../src/render/geometry/clusters/bvh/voxels/sampling.rs) · [砖编码](../../src/render/geometry/clusters/bvh/voxels/bricks.rs)

## 一帧的选择与绘制

虚拟几何页的反馈先区分已达到细化阈值的请求和预取，再按投影半径排序。投影误差用于同一半径档内的优先级。仍被请求的驻留组在同一细化优先级内享有有限的投影半径加权，降低小幅镜头变化引起的页替换。细组的祖先依赖仍由流送器按整组预留。[反馈评分](../../shaders/geometry/cluster_feedback.slang) · [流送准入](../../src/streaming/policy.rs)

逐帧驻留表由同一个单位掩码生成可绘制标志和三种工作量上界，分别对应候选簇、体素簇和砖任务。区域批次使用实例原点包围盒、最大变换尺度和组的投影包围球，算出该批次可能触发 GPU 细化的最低误差。按误差排序的驻留组累计表给出候选簇、体素簇和砖任务的保守上界。普通场景实例沿用每实例驻留上界。范围内被视锥排除的批次仅向簇列表提供可选的物理容量提示，描述符范围与间接绘制仍按可见批次设置。上界包括可能在交接带同时绘制的所有驻留层。没有驻留的细组仍参与空间查询以提交反馈，但不会写入候选或光栅队列。[驻留表](../../src/render/geometry/clusters/paging.rs) · [工作列表](../../src/render/geometry/clusters/gpu.rs)

1. 收集场景实例和 `WorldIndex` 区域原型绑定，区域模型随不可变代理页驻留。CPU 按视图可视半径提交最长 64 行的连续范围，GPU 展开实例表并执行视锥和簇剔除。遍历簇层级时，GPU 根据模型尺度、到边界的距离、投影焦距和组误差决定是否细化。细组及必需祖先均驻留时才替换父层。缺页会发出未来帧的请求。[实例与遍历](../../src/render/geometry/clusters/gpu.rs) · [区域范围](../../src/render/geometry/clusters/gpu/regions.rs) · [页状态](../../src/render/geometry/clusters/paging.rs)
2. 首轮用历史 Hi-Z 将被遮挡的簇暂缓。通过的三角形写入当前深度，体素任务按簇中心的相机前向深度分成 256 个对数桶（10–1,000 米，两端钳位）。GPU 统计各桶的砖任务数，计算前缀和，按由近到远的桶顺序生成间接工作索引。桶内顺序由 GPU 调度决定。[集群遮挡](../../shaders/geometry/occlusion.slang) · [分桶](../../shaders/geometry/brick_bins.slang) · [工作重排](../../shaders/geometry/brick_bin_scatter.slang)
3. Compute 路径用已画三角深度初始化每像素胜者，随后绘制首轮体素。中间 Hi-Z 直接读取胜者的 Reverse-Z 深度。只有实际射中占用体素的像素会提供遮挡，树冠空隙仍能看到后面。网格光栅路径直接将首轮砖写入深度图。用这一轮的 Hi-Z 复查暂缓的簇，补绘三角形及体素。Compute 路径最后合并补绘的三角深度、解析胜者并发布可见性。最终深度用于下一帧。[两阶段绘制](../../src/render/geometry/clusters/gpu.rs) · [深度归约](../../shaders/geometry/hiz.slang) · [胜者解析](../../shaders/geometry/brick_resolve.slang)

### 重叠树冠在哪一层被剔除

簇的保守包围盒投影必须整体被挡住，Hi-Z 才能省掉该簇的所有砖任务。部分被挡住的簇仍须投影砖。Compute 光栅逐像素比较砖最近深度与已有胜者，确定该像素的整个砖都在后面时跳过逐格求交（DDA）。桶排序增加先写入近处遮挡物的机会。[整簇测试](../../shaders/geometry/occlusion.slang) · [像素求交](../../shaders/geometry/brick_raster.slang)

`vegetation raster compare` 会重放相同砖任务，并区分三角深度足以解释、其他实例体素、同实例其他簇体素、同簇体素四种提前退出。四者之和是 `Brick early depth rejects`。通过覆盖筛选的砖像素数等于这一项加 `Brick DDA calls`；覆盖筛选同时包含 DAG 混合和可选的区域交接。最终整簇淘汰看 `Hi-Z rejected voxel clusters`。对比模式额外重放硬件网格光栅，正式耗时使用普通模式。[计数器](../../src/render/geometry/clusters/gpu/bricks.rs)

实现参考 Epic 官方 UE 5.8.4 的 `FRenderer` 主/补绘阶段、`BuildHZBFurthest` 和体素深度分桶。本引擎沿用自己的可见性编码、4³ 稀疏砖和 RDG 资源模型。源码链接需要 Epic 仓库访问权限。[UE 两阶段装配](https://github.com/EpicGames/UnrealEngine/blob/f45729c0b6f097038e72b52d366a62baeca3275b/Engine/Source/Runtime/Renderer/Private/Nanite/NaniteCullRaster.cpp#L7008) · [深度桶选择](https://github.com/EpicGames/UnrealEngine/blob/f45729c0b6f097038e72b52d366a62baeca3275b/Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf#L316) · [桶前缀和及分配](https://github.com/EpicGames/UnrealEngine/blob/f45729c0b6f097038e72b52d366a62baeca3275b/Engine/Shaders/Private/Nanite/NaniteRasterBinning.usf#L253) · [公开的 Nanite Foliage 说明](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage)

## 改什么、看什么

`streaming.json.cluster_pixel_error` 提供普通资产生成和缺少场景设置时的误差默认值。Citadel 的硬表面阈值由 `cluster_pixel_error` 指定，植被自动模式用 `vegetation.pixels`，同时可调风强、表现模式及砖光栅路径。屏幕误差越小，通常选择越细。区域可视半径和页预算分别影响实例数与可用细节，测量时应保持相机、风相位、分辨率及预算一致。观察候选像素、早期拒绝、DDA 次数、硬件深度差、最终覆盖和 GPU 耗时，才能区分少画了细节与同等画质下的提速。[Citadel 配置](../../config/citadel.json) · [通用配置](../../config/streaming.json) · [计数器](../../src/render/geometry/clusters/gpu/bricks.rs)

`mega_shadows` 请求硬件簇加速结构；`prefer_mega_shadows` 允许设备和光线模式支持时自动使用。当前硬件路径对可变形原型启用持久化显式 `TriangleClusterTemplates` 模板缓存与每帧 `INSTANTIATE_TRIANGLE_CLUSTER` 实例化，以 100% 全帧率风动和全精度 f32 世界顶点（`position_truncate_bits = 0`）与光栅树叶保持同步；静态与过渡簇继续命中显式 CLAS 缓存池。[后端选择](../../src/experiments/restir.rs) · [Citadel CLAS 回归](../../src/experiments/citadel.rs)

## Citadel 的 CLAS 阴影页从哪里来

主视图把常驻簇实例和可视半径内已加载的区域实例放入同一张实例表。GPU 按实例、BVH 节点和簇的包围球筛选，结合驻留状态、屏幕误差和植被过渡区间，生成一份 `(实例, 逻辑簇)` 列表。它提供光追想达到的细节。主视图光栅随后做视锥和 Hi-Z 剔除，光追另行分配 CLAS 预算。[实例收集与提交](../../src/render/geometry/clusters/gpu.rs) · [簇级选择](../../shaders/geometry/cluster_cull.slang) · [光栅可见性](../../shaders/geometry/occlusion.slang)

Citadel 默认的 ReSTIR 多次反弹 GI 允许间接光线从屏外命中几何。候选筛选保留视锥内的包围球，也保留离相机最近点在 52 米以内的屏外包围球。更远的屏外几何会被截断。仅直接光照且使用场景光源时，最多两盏方向光可按方向和角半径排除屏外投影体。默认场景的太阳、天空补光、4 盏塔底点灯和 16 盏信标点灯会使直接光照也走上述半径路径。各光源共享随后构建的簇 BLAS。角色太阳 VSM 另由接收面请求虚拟阴影贴图页，使用蒙皮三角形光栅化。[方向筛选](../../src/render/geometry/clusters/gpu/mega.rs) · [屏外范围](../../shaders/geometry/cluster.slang) · [主灯与塔底点灯](../../src/experiments/citadel/terrain.rs) · [信标](../../src/experiments/citadel/monuments.rs) · [蒙皮 VSM](../../src/experiments/composition.rs)

一份三角簇工作提交一页。一个逻辑体素簇覆盖多块砖，离线烘焙为每个有外表面的单元记录 8 个角点，每个暴露面生成 2 个三角形。同骨骼相邻单元的内部面省略。每页最多 64 个顶点、64 个三角形，因此至多容纳 8 个表面单元，暴露面多时会更早换页。GPU 为每个选中的实例按烘焙页数展开，同一原型放置多次就有多份世界空间几何。[砖与页界限](../../src/render/geometry/clusters/bvh/voxels/bricks.rs) · [烘焙页](../../src/render/geometry/clusters/bvh/voxels.rs) · [GPU 展开](../../shaders/geometry/brick_clas.slang)

例如，榕树冠的全部 LOD 共 24 个逻辑体素簇、708 页，单簇最多 94 页。松树冠为 41 簇、743 页，花蕨为 3 簇、116 页。榕木和松木原型只有三角簇。以上数字取自原型的烘焙簇表，每帧的实际请求还取决于实例数和各实例选中的 LOD。[榕树冠](../../assets/citadel/sacred_banyan_canopy.clod) · [松树冠](../../assets/citadel/imperial_pine_canopy.clod) · [花蕨](../../assets/citadel/blossom_fern.clod) · [归档结构](../../src/render/geometry/clusters/archive.rs)

根级的实际成本也因原型而异。Citadel 的十个 `.clod` 原型各有一个逻辑根。在光追中，七个纯三角根各需一页，松树冠、榕树冠和花蕨的体素根分别需 39、40 和 58 页。同一档案还保留了体素化前的三角层级；这三种植物的原始三角根分别有 21、19 和 17 个三角形，各占一页。它们近似原型的形状，切换后枝叶投影细节会改变。[根级成本](../../src/render/geometry/clusters/bvh.rs) · [光追选择](../../src/render/geometry/clusters/gpu/mega.rs)

### 当帧如何决定加载和投影

1. **细页流送按原型共享。** 常驻粗级随原型可用。GPU 反馈所需细组及优先级，流送器把优先级传给祖先，按整个流送单元所需的 64 KiB 页计费。单元可以跨帧复制；只有全部页可用且祖先已就绪，细组才能参与替换。新建 Citadel 的默认上限是每帧派发 64 个页读取、上传 48 页、同时在途 64 页、细页池 1,024 页（64 MiB）。GPU 耗时超出目标后每帧最多上传一页。[预算配置](../../config/citadel.json) · [页池与反馈](virtual-resources.md)
2. **光追按实例预留完整表示。** 候选 cut 的页、顶点和三角形都计入预算，几何成本按冷缓存下全部需要构建来估算。能容纳所有目标时，直接采用目标。否则先保证根覆盖；三种预算中任一容不下所有原生根时，可使用更便宜的源三角根。随后按包围球投影半径分档，同档按实例表顺序，优先升级完整目标，再将剩余空间用于原生根。即使最便宜的整套根也无法放下时，省略整实例并计数。体素页从已选定的表示展开。[GPU 成本](../../shaders/lighting/shadows/shadow_cut_cost.slang) · [优先级](../../shaders/lighting/shadows/shadow_cut_priority.slang) · [预算选择](../../shaders/lighting/shadows/shadow_cut_admit.slang)
3. **预烘焙模板与实例化快路径。** 对可变形原型（含三角与体素 CLAS 页，支持虚拟流送页按需接入），GPU 在该原型簇首次被阴影选中时按槽位代次戳懒烘焙一次 3D 顶点显式 `TriangleClusterTemplates`（`CLUSTER_GEOM_OPAQUE`、`position_truncate_bits = 0`），稳态帧 `Shadow templates built = 0`。每帧约 8.6 万个全帧率风动不透明阴影簇跳过 8 路缓存探测与索引打包，直接写变形世界顶点并走 `INSTANTIATE_TRIANGLE_CLUSTER`（`fast_build = true`），以互不相交的 `clusterIdOffset = count + instSlot` 写入元数据再由 `mega_scatter.comp` 回填统一地址表，最后通过 `Op::BuildClusterBottom::extra_clusters` 与显式缓存池合并构建 CBLAS。静态与带过渡掩码的簇沿用 8 路显式缓存池。
4. **提交、模板与实例化分别计数。** `Requested CLAS jobs` 是目标 cut 所需页数。`Shadow admitted CLAS pages` 是实际所选页数，等于 `Reused CLAS`、`Submitted CLAS builds excluding sentinel` 与 `Instantiated shadow CLAS` 之和；`Shadow templates built` 统计本帧首次烘焙的显式模板数。`Shadow coarse instances` 包括两种粗根，`Shadow source triangle fallback instances` 是其中使用源三角根的实例。`Shadow full detail instances` 表示达到当前可驻留、误差允许的目标，目标本身可能已经很粗。`Shadow root instances omitted` 只统计参与本次投影筛选却连根都未能提交的实例。改变页上限会限制当帧工作和构建暂存，持久 CLAS 槽池仍为跨帧地址复用保留容量。[构建与计数](../../src/render/geometry/clusters/gpu/mega.rs) · [缓存、模板与回填](../../shaders/lighting/shadows/mega_clusters.slang)

### 改造前的默认路线

旧实现按 GPU 原子预留顺序填充 163,840 个槽，队列越界时一个簇只能贡献部分页。缓存槽和构建暂存还可能再次丢页。下面的数据用于衡量原始需求和旧策略的损失。

RTX 5070、160 NPC、1280 × 720，预热 32 帧后采集第 32–127 帧。96 帧共选出 20,401,552 个三角簇和 1,061,597 个体素簇，分别请求 20,401,552 和 22,900,164 页。**占输入 4.95% 的体素簇贡献了 52.89% 的页请求**，每个体素簇平均展开 21.57 页，全部输入平均展开 2.02 页。倍率均以 96 帧总量相除。[逐帧 CSV](../../captures/citadel-benchmark/rtx5070-shadow-pages.csv) · [路线和采样入口](../../examples/citadel_showcase.rs)

| 帧号 | 输入三角簇 | 输入体素簇 | 请求体素页 | 全部请求页 | 入队体素页 | 最终可用页（两类合计） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 183,935 | 11,718 | 253,280 | 437,215 | 126,824 | 139,644 |
| 80 | 216,734 | 11,146 | 239,045 | 455,779 | 120,649 | 147,888 |
| 127 | 232,488 | 10,070 | 216,162 | 448,650 | 110,886 | 152,629 |

每帧至少有 183,935 个三角簇，单靠三角簇就超出队列上限。96 帧全部填满队列，合计 36.32% 的请求入队，32.58% 最终可用。分来源看，50.19% 的体素页和 20.76% 的三角页入队，这个比例取决于原子预留顺序。CSV 中的屏外页数仅覆盖已取得缓存槽的页。这个计数既含后续可能在暂存阶段丢弃的页，也遗漏在前两道容量限制处被丢弃的屏外页。[逐帧计数](../../captures/citadel-benchmark/rtx5070-shadow-pages.csv) · [GPU 计数时点](../../shaders/lighting/shadows/mega_clusters.slang)

### 预算对照

RTX 5070、160 NPC、1280 × 720，使用容量复用策略、TAA、风动和多次反弹 GI。每组新进程预热 32 帧，在相同的 96 个相机位置逐帧读回。下表使用同一批顺序运行，第一组和最后一组均为改造前程序。部署配置文件由 `RENDER_LAB_CONFIG_DIR` 指定；示例命令为 `citadel_showcase OUTPUT --npcs 160 --profile-only --profile-images`，各组均设置 `RENDER_LAB_PROFILE_RESOURCES=1`。[采样程序](../../examples/citadel_showcase.rs) · [768 帧原始计数与时间](../../captures/citadel-benchmark/rtx5070-cluster-lod.csv)

| 配置 | 可用细组 P50 | GPU P50 / P95（ms） | 全帧读回 P50（ms） | 96 帧中每帧最大遗漏实例数 |
| --- | ---: | ---: | ---: | ---: |
| 旧程序，首组 | 未采集 | 32.39 / 34.78 | 74.71 | 未采集 |
| 光追上限 32,768 页，默认流送 | 521 | 24.71 / 26.52 | 78.59 | 0 |
| 默认，1,024 个流送页、163,840 个光追页 | 263 | 26.87 / 28.29 | 66.09 | 0 |
| 细页池为 0，仅使用已固定的几何 | 0 | 20.10 / 21.99 | 57.55 | 0 |
| 细页池 16 页，最多派发 2 个读取、上传 1 页/帧 | 32 | 21.48 / 24.97 | 61.13 | 0 |
| 旧程序，末组 | 未采集 | 31.68 / 33.73 | 70.78 | 未采集 |

四组新策略逐帧满足“实际准入页数 = 命中复用页数 + 实际提交构建页数”（该历史测试早于预烘焙模板实例化，引入模板实例化后则满足“实际准入页数 = 命中复用 + 常规提交 + 模板实例化”），没有缓存抢槽失败。默认组相对首尾旧程序的同机位 GPU 时间差，中位数分别为 −6.04 和 −5.37 ms。第 80 帧原始目标都是 455,779 页；新策略选定 98,980 页，其中 425 个实例达到目标、1,830 个实例使用原生粗根。32,768 档在该帧保住 2,250 个候选实例，1,657 个使用源三角根。第一版仅支持体素根时，同一紧预算试验曾有 1,199 个实例无处可放。2026-12-08 接入显式预烘焙模板实例化与全链路工作组归约/ReBAR 优化后，同一 Citadel 160-NPC 场景在 100% 全帧率风动下的 `gpu_span_ms` 已进一步降至 **15.39 / 16.24 ms**，详见[Citadel 性能与复现](../citadel-benchmark.md)。[光追调度](../../src/render/geometry/clusters/gpu/mega.rs) · [源三角根](../../src/render/geometry/clusters/bvh/shadow_roots.rs)

各配置持续接收实际 GPU 耗时反馈，流入细节可随配置和时序变化。32,768 光追页组的可用细组更多，CPU RHI 准备中位数为 21.80 ms，默认组为 13.27 ms，该轮读回墙钟更长。16 页池最多每帧上传一页；0 页池在包括预热的全部 128 帧均无细页读取或上传。预算内的可用细组数按原型计，根遗漏只涵盖进入投影筛选的实例，两者都不能衡量每像素的阴影误差。[流送决策](../../src/streaming.rs) · [配置说明](../configuration.md)

在 Citadel 场景的 GPU 回归中，可复用 CLAS 缓存与 GI-1.2 硬件簇探针直接针对池化后的场景几何执行验证。[Citadel CLAS 回归](../../src/experiments/citadel.rs)
