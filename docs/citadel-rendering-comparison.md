# Citadel 与公开引擎的性能设计对照

在 1280×720、160 NPC 的广场路线，缓冲分档使 RHI 准备中位数从 180.59 ms 降至 13.54 ms。另一次对照保留该缓冲策略，改为按投影物预算选择光追细节，GPU 中位数从首末两次旧程序的 32.39、31.68 ms 降至 26.87 ms。下面的外部案例用于比较机制，耗时均取本项目实测。[缓冲对照](../captures/citadel-benchmark/rtx5070-production-buffers.csv) · [阴影与流送预算对照](../captures/citadel-benchmark/rtx5070-cluster-lod.csv)

## 缓冲复用：在设备资源层区分逻辑长度、物理容量和退役时间

Unreal Engine 的 `AllocatePooledBuffer` 可尝试继续使用调用者持有的缓冲，对齐方式可选精确尺寸、向上对齐到页或到 2 的幂。RDG 另有瞬态别名机制，让同一帧中生命周期不重叠的资源使用同一段内存。Filament 的共享材质 UBO 在计算需求后留出增长空间，以提交序号和 fence 决定旧范围何时可回收。这些设计解决的约束分别是容量变化、帧内存量与 GPU 仍在读取旧值。[Unreal 缓冲池接口](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/RenderCore/AllocatePooledBuffer) · [Unreal 对齐选项](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/RenderCore/ERDGPooledBufferAlignment) · [Filament 的 UBO 实现](https://github.com/google/filament/blob/main/filament/src/details/UboManager.cpp)

Citadel 已让两个蒙皮池、五个簇工作列表、当帧/前帧风动关节调色板、全局 BVH 节点列表、砖块作业列表及簇对象表显式声明可保留或预留容量，按已退役的帧槽分别持有，描述符长度随当帧数据更新。4 MiB 是本项目测出的最大分档步长。设备本地预算紧张时，额外的预留空间会先让给当前逻辑请求并在必要时按精确尺寸重试。[RHI 实现](../src/rhi/slot.rs) · [项目配置](../config/rhi.json)

## 光追几何：先保证粗层覆盖，再按误差细化

**NVIDIA 的 Cluster-LOD 样例与这里的问题最接近。** 每个原型保留最粗的组及其 CLAS，细组按需流入。RTXMG 把几何池、CLAS 池、缓存 BLAS、每帧加载量和允许渲染的簇数分别做预算。这样有机会在细组尚未到达时继续用粗表示。示例还允许实例共享适配的 BLAS；跨帧缓存依赖引用的 CLAS 地址有效。Remedy 确认《Alan Wake 2》上线了 Mega Geometry，但游戏内部的筛选规则和缓存键没有在该公告中披露。[NVIDIA 流送设计](https://github.com/nvpro-samples/vk_lod_clusters/blob/main/docs/streaming.md#initialization) · [RTXMG 预算](https://github.com/NVIDIA-RTX/RTXMG/blob/main/docs/ClusterLOD.md#streaming-budgets) · [BLAS 缓存条件](https://github.com/nvpro-samples/vk_lod_clusters/blob/main/docs/blas_caching.md#algorithm) · [Remedy 更新说明](https://www.alanwake.com/story/dlss-4-multi-frame-generation-out-now/)

**Unreal 的 Lumen 给远场射线单独准备几何。** 硬件光追可以使用近场的细几何或光追代理，启用 Far Field 后用 World Partition 的 HLOD1 延续远场 GI 和反射。Epic 提醒近场裁剪距离要与远场起点衔接，否则中间会失去覆盖。Nanite Foliage 的远景体素用于主视图表达细碎叶片，它的光栅流程与这里把体素拆回多个光追三角页的成本不同。Unity 也提供按球域、投影立体角和 LOD 过滤光追结构内实例的接口。[Lumen 技术细节](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine) · [Nanite Foliage](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) · [Unity 光追实例筛选](https://docs.unity.com/en-us/engine/6000.5/script-reference/unityengine/rendering/raytracingaccelerationstructure/cullinstances)

**Citadel 现在给光追单独分配细化预算。** 旧路径在第 80 帧有 455,779 个候选页，队列只能容纳 163,840 页。现在按实际页数、顶点数和三角形数预留完整投影物，再按包围球投影大小分配余量。原生根放得下时保留其形状；紧预算下，混合植被还能退回资产里的整套三角根。在这两种情况下，实例都能随预算提高恢复到当帧目标细节。主视图继续按细化组的屏幕误差和驻留状态选层；光追按实例切档。若最便宜的表示仍无法容纳，单独计数遗漏实例。[光追调度](../shaders/shadow_cut_admit.comp) · [运行数据](algorithms/cluster-voxels.md#预算对照)

验收应同时检查近景角色投影、屏外树冠投影、远场间接光遮挡以及镜头切换后的跳变。记录逻辑簇、请求页、完整细化组、回退父组、无表示组、缓存复用和实际构建项。优先指标是预算内还有多少重要投影物缺少任何表示，以及静止镜头是否稳定。只要有粗表示，减少细页就可能是合理的 LOD 决策。

## 风动和角色：按变化来源分配更新量

**先把刚体变换和局部形变分开。** NVIDIA 的动画簇样例支持通过 TLAS 实例变换放置刚体，变形簇则使用新顶点位置构建。Citadel 当前直接把变形或刚性局部点乘上实例矩阵，写入世界空间 CLAS。可先选重复出现、不会变形的树干或石件做小范围试验，共享对象空间几何，仅更新实例变换。比较总 GPU 跨度时要包含新增实例的 TLAS 成本以及射线遍历成本。远景冠层可先用已经存在的阴影代理；近景保留逐姿态更新。在现有风动图像回归达到要求之前，应继续对照强制重建的参考图。[NVIDIA 动画簇样例](https://github.com/nvpro-samples/vk_animated_clusters#introduction) · [Citadel 的变换和缓存键](../shaders/mega_clusters.comp) · [项目图像回归](../src/experiments/restir/studies/mega_tests.rs)

更远期的实验是 AMD 的四面体笼方案。它只更新低分辨率变形笼，把入射光线变换到静止姿态空间，复用细几何的小型 BLAS。代价是额外相交工作和分片线性形变误差。对本场景，应先量清粗代理与对象空间共享的上限，再判断近景风动是否值得引入这套表示。[AMD 研究与限制](https://gpuopen.com/learn/ray-tracing-massive-amounts-animated-geometry/)

**角色模拟有另一套预算。** Unreal 的 Animation Budget Allocator 依据角色重要性，在 CPU 毫秒预算内决定显示骨骼更新频率与是否插值；PhysX 的查询接口可在精确相交前通过掩码和预过滤排除候选。Citadel 粗档已经隔步发布骨骼，下一步可延后未发布子步的显示骨骼采样，并保留根运动、接触和事件的固定时钟。当前碰撞查询已经按层过滤，适合先记录 BVH 访问节点、实际返回数和跨父坐标系的变换次数，再决定是否需要静态与动态查询结构分开。[Epic 动画预算](https://dev.epicgames.com/documentation/en-us/unreal-engine/animation-budget-allocator-in-unreal-engine) · [PhysX 场景查询](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/SceneQueries.html) · [本项目角色子步实测](algorithms/animation-physics.md#角色子步的函数级计时)
