# Citadel 场景性能与复现

当前版本按用途分配跨帧槽缓冲、图像和加速结构的显存。复现命令使用仓库内的 RHI 默认配置。[RHI 实现](../src/rhi/transient_heap.rs) · [流送与阴影预算](algorithms/cluster-voxels.md#预算对照)

## 2026-12-08 阴影簇预烘焙模板实例化与无降频风动加速复测

在同一台 AMD Ryzen 7 9700X + NVIDIA GeForce RTX 5070（Vulkan 1.4，真 3 队列）上，保持**阴影簇 100% 全帧率风动同步（零风动降频、零世界坐标 8 位截断）**，将所有可变形植物/权重原型接入持久化显式 `TriangleClusterTemplates` 模板缓存与每帧 `INSTANTIATE_TRIANGLE_CLUSTER` 实例化路径，并消除阴影裁剪/展开/计数着色器的全局原子与 PCIe 显存热点（`--profile-only --npcs 160`，实验场景零改动，对比去除风动降频后的基线 `d414a02`）：

| 指标（160 NPC 默认配置，96 稳态帧 P50 / P95） | **全帧率风动基线（`d414a02`）** | **预烘焙模板 + ReBAR 原子优化后** | 变化 |
| --- | ---: | ---: | ---: |
| **GPU 整帧跨度 (`gpu_span_ms`)** | **27.83 / 30.34 ms** | **15.39 / 16.24 ms** | **-44.7% / -46.5%**（-12.44 ms，稳态 P95 < 16.67 ms） |
| **GPU 回收等待 (`retire_ms`)** | 27.52 / 30.03 ms | **14.92 / 15.87 ms** | **-45.8%**（-12.60 ms） |
| **单帧墙钟 (`wall_ms`，含回读)** | 45.30 / 48.55 ms | **35.03 / 37.78 ms** | **-22.7%**（-10.27 ms） |
| **阴影 CLAS 构建 + 实例化合计（P50）** | `Build CLAS` 5.743 ms | `Build CLAS` 0.082 + `Instantiate shadow CLAS` 0.582 + `Templates` 0.009 + `Scatter` 0.008 = **0.681 ms** | **-88.1%**（8.4× 提速） |
| **`Pose selected shadow clusters`** | 4.461 / 5.681 ms | **0.454 / 0.754 ms** | **-89.8%**（9.8× 提速） |
| **`Expand selected voxel clusters`** | 2.765 / 3.100 ms | **0.008 / 0.008 ms** | **-99.7%**（345× 提速） |
| **`GPU cluster cull`** | 2.384 / 2.824 ms | **0.048 / 0.054 ms** | **-98.0%**（50× 提速） |
| **`Measure complete shadow cuts`** | 0.388 ms（高驻留 1.290 ms） | **0.023 / 0.027 ms** | **-94% ~ -98%** |
| **`Build dynamic templates` / `Instantiate dynamic CLAS`** | 0.056 / 1.138 ms（P95 2.343 ms） | **0.039 / 1.018 ms（P95 1.519 ms）** | **P95 -35.2%** |
| **`Trace Mega Geometry shadow rays` / `GI-1.2`** | 0.286 / 0.769 ms | **0.387 / 0.797 ms**（此时常驻流送单元由 66 升至 133，主视图簇数 2.7×） | `fast_build: true` 零追踪回退 |
| **稳态模板构建 / 实例化 / 常规重建数** | 0 / 0 / **90,140**（4.83M 三角） | **0**（预热 349 个）/ **86,157** / **685**（31K 三角） | **常规重建 -99.2%** |

**核心改动**：
1. **持久化显式 `TriangleClusterTemplates` + 双池 `BuildClusterBottom`**：在 [rhi/clusters.rs](../src/rhi/clusters.rs) 为显式 `TriangleClusterTemplates` 分配 4 字节/槽位代次戳，在 [rdg/types.rs](../src/rdg/types.rs) 与 [rdg.rs](../src/rdg.rs) 扩展 `Op::BuildClusterBottom::extra_clusters` 双池依赖与 `RayAcceleration` 传播；[mega.rs](../src/render/geometry/clusters/gpu/mega.rs) 与 [mega_clusters.slang](../shaders/lighting/shadows/mega_clusters.slang) 对全部可变形原型（含三角与体素 CLAS 页，支持虚拟页动态流送）按需懒烘焙一次 3D 顶点模板（`position_truncate_bits = 0`、`CLUSTER_GEOM_OPAQUE`），稳态帧 0 模板重建；约 8.6 万风动不透明阴影簇跳过 8 路缓存探测与索引打包，直接走 `INSTANTIATE_TRIANGLE_CLUSTER`（`fast_build: true`）并以互不相交的 `clusterIdOffset = count + instSlot` 写入 `metadata`，静态与过渡簇继续走显式缓存池（`Reused CLAS ~10K`）。
2. **体素/植物姿态与全局原子热点治理**：[mega_clusters.slang](../shaders/lighting/shadows/mega_clusters.slang) 对体素 CLAS 页按砖缓存 `obj.model * jointPalette[joint]` 并直接展开单单元 8 角点（减少 ~8–16× 矩阵乘与全局访存），对三角植物改用线性加权 `float3` 蒙皮，并对计数/分配引入工作组 `groupshared` 归约；[brick_clas.slang](../shaders/geometry/brick_clas.slang)、[cluster_cull.slang](../shaders/geometry/cluster_cull.slang) 与 [shadow_cut_cost.slang](../shaders/lighting/shadows/shadow_cut_cost.slang) 引入工作组前缀和/哈希合并，[stream_requests.slang](../shaders/common/stream_requests.slang) 在 `InterlockedMax` 前增加单调早退检查；将 [mega.rs](../src/render/geometry/clusters/gpu/mega.rs)、[gpu.rs](../src/render/geometry/clusters/gpu.rs) 与 [templates.rs](../src/render/accel/templates.rs) 中遗漏的计数器与参数缓冲迁入设备本地 ReBAR 显存（`prefer_local_buffer`），并将大尺寸 `as_scratch` 扩容步长由 2× 幂次收紧为 16 MiB 对齐。

## 2026-12-07 原生 RTX Mega Geometry 与三批引擎底层升级复测

同一台 AMD Ryzen 7 9700X（4 workers）+ NVIDIA GeForce RTX 5070（Vulkan 1.4，真 3 队列族 Graphics + Async Compute + DMA Transfer）、release 构建、原生 1280 × 720、TAA、32 帧预热 + 96 稳态帧沿广场路线 `citadel::camera(0.74..0.84)` 逐帧读回采样（`--profile-only --npcs 160`，实验场景零改动，全量收益来自引擎核心改进，提交 `ba947fd` vs 基线 `dcb740f`）：

| 指标（160 NPC 默认配置，96 稳态帧 P50 / P95） | **升级前基线（`dcb740f`）** | **升级后（`ba947fd`）** | 变化 |
| --- | ---: | ---: | ---: |
| **GPU 整帧跨度 (`gpu_span_ms`)** | **27.72 / 30.58 ms** | **22.51 / 25.29 ms** | **-18.8% / -17.3%**（-5.21 ms） |
| **单帧墙钟 (`wall_ms`，含回读)** | 49.25 / 52.87 ms | **41.01 / 44.53 ms** | **-16.7% / -15.8%**（-8.24 ms） |
| **RDG 编译 (`compile_ms`)** | 2.30 ms | **1.28 / 1.58 ms** | **-44.2%** |
| **RHI 准备 (`rhi_prepare_ms`)** | 2.65 ms | **2.37 / 3.32 ms** | **-10.5%** |
| **RHI 命令录制 (`record_ms`)** | 0.75 ms | **0.39 / 0.84 ms** | **-47.7%** |
| **RDG 资源屏障 (`resource_barriers`)** | 2,050（121 调用） | **320**（113 调用 / 9 信号 / 3 物理队列） | **-84.4%** |
| **动态加速结构构建/更新次数 (`accel_builds` / `updates`)** | ~961（逐子网格 BLAS） | **6 / 0**（模板 + 实例化 CLAS + Multi-CBLAS + PTLAS） | **-99.4%** |
| **CLAS 缓存命中 (`Reused CLAS`)** | 7,428（7.6%） | **79,511（~82%）** | **+970%** |
| **风动/姿态失效 (`Pose invalidated CLAS`)** | 87,005（89.3%） | **17,073（~18%）** | **-80.4%** |
| **稳态驱动分配 / 释放差值** | 0 / 0（1,728.7 MiB） | **4 / 4**（仅 2 次单调动态簇容量扩容 × 2 帧槽；峰值 2,783.7 MiB / 27.8%） | 零虚假重分配 |
| **GPU 关键热点拆分（P50 ms）** | `Build CLAS` 5.86 / `Pose shadow` 4.83 / `Expand voxel` 2.77 | **`Build CLAS` 1.32** / **`Pose shadow` 2.15** / **`Expand voxel` 0.01** / `Instantiate dynamic CLAS` 1.25 / `Dynamic CBLAS` 0.17 / `PTLAS` 0.12 | **三项阴影 CLAS 合计 13.46 → 3.48 ms（-74.1%）** |

**主要收益来源**：
1. **原生 5 操作 RTX Mega Geometry（`1a53cae` + `ba947fd`）**：补齐 `VK_NV_cluster_acceleration_structure` 全部 5 操作（含 `BUILD_TRIANGLE_CLUSTER_TEMPLATE`、`INSTANTIATE_TRIANGLE_CLUSTER`、Multi-`BUILD_CLUSTERS_BOTTOM_LEVEL`、`MOVE_OBJECTS`）与 `VK_NV_partitioned_acceleration_structure` PTLAS、8 位 `cullMask` 与距离分级风时量化，将动态角色 ~960 个独立 BLAS 折叠为单批模板实例化 + Multi-CBLAS + PTLAS（屏障 2,050 → 320，-84.4%），并将风动植被 CLAS 命中率从 7.6% 提升至 ~82%（三项阴影 CLAS 耗时从 13.46 ms 降至 3.48 ms）；RHI 按形态回收簇/PTLAS 分配并对隐式模板/实例化 CLAS 按 64v/64t 上界定容，彻底消除动态视锥波动时的虚假驱动重分配。
2. **RDG / RHI / 渲染管线三批底层升级（`c91a84a`、`59384eb`、`0127539`）**：RDG `AccessMask(u64)` + `ComputeDisjointWrite` + 裁剪后 16 槽 LRU `FrameTemplate` + 零分配结构指纹使 `compile_ms` 降低 44.2%；RHI 持久映射 + 零分配命令录制 + 真 3 硬件队列族 + VMA 风格渐进分配器使 `record_ms` 降低 47.7%；材质分箱不相交并发写 + `groupshared` 局部直方图分类 + 着色前 `ShadowMaskSlot` VSM 掩码（0.03 ms）+ Ping-Pong TAA 历史（移除全屏 `taa_store.comp`）+ DLSS 直读图像色调映射共同进一步压缩 GPU 尾部开销。

## 2026-12-07 P0/P1/P2 框架重构后复测与性能瓶颈定位

同一台 AMD Ryzen 7 9700X（4 workers）+ NVIDIA GeForce RTX 5070 主机、release 构建、原生 1280 × 720、TAA、32 帧预热 + 96 稳态帧沿广场路线 `citadel::camera(0.74..0.84)` 逐帧读回采样（`--profile-only`）。

| 指标（96 稳态帧 P50 / P95，ms） | **160 NPC（默认）** | **0 NPC（无人群对照）** | **160 NPC + `vegetation shadows adaptive`** |
| --- | ---: | ---: | ---: |
| **GPU 整帧跨度 (`gpu_span_ms`)** | **27.72 / 30.58**（96/96 > 16.67 ms） | **26.19 / 28.83**（96/96 > 16.67 ms） | **17.14 / 20.05**（59/96 > 16.67 ms） |
| **单帧墙钟 (`wall_ms`，含回读)** | 49.25 / 52.87 | 31.36 / 34.14 | 39.59 / 42.91 |
| **主线程模拟 (`main_ms`)** | **4.27 / 4.73**（2×60 Hz 子步） | 0.67 / 0.85 | 3.85 / 4.20 |
| **增量场景提取 (`extract_ms`)** | **2.09 / 2.42**（上传 ~3.8 MiB 姿态） | 0.07 / 0.09 | 2.03 / 2.32 |
| **RDG 构建 / 编译 (`build` / `compile`)** | **5.63 / 2.30**（合计 **7.93 ms**） | 0.74 / 0.46（合计 **1.20 ms**） | 6.26 / 2.54（合计 8.80 ms） |
| **RHI 准备 / 录制 (`prepare` / `record`)** | **2.65 / 0.75** | 0.58 / 0.27 | 2.80 / 0.70 |
| **RDG 模板命中率** | **0 / 96（0%）** | **67 / 96（70%）** | 0 / 96（0%） |
| **RDG 资源屏障 / 提交批次 / 队列数** | **2,050**（121 调用 / 9 提交 / 3 队列） | **299**（104 调用 / 1 提交 / 1 队列） | 2,289（151 调用 / 8 提交 / 3 队列） |
| **本地显存提交峰值 / 驱动占比** | 1,728.7 MiB（17.0%） | 1,408.2 MiB（14.8%） | 1,794.7 MiB（17.5%） |
| **独立 CPU 固定子步（`citadel_cpu_simulation_profile`）** | 均值 **0.886 ms** / P95 **1.087 ms** | — | — |

### 实测五大根因瓶颈

1. **GPU #1（占整帧 GPU 48.5%）— 风动植被导致的 MegaGeometry CLAS 缓存击穿（`13.46 ms`）**：[mega_clusters.slang](../shaders/lighting/shadows/mega_clusters.slang) 对所有风动植物写入连续浮点风时 `windPhase = asuint(view.settings.z)`，使 4,970 个风动部件（137,229 风动骨骼）在每帧都使 8 路 CLAS 缓存失效——97,446 个准入 CLAS 中 **87,005 个（89.3%）每帧 `Pose invalidated`**，仅 7,428 个（7.6%）命中，导致 `Build selected triangle CLAS`（5.86 ms）、`Pose selected shadow clusters`（4.83 ms）与 `Expand selected voxel clusters into CLAS pages`（2.77 ms）每帧重建 90,003 个簇（4.82M 三角面）。即便 0 NPC 仍耗时 14.42 ms；开启 `vegetation shadows adaptive` 后 GPU 跨度立降 **10.58 ms（-38.2%）**。
2. **GPU #2 — `GPU cluster cull` 高裁剪负载（`2.52 ms` 默认 / `3.53 ms` adaptive）**：单帧遍历 1.01M–2.44M 潜在簇与 204K–333K 簇测试，且 L2 选中高达 11.4M 三角、404K 可见体素砖，BVH 逐层间接派发带来多次同步屏障。
3. **CPU 构图/编译 #3 — 160 NPC 蒙皮池碎片区间（✅ 已修复，编译耗时减半）与 960 个动态 `Mesh BLAS` / LOD 档位抖动**：
   - **蒙皮池按批次连续打包 + RDG 子区间拓扑归一化（已落地）**：此前 [skin.rs](../src/render/geometry/skin.rs) 按实体交错分配 `current_pool`/`previous_pool` 偏移，产生上千段碎片 `buffer_ranges`。通过 `reserve_skinned_batches` 按批次预留首见顺序连续区间并在 [ranges.rs](../src/rdg/ranges.rs) / [schedule_cache.rs](../src/rdg/schedule_cache.rs) 归一化子区间拓扑后，160 NPC 稳态实测 `compile_ms` P50 从 **3.21 ms → 1.60 ms（-50.2%）**（P95 3.76 → 2.10 ms），`build_ms` P50 从 **6.17 → 5.75 ms**，`submit_ms` P50 从 **0.45 → 0.32 ms**，`ranges` 模板失配由 8 降至 2。
   - **剩余构图与屏障热点（精准复测定位）**：实测确认 ~2,050 条 `resource_barriers` 中约 1,920 条来自 160 NPC × 6 子网格对应的 **~960 个独立动态 `Mesh BLAS` RDG 资源**（`accel_builds + accel_updates ≈ 961`，在 `Build scene TLAS` 与光追 Pass 中各产生 ~960 条屏障），同时也是 `build_ms`（~5.75 ms）与 `rhi_prepare_ms`（~2.70 ms）的主要来源；移动巡游下 RDG 模板失配则主要由 `SkinnedLod` 档位增减引起的 `GPU skin` Pass 数变化（39/96）和 NPC 进出 `ray_distance` 引起的 `Mesh BLAS` 数量变化（30/96）造成。
4. **CPU 主线程 #4 — 30 Hz 帧下双 60 Hz 固定子步、双份碰撞 BVH 与 3.8 MiB 姿态提取（`main 4.27 ms + extract 2.09 ms`）**：独立单子步已降至 **0.886 ms**（Mover 0.237 ms + Intent 0.137 ms + Display Pose 0.077+0.074 ms），但在 1/30 s 帧间隔下每帧执行 2 个 60 Hz 子步，叠加 `Linear body collision BVH`（0.161 ms）与 `Shared character collision BVH`（0.128 ms）两份重复 BVH 发布，以及提取阶段遍历 160×21 关节并上传 ~3.8 MiB 蒙皮姿态矩阵。
5. **GPU #5 — 动态角色 BLAS 重建 + 光照/降噪/VSM 尾部（`~4.0 ms`）**：`Build triangle BLAS`（0.71 ms 默认 / 2.99 ms adaptive）、`GI-1.2 trace`（0.70 ms）、3 步 `À-trous denoise`（1.19 ms）、`VSM rasterize dirty pages`（0.44 ms）与 `ReSTIR`（0.43 ms）。

## 2026-12-05 第 3–10 步架构重构后验收

同一台 AMD Ryzen 7 9700X + NVIDIA GeForce RTX 5070 主机、release 构建、原生 1280 × 720。完整实施记录与全部复测命令见[重构进度](architecture/refactor-progress.md)。

| 实测项 | 结果 | 验收口径 |
| --- | --- | --- |
| Citadel 160 NPC，独立 CPU 模拟（4 workers，3 轮） | 中位数 **0.990 ms**（范围 0.964–1.030 ms，P95 1.098–1.233 ms；Mover **0.241–0.260 ms**） | 固定子步均值 ≤ 1 ms（重构前 1.695–1.771 ms） |
| Citadel 160 NPC，96 帧稳态 RHI 准备 / 驱动分配 | `rhi_prepare_ms` P50 **2.25 ms**（P95 3.17 ms），驱动分配 **0** 次、释放 **0** 次 | RHI 准备 P50 ≤ 4 ms、驱动分配与释放均为零 |
| Citadel 160 NPC，96 帧稳态 GPU 跨度 / 主线程 | `gpu_span_ms` P50 **29.77 ms**（P95 32.40 ms，96/96 > 16.67 ms）；`main_ms` P50 **4.23 ms**（P95 4.81 ms）；启动 `scene=631.7 ms`, `open=684.8 ms` | 60 Hz 预算 16.67 ms（瓶颈仍在三项 MegaGeometry CLAS 阴影簇 pass：6.21 / 5.61 / 3.22 ms） |
| 工作缓冲峰值对比（RTX 5070 单元实测） | 跨槽瞬态堆 **64.0 MiB** vs 双槽独占 **112.0 MiB**（下降 **42.9%**） | 相对双槽独占下降 ≥ 30% |
| 1,000 交互根休眠（16 KiB `(region, signature)` 块） | 稀疏键+快照中位数 **0.202 ms**（连续键 0.215 ms；125 修改根 0.687 ms；随机键混合签名 **0.323 ms**，48 块，1,645.1 KiB） | 较原版 0.443 ms / 0.289 ms 稀疏键显著收窄，全路径保持快照只读与弱引用代数失效 |
| Highlands 3.4 km 巡游（3,601 tick，跳过前 120） | 完成间隔 P50 **6.59 ms**、P95 **7.77 ms**、max **25.34 ms**（1 帧 > 16.67 ms，tick 3,334）；设备堆峰值 **7.67%**（736.3 MiB）；无覆盖缺口与阴影空洞；稳态 RSS 705.6–941.4 MiB；192 tick 存在角色等待接触页；启动 `setup=592.4 ms` | 设备使用 < 85% 与覆盖连续性达标；RSS 漂移与接触等待待后续专项处理 |
| Mistwood 急转（60 Hz 定频，1280 × 720） | 无呈现 / 实际窗口：`gpu_ms` P50 **4.96 / 4.96 ms**（P95 5.71 / 5.80 ms），`rhi_prepare_ms` P50 **1.15 / 1.21 ms**，`main_ms` P50 **1.95 / 1.90 ms**，缺格 **0**、读错 **0** | 两模式均零缺格、零读错、GPU 与 CPU 准备远低于 16.67 ms |
| Woodland 320 × 180 功能回放（2 NPC，180 帧） | 180 帧全部同时观测到虚拟材质、几何、VSM 与流送体素砖，最大根位置误差 **0.000000 m** | 全程无缺页、根位置零误差 |

## 2026-12-05 流式框架验收

RTX 5070、release、原生 1280 × 720。Citadel 沿广场固定镜头路线逐帧读回，跳过 32 帧后测 96 帧。Highlands 关闭交换链和像素回读，允许双帧在途，沿 3.4 公里路线运行 3,601 个 tick，跳过前 120 个。模拟与休眠另起进程单独计时。[机器可读摘要](../captures/citadel-benchmark/rtx5070-streaming-framework.json) · [广场基准](../examples/citadel_showcase.rs) · [巡游基准](../examples/render_throughput.rs)

| 实测项 | 结果 | 验收口径 |
| --- | --- | --- |
| Citadel 160 NPC，RHI 准备 | P50 2.04 ms，P95 2.86 ms | P50 目标 4 ms |
| Citadel 160 NPC，GPU 执行 | P50 27.26 ms，P95 29.65 ms | 60 Hz 的单帧预算为 16.67 ms |
| Citadel 驱动显存活动 | 分配 0 次，释放 0 次 | 96 帧全程计数差值，目标均为零 |
| Citadel 160 NPC，独立模拟 | 4 workers，均值 1.695 ms，P95 1.977 ms。其中 Mover 均值 0.694 ms | 固定子步均值目标 1 ms |
| 1,000 个交互根实体休眠 | 8 批中位数 0.450 ms，最大 0.643 ms | 未修改的交互实例，通过实际激活与休眠入口，目标低于 0.2 ms |
| Highlands 完成间隔 | P50 5.75 ms，P95 6.42 ms，最大 8.55 ms | 3,480 个稳态间隔中有 0 个超过 16.67 ms |
| Highlands 进程与设备内存 | 稳态 RSS 699–916 MiB，设备堆用量占驱动预算的峰值 7.57% | RSS 目标 ±5%，设备堆预算上限 85% |

同路线上，调整加速结构分配前的 RHI 准备 P50 为 4.39 ms，驱动分配和释放分别为 2,027 次和 212 次。整设备本地显存峰值提交量从 1,708 MiB 降到 1,601 MiB。方案要求的“工作缓冲相对双槽独占下降 30%”仍需按相同工作堆范围测量。[分配统计](../captures/citadel-benchmark/rtx5070-streaming-framework.json)

同一二进制将持久块 / 瞬态缓冲块分别设为 64 / 64、64 / 128、128 / 128 MiB，三次测试各有 2、1、0 次稳态驱动分配，峰值提交量分别为 1,657、1,593、1,601 MiB。默认配置采用 128 / 128 MiB。Highlands 对照轮的进程工作集由 637–876 MiB 升至 702–919 MiB。[RHI 配置](../config/rhi.json)

Citadel 的 GPU 开销集中在选中三角簇的 CLAS 构建、阴影簇蒙皮、体素簇展开，三个 pass 的中位数分别为 5.59、5.39、2.93 ms。并行队列的时间可以重叠。[逐 pass 计时摘要](../captures/citadel-benchmark/rtx5070-streaming-framework.json)

Highlands 在第 849、1,412、2,587 个 tick 平移原点。3,481 个稳态 tick 全部有几何覆盖，区域太阳阴影有效范围内的未覆盖接收像素数始终为零。其中 190 个 tick 有角色等待接触页，最多同时 10 人。RSS 来自 62 个定期和原点变化采样点。[区域生命周期](architecture/entity-resource-streaming.md)

Woodland 的 320 × 180 历史功能回放包含两名 NPC，180 帧均同时观测到虚拟材质、几何、VSM 和流入的体素砖，最大角色根位置误差按米计到六位小数为零（`forest_stream` 与 `world_residency` 示例已在后续重构中退役，森林体素与区域流送现统一由 Mistwood / Highlands 承载）。

```powershell
cargo run --release --locked --example citadel_showcase -- target/bench-citadel --profile-only --npcs 160
cargo run --release --locked --example render_throughput -- target/bench-highlands.json 3601 120
cargo test --release --locked --lib citadel_cpu_simulation_profile -- --ignored --nocapture
cargo test --release --locked --lib thousand_placement_sector_hibernation -- --ignored --nocapture
```

## 2026-12-05 Highlands 角色驻留复测

在同一台 RTX 5070 上交替运行重构前后的 release 二进制各两次。每次都跑完整的 3,601 个 tick，使用原生 1280 × 720，关闭呈现与像素读回。下表保留两次运行各自的结果，跳过前 120 个 tick。主线程计时从 tick 开始到渲染快照就绪，包含模拟和提取。[巡游基准](../examples/render_throughput.rs) · [角色驻留](../src/scene/regions/actors.rs)

| 稳态指标 | 原版第 1 / 2 次 | 重构后第 1 / 2 次 |
| --- | --- | --- |
| 主线程 P95（ms） | 5.90 / 5.27 | 5.00 / 4.76 |
| GPU P95（ms） | 6.97 / 7.26 | 7.06 / 7.17 |
| 帧完成间隔 P95（ms） | 7.00 / 7.28 | 7.05 / 7.18 |
| 最大完成间隔（ms） | 9.11 / 10.28 | 10.55 / 10.27 |
| 超过 16.67 ms 的完成间隔 | 0 / 0 | 0 / 0 |

四次运行的稳态样本均记录到零个无几何覆盖的可见格，太阳阴影有效区域内的未覆盖像素也均为零。两次对照均观察到主线程 P95 降低；端到端 P95 的变化方向不一致。

另用 `windward_pacing --highlands --gpu-only OUT.jsonl 30 60 1280x720` 沿巡游路线运行 30 秒，设置 `RENDER_LAB_PROFILE_MAIN=1` 打开主线程分段计时。原版与新版各走过 1,800 个目标时隙，各提交 1,799 帧。去掉前 120 个时隙后，各有 1,680 个有效样本。驻留更新 P95 从 2.910 ms 降至 2.809 ms，其中接触页选择从 273 µs 降至 243 µs，角色就绪检查从 37 µs 降至 31 µs。两组均无缺失覆盖格或读页错误。另测 1,000 个未修改根实体的实际休眠入口，8 批中位数为 0.434 ms，仍高于 0.2 ms 目标。[定频巡游采样](../examples/windward_pacing.rs) · [休眠基准](../src/scene/regions/tests.rs)

## 2026-12-02 历史基线

2026-12-02 的 RTX 5070 实测中，启用 4 MiB 分档保留容量后，160 NPC、1280 × 720 广场路线的七个核心工作缓冲在 96 个稳态帧中由 645 次重建降至 **8 次**，CPU RHI 资源准备中位数由 180.59 ms 降至 **13.54 ms**，单帧读回墙钟由 236.93 ms 降至 **67.85 ms**；进一步叠加光追投影物预算或自适应植被阴影后，GPU 跨度中位数分别降至 **26.87 ms** 与 **18.52 ms**。

Citadel 将地形、建筑、植被、瀑布、角色和刚体滑道装配进同一世界。默认的 160 名 NPC 包含 32 名跑酷者、32 名弹簧桥行人和 96 名广场巡逻者。上身叠加动作与替代骨架映射是巡逻者可带的属性。关闭人口仍会留下滑道上的 40 个刚体、弹簧和转台。[场景生成](../src/experiments/citadel.rs) · [角色分配](../src/experiments/citadel/crowd.rs) · [物理竞技场](../src/experiments/citadel/physics_arena.rs)

## 这帧做了哪些工作

| 部分 | 影响时间的工作 |
| --- | --- |
| 世界与角色 | 更新驻留；意图系统及 Mover 推进实际位置，显示姿态系统根据接触结果发布骨骼。提取器生成渲染快照与所需调色板。 |
| 几何 | 加载区域代理与常驻根簇，按当前视图和页驻留选择细节。植被风动、普通蒙皮、可见性和按需生成的阴影几何各有成本。 |
| 光照与显示 | 从可见性和深度重建表面，进行材质分箱、ReSTIR、GI、SVGF、环境照明与角色 VSM，随后完成透明度与时域处理。 |
| 设备侧准备和执行 | 构建与编译 RDG 后，RHI 为帧槽准备缓冲/图像、上传并录制命令。GPU 时间戳度量提交后的执行区间。 |

具体顺序、输入与按功能启用的 pass 见[世界与渲染](architecture/README.md)、[可见性与光照](algorithms/visibility-lighting.md)和[角色更新](architecture/character-motion.md)。资产和配置入口见[预制几何](../assets/citadel/)与[Citadel 默认值](../config/citadel.json)。

## 2026-12-02 广场对照实测

Windows、AMD Ryzen 7 9700X（8 核 16 线程）、RTX 5070（驱动 621.14，12,227 MiB 显存）。同一 release 可执行文件、原生 1280 × 720、TAA、固定模拟步长 1/30 秒。每组单独启动进程，预热 32 帧，再用 96 帧沿 `citadel::camera(0.74..0.84)` 从同一路径通过广场。每次等待上一帧的完整读回，开启 CPU 系统计时，跳过窗口、视频编码与截图写盘。下表采用中位数 / P95（毫秒）。RHI 从开始准备到回收，也覆盖一部分 GPU 执行时间，两列不能相加。该模式测量单帧延迟，多帧在途窗口的实际 FPS 需要另测。[基准入口](../examples/citadel_showcase.rs)

| 配置（精确尺寸基线） | 单帧墙钟 | RHI 全程 | RHI 准备 | GPU 跨度 | 主线程 | 场景提取 | 构图 | RDG 编译 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 NPC，默认 | 174.58 / 274.47 | 150.27 / 223.03 | 116.27 / 163.17 | 32.57 / 36.70 | 5.17 / 21.20 | 2.15 / 4.68 | 7.14 / 14.83 | 3.91 / 6.72 |
| 0 NPC，默认 | 118.19 / 179.49 | 107.20 / 132.42 | 70.83 / 80.97 | 29.21 / 32.75 | 0.57 / 17.79 | 0.09 / 0.10 | 2.14 / 3.63 | 1.46 / 4.51 |
| 160 NPC，直接光 | 176.05 / 187.92 | 153.45 / 164.30 | 121.97 / 131.66 | 30.88 / 32.44 | 4.67 / 4.94 | 1.87 / 2.32 | 6.28 / 7.02 | 3.58 / 3.89 |
| 160 NPC，自适应植被阴影 | 156.79 / 172.18 | 132.94 / 148.95 | 113.22 / 127.36 | 18.48 / 20.61 | 4.63 / 4.81 | 1.85 / 2.04 | 6.77 / 7.12 | 3.97 / 4.12 |

**加载与首帧。** 默认 160 NPC 的场景创建耗时 1,064 ms，打开引擎并预热已知技术耗时 1,369 ms，首次 tick 至读回另需 1,519 ms。预热现已同时覆盖可见性、后处理（TAA/DLSS/运动矢量）、VSM 与簇裁剪/MegaGeometry 变体，稳态帧零新建管线。

**CPU 准备与按帧槽容量保留。** 精确尺寸基线下，两块蒙皮池与五个簇工作列表因逻辑长度随视锥小幅波动触发驱动级 `vkFreeMemory`（P50 114.67 ms）与 `vkAllocateMemory`（P50 24.69 ms）。接入 `Graph::retain_buffer_capacity` 与 4 MiB 分档后，在同一二进制上对比精确尺寸与正式默认配置：[RHI 准备](../src/rhi/prepare.rs) · [正式对照 CSV](../captures/citadel-benchmark/rtx5070-production-buffers.csv)

| 运行顺序与配置 | 七个缓冲重建次数 | RHI 准备 P50 / P95 ms | 读回墙钟 P50 / P95 ms | GPU 跨度 P50 / P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 精确尺寸，第一次 | 645 | 180.59 / 193.21 | 236.93 / 250.31 | 31.30 / 32.61 |
| 正式默认分档 | **8** | **13.54 / 28.50** | **67.85 / 102.74** | 30.80 / 31.74 |
| 精确尺寸，第二次 | 645 | 183.57 / 195.87 | 239.99 / 253.57 | 31.41 / 33.01 |
| 正式默认分档，加自适应阴影 | — | 17.76 / 53.33 | 62.91 / 98.09 | **18.52 / 20.48** |

**GPU 阴影几何。** 160 NPC 的默认路径上，阴影簇变形耗时 9.23 / 11.90 ms，构建三角 CLAS 为 6.18 / 6.43 ms，GPU 簇剔除为 4.17 / 5.09 ms。去除全部 NPC 后前两项仍为 9.64 / 11.36 和 6.20 / 6.63 ms。自适应植被阴影采用代理几何，这两个 pass 随之消失，GPU 跨度的中位数降低 14.09 ms（43%），常规三角 BLAS 构建则从 0.62 增至 2.85 ms。关闭 GI 的 GPU 中位数降低 1.69 ms。[阴影簇管线](../src/render/geometry/clusters/gpu/mega.rs)

**角色动画、Mover 与物理。** 下表直接采集默认 160 NPC 在调度器中的每系统运行与提交耗时。数据包含该 tick 的固定子步。动画或物理任务可并行，系统耗时之和无法代表主线程墙钟。刚体滑道、弹簧踏板与转台仍在 0 NPC 场景中运行。[调度计时](../src/sim.rs) · [物理场景](../src/experiments/citadel/physics_arena.rs)

| CPU 系统 | 运行 P50 / P95（ms） | 提交 P50 / P95（ms） |
| --- | ---: | ---: |
| 角色显示姿态图 | 0.48 / 4.84 | 0.80 / 1.37 |
| 角色 Mover | 0.96 / 4.20 | 0.29 / 0.48 |
| 行走与跨越意图 | 0.41 / 2.92 | 0.38 / 0.48 |
| 角色碰撞 BVH 发布 | 0.19 / 0.36 | < 0.01 / < 0.01 |
| 线性刚体碰撞 BVH 发布 | 0.23 / 0.49 | < 0.01 / < 0.01 |
| 线性运动积分 | 0.37 / 5.05 | 0.06 / 0.09 |
| 旋转支撑驱动 | 0.02 / 0.19 | 0.01 / 0.02 |

160 NPC 在本路线每个 1/30 秒的渲染帧提取 160 套更新的骨骼调色板。模拟使用 1/60 秒子步，粗档在交替子步发布姿态。当帧 GPU 蒙皮为 0.32 / 0.56 ms，前一帧顶点为 0.14 / 0.41 ms，上传姿态矩阵为 3.67 / 3.97 MiB。物理表覆盖已单独计时的系统，弹簧接触求解等嵌入 Mover 的工作未独立拆分。[不同模拟档位的子步实测](algorithms/animation-physics.md#角色子步的函数级计时)

## 改进顺序与验证

硬件簇加速结构（CLAS）已修复稳定实例键 `ownerKey` 与风动权重 `plantWindWeight` 一致性，保证区域实例顺序变化与缓存复用时光追与光栅结果严格一致。[Citadel CLAS 回归](../src/experiments/citadel.rs)

1. 2026-12-02 的对照保留了七个主要工作缓冲的重建次数与分配耗时，可与后续更改对比。[历史对照 CSV](../captures/citadel-benchmark/rtx5070-production-buffers.csv)
2. 在相同路线下比较阴影几何表示、更新频率和加速结构复用。自适应代理与投影物预算的收益见[簇流送与阴影预算](algorithms/cluster-voxels.md#预算对照)。
3. 分开调试骨骼求值、根运动、接触和提取。使用独立固定子步数据决定角色 CPU 优化，用新骨架、新移动模式、双向接触用例验收框架能力。[子步实测](algorithms/animation-physics.md) · [功能与设计缺口](architecture/motion-extensibility.md)

## 复现命令

每个目录的 `profile.json` 含 128 帧的 CPU、GPU、作业计数和内存数据。取索引 32 至 127，每帧同名 GPU pass 相加，缺席的 pass 记为零。P95 取升序排列后第 92 个样本。

```powershell
cargo build --release --locked --example citadel_showcase
$bench = ".\target\release\examples\citadel_showcase.exe"
& $bench target/citadel-benchmark/160 --profile-only --npcs 160
& $bench target/citadel-benchmark/0 --profile-only --npcs 0
& $bench target/citadel-benchmark/direct --profile-only --npcs 160 --command "restir gi direct"
& $bench target/citadel-benchmark/adaptive --profile-only --npcs 160 --command "vegetation shadows adaptive"
$env:RENDER_LAB_PROFILE_RESOURCES = "1"
& $bench target/citadel-benchmark/bindings --profile-only --npcs 160
Remove-Item Env:RENDER_LAB_PROFILE_RESOURCES
```

```powershell
# 交互运行 Citadel 旗舰场景（默认 160 NPC，可通过 --npcs 调整人群规模）
cargo run --release --locked -- --experiment citadel
cargo run --release --locked -- --experiment citadel --npcs 256

# 离线录制 30 秒完整展示视频、6 张关键帧 PNG、Chrome Tracing GPU 时间线与伸缩扫描表
cargo run --release --locked --example citadel_showcase -- target/citadel-showcase --sweep
```

<details>
<summary>历史对照：900 帧完整展示路线与旧版 48 帧伸缩扫描</summary>

以下为提交 `780a8fd` 中既有的报告，保留当时的配置与原始口径。完整漫游跨 6 个视角，旧版使用不同的蒙皮与资源准备实现。与本节的 96 帧广场样本不能直接计算版本加速比。

测试环境：**NVIDIA GeForce RTX 5070（12 GB VRAM）**，原生 `1280×720` + Reverse-Z TAA，硬表面屏幕误差 `0.35 px`、植物亚像素体素阈值 `0.55 px`，ReSTIR DI + SVGF + 硬件光追 GI-1.2 + Studio HDR IBL + 动态角色 VSM 全开：

### 3.1 160 NPC 全程 900 帧核心指标前后对比

| 指标项 | 初始基线均值 (P50) | 上一轮均值 (P50) | **本轮池化蒙皮 + MegaGeometry 均值 (P50)** | 峰值变化 (Baseline → Now) | 提速 / 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CPU 模拟主线程 (`main_ms`)** | 6.00 (5.72) ms | 5.70 (5.56) ms | **5.46 (5.38) ms** | 26.47 → **21.96 ms** | 覆盖 58,642 实体全物理/动画步进 |
| **CPU 增量场景提取 (`extract_ms`)** | 2.19 (2.13) ms | 2.17 (2.12) ms | **2.05 (2.02) ms** | 4.50 → **2.89 ms** | 每帧更新动态变换 + 160 角色蒙皮 |
| **CPU RDG 构建 (`rdg_build`)** | 223.43 (224.25) ms | 6.31 (6.20) ms | **5.69 (5.69) ms** | 264.69 → **6.75 ms** | **累计提速 39.3×** |
| **CPU RDG 编译 (`rdg_compile`)** | 9.28 (9.35) ms | 7.37 (7.46) ms | **3.48 (3.07) ms** | 16.25 → **6.94 ms** | **较上一轮再提速 2.43×（1,920 缓冲合并为 2）** |
| **CPU RHI 准备 (`rhi_prepare_ms`)** | — | 6.60 ms | **2.37 ms** | 25.86 → **29.38 ms（首帧页池）** | **较上一轮提速 2.79×（降幅 64.1%）** |
| **CPU RHI 总计 (`rhi_total`)** | 126.95 (120.94) ms | 24.51 (23.57) ms | **19.67 (19.53) ms** | 1,717.54 → **47.41 ms** | **累计提速 6.45×** |
| **GPU 硬件光追 `Build triangle BLAS`** | 74.48 ms（1,004.7 次） | 2.81 ms（1.0 次） | **0.73 ms（1.0 次）** | 8.17 → **1.60 ms** | **较上一轮再提速 3.85×（累计 101.9×）** |
| **GPU MegaGeometry `CLAS + Cluster BLAS`** | —（CPU/Compute 代理网格） | —（0.46 ms 植被代理变形） | **1.03 + 0.34 ms（真实簇几何）** | — → **2.30 + 0.68 ms** | **8 路组相联无锁 CLAS 缓存 + 相位错峰** |
| **GPU 动态角色 VSM 标记 + 脏页光栅** | 26.10 ms | 1.12 ms | **1.13 ms（0.58 + 0.55）** | — → **1.57 + 1.14 ms** | **全 GPU 读取池化蒙皮缓冲偏移切片** |
| **GPU 整帧跨度 (`gpu_span`)** | 99.09 (97.81) ms | 16.19 (16.07) ms | **16.05 (15.95) ms** | 276.66 → 23.26 → **19.28 ms** | **均值 62.3 FPS / P50 62.7 FPS（P95 17.89 ms）** |
| **主存映射上传缓冲 (`nonlocal`)** | 261.0 MiB | 19.0 MiB | **18.7 MiB** | — | **削减 92.8%** |
| **本地显存峰值 (`device_local`)** | 1,117.0 MiB | 1,551.7 MiB | **1,529.0 MiB** | — | 含 `1,024` 页虚拟簇页池与 `163,841` 槽硬件 CLAS 池 |

- **统一虚拟几何流式、硬件 CLAS 缓存与双脚 IK 实测计数**：`1,024` 页池预算完全覆盖场景活跃工作集，30 秒漫游期间共按需增量上传 **82 个 64 KiB 物理页**（零池满抖动回退），近中景稳定保持 ~`98,800` 个植物叶片三角簇、远景 `280 m` 外域保持 ~`1,700` 个亚像素稀疏体素簇，且全部由 `VK_NV_cluster_acceleration_structure` 直接构建硬件簇级光追 BVH；160 名 NPC 累计行走 **5,388.2 m**，80,773 次锁死脚掌样本的水平均方根滑动残差由 **41.49 mm 压至 1.03 mm**。

### 3.2 优化后 GPU Top Pass 拆解（160 NPC，单帧累计毫秒）

| GPU Pass 名称 | 每帧调用次数 | 单帧累计 (ms) | P95 (ms) | 说明 |
| --- | ---: | ---: | ---: | --- |
| `Pose selected shadow clusters` | 1.0 | **1.700** | 2.908 | 8 路组相联无锁 CLAS 缓存命中判定与增量变更簇顶点/索引打包 |
| `Temporal AA resolve` + `Store history` | 2.0 | **1.322** | 1.595 | Reverse-Z 邻域钳位时域抗锯齿与历史帧写回 |
| **`Build selected triangle CLAS` + `Cluster BLAS`** | **2.0** | **1.367（1.031 + 0.337）** | **2.159** | **硬件 `VK_NV_cluster_acceleration_structure` 簇加速结构与底层 BLAS 构建** |
| `SVGF temporal + À-trous denoise` | 4.0 | **1.498** | 2.202 | ReSTIR 直接光时域矩估计与边缘保持小波降噪 |
| `GPU cluster cull` + `Main mesh visibility` | 2.0 | **1.207（0.933 + 0.275）** | 1.751 | **2,447 万源三角面常驻/虚拟分页建筑、Dragon 与区域体素森林裁剪绘制** |
| `GI-1.2 clear + trace hardware cluster probe paths` | 2.0 | **1.034（0.272 + 0.763）** | 1.407 | **硬件簇级光线追踪世界空间哈希辐射度缓存维护与探针路径追踪** |
| **`Build triangle BLAS`** | **1.0** | **0.731** | **1.220** | **单次合批从单一池化蒙皮缓冲按 `vertex_offset` 增量更新动态角色与刚体 BLAS** |
| `VSM mark receivers` + `rasterize dirty pages` | 2.0 | **1.131（0.581 + 0.550）** | 2.064 | **屏幕接收面标记 5 级 Clipmap 需求并直读池化蒙皮缓冲原子光栅化脏阴影页** |
| `Batched ordinary mesh visibility` + `work` | 16.0 | **0.847（0.521 + 0.326）** | 0.200 | 160 名角色（960 子网格）与物理道具 GPU 剔除合批光栅 |
| **`GPU skin mesh` + `previous positions`** | **12.0** | **0.708（0.384 + 0.324）** | **0.297** | **160 名角色当帧与上一帧共 836 万顶点直接写入全场景仅有的 2 个池化缓冲** |
| `Vegetation atmosphere` | 1.0 | **0.464** | 0.624 | 晴空瑞利/米氏散射与远景空气透视 |
| **`Trace Mega Geometry shadow rays`** | **1.0** | **0.404** | **0.561** | **硬件 MegaGeometry 簇级太阳软阴影与点光源可见性射线（含亚像素 LOD 覆盖掩码）** |
| `ReSTIR initial + temporal + spatial` | 2.0 | **0.343** | 0.395 | 多光源时空水塘重采样 |

### 3.3 多梯度人群规模与特性开关伸缩扫描（本轮池化蒙皮 + MegaGeometry vs 初始基线）

| 压测配置 | 实体总数 | CPU `main` (ms) | 提取 `extract` (ms) | **RDG 构建+编译 (ms)** | RHI 总计 (ms) | **本轮 GPU (ms)** | 初始基线 GPU (ms) | `device_local` (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 NPC（全建筑 + 8 Dragon + 区域虚拟流式森林 + 瀑布 + 40 刚体 + GI-1.2）** | 2,338 | **0.60** | **0.08** | **2.18** | **12.17** | **10.94 (91.4 FPS)** | 11.81 | 942.4 |
| **64 NPC（全动作模拟 + GI-1.2）** | 24,859 | **2.58** | **0.78** | **4.22** | **16.25** | **13.97 (71.6 FPS)** | 48.71 | 1,206.2 |
| **160 NPC（默认旗舰配置 + GI-1.2）** | 58,642 | **4.77** | **1.95** | **8.63** | **20.98** | **16.87 (59.3 FPS)** | 103.20 | 1,499.9 |
| **160 NPC + `SimLod` (18m / 36m 开启)** | 58,642 | **4.67** | **1.96** | **9.34** | **21.13** | **17.04 (58.7 FPS)** | 103.02 | 1,498.2 |
| **160 NPC + 仅直接光 ReSTIR（关闭 GI-1.2）** | 58,642 | **4.85** | **2.00** | **8.34** | **19.86** | **15.87 (63.0 FPS)** | 103.13 | 1,485.8 |
| **256 NPC（极限人群压力 + GI-1.2）** | 92,402 | **7.93** | **3.11** | **11.19** | **23.40** | **18.06 (55.4 FPS)** | 150.99 | 1,771.0 |

---

</details>
