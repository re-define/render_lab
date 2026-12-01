# Astral Botanical Citadel：全特性边界探测场景与架构优化实测报告（`citadel`）

`citadel`（**Astral Botanical Citadel / 星象植物圣城**）是为试探 Render Lab 渲染、虚拟几何流式、角色动画与物理管线真实上限而构建的旗舰综合压测场景。场景将预烘焙高精度建筑与雕塑 Cluster LOD、混合 Cluster LOD + `4×4×4` 稀疏体素化植物群落、默认 **160 名（支持 `--npcs 0..=320`）四队列多动作 NPC**、40 刚体动力学滑道 + 72 块弹簧踏板 + 6 座旋转星盘转台、**CPU `WorldIndex` 区域瓦片 + 统一 `ClusterLod` 64 KiB 核外虚拟页池双层流式加载**，以及 **6 种同帧并行着色模型**置于同一套 64 位可见性缓冲与 `LightStack`（ReSTIR DI + SVGF + GI-1.2 + Studio HDR IBL + 全 GPU 驱动动态角色 VSM）管线之下。

代码入口：[src/experiments/citadel.rs](../src/experiments/citadel.rs) · [src/assets/citadel.rs](../src/assets/citadel.rs) · [src/render/clusters/paging.rs](../src/render/clusters/paging.rs) · [examples/citadel_showcase.rs](../examples/citadel_showcase.rs)

---

## 1. 引擎核心内化、弹簧闪烁修复与架构升级

围绕 `citadel` 压测暴露的真实边界，已完成以下核心架构统一与缺陷根治：

| 演进模块 | 关键实现与根因修复 | 核心代码位置 |
| --- | --- | --- |
| **弹簧踏板闪烁根因清零** | 1) 消除跑酷甲板/基座与广场地面在 `y = 0.000000` 处的精确共面 TAA 抖动 Z-Fighting（开挖 `-1.12 m` 东西下沉跑酷庭院与 `r = 9.8m / 15.4m` 双环 `-0.40 m` 护城河，抬升坡道前唇与跑道间距）；<br>2) 将刚体滑道与接球盆移至无遮挡象限 `(±17.5, ∓31.8)` 并抬升弹簧垫行程底面（最低 `+0.19 m` 高于盆顶 `+0.18 m`）；<br>3) 在 `Spring::advance` 与 `SpringSet::apply_impulse` 中增加硬限位单向速度钳位与静止死区，根除多人同踏到底时的向下负速度累积抖动。 | [platforms.rs](../src/physics/platforms.rs) · [course.rs](../src/experiments/motion/silver/contact/course.rs) · [citadel.rs](../src/experiments/citadel.rs) · [physics_arena.rs](../src/experiments/citadel/physics_arena.rs) |
| **统一常驻与核外流式虚拟几何后端** | 升级 `CLOD\x02` 二进制格式并实现 `VirtualPaging` + `ScenePagePool`：根 DAG 组常驻显存（`page_slot = 0`），全部非根细化簇（含三角网格簇与 `4×4×4` 稀疏体素砖块 + 命中页）切分为 64 KiB 对齐 `.pages/.index` 流式包；由 `bvh.comp` / `cluster_cull.comp` 按屏幕像素误差回写 GPU 请求并保持向上闭合单调 DAG 切割，同时原生接入 `WorldIndex` 区域代理渲染，彻底删除实验层专用 `CitadelStreamer`。 | [paging.rs](../src/render/clusters/paging.rs) · [archive.rs](../src/render/clusters/archive.rs) · [gpu.rs](../src/render/clusters/gpu.rs) · [bvh.comp](../shaders/bvh.comp) · [cluster_cull.comp](../shaders/cluster_cull.comp) |
| **动态角色硬件光追 BLAS 持久化合批** | 新增 `Op::BuildBlasBatch` 与原始指针数组 `cmd_build_acceleration_structures_khr` 批量录制（将 ~63 个命令缓冲压缩为单次合批调用）；按 `(instance_id, mesh_id)` 跨帧保留 `VkAccelerationStructureKHR` 槽位并启用 `PREFER_FAST_BUILD \| ALLOW_UPDATE` 帧间增量 Refit；常驻缓存蒙皮网格光追索引缓冲（消除每帧 960 次 `Pack native ray indices` 派发）并对 `48 m` 外次级反弹角色执行距离裁剪。 | [ray.rs](../src/rhi/ray.rs) · [slot.rs](../src/rhi/slot.rs) · [rays.rs](../src/render/rays.rs) · [geometry.rs](../src/render/geometry.rs) |
| **全 GPU 驱动动态蒙皮 VSM 阴影** | 移除动态角色在 CPU 单线程重蒙皮 512 万面与每帧 245.9 MiB PCIe 顶点上传的路径；直接通过 64 位设备地址表复用 `SkinBatches` 已产出的 `device_local` 蒙皮顶点缓冲，在 GPU 上并行计算子网格光空间包围盒与顺序无关姿态哈希（`vsm_skin_bounds.comp`）、脏页 64 面作业紧凑化（`vsm_skin_jobs.comp`）及逐面原子光栅化（`vsm_raster_skinned.comp`）。 | [vsm.rs](../src/render/vsm.rs) · [vsm_skin_bounds.comp](../shaders/vsm_skin_bounds.comp) · [vsm_skin_jobs.comp](../shaders/vsm_skin_jobs.comp) · [vsm_raster_skinned.comp](../shaders/vsm_raster_skinned.comp) |
| **通用模块内化与冗余预设收敛** | `ClusterLod`、`LightStack`（ReSTIR + GI-1.2 + SVGF）、`ibl`、`foliage` 内化至 `src/render/` 与 `src/assets/`；移除被 `citadel` 完整覆盖的 `clusters`、`movement`、`mixed`、`confluence`、`forest-karst` 5 项旧预设。 | [clusters.rs](../src/render/clusters.rs) · [lighting.rs](../src/render/lighting.rs) · [ibl.rs](../src/render/ibl.rs) · [foliage.rs](../src/assets/foliage.rs) |

---

## 2. 预烘焙虚拟分页高精度资产库（`assets/citadel/`）

全部 10 类硬表面建筑、雕塑浮雕与混合体素化植物均统一烘焙为 `CLOD\x02` 常驻根簇归档 + 伴随 `.pages/.index` 64 KiB 虚拟几何流式包，持久化于 [assets/citadel/](../assets/citadel/)：

| 资产前缀（`.clod` + `.pages/.index`） | 类型与表示 | 顶点数 | 三角面数 | Meshlets / DAG 组 | 体素替换 / 风动骨骼 / 虚拟分页 |
| --- | --- | ---: | ---: | ---: | --- |
| `astral_spire` | 硬表面 Cluster LOD + `SurfacePalette` 保接缝 | 42,796 | 164,480 | 2,680 / 173 组 | 5 层嵌套齿轮浑天星盘 · 虚拟 64 KiB 分页 |
| `corinthian_arch` | 硬表面 Cluster LOD + `SurfacePalette` 保接缝 | 20,878 | 42,882 | 885 / 57 组 | 24 凹槽科林斯双柱 + 藻井拱券 · 虚拟分页 |
| `runic_obelisk` | 硬表面 Cluster LOD + `SurfacePalette` 保接缝 | 23,150 | 89,972 | 1,464 / 89 组 | 1.5 圈扭转凹槽碑身 + 双螺旋金带 · 虚拟分页 |
| `sanctuary_shrine` | 星晷火盆圆坛 Cluster LOD + `SurfacePalette` | 7,384 | 28,424 | 469 / 34 组 | `WorldIndex` 远景与大道圆坛 · 虚拟 64 KiB 分页 |
| `relief_medallion` | 科林斯山花星盘高浮雕勋章 Cluster LOD | 5,384 | 20,482 | 337 / 26 组 | 柱廊、尖塔与方尖碑浮雕饰板 · 虚拟分页 |
| `sacred_banyan_{wood,canopy}` | 树干 Cluster LOD + 树冠混合 `4×4×4` 稀疏体素 | 50,219 | 45,619 | 1,262 / 93 组 | **14 组体素替换（45 个 4³ 砖块）** · 38 根风动骨骼 · 虚拟分页 |
| `imperial_pine_{wood,canopy}` | 树干 Cluster LOD + 针叶混合 `4×4×4` 稀疏体素 | 88,457 | 45,727 | 1,760 / 120 组 | **10 组体素替换（44 个 4³ 砖块）** · 46 根风动骨骼 · 虚拟分页 |
| `blossom_fern` | 羽状复叶 + 花序混合 `4×4×4` 稀疏体素 | 5,090 | 4,398 | 125 / 11 组 | **3 组体素替换（13 个 4³ 砖块）** · 25 根风动骨骼 · 虚拟分页 |
| `regions/`（`directory.json` + 瓦片） | CPU `640m × 640m` 区域 `WorldIndex` | — | — | 20×20 瓦片 | **7,055 个区域实例布局**（含动态物化 `BoxCollider` 界碑） |

同场叠加 8 尊 831,812 面 Stanford Dragon 雕像与 160 名银狼角色（32,014 面/人），全场景源几何达 **25,327,178（2,533 万）三角面**、**58,842 个 ECS 实体**。

---

## 3. RTX 5070 优化前后实测对比（1280×720 @ 30 FPS 确定性漫游 900 帧）

测试环境：**NVIDIA GeForce RTX 5070（12 GB VRAM）**，原生 `1280×720` + Reverse-Z TAA，ReSTIR DI + SVGF + 硬件光追 GI-1.2 + Studio HDR IBL + 动态角色 VSM 全开：

### 3.1 160 NPC 全程 900 帧核心指标前后对比

| 指标项 | 优化前均值 (P50) | 优化后均值 (P50) | 峰值变化 (Before → After) | 提速 / 降幅 |
| --- | ---: | ---: | ---: | ---: |
| **CPU 模拟主线程 (`main_ms`)** | 6.00 (5.72) ms | **7.85 (7.64) ms** | 26.47 → 26.12 ms | 覆盖 58,842 实体全物理/动画步进 |
| **CPU 增量场景提取 (`extract_ms`)** | 2.19 (2.13) ms | **2.64 (2.62) ms** | 4.50 → 5.16 ms | 每帧更新 ~2,928 变换 + 160 蒙皮 |
| **CPU RDG 构建 (`rdg_build`)** | 223.43 (224.25) ms | **7.27 (7.22) ms** | 264.69 → **10.00 ms** | **提速 30.7×（消除 CPU VSM 重蒙皮）** |
| **CPU RDG 编译 (`rdg_compile`)** | 9.28 (9.35) ms | **7.64 (8.32) ms** | 16.25 → **14.39 ms** | 消除 ~1,970 个冗余 Pass 节点 |
| **CPU RHI 准备与录制 (`rhi_total`)** | 126.95 (120.94) ms | **27.13 (26.93) ms** | 1,717.54 → **136.11 ms** | **提速 4.7×（持久化 BLAS + 合批录制）** |
| **GPU 硬件光追 `Build triangle BLAS`** | 74.48 ms（1,004.7 次） | **1.10 ms（1.0 次）** | — → 2.98 ms | **提速 67.5×（合批 `ALLOW_UPDATE` + 距离裁剪）** |
| **GPU 动态角色 VSM 光栅 + 解析** | 26.10 ms（13.20 + 12.91） | **< 1.03 ms（0.75 + <0.28）** | — → 3.03 ms | **提速 > 25×（全 GPU 蒙皮流直读紧凑光栅）** |
| **GPU 整帧跨度 (`gpu_span`)** | 99.09 (97.81) ms | **20.13 (19.87) ms** | 276.66 → **26.21 ms** | **提速 4.92×（10.1 FPS → 49.7 FPS）** |
| **主存映射上传缓冲 (`nonlocal`)** | 261.0 MiB | **18.9 MiB** | — | **削减 92.8%（省去 245.9 MiB/帧 PCIe 顶点流）** |
| **本地显存峰值 (`device_local`)** | 1,117.0 MiB | **934.5 MiB** | — | 统一 64 KiB 虚拟簇页池与瞬态别名复用 |

- **统一虚拟几何流式与双脚 IK 实测计数**：30 秒漫游期间统一 `ScenePagePool` 共完成 **790 次 64 KiB 物理页上传**、峰值 **1,531 次异步磁盘读取**与 **1,193 次池预算驱逐重读**；160 名 NPC 累计行走 **5,413.5 m**，80,648 次锁死脚掌样本的水平均方根滑动残差由 **41.68 mm 压至 1.04 mm**。

### 3.2 优化后 GPU Top Pass 拆解（160 NPC，单帧累计毫秒）

| GPU Pass 名称 | 每帧调用次数 | 单帧累计 (ms) | P95 (ms) | 说明 |
| --- | ---: | ---: | ---: | --- |
| `Temporal AA resolve` + `Store history` | 2.0 | **3.461** | 5.312 | Reverse-Z 邻域钳位时域抗锯齿与历史帧写回 |
| `SVGF temporal + À-trous denoise` | 4.0 | **2.623** | 4.874 | ReSTIR 直接光时域矩估计与边缘保持小波降噪 |
| `VSM mark receivers` | 1.0 | **1.913** | 3.787 | 屏幕接收面深度反投影标记 5 级 Clipmap 虚拟阴影页需求 |
| **`Build triangle BLAS batch`** | **1.0** | **1.103** | 2.260 | **单次合批更新全部近景动态角色与刚体硬件光追 BLAS** |
| **`VSM rasterize dirty pages`** | **1.0** | **0.750** | 1.846 | **全 GPU 读取 `device_local` 蒙皮缓冲原子光栅化脏阴影页** |
| `GPU cluster cull` + `Main mesh visibility` | 2.0 | **0.917** | 1.585 | **2,020 万面常驻/虚拟分页建筑、Dragon 与区域体素森林裁剪绘制** |
| `GI-1.2 clear + trace hardware probe paths` | 2.0 | **1.255** | 2.504 | 硬件光追世界空间哈希辐射度缓存维护与探针路径追踪 |
| `Batched ordinary mesh visibility` + `work` | 16.0 | **0.972** | 0.202 | 160 名角色（960 子网格）与物理道具 GPU 剔除合批光栅 |
| `Vegetation atmosphere` | 1.0 | **0.688** | 1.680 | 晴空瑞利/米氏散射与远景空气透视 |
| `GPU skin mesh` + `previous positions` | 12.0 | **0.574** | 0.164 | 160 名角色当帧与上一帧共 836 万顶点合批蒙皮 |
| `ReSTIR initial + temporal + spatial` | 2.0 | **0.460** | 0.654 | 多光源时空水塘重采样 |
| `Trace hardware proxy shadow rays` | 1.0 | **0.291** | 0.452 | 硬件光追太阳软阴影与点光源可见性射线 |

### 3.3 多梯度人群规模与特性开关伸缩扫描（优化后 vs 优化前 GPU 对比）

| 压测配置 | 实体总数 | CPU `main` (ms) | 提取 `extract` (ms) | RDG 构建+编译 (ms) | RHI 总计 (ms) | **优化后 GPU (ms)** | 优化前 GPU (ms) | `device_local` (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 NPC（全建筑 + 8 Dragon + 区域虚拟流式森林 + 瀑布 + 40 刚体 + GI-1.2）** | 2,538 | **0.59** | **0.09** | **3.99** | 14.97 | **12.34 (81.0 FPS)** | 11.81 | 348.2 |
| **64 NPC（全动作模拟 + GI-1.2）** | 25,059 | **3.50** | **1.11** | **7.95** | 22.71 | **18.01 (55.5 FPS)** | 48.71 | 603.7 |
| **160 NPC（默认旗舰配置 + GI-1.2）** | 58,842 | **6.75** | **2.54** | **14.98** | 29.13 | **21.36 (46.8 FPS)** | 103.20 | 885.2 |
| **160 NPC + `SimLod` (18m / 36m 开启)** | 58,842 | **6.60** | **2.59** | **15.55** | 29.63 | **21.71 (46.1 FPS)** | 103.02 | 885.2 |
| **160 NPC + 仅直接光 ReSTIR（关闭 GI-1.2）** | 58,842 | **6.74** | **2.49** | **14.15** | 27.27 | **19.88 (50.3 FPS)** | 103.13 | 869.9 |
| **256 NPC（极限人群压力 + GI-1.2）** | 92,602 | **10.84** | **3.88** | **20.88** | 33.67 | **23.09 (43.3 FPS)** | 150.99 | 1,165.3 |

---

## 4. 后续待演进的引擎边界项

在完成虚拟几何后端统一以及动态角色光追与阴影瓶颈清零后，当前引擎面向更高阶商业制作仍保留以下 5 个清晰演进方向：

1. **骨骼蒙皮网格几何 LOD（Skeletal Mesh LOD）与视锥/遮挡前蒙皮裁剪**：目前远近角色仍统一使用 32,014 面全精度网格执行 `SkinBatches`（256 人时骨骼矩阵上传约 10.2 MiB/帧），且 RHI 对 ~1,000+ 独立蒙皮输出缓冲的槽位准备耗时约 27–33 ms；引入多级骨骼简化网格与统一大池化蒙皮顶点缓冲（Single Mega Skinned Buffer + Offset）可进一步把 256 人 RHI CPU 压至 `< 5 ms`。
2. **64 位可见性缓冲的半透明合成（OIT / Forward Alpha）、GPU 粒子与延迟贴花管线**：补齐玻璃、烟雾光束、水花飞沫粒子及地表延迟贴花（Decals）。
3. **切线空间法线贴图（Tangent Normal Maps）、BCn 硬件块压缩与各向异性 Mipmap 采样**：扩展顶点切线架并将通用纹理图集由未压缩 `RGBA8` SSBO 升级为硬件 `BC7 / BC5` Mip 纹理采样。
4. **动态刚体间窄相碰撞（Rigid-Rigid Narrowphase）、接触力臂力矩耦合与通用关节/布娃娃约束**。
5. **场景自动体素化多层 NavMesh 全局寻路与动态障碍局部重规划**。

---

## 5. 复现命令

```powershell
# 交互运行 Citadel 旗舰场景（默认 160 NPC，可通过 --npcs 调整人群规模）
cargo run --release --locked -- --experiment citadel
cargo run --release --locked -- --experiment citadel --npcs 256

# 离线录制 30 秒完整展示视频、6 张关键帧 PNG、Chrome Tracing GPU 时间线与伸缩扫描表
cargo run --release --locked --example citadel_showcase -- target/citadel-showcase --sweep
```
