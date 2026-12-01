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
| **单一池化蒙皮大缓冲（Mega Skinned Buffer + Offset）** | 将全场景动态角色蒙皮输出收敛为最多 **2 个 RDG Buffer**（`"GPU-skinned vertices"` `32 B/v` + `"Previous GPU-skinned positions"` `16 B/v`，由 `1,920` 个独立资源压缩至 `2` 个）；在 RDG 地址表引入 64 位设备地址字节偏移 `AddressEntry`（零着色器 ALU 开销切分子网格），并为 `BlasBuild`、`plain.mesh`、`outline_*.{comp,mesh}` 与 `ray_gather.comp` 补齐 `vertexOffset`，将 RDG 编译耗时压降 **52.8%（P50 降幅 58.8%）**、RHI CPU 准备耗时压降 **64.1%**。 | [skin.rs](../src/render/geometry/skin.rs) · [skin.comp](../shaders/skin.comp) · [rdg.rs](../src/rdg.rs) · [prepare.rs](../src/rhi/prepare.rs) · [geometry.rs](../src/render/geometry.rs) |
| **硬件簇级加速结构光追（MegaGeometry CLAS + Cluster BLAS）** | 基于 `VK_NV_cluster_acceleration_structure` 将常驻建筑/雕塑、`CLOD\x02` 虚拟分页资产、`4×4×4` 稀疏体素树冠及 `WorldIndex` 核外区域流式实例统一纳入 8 路组相联无锁 GPU CLAS 缓存池（`mega_clusters.comp`），直接从主视图 GPU 裁剪簇切割构建 `Triangle CLAS` + `ClusterBottom BLAS` 驱动 ReSTIR 阴影与 `GI-1.2` 二次反弹，彻底淘汰 CPU/Compute 植被阴影代理网格展开，并结合视锥外 `52 m` 投射体裁剪与按实例黄金分割风场相位错峰消除周期性重建尖峰。 | [mega.rs](../src/render/clusters/gpu/mega.rs) · [mega_clusters.comp](../shaders/mega_clusters.comp) · [clusters.rs](../src/rhi/clusters.rs) · [gpu.rs](../src/render/clusters/gpu.rs) · [cluster.glsl](../shaders/cluster.glsl) |
| **动态角色硬件光追 BLAS 持久化合批** | 统一 `Op::BuildBlas` 原始指针数组 `cmd_build_acceleration_structures_khr` 单次合批录制；按 `(instance_id, mesh_id)` 跨帧保留 `VkAccelerationStructureKHR` 槽位并基于池化蒙皮缓冲字节偏移执行增量更新，常驻缓存蒙皮网格光追索引缓冲并对 `48 m` 外次级反弹角色执行距离裁剪，将 `Build triangle BLAS` 进一步压至 **`0.73 ms`**。 | [ray.rs](../src/rhi/ray.rs) · [record.rs](../src/rhi/record.rs) · [rays.rs](../src/render/rays.rs) · [geometry.rs](../src/render/geometry.rs) |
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
| `sacred_banyan_{wood,canopy}` | 树干 Cluster LOD + 树冠混合 `4×4×4` 稀疏体素 | 50,219 | 45,619 | 1,262 / 93 组 | **23 组体素替换（0.32m 细网格）** · 38 根风动骨骼 · 73 页虚拟分页 |
| `imperial_pine_{wood,canopy}` | 树干 Cluster LOD + 针叶混合 `4×4×4` 稀疏体素 | 88,457 | 45,727 | 1,760 / 120 组 | **39 组体素替换（0.28m 细网格）** · 46 根风动骨骼 · 89 页虚拟分页 |
| `blossom_fern` | 羽状复叶 + 花序混合 `4×4×4` 稀疏体素 | 5,090 | 4,398 | 125 / 11 组 | **3 组体素替换（0.15m 细网格）** · 25 根风动骨骼 · 5 页虚拟分页 |
| `regions/`（`directory.json` + 瓦片） | CPU `640m × 640m` 区域 `WorldIndex` | — | — | 20×20 瓦片 | **7,055 个区域实例布局**（`280 m` 可视半径 + 动态物化 `BoxCollider` 界碑） |

同场叠加 8 尊 831,812 面 Stanford Dragon 雕像与 160 名银狼角色（32,014 面/人），全场景源几何达 **24,469,021（2,447 万）三角面**、**58,642 个 ECS 实体**；预烘焙资产库总计 **42.00 MiB**（`.clod` `18.22 MiB` + `.pages/.index` `23.27 MiB` / `372` 页 + `regions/` `0.51 MiB`）。

---

## 3. RTX 5070 优化前后实测对比（1280×720 @ 30 FPS 确定性漫游 900 帧）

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

## 4. 后续待演进的引擎边界项

在完成单一池化蒙皮大缓冲（2 个全场景 RDG Buffer + 偏移切片）以及 MegaGeometry 硬件簇级加速结构统一后，当前引擎面向更高阶商业制作仍保留以下 5 个清晰演进方向：

1. **骨骼蒙皮网格几何 LOD（Skeletal Mesh LOD）与视锥/遮挡前蒙皮裁剪 + GPU 骨架矩阵评估**：目前远近角色仍统一使用 32,014 面全精度网格执行 `SkinBatches`（256 人时骨骼矩阵上传约 10.2 MiB/帧），且 `posed_surfaces` 对 1,536 个子网格的 CPU 姿态表构建耗时约 7–8 ms；引入多级骨骼简化网格与 GPU 端关节调色板生成可进一步降低 256+ 人群的 CPU `rdg_build` 与矩阵上传带宽。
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
