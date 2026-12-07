# Citadel（星界植物圣城）完整渲染流程详解

`citadel`（Astral Botanical Citadel）是 Render Lab 功能覆盖最全的旗舰实验场景，在一帧内同时组合了**高模硬表面 Cluster LOD 遗迹、混合三角/稀疏体素风动植被、160 名 GPU 池化蒙皮 NPC、物理竞技场刚体/弹簧/转台、GPU 瀑布粒子流体、原生 5 操作 RTX Mega Geometry、ReSTIR DI + SVGF + GI-1.2 双反弹全局光照 + Studio HDR IBL、动态角色 VSM 与 Ping-Pong TAA**。

- **入口与配置**：[citadel.rs](../../src/experiments/citadel.rs) · [config/citadel.json](../../config/citadel.json) · [config/skinned_lod.json](../../config/skinned_lod.json)
- **实测性能数据**：[Citadel 性能与复现](../citadel-benchmark.md)（RTX 5070 160-NPC 稳态 `gpu_span_ms` P50/P95 **15.39 / 16.24 ms**）

---

## 1. 场景装配与核心配置

[citadel::build](../../src/experiments/citadel.rs#L77-L168) 构建世界并挂接以下驱动组件，由 [assembly.rs](../../src/experiments/assembly.rs#L91-L153) 与 [citadel::MODULE](../../src/experiments/citadel.rs#L48-L66) 自动装配渲染器：

| 组件 / 配置项 | 默认值 | 触发安装的渲染模块 |
| --- | --- | --- |
| `lab.citadel` | `npcs: 160`（支持 `0..=320`），`actor_vsm_base_metres: 1.4`，`receiver_height_m: [-3.0, 18.0]` | `SkinnedVsmShadowAlgorithm`（动态角色太阳 VSM）与巡游相机路线（30 s） |
| `engine.clusters.pixel_error` + `WorldIndex` | `0.35 px`；`640 m × 640 m` 区域，`visual_radius: 280.0 m`，`prefetch_margin: 48.0 m`；页池 `1024` 页（64 MiB），每帧上传上限 `48` 页 | `ClusterLod`（统一虚拟几何分页 + 两阶段 Hi-Z 光栅 + 区域代理展开） |
| `lab.vegetation` | `preset: "citadel"`，`mode: "auto"`，`raster: "auto"`，`wind: 1.15`，`pixels: 0.55`，`prefer_mega_shadows: true` | `WindSystem` 帧率风相位更新 + `AerialPerspectiveEffect` + 4 种 GI 植被/地形材质 + Mega Geometry 阴影簇 |
| `lab.surface-effects` | `kind: "water"` | `Effects` 自定义几何路由（2 处阶梯瀑布 GPU 粒子求解与网格重建） |
| `lab.cartoon`（`npcs > 0`） | 建场时调用 `cartoon::disable_image_outline` 将默认屏幕描边切为 `Outline::Off`，保留面部 SDF 阴影与卡通着装参数 | `Cartoon` 接管普通网格绘制（160 NPC 池化蒙皮与普通物理体）+ 注册 `Character cel pixels` |
| `lab.restir` + `lab.ibl` | ReSTIR `candidates: 6`、`sampling: "restir"`、`denoise: "svgf"`、`gi: "multi"`、`rays: "auto"`；IBL `exposure: -0.35`、`yaw: 26°`、`sky: false` | `LightStack`（`Restir` 生产者 + `Ibl` 生产者），并将内置 `Pbr`/`Toon` 替换为 `mixed_material.comp`/`mixed_toon.comp` |
| `engine.post_mode` | `"taa"` | `TaaPostAlgorithm`（Ping-Pong 双历史缓冲） |

**场景光源清单**（[terrain.rs](../../src/experiments/citadel/terrain.rs#L57-L83)、[monuments.rs](../../src/experiments/citadel/monuments.rs#L233-L255)）：
- 2 盏平行光：金黄主太阳光（方向 `[-0.52, 0.76, 0.39]` 朝向天空，强度 `2.15`，太阳盘角半径 `0.30°`）+ 天顶冷蓝补光（强度 `0.44`，`sky_fraction: 0.80`）。
- 20 盏点光源：中央星塔底座 4 盏暖光上射灯（`range: 26.0 m`，强度 `34.0`）+ 内外两圈共 16 盏方尖碑琥珀/青色信标灯（`range: 22.0 m`，强度 `26.0 / 24.0`，并配有自发光水晶球 `EMITTER`）。

---

## 2. 单帧渲染流程全景图

```mermaid
flowchart TD
    A["主线程：模拟与快照提取\n160 NPC 动画/Mover/物理 + 40 刚体 + 区域驻留 → 不可变 Snapshot"] --> B

    subgraph G1["阶段 1：帧前变形与统一几何可见性（Visibility Buffer）"]
        B["风骨骼调色板（wind_palettes.comp）\n当前帧 + 上一帧风动矩阵"] --> C["GPU 簇遍历与裁剪\ncluster_tables → cluster_traverse → cluster_cull（+ 流送页反馈）"]
        C --> D["第一阶段光栅（历史 Hi-Z 遮挡剔除）\n三角簇 Mesh Shader + 256 对数深度桶 4×4×4 体素砖 Compute DDA"]
        D --> E["普通与动态几何提交\nCartoon 驱动 160 NPC 池化 GPU 蒙皮 + 40 刚体/信标球 + 瀑布 water_integrate/water_surface"]
        E --> F["中间 Hi-Z 构建（hiz.slang）→ 第二阶段补绘暂缓三角与体素砖\nbrick_seed_merge + brick_resolve 发布最终 RG32UI 可见性 + D32 Reverse-Z 深度"]
    end

    subgraph G2["阶段 2：原生 RTX Mega Geometry 与硬件加速结构"]
        C --> M1["阴影预算准入（163,840 页 / 5.24M 三角上限）\nshadow_cut_cost → shadow_cut_priority（64 档）→ shadow_cut_admit → shadow_cut_roots"]
        M1 --> M2["体素展开 brick_clas.comp + 姿态与分流 mega_clusters.slang\n懒烘焙显式 TriangleClusterTemplates（稳态 0 次）\n风动不透明簇 → INSTANTIATE_TRIANGLE_CLUSTER + mega_scatter.comp\n静态/过渡簇 → 8 路显式 CLAS 缓存池"]
        M2 --> M3["双池 CBLAS（Op::BuildClusterBottom + extra_clusters）"]
        E --> M4["160 NPC 动态角色模板实例化（≤48 m）→ Multi-CBLAS + 静态 BLAS"]
        M3 --> M5["Build scene PTLAS / TLAS"]
        M4 --> M5
    end

    F --> V["阶段 3：可见性解析与运动向量\nvisibility::resolve（ShadeItem 表 / 地址表 / surface_motion.comp）"]

    subgraph G3["阶段 4：LightStack 光照计算（ReSTIR DI + SVGF + GI-1.2 + IBL）"]
        V --> R1["restir_surface.comp 重建 32B 接收面（区分双面薄树叶 sky < 0）"]
        R1 --> R2["ReSTIR DI：restir_reproject → restir_initial（6 候选）→ restir_spatial"]
        M5 --> R3["Trace Mega Geometry shadow rays\nmega_shadow.rgen + mega_shadow.rahit（去 TAA 抖动过渡掩码）"]
        R2 --> R3
        R3 --> R4["SVGF：restir_temporal_filter → restir_atrous（步长 1, 2, 4）→ restir_commit"]
        R1 --> GI1["GI-1.2：8×8 屏幕探针（每探针 8 路径）\ngi12_clear → 屏幕空间预追踪 + 硬件光追 → gi12_cache → gi12_probe → gi12_store → gi12_resolve"]
        M5 --> GI1
    end

    subgraph G4["阶段 5：材质分箱并行着色"]
        R4 --> SH["classify.comp（groupshared 直方图）→ allocate.comp → scatter.comp\n各活跃 Bin 以 ComputeDisjointWrite 并行写线性 RGBA32F 场景色"]
        GI1 --> SH
    end

    subgraph G5["阶段 6：Post-shade 场景阶段与时域显示"]
        SH --> VSM["Post-shade 动态角色 VSM（SkinnedVsmShadowAlgorithm::apply）\nvsm_mark → vsm_skin_bounds → vsm_allocate/clear → vsm_skin_jobs → vsm_raster_skinned → skinned_vsm_resolve"]
        VSM --> ATM["AerialPerspectiveEffect：vegetation_sky.comp（Preset::Citadel 天空背景）"]
        ATM --> TR["transparency::composite（如有 BLEND 表面）"]
        TR --> TAA["Ping-Pong TAA（taa.comp，A/B 双历史零全屏拷贝）"]
        TAA --> TM["ACES 色调映射（tone_map.comp）→ 选中轮廓（如有）→ 呈现/回读"]
    end
```

---

## 3. 逐阶段详细执行拆解

### 阶段 0：主线程模拟与快照提取
1. **多时钟模拟**：主线程在 `Engine::tick` 中执行帧系统（`Vegetation wind` 推进连续风时 `time`、`Effect playback` 推进瀑布时间）与固定子步系统（160 NPC 的 UAF 姿态图、跑酷 Hand-IK、RVO 人群避让、CharacterMover；40 动态刚体 + 72 弹簧板 + 6 转台物理求解；区域 `Residency` 异步流送推进）。
2. **增量场景提取**：[RenderScene](../../src/render/scene.rs) 将变更的实体变换、骨骼调色板（160 NPC 姿态矩阵）、材质与光源表打包为不可变 `Snapshot`，交由构建线程建图。

### 阶段 1：帧前变形与统一几何可见性
1. **GPU 植被风动调色板**（[gpu.rs](../../src/render/geometry/clusters/gpu.rs#L277-L291)）：为全部常驻与区域植物实例分派风动骨骼矩阵计算（当前帧 + 上一帧风相位，供表面运动向量使用）。
2. **Cluster LOD 遍历、反馈与两阶段 Hi-Z 光栅**（[gpu.rs](../../src/render/geometry/clusters/gpu.rs)）：
   - **覆盖对象**：10 个预烘焙 `.clod` 原型（星界尖塔、科林斯拱门、符文方尖碑、圣殿神龛、浮雕、榕树干/冠、松树干/冠、花蕨）、831k 三角巨龙雕像、中央广场地形与 16 块外围山地丘陵。
   - **CPU 区域裁剪**：按 `visual_radius = 280.0 m` 收集 `WorldIndex` 区域批次；因为开启了 Mega Geometry，CPU **跳过**视锥裁剪（保留潜在屏外阴影投射批次交给 GPU 裁剪）。
   - **GPU 细化与遮挡**：`cluster_tables` 展开区域实例表 → `cluster_traverse` / `cluster_cull` 按屏幕误差（硬表面 `0.35 px`、树叶 `0.55 px`）与虚拟页驻留掩码选择簇集合并回传流送请求（每帧最多请求 64 页、上传 48 页、GPU 细页池 1,024 页）。
   - **首轮 + 补绘两阶段光栅**：首轮使用上帧历史 Hi-Z 暂缓被遮挡簇；可见三角簇经 Mesh Shader 写入 `RG32UI` 可见性与 `D32_SFLOAT` 深度；可见体素簇按相机前向深度分进 256 个对数桶（10–1,000 m）由近到远排序，进入 Compute 体素胜者竞争（`brick_raster.comp`，4×4×4 稀疏砖 DDA）。
3. **普通几何、160 NPC 池化蒙皮与瀑布流体**：
   - **160 NPC + 40 刚体 + 信标水晶球**：路由至 `Cartoon::draw`（[cartoon/renderer.rs](../../src/experiments/cartoon/renderer.rs#L23-L108)）。[skin.rs](../../src/render/geometry/skin.rs) 通过 `reserve_skinned_batches` 按批次在全局池中预留连续顶点段，按 `SkinnedLodSettings`（`medium: 140 px`、`coarse: 48 px`）选择 LOD 档位，一次批派发完成当前帧与上一帧 GPU 蒙皮；非自发光且距离相机 `≤ 48 m`（`ray_distance`）的蒙皮表面同时发布给光追子系统。
   - **两处阶梯瀑布**：被 `Effects` 自定义路由（[effects.rs](../../src/experiments/effects.rs#L250-L310)）接管，运行 `water_integrate.comp`（当前 + 上一帧颗粒积分）与 `water_surface.comp`（49×241 网格顶点重建），写入同一可见性/深度缓冲并发布光线表面。
4. **中间 Hi-Z 与补绘解析**：用首轮三角 + 体素胜者深度归约生成当帧 Hi-Z，复查首轮暂缓的簇并补绘三角与体素砖；最后经 `brick_seed_merge` 合并补绘三角深度，`brick_resolve` 将胜者发布回主可见性图与最终深度图。

### 阶段 2：原生 5 操作 RTX Mega Geometry 阴影与光追场景
这是 Citadel 在 RTX 5070 上 100% 全帧率风动跑进 16.67 ms 内的核心路径（[mega.rs](../../src/render/geometry/clusters/gpu/mega.rs)、[templates.rs](../../src/render/accel/templates.rs)）：
1. **阴影候选筛选与预算准入**（[cluster.slang](../../shaders/geometry/cluster.slang#L83-L91)、[shadow_cut_admit.slang](../../shaders/lighting/shadows/shadow_cut_admit.slang)）：
   - 因默认开启 `gi: "multi"` 与 20 盏点光源，`outsideCasterVolume` 保留全部视锥内物体以及包围球距相机 `≤ 52 m` 的屏外投射体。
   - `shadow_cut_cost.comp` 统计每实例目标 cut 成本 → `shadow_cut_priority.comp` 按屏幕投影半径分 64 档 → `shadow_cut_admit.comp` 在 `163,840` 页 / `5.24M` 三角预算下为全实例预留完整表示（优先保目标细节，预算受压时降级至原生粗根或 17–21 面的源三角根）→ `shadow_cut_roots.comp` / `brick_clas.comp` 展开体素簇页。
2. **显式预烘焙模板 + 每帧全帧率实例化**（[mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang)）：
   - **懒烘焙模板**：首次被选中的可变形植物/权重原型簇（含三角与体素页、支持流送细页动态加入）按槽位代次戳烘焙一次全精度 f32（`position_truncate_bits = 0`）不透明 `TriangleClusterTemplates`；稳态帧模板重建数为 **0**。
   - **风动快路径**：约 8.6 万个全帧率风动不透明阴影簇（无降频、与光栅风相位完全同步）跳过 8 路缓存探测与索引打包，直接按砖缓存 `worldPose` 输出变形世界顶点，走 `INSTANTIATE_TRIANGLE_CLUSTER`（`fast_build = true`），经 `mega_scatter.comp` 写回统一地址表。
   - **静态缓存池**：静态建筑与带过渡掩码的簇沿用 8 路显式 CLAS 缓存池（命中复用约 1 万页，`Reused CLAS`）。
3. **双池 CBLAS + 动态角色 Multi-CBLAS + PTLAS**：
   - 阴影双池通过 `Op::BuildClusterBottom` 的 `extra_clusters` 字段合并构建集群底层 CBLAS。
   - 距离相机 `≤ 48 m` 的蒙皮 NPC 与动态表面走拓扑模板实例化 + Multi-`BUILD_CLUSTERS_BOTTOM_LEVEL`，与静态 BLAS、阴影 CBLAS 一并组装为顶层 `VK_NV_partitioned_acceleration_structure` PTLAS（或回退 TLAS）。

### 阶段 3：可见性解析与表面运动向量
[visibility::resolve](../../src/render/visibility.rs) 打包本帧统一 `ShadeItem[]` 与设备地址表，并在需要时运行 `surface_motion.comp`（结合当前帧与上一帧模型矩阵/骨骼调色板/风动调色板/瀑布历史顶点）输出全屏运动向量供 ReSTIR 时域重投影、SVGF、GI-1.2 与 TAA 消费。

### 阶段 4：LightStack 光照管线（ReSTIR DI + SVGF + GI-1.2 + IBL）
1. **接收面重建**：`restir_surface.comp` 从可见性 ID 与深度重建 32 字节 `Surface`（世界坐标、八面体法线、`sky` 编码：薄双面树叶存为负值 `-(1 + sky)` 以便后续放宽滤波阈值与双面透射响应）。
2. **ReSTIR DI 直接光采样**（[restir/graph.rs](../../src/render/lighting/restir/graph.rs)）：
   - `restir_reproject.comp` 沿运动向量重投影上帧水库 → `restir_initial.comp` 从场景 22 盏灯中每像素采样 6 个候选并结合历史 → `restir_spatial.comp` 邻域空间复用。
   - `Trace Mega Geometry shadow rays`（`mega_shadow.rgen` + `mega_shadow.rahit` + `mega_shadow.rmiss`）：每像素发射 1 条可见性射线（太阳盘面按 `0.30°` 角半径做软影采样）；仅带 LOD 过渡掩码的簇触发 `mega_shadow.rahit`，并在 [cluster_hit.slang](../../shaders/geometry/cluster_hit.slang#L9-L12) 减去每帧 TAA 亚像素抖动稳定覆盖掩码。
3. **SVGF 时空降噪**（[denoise.rs](../../src/render/lighting/denoise.rs)）：`restir_temporal_filter.comp` 累积时域一/二阶矩 → 3 步 `restir_atrous.comp`（步长 `1, 2, 4`，对 `sky < 0` 树叶放宽法线与深度边界停止阈值）→ `restir_commit.comp` 写回历史，产出 `Signal::Direct`。
4. **GI-1.2 多反弹漫反射全局光**（[diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs#L212-L292)）：
   - 每 8×8 像素生成一个屏幕探针，每探针追踪 8 条路径。
   - `gi12_clear.comp` 清理采样并淘汰过期世界体素格 → 屏幕空间预追踪 + 硬件光追补全首命中并采样世界哈希缓存 → `gi12_cache.comp` 解析首命中直接光与延迟二次反弹 → `gi12_probe.comp` 积分探针并传递二次命中 → `gi12_store.comp` 存探针历史 → `gi12_resolve.comp` 上采样解析至全屏像素，产出 `Signal::IndirectDiffuse`。
5. **Studio HDR IBL**：提供环境辐照度贴图与曝光/旋转控制（`-0.35 EV`、`26°`、`sky: false` 不直接覆写天空背景，交由后续 `vegetation_sky.comp` 绘制圣城天空）。

### 阶段 5：材质分箱与 6 种着色模型并行着色
[material/shading.rs](../../src/render/material/shading.rs) 执行 `classify.comp`（工作组 `groupshared` 局部直方图归约）→ `allocate.comp` → `scatter.comp`，随后对所有非零使用的材质 Bin 以 `Access::ComputeDisjointWrite` **无 WAW 屏障并行**间接派发，写入线性 `RGBA32F` 场景色：

| 材质 Bin（注册名） | 对应着色器 | 消费的光照输入 | 覆盖的场景对象 |
| --- | --- | --- | --- |
| `PBR pixels` | `mixed_material.comp` | `MIXED`（IBL + Direct + Indirect + SceneLights + ShadowMask） | 遗迹大理石/镀金青铜、青铜巨龙、物理刚体、信标自发光球 |
| `Toon pixels` | `mixed_toon.comp` | `MIXED` | 碧玉方尖碑/神龛、碧玉巨龙、卡通物理块 |
| `GI woodland soil` / `GI limestone` | `gi_woodland_soil.comp` / `gi_limestone.comp` | `DIRECT_DIFFUSE`（Direct + Indirect） | 外围山地丘陵、中央雕刻石广场 |
| `GI foliage` / `GI bark` | `gi_foliage.comp` / `gi_bark.comp` | `DIRECT_DIFFUSE`（树叶含双面透射） | 榕树、松树、花蕨的叶冠与树干 |
| `Character cel pixels` | `character_gi.comp` | `INDIRECT`（融合面部 SDF 阴影、角色色阶与 GI 间接光） | 160 名蒙皮 NPC |
| `Cascade water` | `water_material.comp` | 无（着色器内固定光向、天空渐变、Fresnel 与泡沫） | 两处阶梯瀑布 |

### 阶段 6：Post-shade 场景阶段、TAA 与显示输出
按 [pipeline.rs](../../src/render/pipeline.rs#L329-L440) 的固定 7 步序执行：
1. **Post-shade 角色 VSM 太阳影**（`SkinnedVsmShadowAlgorithm::apply`）：由于场景内存在未声明 `ShadowMask` 的自定义 GI/角色/水体着色器，`scene_consumes_shadow_mask` 返回 `false`，因此 VSM 在着色后执行（`npcs == 0` 时完全跳过）：
   - `vsm_mark.comp` 标记深度接收面所需页 → `vsm_skin_bounds.comp` 收集蒙皮投影体光空间包围盒 → `vsm_allocate.comp` / `vsm_clear.comp` 分配并清理脏页（5 级 × 8×8 页，128 物理槽，每帧最多更新 80 页）→ `vsm_skin_jobs.comp` → `vsm_raster_skinned.comp` 光栅脏页 → `skinned_vsm_resolve.comp` 对世界高度 `[-3.0, 18.0] m` 内的像素调制阴影因子。
2. **圣城大气天空**（`AerialPerspectiveEffect`）：`vegetation_sky.comp`（`Preset::Citadel`，`haze: None` 无远景雾遮挡）为背景像素绘制圣城天空渐变与太阳光晕。
3. **透明合成**：`transparency::composite`（当存在 `AlphaMode::Blend` 表面时执行 16×16 像素块排序合成；默认 Citadel 全为不透明表面，快速跳过）。
4. **时域抗锯齿（TAA）**：[TaaPostAlgorithm](../../src/render/post/taa.rs) 运行 `taa.comp` 使用按 `ViewId` 隔离的 A/B Ping-Pong 双历史缓冲完成重投影、邻域夹紧与历史写回（零额外全屏拷贝 Pass）。
5. **色调映射与叠加**：`tone_map.comp` 执行一次 ACES Filmic 曲线 + sRGB 编码输出 BGRA8；因默认关闭角色 `Outline::Image`，仅在控制台/UI 选中某实体时执行 `Selection outline`（`outline_image.comp`）。

---

## 4. 关键距离/预算边界与调试命令

| 边界项 | 默认值 | 影响范围 |
| --- | --- | --- |
| 蒙皮光追距离 `ray_distance` | `48.0 m` | 超过 48 m 的 NPC 不进入动态 CBLAS/PTLAS（失去 ReSTIR 光追影） |
| 角色 VSM 覆盖范围与高度 | 约 `±67–89 m`（`1.4 m × 16 × 4`），高度 `[-3, 18] m` | 超出范围或高于 18 m 的接收面无角色 VSM 太阳影 |
| 屏外 Mega Geometry 阴影截断 | `52.0 m`（球面距离） | 移出视锥且距相机 > 52 m 的树木/遗迹不再投射长阴影 |
| 区域可视半径 `visual_radius` | `280.0 m`（`prefetch: 48 m`） | 超过 280 m 的区域树林/地标跳过光栅与阴影 |
| 阴影 CLAS 页 / 三角预算 | `163,840` 页 / `5,242,880` 三角 | 超限时按投影半径优先保近景，远景退回粗根或源三角根 |
| 虚拟几何细页池预算 | `1,024` 页（64 MiB），每帧上传 ≤ 48 页 | 超过目标帧时背压降至 1 页/帧 |

**常用复现与运行时开关**：
- 离线性能剖析：`cargo run --release --locked --example citadel_showcase -- OUTPUT --npcs 160 --profile-only`
- 控制台切换阴影/光照/后处理：`vegetation shadows mega/adaptive/coarse`、`restir gi direct/single/multi/uncached`、`feature forest/water/actor/ibl/restir on/off`、`post off/taa/dlss/dlaa`。
