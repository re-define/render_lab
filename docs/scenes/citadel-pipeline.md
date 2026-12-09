# Citadel（星界植物圣城）完整渲染流程详解

`citadel`（Astral Botanical Citadel）是 Render Lab 功能覆盖最全的旗舰实验场景，在一帧内同时组合了**高模硬表面 Cluster LOD 遗迹、混合三角/稀疏体素风动植被、160 名 GPU 池化蒙皮 NPC、物理竞技场刚体/弹簧/转台、GPU 瀑布粒子流体、原生 5 操作 RTX Mega Geometry、NVIDIA RTXDI 2-ray ReSTIR DI + GI-1.2 双反弹全局光照 + 独立 NRD ReLAX 降噪 + Studio HDR IBL、动态角色 VSM 与 Ping-Pong TAA**。

- **入口与配置**：[citadel.rs](../../src/experiments/citadel.rs) · [config/citadel.json](../../config/citadel.json) · [config/skinned_lod.json](../../config/skinned_lod.json)
- **实测性能数据**：[Citadel 性能与复现](../citadel-benchmark.md)（RTX 5070 160-NPC 稳态 `gpu_span_ms` P50/P95 **15.39 / 16.24 ms**）

---

## 1. 场景装配与核心配置

[citadel::build](../../src/experiments/citadel.rs#L77-L168) 构建世界并挂接以下驱动组件，由 [assembly.rs](../../src/experiments/assembly.rs#L91-L153) 与 [citadel::MODULE](../../src/experiments/citadel.rs#L48-L66) 自动装配渲染器：

| 组件 / 配置项 | 默认值 | 触发安装的渲染模块 |
| --- | --- | --- |
| `lab.citadel` + `lab.citadel.day_cycle` + `engine.vsm.skinned` | `npcs: 160`（支持 `0..=320`），`day_cycle` 默认 `enabled: true`、`start_hour: 15.8`、`cycle_seconds: 72.0`，`actor_vsm_base_metres: 1.4`，`receiver_height_m: [-3.0, 18.0]` | 核心 `SkinnedVsmFeature` 自动安装 `SkinnedVsmShadowAlgorithm`（动态角色着色前太阳/月光 VSM）；`citadel::MODULE` 注册 `DayNightSystem`（24 小时连续昼夜循环）并提供巡游相机路线（30 s） |
| `engine.clusters.pixel_error` + `WorldIndex` | `0.35 px`；`640 m × 640 m` 区域，`visual_radius: 280.0 m`，`prefetch_margin: 48.0 m`；页池 `1024` 页（64 MiB），每帧上传上限 `48` 页 | 核心 `ClusterLodFeature`（统一虚拟几何分页 + 两阶段 Hi-Z 光栅 + 区域代理展开） |
| `lab.vegetation` | `preset: "citadel"`，`mode: "auto"`，`raster: "auto"`，`wind: 1.15`，`pixels: 0.55`，`prefer_mega_shadows: true` | 核心 `VegetationFeature`（`WindSystem` 帧率风相位更新 + `AerialPerspectiveEffect` + 植被/石材 ABI v2 材质 + Mega Geometry 阴影簇） |
| `lab.surface-effects` | `kind: "water"` | 核心 `SurfaceEffectsFeature`（`Effects` 自定义几何贡献者：2 处阶梯瀑布 GPU 粒子求解与网格重建 + `Playback` 时钟） |
| `lab.cartoon`（`npcs > 0`） | 建场时调用 `cartoon::disable_image_outline` 将默认屏幕描边切为 `Outline::Off`，保留面部 SDF 阴影与卡通着装参数 | 核心 `CartoonFeature`（160 NPC 池化蒙皮与普通物理体 + 注册统一 `character.comp`） |
| `lab.restir` + `lab.ibl`（或独立 `engine.lighting.*`） | ReSTIR `candidates: 8`（配 GPU 3D Local Light Grid）、`sampling: "restir"`、`denoise: "relax"`（含 NRD SIGMA）、`gi: "multi"`、`rays: "auto"`；IBL `exposure: -0.35`、`yaw: 26°`、`sky: false` | `PipelineModules` 5 个光照/光追槽（`SceneRayAccel`、`SceneDirectLighting`、`SceneDenoiser`、`SceneDiffuseGi`、`SceneLayerEnvironment`），全部材质统一走 ABI v2 `lighting_abi.slang` |
| `engine.post_mode` | `"taa"` | `TaaPostAlgorithm`（Ping-Pong 双历史缓冲） |

**场景光源与 24 小时昼夜循环**（[day_night.rs](../../src/experiments/citadel/day_night.rs)、[terrain.rs](../../src/experiments/citadel/terrain.rs#L57-L83)、[monuments.rs](../../src/experiments/citadel/monuments.rs#L233-L255)）：
- 2 盏平行光：金黄主太阳/银蓝月光主方向光（槽位稳定保持第 0 盏，昼间按 26° 倾角黄道运行，入夜后平滑过渡为对跖银蓝月光且仰角维持 `y ≥ 0.08`，确保 ReSTIR 主太阳拆分、NRD ReLAX 历史、GI-1.2 哈希缓存与角色 VSM 跨日出日落零历史重置）+ 天顶补光（`sky_fraction: 0.80`，随昼夜/暮光动态调制色温与强度）。
- 20 盏点光源：中央星塔底座 4 盏暖光上射灯（`range: 26.0 m`）+ 内外两圈共 16 盏方尖碑琥珀/青色信标灯（`range: 22.0 m`，配自发光水晶球 `EMITTER`）；正午柔化至 `0.45×`，入夜增强至 `1.95×` 照亮遗迹与林冠，并同步平滑调制 `lab.ibl` 曝光与 `vegetation_sky.comp` 24 小时动态天空（日出/日落霞光与太阳盘、对跖月盘光晕、三维星空与地平线雾色）。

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

    F --> V["阶段 3：可见性解析、运动向量与 Pre-shade 角色 VSM\nvisibility::resolve（ShadeItem / 地址表 / surface_motion.comp）\nSkinnedVsmShadowAlgorithm::build_shadow_mask → ShadowMaskSlot（高度 [-3, 18] m）"]

    subgraph G3["阶段 4：PipelineModules 光照 DAG（3D Light Grid + ReSTIR DI + NRD SIGMA/ReLAX + GI-1.2 + IBL）"]
        V --> R1["restir_surface.comp 重建 32B 接收面（区分双面薄树叶 sky < 0）"]
        R1 --> R2["ReSTIR DI 2-ray：3D Light Grid clear/build → restir_reproject → restir_initial → 初始可见性射线 → restir_temporal + Boiling Filter → restir_spatial"]
        M5 --> R3["Trace Mega Geometry shadow rays (ClusterRays)\nmega_shadow.rgen + rahit + opaque_shadow.rchit（float hitDist + Pre-shade 角色 VSM）"]
        V --> R3
        R2 --> R3
        R3 --> S1["NRD SIGMA（主太阳阴影）：sigma_spatial（物理接触硬化）→ sigma_temporal（16 B/px 历史 + shadowReactive）"]
        R3 --> R4["感知空间 NRD ReLAX（纯局域光）：pre-pass → Fast/Main 时域 → History Fix → 4 步 3×3 À-trous → History Clamping + 解析合成 sunEv·sigmaVis"]
        S1 --> R4
        R1 --> GI1["GI-1.2：8×8 屏幕探针（每探针 8 路径）\ngi12_clear → 屏幕空间预追踪 + 硬件光追 → gi12_cache → gi12_probe → gi12_store → gi12_resolve"]
        M5 --> GI1
        GI1 --> GI2["独立 NRD ReLAX（Indirect）：pre-pass → Fast/Main 时域 → History Fix → 3 步 3×3 À-trous → History Clamping"]
    end

    subgraph G4["阶段 5：统一 ABI v2 材质分箱并行着色（含 Pre-shade ShadowMaskSlot）"]
        R4 --> SH["classify.comp（groupshared 直方图）→ allocate.comp → scatter.comp\n全部 Bin 绑定固定 Binding 0..14（lighting_abi.slang）并行写线性 RGBA32F 场景色"]
        GI2 --> SH
    end

    subgraph G5["阶段 6：场景阶段与时域显示"]
        SH --> ATM["AerialPerspectiveEffect：vegetation_sky.comp（Preset::Citadel 天空背景）"]
        ATM --> TR["transparency::composite（如有 BLEND 表面）"]
        TR --> TAA["Ping-Pong TAA（taa.comp，A/B 双历史零全屏拷贝）"]
        TAA --> TM["ACES 色调映射（tone_map.comp）→ 选中轮廓（如有）→ 呈现/回读"]
    end
```

---

## 3. 逐阶段详细执行拆解

### 阶段 0：主线程模拟与快照提取
1. **多时钟模拟**：主线程在 `Engine::tick` 中执行帧系统（`Vegetation wind` 推进连续风时 `time`、`Effect playback` 推进瀑布时间、`Citadel day-night cycle` 按 `cycle_seconds` 推进 24 小时天体轨道与全灯组/IBL/动态天空）与固定子步系统（160 NPC 的 UAF 姿态图、跑酷 Hand-IK、RVO 人群避让、CharacterMover；40 动态刚体 + 72 弹簧板 + 6 转台物理求解；区域 `Residency` 异步流送推进）。
2. **增量场景提取**：[RenderScene](../../src/render/scene.rs) 将变更的实体变换、骨骼调色板（160 NPC 姿态矩阵）、材质与光源表打包为不可变 `Snapshot`，交由构建线程建图。

### 阶段 1：帧前变形与统一几何可见性
1. **GPU 植被风动调色板**（[gpu.rs](../../src/render/geometry/clusters/gpu.rs#L277-L291)）：为全部常驻与区域植物实例分派风动骨骼矩阵计算（当前帧 + 上一帧风相位，供表面运动向量使用）。
2. **Cluster LOD 遍历、反馈与两阶段 Hi-Z 光栅**（[gpu.rs](../../src/render/geometry/clusters/gpu.rs)）：
   - **覆盖对象**：10 个预烘焙 `.clod` 原型（星界尖塔、科林斯拱门、符文方尖碑、圣殿神龛、浮雕、榕树干/冠、松树干/冠、花蕨）、831k 三角巨龙雕像、中央广场地形与 16 块外围山地丘陵。
   - **CPU 区域裁剪**：按 `visual_radius = 280.0 m` 收集 `WorldIndex` 区域批次；因为开启了 Mega Geometry，CPU **跳过**视锥裁剪（保留潜在屏外阴影投射批次交给 GPU 裁剪）。
   - **GPU 细化与遮挡**：`cluster_tables` 展开区域实例表 → `cluster_traverse` / `cluster_cull` 按屏幕误差（硬表面 `0.35 px`、树叶 `0.55 px`）与虚拟页驻留掩码选择簇集合并回传流送请求（每帧最多请求 64 页、上传 48 页、GPU 细页池 1,024 页）。
   - **首轮 + 补绘两阶段光栅**：首轮使用上帧历史 Hi-Z 暂缓被遮挡簇；可见三角簇经 Mesh Shader 写入 `RG32UI` 可见性与 `D32_SFLOAT` 深度；可见体素簇按相机前向深度分进 256 个对数桶（10–1,000 m）由近到远排序，进入 Compute 体素胜者竞争（`brick_raster.comp`，4×4×4 稀疏砖 DDA）。
3. **普通几何、160 NPC 池化蒙皮与瀑布流体**：
   - **160 NPC + 40 刚体 + 信标水晶球**：由核心 `Cartoon::draw` 几何贡献者（[features/cartoon.rs](../../src/render/features/cartoon.rs)）驱动。[skin.rs](../../src/render/geometry/skin.rs) 通过 `reserve_skinned_batches` 按批次在全局池中预留连续顶点段，按 `SkinnedLodSettings`（`medium: 140 px`、`coarse: 48 px`）选择 LOD 档位，一次批派发完成当前帧与上一帧 GPU 蒙皮；非自发光且距离相机 `≤ 48 m`（`ray_distance`）的蒙皮表面同时发布给光追子系统。
   - **两处阶梯瀑布**：被核心 `Effects` 自定义几何贡献者（[features/effects.rs](../../src/render/features/effects.rs)）接管，运行 `water_integrate.comp`（当前 + 上一帧颗粒积分）与 `water_surface.comp`（49×241 网格顶点重建），写入同一可见性/深度缓冲并发布光线表面。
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

### 阶段 4：LightStack 光照管线（ReSTIR DI + GI-1.2 + NRD ReLAX + IBL）
1. **接收面重建与远景防闪烁**：`restir_surface.comp` 与 `resolve.slang` 共用 [pbr_diffuse.slang](../../shaders/common/pbr_diffuse.slang) 的重心预滤波 `samplePbrPaletteBary`（消除粗 Cluster LOD 跨材质三角形的幽灵材质与亚像素跳变）以及 [surface.slang](../../shaders/materials/surface.slang) 的解析重心导数 Geometric Specular AA（`geometricSpecularAaRoughness`），同时重建 32 字节 `Surface`（薄双面树叶存为负值 `-(1 + sky)`）。
2. **ReSTIR DI 2-ray + GPU 3D Local Light Grid + 平行光拆分**（[restir/graph.rs](../../src/render/lighting/restir/graph.rs) · [restir/math.rs](../../src/render/lighting/restir/math.rs) · [restir_light_grid.slang](../../shaders/lighting/restir/restir_light_grid.slang)）：
   - `directional_split` 将主导平行光（太阳/月光）与次级平行天顶补光（`sky_fraction = 0.80`）移出局域光表确定性评估；`partition_gpu_light_bytes` 将 20 盏有限半径点光源（`22–26 m`）散射进相机居中世界对齐的 `32×16×32` GPU 3D 局域光网格（自适应格距 `7.7 m`，`clear+build` 实测仅 `0.004 ms`，单 δ 灯走零方差单次求值快路径），使 `candidates: 8` 即可 100% 命中当前体素内有效信标灯并消除夜间柱廊噪点；随后经 `restir_reproject.comp` → Pass 2 初始可见性射线 → `restir_temporal.comp`（`RAB_AreMaterialsSimilar` + 留一均值 8×8 Boiling Filter）→ `restir_spatial.comp` Pairwise MIS 空间复用。
   - `Trace Mega Geometry shadow rays`（`Shader::ClusterRays`：`mega_shadow.rgen` + `mega_shadow.rahit` + `opaque_shadow.rchit` + `mega_shadow.rmiss`）：局域光水库继续走 `SKIP_CLOSEST_HIT` 零开销二值遮挡；ReLAX 下不透明表面主太阳射线改用 `rayShadowHitDist` 记录精确最近遮挡距离（VSM 全遮挡写 `0.05 m` 并跳过射线），输出至独立 8 B/px `rawSunShadow` 通道，保证 `raw` 100% 仅含局域光与天光。
3. **独立 NRD SIGMA（主太阳阴影）+ 感知空间 NRD ReLAX（Direct 局域光 + Indirect GI-1.2）**（[denoise.rs](../../src/render/denoise.rs) · [sigma.rs](../../src/render/denoise/sigma.rs) · [relax.rs](../../src/render/denoise/relax.rs)）：
   - 先经 `restir_commit_reservoir.comp` 写回空间前 `R_temp` 水库历史；NRD SIGMA（`sigma_spatial` + `sigma_temporal`，共 `0.456 ms`）对不透明主太阳阴影做物理接触硬化（`penumbraPx < 0.75 px` 半径归零杜绝靴底/柱基漏光，连续地面移动阴影单帧重置并产出精确标量 `shadowReactive`）；感知空间 NRD ReLAX Direct 仅对纯局域光滤波并在写回纯局域光历史后解析合成 `sunEv * sigmaVis`（保持金属/大理石太阳高光锐利），将 `max(localReactive, shadowReactive)` 经 `directLight.moments.w → hdrColor.a` 统一透传给 **TAA 与 DLSS**；GI-1.2 Indirect 保持独立 3 步 ReLAX 零侵入。
4. **GI-1.2 多反弹漫反射全局光**（[diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs#L216-L330)）：
   - 每 8×8 像素生成一个屏幕探针，每探针追踪 8 条路径（核心算法保持不变）。
   - `gi12_clear.comp` 清理采样并淘汰过期世界体素格 → 屏幕空间预追踪 + 硬件光追补全首命中并采样世界哈希缓存 → `gi12_cache.comp` 解析首命中直接光与延迟二次反弹 → `gi12_probe.comp` 积分探针并传递二次命中 → `gi12_store.comp` 存探针历史 → `gi12_resolve.comp` 上采样解析为 `Signal::RawIndirectDiffuse`，再由独立降噪模块完成全分辨率时域/空域降噪。
5. **Studio HDR IBL**：提供环境辐照度贴图与曝光/旋转控制（`-0.35 EV`、`26°`、`sky: false` 不直接覆写天空背景，交由后续 `vegetation_sky.comp` 绘制圣城天空）。

### 阶段 5：统一 ABI v2 材质分箱并行着色
[material/shading.rs](../../src/render/material/shading.rs) 执行 `classify.comp`（工作组 `groupshared` 局部直方图归约）→ `allocate.comp` → `scatter.comp`，随后对所有非零使用的材质 Bin 绑定统一的 **ABI v2 Binding `0..14`**（[lighting_abi.slang](../../shaders/materials/lighting_abi.slang)）与 8 字节 `[materialBin, lightingFlags]` Push Constant，以 `Access::ComputeDisjointWrite` **无 WAW 屏障并行**间接派发，写入线性 `RGBA32F` 场景色：

| 材质 Bin（注册名） | 统一 ABI v2 着色器 | 消费的 ABI v2 通道 | 覆盖的场景对象 |
| --- | --- | --- | --- |
| `PBR pixels` | `pbr.comp` | IBL + Direct + Indirect + SceneLights + Pre-shade ShadowMask | 遗迹大理石/镀金青铜、青铜巨龙、物理刚体、信标自发光球 |
| `Toon pixels` | `toon.comp` | IBL + Direct + Indirect + SceneLights + Pre-shade ShadowMask | 碧玉方尖碑/神龛、碧玉巨龙、卡通物理块 |
| `GI woodland soil` / `GI limestone` | `gi_woodland_soil.comp` / `gi_limestone.comp` | Direct + Indirect + ShadowMask | 外围山地丘陵、中央雕刻石广场 |
| `GI foliage` / `GI bark` | `vegetation_material.comp` / `vegetation_bark.comp` | Direct + Indirect + ShadowMask（树叶含双面透射） | 榕树、松树、花蕨的叶冠与树干 |
| `Character cel pixels` | `character.comp` | Indirect + SceneLights + ShadowMask（融合面部 SDF 与色阶） | 160 名蒙皮 NPC |
| `Cascade water` | `water_material.comp` | 固定光向、天空渐变、Fresnel 与泡沫（兼容 ABI v2 槽位） | 两处阶梯瀑布 |

### 阶段 6：场景阶段、TAA 与显示输出
在材质着色前，`SkinnedVsmShadowAlgorithm::build_shadow_mask` 已完成角色太阳 VSM（`vsm_mark` → `vsm_skin_bounds` → `vsm_allocate/clear` → `vsm_skin_jobs` → `vsm_raster_skinned` → `skinned_vsm_mask.comp`，`npcs == 0` 时跳过）并写入 `ShadowMaskSlot`（高度范围 `[-3.0, 18.0] m`），仅在着色阶段调制直接太阳光而不压暗 GI/IBL/自发光。材质着色后按 [pipeline.rs](../../src/render/pipeline.rs#L368-L450) 执行：
1. **圣城 24 小时动态天空**（`AerialPerspectiveEffect`）：`vegetation_sky.comp`（由 `PlantSettings.sky_sun_dir` 驱动动态分支）为背景像素绘制昼夜/黎明/黄昏渐变天空、太阳盘与 Mie 霞光、对跖月盘与月晕、三维星空及与实时地平线色匹配的远景大气透视。
2. **透明合成**：`transparency::composite`（当存在 `AlphaMode::Blend` 表面时执行 16×16 像素块排序合成；默认 Citadel 全为不透明表面，快速跳过）。
3. **时域抗锯齿（TAA）与 DLSS 统一响应掩码**：[TaaPostAlgorithm](../../src/render/post/taa.rs) 运行 `taa.comp` 使用按 `ViewId` 隔离的 A/B Ping-Pong 双历史缓冲，在标准可逆 Reinhard Tonemap 空间完成 3×3 YCoCg 方差裁剪与对称混合并消费 SIGMA + ReLAX 统一光照响应掩码（同时已接入 `dlss.slang` 的 `pInBiasCurrentColorMask`）。
4. **色调映射与叠加**：`tone_map.comp` 执行一次 ACES Filmic 曲线 + sRGB 编码输出 BGRA8；因默认关闭角色 `Outline::Image`，仅在控制台/UI 选中某实体时执行 `Selection outline`（`outline_image.comp`）。

---

## 4. 关键距离/预算边界与调试命令

| 边界项 | 默认值 | 影响范围 |
| --- | --- | --- |
| 蒙皮光追距离 `ray_distance` | `48.0 m` | 超过 48 m 的 NPC 不进入动态 CBLAS/PTLAS，由着色前角色 VSM（`ShadowMaskSlot`）无缝接管其太阳影并融合进 ReSTIR DI 主太阳通道 |
| 角色 VSM 覆盖范围与高度 | 约 `±67–89 m`（`1.4 m × 16 × 4`），高度 `[-3, 18] m` | 超出范围或高于 18 m 的接收面无角色 VSM 太阳影 |
| 屏外 Mega Geometry 阴影截断 | `52.0 m`（球面距离） | 移出视锥且距相机 > 52 m 的树木/遗迹不再投射长阴影 |
| 区域可视半径 `visual_radius` | `280.0 m`（`prefetch: 48 m`） | 超过 280 m 的区域树林/地标跳过光栅与阴影 |
| 阴影 CLAS 页 / 三角预算 | `163,840` 页 / `5,242,880` 三角 | 超限时按投影半径优先保近景，远景退回粗根或源三角根 |
| 虚拟几何细页池预算 | `1,024` 页（64 MiB），每帧上传 ≤ 48 页 | 超过目标帧时背压降至 1 页/帧 |

**常用复现与运行时开关**：
- 离线性能剖析：`cargo run --release --locked --example citadel_showcase -- OUTPUT --npcs 160 --profile-only`
- 控制台切换阴影/光照/昼夜/后处理：`citadel time [0..24]`、`citadel day-cycle [on|off|speed SECONDS]`、`vegetation shadows mega/adaptive/coarse`、`restir gi direct/single/multi/uncached`、`restir denoise relax/svgf/spatial/off`、`feature forest/water/actor/ibl/restir on/off`、`post off/taa/dlss/dlaa`。
