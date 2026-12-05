# 多几何统一管线：普通网格、蒙皮、三角簇、稀疏体素砖与流送边界

Render Lab 在同一帧内并存七类几何输入：普通刚体网格、GPU 池化蒙皮网格、Cluster LOD 三角簇（静态 / 植物风动 / 加权骨骼蒙皮）、混合 `4×4×4` 稀疏体素砖、区域 HLOD 轮廓、程序化动态水面以及半透明与独立森林流送路径。本篇说明这些几何表示在**数据模型、可见性缓冲、表面重建、着色分箱、运动矢量、阴影与光追**各层如何收敛到统一契约，并明确标出当前尚未打通的接缝。

## 1. 端到端收敛架构

除 `AlphaMode::Blend` 与遗留的 `forest_stream` 外，所有不透明与遮罩几何都在**主可见性缓冲（`RG32UI`）+ Reverse-Z 深度（`D32_SFLOAT`）+ 统一 `ShadeItem[]` 表面记录表**处汇合，使下游材质着色、运动矢量、ReSTIR/GI-1.2 接收面、虚拟纹理反馈、屏幕描边与区域计数无需关心上游几何来源。

```mermaid
flowchart TD
    subgraph Frontend["几何前端与光栅化"]
        O["普通刚体 / 池化蒙皮 / AlphaMask\nOrdinaryDrawList 或 plain.mesh"]
        HLOD["区域 HLOD 轮廓\ndistrict.mesh / district_partial.mesh"]
        FX["动态水面与河道\nwater / river compute + raster_plain"]
        CL["Cluster LOD 三角簇\n场景实例 + WorldIndex 区域代理\ncluster.mesh / cluster_plant.mesh"]
        VX["4x4x4 稀疏体素砖\nbrick_raster.comp 或 brick.mesh\n(合成 hit 页编码)"]
        OUT["几何描边 Hull / Quad\nvis = (0, 1)"]
        BL["半透明 AlphaMode::Blend\nblend_bins.comp (不写主可见性)"]
        FS["独立森林流送 forest_stream\n私有 RG32UI + 私有深度"]
    end

    subgraph Unified["统一可见性契约"]
        VB["Primary Visibility RG32UI (vis.x, vis.y)\n+ Reverse-Z Depth D32_SFLOAT"]
        ITEMS["统一表面表 ShadeItem[] (176 B/项)\n前缀 0..prefix.count = 簇与区域代理\n后缀 prefix.count.. = 普通/水面/遮罩/HLOD"]
        ADDR["统一设备地址表 addr[] (u64 BDA)\n顶点 / 索引 / 簇表 / 细页表 / 姿态 / 属性"]
    end

    subgraph Downstream["共享下游消费者 (surfaceTriangle)"]
        SHADE["材质分箱与间接着色\nclassify -> allocate -> scatter -> resolve.glsl"]
        MV["统一运动矢量\nsurface_motion.comp (6 种运动源)"]
        GI["ReSTIR DI + GI-1.2\nrestir_surface.comp / gi12_cluster.rchit"]
        VT["虚拟纹理反馈 / 屏幕描边 / 区域计数\nmaterial_feedback / outline_image / count_region_visibility"]
        VSM["VSM 太阳阴影解析\nregional_vsm_resolve / skinned_vsm_resolve"]
    end

    O --> VB
    HLOD --> VB
    FX --> VB
    CL --> VB
    VX --> VB
    OUT --> VB
    O --> ITEMS
    HLOD --> ITEMS
    FX --> ITEMS
    CL --> ITEMS
    VX --> ITEMS
    ITEMS --> ADDR

    VB --> SHADE
    ITEMS --> SHADE
    VB --> MV
    ITEMS --> MV
    VB --> GI
    ITEMS --> GI
    VB --> VT
    ITEMS --> VT
    VB --> VSM

    SHADE -->|"SceneLayers.color"| BL
    FS -->|"深度对比合入主颜色\nforest_actor_resolve.comp"| SHADE
```

## 2. 路由判定：实例如何进入对应几何路径

主线程在提取阶段通过 `RenderInstance::geometry_path` 与 `GeometryRoutes::new` 决定每个场景实体走普通路径还是 Cluster LOD 路径，另外由渲染组合器按自定义路由优先拦截特效表面：[实例路由](../../src/render/scene.rs) · [路由构建](../../src/render/scene/routes.rs) · [组合器](../../src/render/pipeline/composition.rs)

| 几何类型 | 入口判定条件 | 主要实现入口 |
| --- | --- | --- |
| 自定义 `SurfaceRoute`（水面 / 河道） | 材质为 `Shading::Custom("Cascade water" \| "Woodland river")`（同时标记 `ORDINARY`） | [effects.rs](../../src/experiments/effects.rs) |
| 普通几何 `GeometryPath::Ordinary` | 满足以下任一条件即落入普通路径：未启用 `cluster_lod`；网格无 `meshlets`/`hierarchy`；标记 `lab.cluster_lod.ordinary`；`alpha_mode != Opaque`；携带 `surface_vertices`（第二套 UV 或切线）；带 `skin` 但非 `engine.clusters.weighted` 加权簇网格；带 `regional_hlod`；启用了 `Edges`/`Hull`/`Quad` 几何描边或带 `topology` 的边描边 | [geometry.rs](../../src/render/geometry.rs) · [draw_list.rs](../../src/render/geometry/draw_list.rs) |
| Cluster LOD（场景实例） | 非上述条件且存在 `meshlets` + `hierarchy`（含硬表面静态簇、带 `PlantGeometry` 的风动/体素簇、`engine.clusters.weighted` 加权蒙皮簇） | [clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs) |
| Cluster LOD（区域代理实例） | 来自 `WorldIndex` 不可变区域页的 `RegionProxy`，通过 `engine.clusters.region_bindings` 绑定到原型网格与材质 | [clusters/gpu/regions.rs](../../src/render/geometry/clusters/gpu/regions.rs) |
| 独立森林流送 `forest_stream` | 场景携带 `lab.forest_stream` 组件，作为 `SceneStage::Backdrop` 接入 | [vegetation/streaming.rs](../../src/experiments/vegetation/streaming.rs) |

## 3. 统一核心契约：可见性编码、表面表与 `surfaceTriangle`

### 3.1 64 位可见性缓冲（`RG32UI` / `uvec2`）编码规范

主可见性附件每个像素存放一个 64 位无符号整数对 `(vis.x, vis.y)`，所有写入主可见性缓冲的几何路径遵守同一套解码约定：[可见性目标](../../src/render/visibility.rs) · [着色重建](../../shaders/surface.glsl) · [分类分箱](../../shaders/classify.comp)

| 写入者 | `vis.x` | `vis.y` | 写入目标 |
| --- | --- | --- | --- |
| 背景 / 天空 | `0` | `0` | 主 `Visibility IDs` |
| 几何描边（`outline_hull.mesh` / `outline_quad.mesh`） | `0` | `1`（在 `classify.comp` 中直接填墨线色 `0xff33283b`） | 主 `Visibility IDs` |
| 普通刚体 / 池化蒙皮 / AlphaMask / 水面 / 区域 HLOD | `surface_id + 1`（位于 `prefix.count..`） | `tri`（直接索引 `uvec4 faces[]`） | 主 `Visibility IDs` |
| Cluster LOD 三角簇（场景与区域代理） | `obj.routing.y + 1`（位于 `0..prefix.count`） | `(cluster_id << 6) \| tri_in_cluster`（单簇最多 64 三角形） | 主 `Visibility IDs` |
| `4×4×4` 稀疏体素砖（Compute 与 Mesh 两条路径） | `obj.routing.y + 1`（位于 `0..prefix.count`） | `((page_base + (tag >> 24)) << 6) \| tri_in_page`（指向合成 hit/CLAS 盒面页内三角形 `0..63`） | 主 `Visibility IDs` |
| **分叉路径** `forest_stream`（橡树簇 / 草丛 / 橡树体素） | `(lod << 16) \| (lit8 << 8) \| mat_id` | `packHalf2x16(uv)` | 私有 `Forest hit material and UV` |

**体素与三角形统一的关键设计**：体素离线烘焙时，每个逻辑 `VOXEL_CLUSTER` 后都会在簇表尾部（`streams.count..streams.shadow_count`）追加若干合成**命中 / CLAS 页**（每页至多 8 个暴露单元 × 8 角点 = 64 顶点、64 个暴露面三角形）。无论是 Compute DDA 光栅化还是 Mesh Shader 光栅化，命中体素后写出的 `vis.y` 都是与普通三角簇完全同构的 `(synthetic_cluster_id << 6) | tri_in_page`，因此在着色、运动矢量、虚拟纹理反馈与 GI-1.2 中彻底消除“像素是体素还是三角形”的外部分支差异。[体素砖编码](../../src/render/geometry/clusters/bvh/voxels/bricks.rs) · [体素光栅](../../src/render/geometry/clusters/gpu/bricks.rs)

### 3.2 统一表面表 `ShadeItem`（176 字节）与 `SurfaceInstance`（144 字节）

每帧构建的 `ResolveInputs` 包含六个核心绑定：`ids`、`objects`（`ShadeItem[]`）、`addresses`（`u64[]` 缓冲设备地址表）、`camera`、`depth`、`motion`。[表面表实现](../../src/render/visibility/tables.rs) · [材质绑定结构](../../src/render/material/bindings.rs) · [GLSL 定义](../../shaders/cluster.glsl)

- **`SurfaceInstance`（144 B，GLSL `Instance`）**：
  - `model: mat4`（64 B）：世界变换矩阵（GPU 池化蒙皮因已输出世界顶点，设为单位矩阵）。
  - `color: vec4`（16 B）：材质基色乘以 `Instance.appearance` 线性 RGB 染色。
  - `params: vec4`（16 B）：`[metallic, roughness, max_scale 或 cartoon_azimuth, diffuse_transmission 或 cartoon_threshold]`。
  - `tex: uvec4`（16 B）：`[atlas_offset, width, height, flags]`，其中 `tex.w` 编码共享几何与材质状态位：
    - `bit 0`：`edge_ink`（按三角形边掩码描边）；`bit 5`：`visualize_lod`（LOD 调色板可视化）；
    - `bit 6`：`PLANT`（植物骨骼加权顶点）；`bit 8`：`HAS_VOXEL`（参与叶冠混合 LOD）；`bit 9`：`GEOMETRY_VIEW`（三角橙 / 体素青视图）；
    - `bit 10`：`TEMPORAL_REACTIVE`（通知 TAA 降低历史权重）；`bit 12`：`WIND_DEFORM`（采样风动骨骼调色板）；
    - `bit 13`：`LIGHT_EMITTER`（排除出 ReSTIR 接收面）；`bit 14`：`WEIGHTED_VERTICES`（64 B 加权顶点）；`bit 15`：`SKELETAL_POSE`（采样集群骨骼姿态）；
    - `bit 16`：`material.ink`（默认屏幕空间描边资格）；`bits 17..31`：虚拟纹理句柄（`sampleVirtual`）。
  - `routing: uvec4`（16 B）：在 `ShadeItem.obj` 中存放 `[material_bin, face_sdf_offset, palette_addr_slot, palette_base_offset]`；在剔除专用表 `ClusterScene.instances` 中则复用为 `[regional_coverage_seed_weight, surface_id, asset_index, palette_base_offset]`。
  - `mr: uvec4`（16 B）：`[pbr_atlas_offset, pbr_w, pbr_h, material_slot]`。
- **`ShadeItem`（176 B，GLSL `Item`）**：在 `SurfaceInstance` 后追加两个 `uvec4`：
  - `refs: uvec4`：`[vert_addr_slot, idx_addr_slot, clusters_addr_slot, cluster_word]`。
    - `cluster_word == 0`：普通几何（`faces` 为 `uvec4[tri]`，第 4 分量为边掩码）；
    - `cluster_word == 1`：常驻非分页簇；
    - `cluster_word >= 2`：分页簇，页表设备地址在 `addr[refs.w - 2]`。
  - `appearance: uvec4`：`[packed_tint_rgba8, entity_id_lo, entity_id_hi, policy_and_attr]`，携带 64 位实体/放置 ID（供屏幕描边与视图选中跨代理升级保持一致）、描边策略以及普通几何的 `surface_vertices` 地址槽与蒙皮标志。

**前缀 / 后缀布局**：`ClusterLod` 在构图初期先用 `cluster_tables.comp`（场景实例）和 `regional_cluster_tables.comp`（区域代理）并行展开 `0..prefix.count` 的 `ShadeItem[]` 与 `Previous[]`；随后所有普通、水面、遮罩与 HLOD 表面通过 `SurfaceRecords::register_scene` 追加到 `prefix.count..`，由 `ordinary_slots.comp` 在 `PassPhase::Bins` 阶段展开并拼成同一份 `objects` 缓冲。

### 3.3 统一表面重建：`surfaceTriangle(...)`

所有着色器、运动矢量、ReSTIR 接收面、虚拟纹理反馈与 GI-1.2 簇光追命中都调用 [shaders/surface.glsl](../../shaders/surface.glsl) 中的 `surfaceTriangleWithPalette(...)`，按三分支完成世界空间三角形与属性重建：

1. **普通几何分支（`item.refs.w == 0`）**：从 `addr[refs.y]` 直接读取 `uvec4(v0, v1, v2, edgeMask)`，按 `WEIGHTED_VERTICES` / `PLANT` / 默认 32 B `Vertex` 读取顶点并乘以 `obj.model`。
2. **簇三角分支（`item.refs.w != 0` 且 `(c.meta.w & VOXEL_CLUSTER) == 0`）**：通过 `c = Meshlets(addr[refs.z]).v[primitive >> 6]` 取簇头；若 `pageSlot = c.meta.z >> 8` 非零，则从 `SurfacePageTable(addr[refs.w - 2]).pages[pageSlot - 1]` 重定向顶点与索引地址；解包簇内 3 个字节局部索引，再经同一顶点提取路径完成静态变换、植物风动（`plantMatrix`）或加权蒙皮（`skeletalTransform`）。
3. **簇体素分支（`item.refs.w != 0` 且 `(c.meta.w & VOXEL_CLUSTER) != 0`）**：读取合成命中页的暴露面字 `faceWord = index.v[c.span.z + (primitive & 63) / 2]`，从 `BrickWords` 中取出 `PlantCell` 与 `PlantBrick`，算出该体素单元包围盒 8 角点中的当前面 3 个角点，若启用 `WIND_DEFORM` 则施加砖块绑定骨骼的风动矩阵，并用 3-lobe 球面法线 `cellNormal(cell, face)` 与单元常数 `cell.uv` 输出完全相同的 `(clip, pos, norms, uv)`。

## 4. 七类几何的前端准备、光栅与阴影/光追接入细节

### 4.1 普通刚体与 GPU 池化蒙皮
- **蒙皮**：`SkinBatches` 将全部普通蒙皮网格打包进两个场景级局部缓冲 `"GPU-skinned vertices"`（32 B/顶点）与 `"Previous GPU-skinned positions"`（16 B/顶点），由 `skin.comp` 与 `skin_previous.comp` 在世界空间求值。CPU 侧 `SkinnedLods` 按屏幕跨度为无拓扑依赖的蒙皮网格选择 2 级简化网格。[蒙皮池](../../src/render/geometry/skin.rs) · [蒙皮 LOD](../../src/render/geometry/skinned_lod.rs)
- **光栅批处理**：小于 16 个表面或参考绘制模式直接逐表面发射 `plain.mesh` + `visibility.frag`；16–256 个表面打包进 `OrdinaryDrawList`，依次运行 `ordinary_cull.comp`（刚体测 8 角点、蒙皮扫变形顶点）→ `ordinary_work.comp`（保序前缀和生成间接参数）→ `ordinary.mesh`（二分查找所属表面，每工作组输出至多 32 三角形）。[批量光栅](../../src/render/geometry/draw_list.rs)
- **几何描边**：`Edges` 运行 `outline_edges.comp` 生成逐面边掩码供 `resolve.glsl` 着色；`Hull` 与 `Quad` 直接向同一组可见性/深度附件写入 `(0, 1)`。[描边模块](../../src/render/outline.rs)

### 4.2 Cluster LOD 三角簇与混合稀疏体素砖
- **离线与分页**：每个网格经 `meshoptimizer_rs::clusterlod` 生成单调簇 DAG 与 8 叉空间 BVH，可附加 `4×4×4` 稀疏体素砖替换粗层叶冠，并持久化为 `.clod` v2 归档 + 64 KiB `.pages`/`.index` 虚拟细页包。最粗根层永久常驻，非根细组按 GPU 反馈由共享 `ScenePagePool` 异步流送。[BVH 打包](../../src/render/geometry/clusters/bvh.rs) · [细页流送](../../src/render/geometry/clusters/paging.rs) · [归档格式](../../src/render/geometry/clusters/archive.rs)
- **三类形变统一进簇**：静态簇用 32 B 顶点 + `obj.model`；植物风动用 `plants.comp` 生成每实例风动骨骼调色板；加权蒙皮簇（`engine.clusters.weighted`）由 `clusters/gpu/skeleton.rs` 上传按角色排列的 `[保守包围球, 根矩阵, 关节矩阵...]`，在 `cluster.mesh`、`surface.glsl`、`mega_clusters.comp` 与 `surface_motion.comp` 中实时线性混合蒙皮。
- **两阶段 Hi-Z 与体素光栅**：
  1. `instances.comp` → 逐层 `bvh.comp`（输出缺页反馈）→ `cluster_cull.comp`（LOD 切面与叶冠过渡带判断）→ `occlusion.comp`（对照上帧带浮动原点平移修正的 Hi-Z，分出首轮三角、暂缓簇与按 256 对数深度分桶的体素砖任务）。
  2. 首轮 `cluster.mesh` 与普通几何写入主可见性/深度。
  3. **体素光栅双后端**：
     - **Compute 路径**（支持 64 位缓冲原子时的默认路径）：`brick_seed.comp` 用已画硬件深度初始化 `uint64_t winners[]` → `brick_bin_prefix.comp` / `brick_bin_scatter.comp` 由近及远重排砖任务 → `brick_raster.comp` 以 32 通道负载均衡执行早期深度拒绝与 3D DDA，并用 `atomicMax` 竞争 `(hit_handle, depthBits)`；最终由 `brick_resolve.comp`（32 位范围句柄直接二分还原）或 `brick_resolve_job.comp`（总句柄超 32 位时回退到按任务索引重追踪胜出砖）解出 `(vis, depth)`，通过 `Op::WritePixels` 写回主可见性/深度图。
     - **Mesh Shader 路径**（`BrickRaster::Mesh`）：小于等于 `4×4` 像素且面积 ≤ 4 的微砖直接在 `brick.mesh` 内完成 DDA 并输出单像素微三角，大砖输出 2 三角包围四边形并在 `brick.frag` 中以 `depth_less` 执行 DDA。
  4. 以首轮结果（Compute 读 `winners`、Mesh 读硬件深度）构建当帧 Hi-Z，复查暂缓簇并补绘二轮三角与体素，最后更新历史 Hi-Z。

### 4.3 区域 HLOD、水面、AlphaMask 与 AlphaBlend
- **区域 HLOD 轮廓**：经 `Ordinary` 路由但走 `district.mesh` / `district_partial.mesh` + `visibility_plant.frag`，利用顶点 `uv.y` 中打包的 32 米格坐标对照 `region_visual_radius` 与缺失格表执行剔除或 `regional_handoff.glsl` 屏幕门淡出，最终仍写入标准普通可见性 ID。
- **程序化水面 / 河道**：Compute 积分/变形顶点后调用 `register_scene` 与 `raster_plain` 进入主可见性缓冲，并注册为动态光追表面，着色走标准 `resolve.glsl` 材质分箱（河道额外在 `SceneStage::Reflections` 运行 `river_reflections.comp` 屏幕空间反射）。
- **AlphaMask vs AlphaBlend**：`AlphaMode::Mask` 用 `alpha_mask.mesh` + `alpha_mask.frag` 裁切后写入主可见性缓冲，后续完全统一；`AlphaMode::Blend` **不写入主可见性缓冲**，而是收集进 `t.blended`（仅注册 `ShadeItem`），在主着色完成后运行 `blend_bins.comp`（16×16 屏幕块分箱，块溢出退化全扫）+ `blend_resolve.comp`（每批取最近 8 层精确深度排序、内联仅支持 PBR/Toon 混合，不支持自定义材质与光照栈）。[透明合成](../../src/render/pipeline/transparency.rs)

### 4.4 下游消费者、VSM 阴影与光追 / MegaGeometry CLAS
- **材质分箱与着色**：`classify.comp` 按 `items[vis.x-1].obj.routing.x` 统计各材质像素数 → `allocate.comp` 分配紧凑工作队列偏移 → `scatter.comp` 散布像素坐标 → 各注册材质核以 `Op::ComputeIndirect` 调用 `resolve.glsl` 完成表面重建与着色。[着色分发](../../src/render/material/shading.rs)
- **运动矢量**：`surface_motion.comp` 根据 `PreviousSurface.info.z` 分 6 种运动源重建上一帧位置（`0=Camera`、`1=Rigid`、`2=OrdinarySkin/Water`、`3=PlantWind`、`4=Unavailable`、`5=ClusterSkin`），并将 `SURFACE_ORDINARY(1)` / `SURFACE_CLUSTER_TRIANGLE(2)` / `SURFACE_VOXEL(3)` 编入表面标签低位，避免三角↔体素切换产生拖影。[运动矢量](../../shaders/surface_motion.comp)
- **VSM 太阳阴影**：静态与区域投影体由 CPU 预简化轮廓（或 6×5×6 八面体叶冠包络）分箱后经 `vsm_raster.comp` 软件光栅；蒙皮投影体经 `vsm_skin_bounds.comp` → `vsm_skin_jobs.comp` → `vsm_raster_skinned.comp` 更新脏页。解析阶段读取主深度与 `vis.x != 0` 反向投影，在着色后直接乘入场景颜色。[VSM](../../src/render/lighting/shadows.rs)
- **光追与 MegaGeometry CLAS**：
  - 普通网格与水面注册为 `accel::Surface`，走软件 BVH、硬件内联查询或 RT 管线 BLAS/TLAS（支持 `GeometryAssets::shadow_proxy` 替换遮挡网格）。
  - 启用 MegaGeometry CLAS 时，`clusters/gpu/mega.rs` 基于主视图 GPU 切面做实例级页预算准入（`shadow_cut_cost` / `priority` / `admit`），将体素逻辑簇展开为盒面页（`brick_clas.comp`），通过 `mega_clusters.comp` 在 GPU 上对三角簇、体素页与加权蒙皮簇执行世界空间姿态变换并维护 `131,072` 槽 CLAS 缓存，最终合并构建单一 `Forest cluster BLAS` 接入 TLAS 末尾。阴影任意命中着色器（`mega_shadow.rahit`）执行与光栅一致的 `coveredHit` 随机过渡裁剪；GI-1.2 最近命中（`gi12_cluster.rchit`）直接调用 `surfaceTriangle`，与主渲染共享同一套属性重建。
  - 未启用 MegaGeometry 时，由 `clusters/gpu/proxy.rs` 生成简化代理网格（植物八面体包络、近处源三角子集或最粗蒙皮切面）作为普通动态光追表面提交。

## 5. 当前尚未统一的 10 处关键接缝

| # | 接缝位置 | 具体表现与代价 | 统一方向 |
| --- | --- | --- | --- |
| 1 | `forest_stream` 独立平行管线 | `src/experiments/vegetation/streaming.rs` 另起约 20 个着色器、私有 `RG32UI` 编码、另一套 3-word 体素砖格式、独立 `Streamer`/图集/VSM，并强制关闭时域输入（`lacks_temporal_inputs = true`），阻断 TAA/DLSS；`region_grass.mesh` 也绑定于此路径。 | 将森林流送树皮/地表纹理图集与草丛原型并入统一 `ClusterLod` + `material::streamed` + `RegionTables`，废弃 `forest_stream`。 |
| 2 | `AlphaMode::Blend` 绕过光照与材质栈 | 独立 16×16 块深度剥离混合，禁止 `Shading::Custom`，内联重实现 PBR/Toon 且无 ReSTIR/GI/IBL/VSM，且强迫透明网格退回 `Ordinary` 并覆写运动矢量为零。 | 允许 `Blend` 消费统一 `FrameLighting` 信号（至少 IBL/太阳/VSM），并保留正确刚体/蒙皮运动矢量。 |
| 3 | 多项特性门槛将网格踢出 `ClusterLod` | `surface_vertices`（UV2 / 作者切线）、`AlphaMode::Mask`、几何描边与非加权蒙皮均被排除在 `ClusterLod` 之外；`physical_surface.glsl` 硬性限定 `item.refs.w == 0u` 才读扩展顶点属性。 | 在 `.clod` / 细页流中增加可选切线与第二套 UV 流，并允许 `cluster.mesh` 支持 alpha-mask 片元路径。 |
| 4 | 两套骨骼蒙皮架构并存 | 普通蒙皮预先写入全局世界空间顶点池 + CPU 离散 LOD；加权簇蒙皮在光栅/着色/CLAS/运动各阶段重复实时蒙皮，且整角色共用单一保守包围球；VSM 对加权簇角色找不到缓存姿态，被迫用完整源网格重新走 `SkinBatches` 蒙皮。 | 统一加权簇的按骨骼/分段包围盒剔除，并让蒙皮 VSM 直接消费簇姿态或共享蒙皮结果。 |
| 5 | 体素光栅双后端与缺 Storage Image | Compute 路径需分配 20 B/px 中间缓冲并做两次全屏 `Op::WritePixels` 拷贝；32 位句柄溢出时退回 `brick_resolve_job.comp` 二次 DDA（且该着色器漏出 `prewarm_shaders`）；中帧 Hi-Z 需分叉 `hiz_winners` / `hiz_depth`。 | 在 RDG 开放 Storage Image 写支持，让 Compute 体素解析直接合入或写入图像，减少 2× 全屏拷贝并补齐预热。 |
| 6 | 区域代理与场景实例在光追/材质上不对等 | 非 Mega 模式下 `clusters/gpu.rs` 仅对 `Placements::Scene` 发射 RT 代理，`Placements::Regional` 在非 CLAS 光追下完全不可见；区域代理也不能走普通几何、透明或 `surface_vertices` 路径。 | 为非 CLAS 路径补齐区域代理裁剪提交，并逐步统一场景与区域实例的句柄抽象。 |
| 7 | VSM 完全绕过 Cluster LOD、体素与风动 | 静态/区域 VSM 使用 CPU 简化轮廓与静态八面体包络，不随风动、不复用 GPU 簇切面与体素砖；蒙皮 VSM 又独立一套管线；解析阶段在着色后直接乘暗 `color`，错误压暗 IBL/GI/自发光。 | 将 VSM 作为 `LightingInput::ShadowMap` 接入光照栈仅调制直射太阳光，并逐步让动态/植被阴影共享 GPU 簇或代理。 |
| 8 | 光追三后端几何一致性断层 | Mega CLAS 支持体素盒面、风动、加权蒙皮与 `rahit` 随机交接；Inline 查询无法用 NV CLAS 只能退回粗糙代理；`GeometryAssets::shadow_proxy` 仅接入普通几何而未接入 `ClusterLod`。 | 统一 `GeometryAssets` 遮挡覆盖到簇路径，并明确记录 Inline/Software 与 CLAS 的代理能力矩阵。 |
| 9 | 运动矢量 6 分支与标签断层 | `surface_motion.comp` 维护 6 套重建分支，`SkinnedLods` 切级回退 `Unavailable`，区域实例跳过 `transform_version` 响应标记检测，`Blend` 覆写底层运动。 | 统一变换/姿态代次标记协议，收束普通与簇蒙皮的历史接口。 |
| 10 | 实验特有数据借道核心结构传递 | `Cartoon` 借用 `SurfaceInstance.params[2..4]` 与 `routing[1..4]` 夹带光照角与面部 SDF 偏移；`River` 依赖 `visibility.x == reflector.id` 在着色后单独读写 `SceneLayers.color`。 | 引入类型化材质附加参数区与标准后着色效果钩子，避免复写核心 `SurfaceInstance` 字段语义。 |
