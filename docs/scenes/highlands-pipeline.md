# Highlands（翠岭朝圣道）完整渲染流程详解

`highlands`（Emerald Sanctuary Highlands）是面向大世界流送与持续高吞吐设计的 **8.2 km × 4.1 km 无缝多生态场景**。它在不启用光追/ReSTIR 的纯光栅 + 虚拟阴影管线下，同时承载持久化 Cluster LOD 山地湖泊地形、**864 m 区域流送 + 2.8 km 远景 `REGIONAL_HLOD` 剪影**、~5,200 名跨格行人 + 8 名 GPU 蒙皮神殿守卫、9 座永久动力瀑布广场（162 动态刚体、36 弹簧板、18 转台）、24 座关键帧风车、风动体素植被、**着色前（Pre-shade）区域太阳 VSM**、远景山雾与 Ping-Pong TAA。

- **入口与配置**：[highlands.rs](../../src/experiments/highlands.rs) · [config/highlands.json](../../config/highlands.json)
- **大世界驻留与性能实测**：[无缝大世界与 Highlands 巡游测量](../architecture/seamless-large-world.md)

---

## 1. 场景装配与核心配置

[highlands::build](../../src/experiments/highlands.rs#L179-L706) 与 [highlands::MODULE](../../src/experiments/highlands.rs#L138-L159) 挂接以下渲染与流送组件：

| 组件 / 配置项 | 默认值 | 触发安装的渲染模块 |
| --- | --- | --- |
| `lab.highlands` | `origin: [-20480, 17408]`（大坐标浮动原点起始），`256 × 40` 格（8,192 × 4,096 m），`visual_radius: 864.0 m`，`prefetch_margin: 192.0 m`，`startup_refinement_frames: 180` | 行人 AI（`crowd::install`）、动力广场循环与守卫步态（`kinetics::install`）、60 s 巡游相机路线 |
| `engine.clusters.pixel_error` + `STREAM_BUDGET_SETTING` | `0.35 px`；页池 `3,584` 页（224 MiB），每帧请求 `192` 页、上传 `144` 页、在途 `192` 页 | `ClusterLod`（统一虚拟几何流送 + 两阶段 Hi-Z 光栅 + 区域代理展开） |
| `engine.clusters.counted_region_tags` | `crowd::TAG_RANGE` | 屏幕不透明像素级可见行人计数 pass（`count_region_visibility.comp`） |
| `lab.vegetation` | `preset: "meadow"`，`pixels: 0.50`，`wind: 1.05`，`haze: { start_m: 250, end_m: 920, max_opacity: 0.88 }` | `WindSystem` + `AerialPerspectiveEffect` + 3 种 `scene_lit` 植被/草地材质 |
| `engine.vsm.regional` | `finest_page_metres: 11.0`，`silhouette_triangles: 240` | `RegionalVsmShadowAlgorithm`（着色前太阳 VSM，覆盖所有建筑、树木、行人、动静态物体） |
| `engine.post_mode` | `"taa"` | `TaaPostAlgorithm`（Ping-Pong 双历史） |
| 光源与无光追栈 | 1 盏金黄午后太阳平行光（强度 `2.55`）+ 每座山麓圣殿入口 1 盏暖琥珀火盆点光源（`range: 28 m`，强度 `32.0`）；**不挂 `lab.restir` 与 `lab.ibl`** | 无 `LightStack`，全部材质直接消费 GPU `SceneLights` 灯表与着色前 `ShadowMaskSlot` |

---

## 2. 单帧渲染流程全景图

```mermaid
flowchart TD
    A["主线程：大世界驻留、浮动原点与模拟\nResidency 864 m 视觉 + 192 m 预取 / 浮动原点平移 rebase\n~5,200 行人 + 8 蒙皮守卫 + 162 刚体/36 弹簧/18 转台/24 风车"] --> B

    subgraph G1["阶段 1：帧前变形与统一几何可见性"]
        B["GPU 风动骨骼调色板（wind_palettes.comp）\n含浮动原点连续风相位补偿 origin_wind_phase"] --> C["CPU 区域视锥 + 864 m 半径剔除（regions::cull_to_view）\nGPU 展开 cluster_tables → cluster_traverse → cluster_cull（0.35 / 0.50 px）"]
        C --> D["第一阶段光栅（历史 Hi-Z + 原点平移偏移 hiz_shift）\n三角簇 Mesh Shader + 256 深度桶 4×4×4 稀疏体素砖 Compute DDA"]
        D --> E["普通与蒙皮几何提交\n8 蒙皮守卫 + 探险家池化 GPU 蒙皮 + 162 动态刚体/900 路边货箱 + 2.8 km REGIONAL_HLOD 远景剪影"]
        E --> F["中间 Hi-Z 构建 → 第二阶段补绘暂缓三角与体素砖\nbrick_seed_merge + brick_resolve 发布 RG32UI 可见性 + D32 Reverse-Z 深度"]
    end

    F --> V["阶段 2：可见性解析与运动向量\nvisibility::resolve（ShadeItem 表 + 地址表 + surface_motion.comp）"]

    subgraph G2["阶段 3：Pre-shade 区域太阳 VSM（写入 ShadowMaskSlot）"]
        V --> VSM1["CPU 增量同步区域代理光空间轮廓（≤ 240 三角/原型，树冠回退 6×5×6 八面体包络）\nVsmAnchor 锚定防原点平移清缓存"]
        VSM1 --> VSM2["vsm_mark.comp 标记可见接收面页 → vsm_allocate / vsm_clear（5 级 × 8×8，最细 11 m，覆盖 ±352 m）"]
        VSM2 --> VSM3["vsm_raster.comp（静态与区域轮廓）+ vsm_skin_bounds/jobs/raster_skinned（活动蒙皮守卫）"]
        VSM3 --> VSM4["regional_vsm_mask.comp 连续跨级滤波（sampleContinuousShadow）\n输出逐像素 [0,1] 太阳可见性至 ShadowMaskSlot"]
    end

    subgraph G3["阶段 4：材质分箱并行着色（全部 scene_lit 直连场景灯 + ShadowMaskSlot）"]
        VSM4 --> SH["classify → allocate → scatter → 5 个活跃 Bin 并行着色（ComputeDisjointWrite）\npbr_scene / toon_scene / vegetation_ground_scene / vegetation_bark_scene / vegetation_scene\n仅太阳直射乘 ShadowMaskSlot，点光源与环境项不被压暗"]
        SH --> CNT["count_region_visibility.comp 统计可见行人实例与像素数"]
    end

    subgraph G4["阶段 5：远景山雾与时域显示"]
        CNT --> ATM["AerialPerspectiveEffect：vegetation_sky.comp\nPreset::Meadow 天空 + 250–920 m 距离山雾（最大不透明度 0.88）"]
        ATM --> TR["transparency::composite（如有混合透明体）"]
        TR --> TAA["Ping-Pong TAA（taa.comp）"]
        TAA --> TM["ACES 色调映射（tone_map.comp）→ 可选选中轮廓 → 呈现/回读"]
    end
```

---

## 3. 逐阶段详细执行拆解

### 阶段 0：大世界分区驻留、浮动原点与物理模拟
1. **双层流送架构**：[highlands.rs](../../src/experiments/highlands.rs#L599-L662) 烘焙 `32 × 32` 格扇区的 `WorldIndex`，视觉兴趣半径 `864 m` + 预取外延 `192 m`，同时把山地/湖泊视觉区块与 `2.8 km` 远景村庄/松林/道路剪影写入 `VisualSector`（带 `REGIONAL_HLOD` 组件与 `RECEIVER_ONLY` 标记）。
2. **大坐标浮动原点平移（Floating-Origin Rebase）**：起始原点 `[-20480, 17408]`（距绝对零点 > 800 km），行进过程中当相机远离当前局部原点时自动执行 `World::rebase_regions`，同步平移碰撞体、动力学重刷点 `CascadeSpawn`、VSM 锚点 `VsmAnchor`、Hi-Z 原点偏移 `hiz_shift` 及风动相位 `origin_wind_phase`，保证跨 kilometer 平移时无画面跳变和阴影缓存抖动。

### 阶段 1：帧前变形与统一几何可见性
1. **CPU 粗剔除生效**：与 `citadel` 不同，Highlands 不开启光追/Mega Geometry（`request_ray_proxies = false`, `mega = false`），因此 [gpu.rs](../../src/render/geometry/clusters/gpu.rs#L247-L249) 会在 CPU 阶段执行 `regions::cull_to_view`，在预留 GPU 工作列表前直接裁掉完全在视锥外的区域批次，大幅降低大半径（864 m）下的 GPU 负载。
2. **四类几何汇聚至同一可见性缓冲**：
   - **区域流送 + 持久化 Cluster LOD**：建筑遗迹（尖塔、拱门、方尖碑、神龛、浮雕、871k 巨龙）、扫描巨石/树桩、木屋/钟楼/市集、花岗岩道路块、~5,200 名区域行人网格（`crowd`）、以及松树/榕树/花蕨混合三角+体素树冠（硬表面阈值 `0.35 px`、树叶阈值 `0.50 px`、风强 `1.05`）。
   - **普通动态几何**：162 个动力学广场刚体方块/球体、36 块弹簧板、18 个转台、24 座关键帧动画风车叶片、路边可交互货箱（`ORDINARY`）。
   - **GPU 池化蒙皮角色**：8 名 11 骨骼神殿守卫（`worker_rig`）+ 可操控的朝圣探险家角色。
   - **远景 `REGIONAL_HLOD` 视觉区块**：覆盖至 `2,800 m` 的远山/森林/道路剪影，仅在距离小于 `horizon` 时保留（[geometry.rs](../../src/render/geometry.rs#L428-L442)），被标为 `RECEIVER_ONLY` 不参与阴影投射。
3. **两阶段 Hi-Z + Compute 稀疏体素砖**：与全引擎一致，历史 Hi-Z 首轮光栅 → 256 对数桶体素砖 DDA → 中间 Hi-Z 归约 → 补绘暂缓簇 → `brick_seed_merge` + `brick_resolve`。

### 阶段 2 & 3：Pre-shade 区域太阳 VSM（`RegionalVsmShadowAlgorithm`）
Highlands 中所有活跃材质均为内置 `Pbr`/`Toon` 或 `register_scene_lit` 注册的植被材质，且存在活动太阳光，因此 `scene_consumes_shadow_mask(s)` 返回 **`true`**，走**着色前 `ShadowMaskSlot` 管线**：
1. **增量轮廓与页分箱**（[regional.rs](../../src/render/lighting/shadows/regional.rs)）：
   - 每个静态与区域原型简化为最多 `240` 个三角形的光空间投影轮廓（断连叶卡自动回退 `6×5×6` 体素八面体树冠包络）；路面/台地/地形远景（`terrain_tag` / `RECEIVER_ONLY`）免于投射。
   - `VsmAnchor` 允许在小幅浮动原点平移（≤ 512 格）下仅偏移 `world_offset`，实现**零脏页复用**已缓存的静态阴影深度。
2. **5 级 × 8×8 Clipmap 与连续滤波**：
   - 最细页宽 `11.0 m`，最粗第 4 级单页宽 $11 \times 2^4 = 176\text{ m}$；8×8 网格核心覆盖以相机为中心的约 **±528 m**（由 [vsm_sample.slang](../../shaders/lighting/shadows/vsm_sample.slang#L52-L66) 按 `edge = 3` 页宽即 `528 m` 向外圈 `352–528 m` 平滑淡出至全亮，消除硬边裁切）。
   - `vsm_mark.comp` 标页 → `vsm_allocate` / `vsm_clear` → `vsm_raster.comp`（区域轮廓）+ `vsm_raster_skinned.comp`（活动守卫蒙皮）→ `regional_vsm_mask.comp` 写入全屏 `f32[]` 太阳可见性掩码 `ShadowMaskSlot` 并统计 `Sun shadow deferred pages` / `Sun shadow uncovered interior pixels`。

### 阶段 4：材质分箱与着色（5 个活跃 `scene_lit` Bin）
不经过 `LightStack`，由 [shading.rs](../../src/render/material/shading.rs#L113-L125) 自动为每个支持 `scene_lit` 的 Bin 绑定场景灯表（金黄太阳 + 圣殿火盆点光源）与 `ShadowMaskSlot`，以 `ComputeDisjointWrite` 并行执行：

| 材质 Bin | 实际派发着色器 | 覆盖对象 |
| --- | --- | --- |
| `PBR pixels` | `pbr_scene.comp` | 路面、崖壁、湖面、遗迹大理石、巨龙、木屋/市集、货箱、行人、探险家/守卫 |
| `Toon pixels` | `toon_scene.comp` | 碧玉尖塔/方尖碑/神龛、部分动力广场块 |
| `Meadow ground` | `vegetation_ground_scene.comp` | 翠绿高山草甸地形 |
| `Tree bark` | `vegetation_bark_scene.comp` | 松树与榕树树干 |
| `Vegetation pixels` | `vegetation_scene.comp` | 松针、榕树冠、湖岸花蕨 |

着色完成后运行 `count_region_visibility.comp`（[count_visible.rs](../../src/render/geometry/clusters/count_visible.rs)），对 `crowd::TAG_RANGE` 统计屏幕实际可见的行人数与覆盖像素数。

### 阶段 5：高山大气雾、TAA 与显示
1. **天空与远景山雾**：`AerialPerspectiveEffect` 派发 `vegetation_sky.comp`（`Preset::Meadow`、`haze: 250.0–920.0 m`、`max_opacity: 0.88`），在将远山与 864 m 区域边缘自然融进淡青色高山雾气的同时，为无几何像素绘制草甸晴空。
2. **TAA + ACES**：默认启用 Ping-Pong TAA（`taa.comp`）消除 0.35 px 亚像素细密几何与远景松针的闪烁，再经 `tone_map.comp` 输出 ACES + sRGB 显示像素。

---

## 4. 关键距离/预算边界与复现命令

| 边界项 | 默认值 | 说明 |
| --- | --- | --- |
| 区域流送视觉 / 预取半径 | `864.0 m` / `+192.0 m` | CPU 视觉批次与区域代理加载范围 |
| 远景 HLOD 视距 | `2,800 m`（`max(haze.end_m * 1.65, 2800)`） | 远山地形、远林、道路剪影覆盖半径 |
| 区域太阳 VSM 覆盖 | 最细 `11 m` / 最粗 `176 m`（`352–528 m` 淡出） | 超过外圈 `528 m` 平滑过渡为全亮 |
| 距离山雾区间 | `250 m → 920 m`（上限 `0.88`） | 遮掩 864 m 区域流送边缘与 2.8 km HLOD 过渡 |
| 虚拟几何细页池 | `3,584` 页（224 MiB），上传 `144` 页/帧 | 高速 3.4 km 巡游下保持零几何缺格 |

- **启动巡游**：`cargo run --release --locked -- --experiment highlands --tour`
- **离屏吞吐测量**：`cargo run --release --locked --example render_throughput -- highlands`
