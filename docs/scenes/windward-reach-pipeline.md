# Windward Reach（潮汐港堤道）完整渲染流程详解

`windward-reach`（潮汐港穿越验收场景）是一个 **12.288 km × 1.056 km** 狭长连续海岸堤道世界，核心用于验收**大坐标浮动原点、快速 4.1 km 往返穿越下的零缺格区域流送、3,072 名跨分区居民、着色前区域太阳 VSM 连续性与低开销高吞吐光栅管线**。

- **入口与配置**：[windward.rs](../../src/experiments/windward.rs) · [config/windward-reach.json](../../config/windward-reach.json) · [config/windward-shadows.json](../../config/windward-shadows.json) · [config/windward-residents.json](../../config/windward-residents.json)
- **穿越验收与实测**：[潮汐港实录、分区与帧时间](../windward-reach.md)

---

## 1. 场景装配与核心配置

[windward::build](../../src/experiments/windward.rs#L359-L691) 与 [windward::MODULE](../../src/experiments/windward.rs#L70-L90) 装配以下组件（特别注意：**全场景仅使用内置 `Shading::Pbr` 材质，不挂 `lab.restir`/`lab.ibl`，且默认不设置 `engine.post_mode` 即关闭 TAA**）：

| 组件 / 配置项 | 默认值 | 触发安装的渲染模块 |
| --- | --- | --- |
| `lab.windward_reach` | `origin: [31256, -31248]`（距原点 > 1,400 km），`384 × 33` 格（12,288 × 1,056 m），`visual_radius: 320.0 m`，`prefetch_margin: 128.0 m`，`startup_refinement_frames: 48` | 居民/巡检员/动态货箱模拟系统（`residents::install`）与 90 s 往返 4.1 km 巡游路线 |
| Cluster LOD 阈值与流送预算 | 未单独覆盖 `engine.clusters.pixel_error`（沿用 [config/streaming.json](../../config/streaming.json#L25-L27) 默认 `1.0 px`、细页池 `512` 页 / 32 MiB、上传 `32` 页/帧） | `ClusterLod`（因实体具备簇层级自动挂载） |
| `engine.clusters.counted_region_tags` | `crowd::TAG_RANGE`（3,072 名居民） | 屏幕可见居民数与像素覆盖计数 pass（`count_region_visibility.comp`） |
| `lab.vegetation` | `preset: "river"`，`pixels: 1.35`，`wind: 0.90`，`haze: { start_m: 120.0, end_m: 540.0, max_opacity: 0.86 }` | `WindSystem` + `AerialPerspectiveEffect`（虽然注册了植被自定义材质程序，但本场景所有植物均直接绑定标准 `Shading::Pbr` 材质，未使用的植被 Bin 在分箱阶段被零开销跳过） |
| `engine.vsm.regional` | `finest_page_metres: 6.0`，`silhouette_triangles: 120` | `RegionalVsmShadowAlgorithm`（**着色前 `ShadowMaskSlot` 路径**） |
| `engine.post_mode` | **未设置（默认 `Mode::Off`）** | 跳过 TAA，线性 HDR 直接进入 ACES 色调映射（可在运行时通过 `post taa` 手动开启） |
| 场景光源 | 1 盏晚午太阳平行光（方向 `[-0.28, -0.72, 0.66]`，颜色 `[1.0, 0.91, 0.78]`，强度 `2.45`） | 仅直接太阳光 + 着色前 VSM 太阳掩码 |

---

## 2. 单帧渲染流程全景图

```mermaid
flowchart TD
    A["主线程：跨分区驻留、浮动原点与模拟\nResidency 320 m 视觉 + 128 m 预取 / 越过 1,024 m 分区边界\n3,072 居民 + 巡检员（CharacterBody）+ 动态货箱 + 关键帧潮汐信号风向标"] --> B

    subgraph G1["阶段 1：帧前变形与统一几何可见性"]
        B["GPU 风动骨骼调色板（wind_palettes.comp，风强 0.90）\n随浮动原点平滑平移 origin_wind_phase"] --> C["CPU 区域视锥 + 320 m 半径剔除（regions::cull_to_view）\nGPU 展开 cluster_tables → cluster_traverse → cluster_cull（1.0 / 1.35 px）"]
        C --> D["第一阶段光栅（历史 Hi-Z + hiz_shift）\n三角簇 Mesh Shader + 256 深度桶 4×4×4 体素树冠 Compute DDA"]
        D --> E["普通与动态几何提交\n堤道巡检员（刚体挂件）/ 跨区巡逻工人（worker_rig 池化 GPU 蒙皮）/ 货箱 / 潮汐信号风向标 / 海岸远景 HLOD"]
        E --> F["中间 Hi-Z 构建 → 第二阶段补绘暂缓三角与体素砖\nbrick_seed_merge + brick_resolve 发布 RG32UI 可见性 + D32 深度"]
    end

    F --> V["阶段 2：可见性解析（visibility::resolve）\n无 TAA 与 ReSTIR 时跳过表面运动向量 pass，仅打包 ShadeItem 与地址表"]

    subgraph G2["阶段 3：Pre-shade 区域太阳 VSM（写入 ShadowMaskSlot）"]
        V --> VSM1["CPU 增量同步区域与活动投射体轮廓（≤ 120 三角/原型；海面/路面/海岸基座免投射）\n跨分区身份交接与浮动原点平移零脏页复用"]
        VSM1 --> VSM2["vsm_mark.comp → vsm_allocate / vsm_clear（5 级 × 8×8，最细 6 m / 最粗 96 m）"]
        VSM2 --> VSM3["vsm_raster.comp（静态港口/灯塔/渔船/树木/居民轮廓）+ vsm_raster_skinned.comp（活动巡逻工人）"]
        VSM3 --> VSM4["regional_vsm_mask.comp（sampleContinuousShadow，外圈 192–288 m 渐隐）\n输出逐像素 [0,1] 太阳可见性至 ShadowMaskSlot"]
    end

    subgraph G3["阶段 4：单 Bin 材质分箱着色与可见居民计数"]
        VSM4 --> SH["classify → allocate → scatter → 仅派发活跃 Bin 0：pbr_scene.comp\n（其余未使用 Bin 直接跳过派发，保留零开销计数器）\n消费晚午太阳平行光 + ShadowMaskSlot → 写入线性 RGBA32F 场景色"]
        SH --> CNT["count_region_visibility.comp 统计屏幕可见居民数与像素覆盖"]
    end

    subgraph G4["阶段 5：海雾与直出显示（无 TAA）"]
        CNT --> ATM["AerialPerspectiveEffect：vegetation_sky.comp\nPreset::River 天空 + 120–540 m 海岸海雾（最大不透明度 0.86）"]
        ATM --> TM["ACES 色调映射（tone_map.comp）→ 可选选中轮廓 → 呈现/回读"]
    end
```

---

## 3. 逐阶段详细执行拆解

### 阶段 0：跨 1,024 m 分区流送与身份交接
1. **32 格扇区与双表示无缝切换**：[windward.rs](../../src/experiments/windward.rs#L575-L613) 构建 `384 × 33` 格世界索引（每扇区 `32 × 32` 格 = `1,024 m × 1,024 m`），视觉兴趣半径 `320 m`，预取外延 `128 m`。所有海港建筑、灯塔、渔屋、栈桥、帆船、起重机、玄武岩海岬、松树/榕树与 3,072 名居民均使用**同一份预烘焙 `.clod` 簇 DAG 与风动绑定框架**，在区域细页尚未就绪前立即可绘制常驻粗层，细页到达后平滑细化。
2. **模拟与动态体**：巡检员（`Causeway surveyor`）行走跨越流送桥面碰撞体；区域内动态激活的跨区巡逻工人（`worker_rig` 11 骨骼）与物理货箱在进入/离开扇区时通过稳定放置键交接；灯塔旁的潮汐信号风向标由关键帧轨道 `Track` 每 5 秒旋转一周。

### 阶段 1：帧前变形与几何可见性
1. **CPU 视锥 + 320 m 半径双剔除**：无光追依赖，[regions::cull_to_view](../../src/render/geometry/clusters/gpu/regions.rs#L332-L353) 直接在 CPU 阶段过滤掉 320 m 外和视锥外的区域批次。
2. **四类几何统一写入可见性缓冲**：
   - **区域 Cluster LOD 与体素树冠**：堤道、32 m 波浪海面瓦片（`water_tile(28)`）、灯塔、玄武岩海岬、科林斯拱门、神龛、渔屋、渔网阁、栈桥、帆船、起重机、市集、货堆、海滨灌木、3,072 名居民与风动松/榕树冠（`pixels: 1.35`, `wind: 0.90`）。
   - **海岸远景 HLOD**：[coast::horizon](../../src/experiments/windward/coast.rs#L420-L458) 放置覆盖整条海岸线的远景海面、堤道基座与海岬轮廓（带 `REGIONAL_HLOD` 与 `RECEIVER_ONLY`），保证 320 m 流送圈外仍能看到连贯的海岸线与远处地平线。
   - **动态普通与蒙皮几何**：巡检员挂件、旋转信号风向标、物理货箱以及进入活动圈的 11 骨骼 GPU 蒙皮工人。

### 阶段 2：精简可见性解析（默认跳过运动向量）
因为 Windward Reach 既未开启 ReSTIR/GI，默认又未启用 TAA（`engine.post_mode` 为 `None`），`visibility::resolve` **无需生成全屏表面运动向量缓冲**（[pipeline.rs](../../src/render/pipeline.rs#L298-L300)），直接节省一轮全屏运动向量计算与上一帧蒙皮/风动矩阵求值开销。

### 阶段 3：Pre-shade 区域太阳 VSM（`RegionalVsmShadowAlgorithm`）
全场景全部材质均为内置 `Shading::Pbr` 且存在晚午太阳光，`scene_consumes_shadow_mask(s)` 返回 **`true`**，走高效的**着色前太阳掩码路径**：
- **更紧凑的轮廓与更高近景精度**：`finest_page_metres: 6.0`、`silhouette_triangles: 120`；最粗层页宽 $6 \times 2^4 = 96\text{ m}$，外圈按 `sampleContinuousShadow` 从 **192 m 到 288 m** 平滑淡出至全亮（正好匹配 320 m 区域流送半径，避免流送边界露出硬影断层）。
- **零投影冗余**：堤道桥面、海面、海岬基座与海岸地形（`terrain_tag`）及远景 HLOD（`RECEIVER_ONLY`）不进入投影分箱，仅灯塔、拱门、渔屋、帆船、树冠、居民与活动工人投射太阳影。
- **跨分区与原点平移零闪断**：区域代理切换为活动实体时沿用相同世界坐标与轮廓指纹，浮动原点平移经 `VsmAnchor` 补偿，保持静态阴影页稳定命中复用。

### 阶段 4：单 Bin PBR 着色与可见居民计数
- 虽然 `vegetation::MODULE` 注册了 3 个植被自定义材质程序，但 Windward Reach 的全部物体均使用 `Shading::Pbr`，因此 [shading.rs](../../src/render/material/shading.rs#L76-L99) 的 `active_bins` 位图仅点亮 **Bin 0 (`PBR pixels`)**，仅派发 1 次间接着色 `pbr_scene.comp`（跳过其余 0 实例 Bin，消除无效派发与屏障）。
- `pbr_scene.comp` 读取晚午太阳光与 `ShadowMaskSlot`，直接把太阳阴影仅作用在太阳直射分量上，输出线性 `RGBA32F` 场景色；紧接着 `count_region_visibility.comp` 统计可见居民数与屏幕像素覆盖率。

### 阶段 5：海岸雾与无 TAA 直出显示
1. **海岸大气与雾效**：`vegetation_sky.comp` 使用 `Preset::River` 海岸色调与 `120–540 m` 距离雾（`max_opacity: 0.86`），柔和过渡 320 m 区域边界与远景海岸 HLOD。
2. **直出 ACES 色调映射**：默认跳过 TAA，`tone_map.comp` 直接将线性场景色转换为 sRGB BGRA8 输出（如需在交互窗口抗锯齿，可在控制台输入 `post taa` 动态开启）。

---

## 4. 关键距离/预算边界与复现命令

| 边界项 | 默认值 | 说明 |
| --- | --- | --- |
| 区域流送视觉 / 预取半径 | `320.0 m` / `+128.0 m` | 针对 4.1 km 高速穿越控制的紧凑工作集 |
| 区域太阳 VSM 覆盖 | 最细 `6 m` / 最粗 `96 m`（`192–288 m` 淡出） | 与 320 m 视觉半径与 120–540 m 海雾协同衔接 |
| 海岸海雾区间 | `120 m → 540 m`（上限 `0.86`） | 平滑融合近港细节与远处海岸剪影 |
| 虚拟几何细页池（全局默认） | `512` 页（32 MiB），上传 `32` 页/帧 | `streaming.json` 默认预算 |

- **启动巡游**：`cargo run --release --locked -- --experiment windward-reach --tour`
- **无呈现吞吐与穿越验收**：`cargo run --release --locked --example render_throughput -- windward-reach`
