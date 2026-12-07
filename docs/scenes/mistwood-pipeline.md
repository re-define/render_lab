# Mistwood（雾溪森林）完整渲染流程详解

`mistwood`（雾溪森林）是一个 **3.072 km × 3.072 km** 混交林河谷场景，聚焦于**高密度多层树冠（4 层树冠 + 林下草丛 + 真实扫描树 GLB `.clod`）的三角簇/稀疏体素砖动态切换、GPU 河流平流与屏幕空间岸景反射、叶面漫反射透射、Studio HDR IBL + 下午太阳、着色后区域太阳 VSM 与急转零卡顿流送验证**。

- **入口与配置**：[mistwood.rs](../../src/experiments/mistwood.rs) · [config/mistwood.json](../../config/mistwood.json)
- **实测运行与急转性能**：[雾溪森林运行与实测](../mistwood.md) · [历次植被对照](../mistwood-benchmarks.md)

---

## 1. 场景装配与核心配置

[mistwood::build](../../src/experiments/mistwood.rs#L137-L244) 与 [mistwood::MODULE](../../src/experiments/mistwood.rs#L94-L113) 挂接以下组件：

| 组件 / 配置项 | 默认值 | 触发安装的渲染模块 |
| --- | --- | --- |
| `lab.mistwood` | `12 × 12` 行政区（每区 256 m，共 `3,072 × 3,072 m`），`patrols: 8`（支持 `--npcs 0..=32`），`visual_radius_m: 880.0`，`prefetch_m: 48.0`，`native_canopy_only: true`，`horizon_m: 880.0` | 36 s 河谷低空穿林 + 跃升俯瞰巡游路线；`patrols > 0` 时加载巡逻角色接触时钟 |
| `lab.vegetation` | `preset: "meadow"`，`pixels: 2.8`（`foliage_error_px`），`wind: 0.45`，`haze: { start_m: 75.0, end_m: 774.4, max_opacity: 0.76 }` | `ClusterLod` + `WindSystem` + `AerialPerspectiveEffect`（硬表面簇误差沿用 `streaming.json` 默认 `1.0 px`） |
| `lab.surface-effects` | `kind: "river"`（[effects::river::install](../../src/experiments/effects/river.rs#L36-L75)） | `Effects` 自定义几何路由（600 m 弯曲河道 33×1,201 顶点 GPU 平流网格）+ **`RiverReflectionsEffect`**（`EffectStage::Reflections`） |
| `lab.cartoon`（`patrols > 0`） | 建场调用 `cartoon::disable_image_outline` 关闭默认屏幕描边 | `Cartoon` 接管普通/蒙皮角色绘制 + 注册 `Character cel pixels`（`character.comp`，因无 ReSTIR） |
| `lab.ibl` | `exposure: -0.65`、`yaw: 0.8°`、`sky: false`、`view: "combined"` | `LightStack`（仅挂载 Studio HDR `Ibl` 生产者），并将内置 `Shading::Pbr` 替换为 `mixed_material.comp`（`LightingInput::MIXED`） |
| `engine.vsm.regional` | `finest_page_metres: 7.0`，`silhouette_triangles: 144` | `RegionalVsmShadowAlgorithm`（因场景含 `river_material` / `character` 等无 `ShadowMask` 自定义材质，自动走**着色后 `regional_vsm_resolve.comp`**） |
| `engine.post_mode` | `"taa"` | `TaaPostAlgorithm`（Ping-Pong 双历史，急转时复用同尺寸颜色/深度/标签存储） |
| 场景光源与叶透射 | 1 盏下午太阳平行光（方向 `[-0.42, -0.68, 0.49]`，强度 `2.15`）+ 树叶/蕨类/莎草材质开启 `diffuse_transmission: 0.35` | `mixed_material.comp` 同时叠加 Studio HDR IBL 环境光、下午太阳直射与背光叶透射 |

---

## 2. 单帧渲染流程全景图

```mermaid
flowchart TD
    A["主线程：混交林分区驻留与巡逻角色模拟\n12×12 分区高度场地形 + 880 m 视觉 / 48 m 预取\n8 名巡逻角色（UAF/Mover）+ WindSystem（wind 0.45）+ River 时钟"] --> B

    subgraph G1["阶段 1：帧前变形与统一几何可见性"]
        B["GPU 风动骨骼调色板（wind_palettes.comp，当前 + 上一帧）"] --> C["CPU 区域视锥 + 880 m 半径剔除（regions::cull_to_view）\nGPU 展开 cluster_tables → cluster_traverse → cluster_cull\n树冠/草丛 2.8 px 误差（native_canopy_only 全程原生三角+体素砖）"]
        C --> D["第一阶段光栅（历史 Hi-Z）\n三角簇 Mesh Shader + 256 深度桶 4×4×4 体素砖 Compute DDA"]
        D --> E["动态几何与河道路由提交\nCartoon 驱动 8 名蒙皮巡逻角色 + 静态分区地面/河床\nEffects 路由河道平流：river_surface.comp + river_previous.comp（33×1,201 顶点）\n并将河面 Reflector 发布至 FrameBlackboard"]
        E --> F["中间 Hi-Z 构建 → 第二阶段补绘暂缓三角与体素砖\nbrick_seed_merge + brick_resolve 发布 RG32UI 可见性 + D32 深度"]
    end

    F --> V["阶段 2：可见性解析与运动向量\nvisibility::resolve（ShadeItem 表 + 地址表 + surface_motion.comp，含河面平流运动）"]
    V --> IBL["阶段 3：LightStack（Studio HDR IBL 环境准备）\n提供预过滤环境贴图 + 曝光 -0.65 EV / 旋转 0.8° 参数"]

    subgraph G2["阶段 4：材质分箱并行着色"]
        IBL --> SH["classify → allocate → scatter → 活跃 Bin 并行着色（ComputeDisjointWrite）\nBin 0：mixed_material.comp（树干/叶冠含 0.35 透射/林地 ARM PBR/岩石/静态水）\nCustom：river_material.comp（动态河道基础水体着色）\nCustom：character.comp（8 名巡逻角色赛璐璐 + 面部 SDF）"]
    end

    subgraph G3["阶段 5：Post-shade 场景阶段（阴影 → 河面反射 → 林雾）"]
        SH --> VSM["1. Post-shade 区域太阳 VSM（RegionalVsmShadowAlgorithm::apply）\nvsm_mark → vsm_allocate/clear（最细 7 m / 144 三角轮廓，外圈 224–336 m 淡出）\nvsm_raster + vsm_raster_skinned → regional_vsm_resolve.comp 调制场景色"]
        VSM --> REF["2. RiverReflectionsEffect（EffectStage::Reflections）\nriver_reflections.comp 从 FrameBlackboard 读取河面，追踪屏幕空间岸景与树冠倒影"]
        REF --> ATM["3. AerialPerspectiveEffect（EffectStage::Atmosphere）\nvegetation_sky.comp（Preset::Meadow 天空 + 75–774.4 m 林间雾气，上限 0.76）"]
    end

    subgraph G4["阶段 6：透明合成与时域显示"]
        ATM --> TR["transparency::composite（如有 BLEND 表面）"]
        TR --> TAA["Ping-Pong TAA（taa.comp，消费河面/树叶/角色完整运动向量）"]
        TAA --> TM["ACES 色调映射（tone_map.comp）→ 可选选中轮廓 → 呈现/回读"]
    end
```

---

## 3. 逐阶段详细执行拆解

### 阶段 0：混交林分区与资产布局
1. **多物种混合 `.clod` 资产**（[flora.rs](../../src/experiments/mistwood/flora.rs)）：
   - 程序生成云杉（树干 + 0.18 m 体素树冠）、复用圣城榕树干/冠与花蕨 `.clod`、导入真实扫描树模型 `tree-small-02.glb`（自动附加 2 节风动骨骼与 0.075 m 体素叶冠并烘焙 `.clod`）、扫描巨石/树桩、以及 16 簇拼接的林下莎草丛（`Woodland sedge patch`）。
   - 所有叶片与莎草材质均设置 `diffuse_transmission = 0.35`（背光树冠与林下草丛呈现柔和透光）；林地使用漫反射 + ARM（AO/Roughness/Metallic）贴图。
2. **原生树冠 vs 远景树冠 HLOD 模式**：
   - 默认 `native_canopy_only: true`、`visual_radius_m: 880.0`，全 880 m 视距内完全由原生 Cluster LOD 三角簇 + `4×4×4` 稀疏体素砖覆盖（`HLOD_HANDOFF = 0.0`），彻底避免远景树冠网格交接 pop-in。
   - 当配置改为 `native_canopy_only: false` 时，[districts.rs](../../src/experiments/mistwood/districts.rs#L66-L79) 会烘焙每区远景树冠剪影（带 `REGIONAL_HLOD` 与 `RECEIVER_ONLY`），并在 `handoff_m = 32.0 m` 区间内通过 [cluster.slang](../../shaders/geometry/cluster.slang#L60-L65) 的 `cameraCoverage` 进行抖动平滑交接。
3. **地形与河道统一雕刻**：12×12 分区高度场地形（带物理碰撞体）与动态河道共享同一条 `river::center(z)` / `river::width(z)` 曲线，静态水面自动避让 `z ∈ [-530, 70]` 的动态河段（由单元测试保证零重面穿插）。

### 阶段 1：帧前变形、两阶段 Hi-Z 与河道平流
1. **Cluster LOD + 稀疏体素砖**：CPU 按 `880 m` 视觉半径 + 视锥剔除（`regions::cull_to_view`）收集森林区域批次；GPU 按 `foliage_error_px = 2.8` 在近处细叶三角簇与中远景 `4×4×4` 稀疏体素砖之间自动平滑切换，并执行两阶段 Hi-Z 遮挡剔除与 256 对数深度桶 Compute 体素光栅。
2. **动态河道 `SurfaceRoute`**（[effects/river.rs](../../src/experiments/effects/river.rs#L77-L137)）：
   - `Effects` 路由接管 `Forest river` 实体，先派发 `river_surface.comp`（计算 `33 × 1,201` 顶点沿弯道流速场的实时波形与切线，流速随横向位置呈抛物线分布 $v = 1.10 + 0.61(1 - u^2)$），再派发 `river_previous.comp` 沿河道精确回溯上一帧水体顶点位置供运动向量使用。
   - 同时将河面 `Reflector`（含表面缓冲与逆矩阵）发布到 `FrameBlackboard` 的 `RiverReflectorsSlot`，供着色后反射 Pass 消费。
3. **巡逻角色**：`patrols > 0`（默认 8 名）时经 `Cartoon::draw` 执行池化 GPU 蒙皮与面部 SDF 参数绑定（屏幕描边已默认关闭）。

### 阶段 2 & 3：可见性解析与 Studio HDR IBL
- `visibility::resolve` 生成统一 `ShadeItem[]`、地址表及全屏表面运动向量（同时覆盖相机运动、风动树叶、8 名巡逻角色和河流平流水面，确保 TAA 下的水面与树叶无重影）。
- `LightStack` 仅激活 `Ibl` 生产者（无 ReSTIR / 光追加速结构），发布预过滤 Studio HDR 环境贴图（`-0.65 EV`、`yaw: 0.8°`、`sky: false`）。

### 阶段 4：材质分箱并行着色
因 `LightStack` 存在，内置 `Pbr` 被替换为 `mixed_material.comp`（`LightingInput::MIXED`），结合场景灯表（下午太阳）与 IBL 环境光完成物理着色：

| 材质 Bin | 实际派发着色器 | 覆盖对象 |
| --- | --- | --- |
| `PBR pixels` | `mixed_material.comp` | 全部树木树干/叶冠（含 0.35 叶透射）、花蕨、莎草、扫描树、巨石/树桩、林地 ARM 地形、远段静态河水 |
| `Forest river water` | `river_material.comp` | 600 m 动态平流河道基础水体着色 |
| `Character cel pixels` | `character.comp` | `patrols > 0` 时的 8 名巡逻角色（面部 SDF 阴影 + 赛璐璐色阶） |

### 阶段 5：Post-shade 区域 VSM → 河面反射 → 林间雾气
按 [pipeline.rs](../../src/render/pipeline.rs#L329-L358) 的严格顺序依次叠加三层场景效果：
1. **Post-shade 区域太阳 VSM**（`RegionalVsmShadowAlgorithm::apply`）：因 `river_material.comp` 与 `character.comp` 不声明 `ShadowMask`，`scene_consumes_shadow_mask` 返回 `false`，因此 VSM 在着色后执行：
   - 最细页宽 `7.0 m`、每原型最多 `144` 三角轮廓（树冠自动使用 `6×5×6` 体素八面体包络，分区地形 `RECEIVER_ONLY` 免投射）；最粗页宽 $7 \times 2^4 = 112\text{ m}$，外圈 **224–336 m** 连续淡出。
   - `vsm_mark.comp` → `vsm_allocate`/`clear` → `vsm_raster.comp` + `vsm_raster_skinned.comp` → `regional_vsm_resolve.comp` 调制场景色（因此岸边树林先带阴影，随后才被河面反射采样！）。
2. **河面屏幕空间岸景反射**（`RiverReflectionsEffect` → `river_reflections.comp`）：从 `FrameBlackboard` 取出 `RiverReflectorsSlot`，仅对河面像素在已着色且带阴影的当前帧 HDR 颜色与深度上执行屏幕空间反射采样，将两岸树冠、阳光与天空柔和映入流动水面。
3. **林间大气与雾气**（`AerialPerspectiveEffect` → `vegetation_sky.comp`）：`Preset::Meadow` 绘制林隙天空，并对 `75.0 m → 774.4 m`（`0.88 × horizon_m`）施加最大不透明度 `0.76` 的森林远景薄雾，与 880 m 视觉边界无缝衔接。

### 阶段 6：透明合成、TAA 与 ACES 显示
- `transparency::composite`（如有混合表面）→ Ping-Pong TAA（`taa.comp`，快速 180° 急转时自动复用同分辨率颜色/深度/标签显存存储）→ ACES 色调映射（`tone_map.comp`）→ 可选选中轮廓输出。

---

## 4. 关键距离/预算边界与复现命令

| 边界项 | 默认值 | 说明 |
| --- | --- | --- |
| 森林视觉 / 预取半径 | `880.0 m` / `+48.0 m` | 覆盖 3×3 以上行政区，`native_canopy_only: true` 无远景树冠切换 |
| 植被簇屏幕误差 | `2.8 px`（风强 `0.45`，叶透射 `0.35`） | 控制近景叶片三角与中远景 `4×4×4` 稀疏体素砖的切换距离 |
| 区域太阳 VSM 覆盖 | 最细 `7 m` / 最粗 `112 m`（`224–336 m` 淡出） | 着色后解析，确保河面反射包含两岸真实树影 |
| 林间雾气区间 | `75.0 m → 774.4 m`（上限 `0.76`） | 营造林深空气透视并柔化 880 m 边缘 |

- **启动巡游**：`cargo run --release --locked -- --experiment mistwood --tour`
- **调整巡逻人数**：`cargo run --release --locked -- --experiment mistwood --npcs 16`
- **体素砖光栅对比模式**（控制台）：`vegetation raster compare` / `vegetation mode auto/triangles/voxels` / `vegetation view paths/beauty`。
