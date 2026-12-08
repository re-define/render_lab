# 场景自定义渲染技术实现机制与接口现存问题

本文基于当前代码库（已打通 `PipelineModules` 全部 12 槽真实生产接线，并完成多 `GeometryContributor`、统一 `RenderFeatureRegistry` 与 5 项实用特性核心化、统一材质着色器光照 ABI v2、多 `ShadowMaskSlot` 合成与 `LightStack`/`Producer` 双轨收口）说明两件事：
1. **现状实现**：Render Lab 当前如何为一个场景装配自定义几何、材质、阴影、光照、特效、后处理、覆盖层与伴随模拟系统；
2. **现存问题**：在解决上述 5 项核心架构痛点后，这套自定义扩展接口**剩余的 5 个演进项**、代码落点与影响。

关于面向全场景零侵入复用的长期演进方案（`RenderProfile` / `CapabilityNegotiator` / 多视图与异步热切），见[渲染技术盘点与统一模块化渲染架构设计方案](modular-rendering-architecture.md)。

---

## 一、总览：从场景数据到自定义 RDG 帧图

当前引擎遵循**“纯数据声明（`World` 组件） → 统一 `RenderFeatureRegistry` 装配（`ConfiguredWorld`） → 单轨 12 槽 `PipelineModules` + `FrameBlackboard` 建图”**的三段式架构：

```mermaid
flowchart TD
    subgraph S1["1. 场景声明（scene::World）"]
        COMP["World 组件键\nengine.clusters.* / engine.vsm.{regional,skinned} / engine.post_mode\nengine.lighting.{accel,direct,denoiser,gi} / lab.restir / lab.ibl / lab.composition\nlab.vegetation / lab.surface-effects / lab.cartoon / lab.citadel"]
        MAT["Entity.material.shading\nPbr / Toon / Shading::Custom(name)"]
    end

    subgraph S2["2. 统一特性装配（RenderFeatureRegistry::builtin）"]
        CORE["核心 RenderFeatureRegistry\nClusterLod / RegionalVsm / SkinnedVsm\nVegetation(Wind+Sky) / SurfaceEffects(Water+River+Refl) / Cartoon(SDF+Outlines)\n自动汇总 SnapshotRegistry + MaterialPrograms + Schedule + GeometryModules"]
        DWL["DefaultWorldLoader（无实验核心轨）\n核心模拟 + RenderFeatureRegistry + lighting::install_world_modules"]
        EWL["ExperimentWorldLoader（实验宿主轨）\n复用相同 RenderFeatureRegistry + 仅追加实验玩法/相机/基准灯库"]
    end

    subgraph S3["3. 单轨 12 槽 PipelineModules"]
        GM["GeometryModules::finish()\n按 priority 排序 GeometryContributor[]\n合并 5 个独立光照槽 → SceneRenderer(modules)"]
    end

    subgraph S4["4. 帧图编排（build_frame_with_staged_modules）"]
        G["submit_contributors(modules.geometry)\nCluster LOD / Fluid / Cartoon / Ordinary 等平等贡献者"]
        VIS["Visibility Resolve → FrameBlackboard\nVisibilitySlot / DepthSlot / MotionSlot"]
        PRE["Multi-Shadow Pre-shade\nmodules.shadows[].build_shadow_mask() → min() 合并入 ShadowMaskSlot"]
        LIG["Lighting DAG（collect_module_stages + stages::order）\nmodules.{accel, direct_lighting, denoiser, global_illumination, environment}"]
        SHADE["modules.material.shade() — 统一 ABI v2（固定 Binding 0..14 + 8 B Push）\n按 MaterialPrograms 分箱并发着色 → HdrColorSlot"]
        EFF["Post-shade Shadows(若回退) → Backdrop → Effects(Reflections)\n→ Particles → Effects(Atmosphere) → Transparency"]
        POST["modules.post_override / post::resolve → modules.tone_map\n→ Display Overlays & Selection Ink → RDG Output"]
    end

    COMP --> DWL
    COMP --> EWL
    MAT --> DWL
    MAT --> EWL
    CORE --> DWL
    CORE --> EWL
    DWL --> GM
    EWL --> GM
    GM --> G --> VIS --> PRE --> LIG --> SHADE --> EFF --> POST
```

核心所有权规则：
- `scene::World` 仅保存可序列化的纯数据组件、实体与资产句柄，对 `render` 与 `experiments` 保持零反向依赖；
- `render` 保持与 `engine` / `experiments` 零反向依赖（全仓维持 **18/18 顶层生产模块 0 环 / 0 SCC**）；
- 每一帧主线程用 `SceneExtractor`（按 `SnapshotRegistry`）提取不可变 `Snapshot`，构建线程调用 `Technique::build(&Snapshot)` 产出 `FrameGraph`。

---

## 二、当前引擎如何实现一个场景自定义技术

### 2.1 在 `World` 中声明组件键与自动快照提取

1. **写入场景配置组件**：场景建场时将 JSON 配置或类型化组件写入 `World` 实体，核心 `RenderFeatureRegistry::builtin()` 与 `lighting::install_world_modules` 自动识别：
   - **几何、植被、水体、卡通与阴影键（均已核心化，无实验宿主亦可直接生效）**：
     - `engine.clusters.pixel_error`（[clusters.rs](../../src/render/geometry/clusters.rs)）与 `lab.vegetation`（[features/vegetation.rs](../../src/render/features/vegetation.rs)）：启用 Cluster LOD、植被材质、`WindSystem` 与 `AerialPerspectiveEffect`；
     - `engine.vsm.regional`（[shadows.rs](../../src/render/lighting/shadows.rs)）与 `engine.vsm.skinned`（[shadows/skinned.rs](../../src/render/lighting/shadows/skinned.rs)）：启用区域太阳 VSM 与动态蒙皮角色 VSM（可同场共存并合并至 `ShadowMaskSlot`）；
     - `lab.surface-effects`（[features/effects.rs](../../src/render/features/effects.rs)）：启用程序瀑布 / 弯曲河道几何贡献者、`Playback` 时钟与 `RiverReflectionsEffect`；
     - `lab.cartoon`（[features/cartoon.rs](../../src/render/features/cartoon.rs)）：启用角色面部 SDF 提取、`character.comp` 与多模式轮廓描边；
     - `engine.post_mode`（[post.rs](../../src/render/post.rs)）与 `PARTICLE_EMITTER`（[scene/keys.rs](../../src/scene/keys.rs)）：启用默认时域后处理与纯数据驱动 GPU 计算粒子。
   - **独立光照 / 光追组件键（兼容传统 `lab.restir`）**：
     - `engine.lighting.accel`（[accel/interface.rs](../../src/render/accel/interface.rs)）、`engine.lighting.direct`（[direct.rs](../../src/render/lighting/direct.rs)）、`engine.lighting.denoiser`（[denoise.rs](../../src/render/lighting/denoise.rs)）、`engine.lighting.gi`（[diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs)）：可独立配置并激活单个光追/GI/降噪槽位（例如单独启用 `engine.lighting.gi` 而无需声明 `lab.restir`）；
     - `lab.restir`（[restir.rs](../../src/render/lighting/restir.rs)）与 `lab.ibl`（[ibl.rs](../../src/render/lighting/ibl.rs)）：100% 向后兼容旧场景存档，作为上述 4 槽与 Studio HDR IBL 的统一回退配置；
     - `lab.composition`（[lighting.rs](../../src/render/lighting.rs)）：支持按槽位独立热切开关（`ibl`、`restir`、`direct`、`denoiser`、`gi`、`accel`、`forest`、`water`、`actor`）。
2. **自动聚合快照提取（`SnapshotRegistry`）**：
   - `SnapshotRegistry::default()`（[scene/components.rs](../../src/render/scene/components.rs)）内置核心光照/加速/粒子/材质组件，并自动遍历 `RenderFeatureRegistry::builtin()` 收集所有内置 `RenderFeature::snapshot_components()`（包括 `cartoon::SNAPSHOT` 的头部世界矩阵派生提取、`effects::SNAPSHOT`、`vegetation::SNAPSHOT`、`clusters::SNAPSHOT`）；
   - 实验模块只需为纯实验专有键（如 `lab.citadel`）通过 `SnapshotRegistry::with_extensions(...)` 追加少量扩展条目。

### 2.2 统一特性注册与加载器收敛

两条加载轨现已共享同一套核心特性管线：

1. **核心 `RenderFeatureRegistry::builtin()`**（[render/features.rs](../../src/render/features.rs)）：
   - 按顺序注册 6 项核心特性：`ClusterLodFeature`、`RegionalVsmFeature`、`SkinnedVsmFeature`、`VegetationFeature`、`SurfaceEffectsFeature`、`CartoonFeature`；
   - 提供统一的 `validate_device(world, ray_caps)`、`snapshot_components()`、`register_materials(world, materials)` 与 `install_all(world, ctx)`。
2. **核心无实验轨 — [DefaultWorldLoader](../../src/engine/transition.rs)**：
   - 执行 `engine::assembly::install_simulation` 安装核心物理/移动/UAF 动画系统；
   - 调用 `RenderFeatureRegistry::builtin().validate_device(...)` 与 `install_all(...)` 一次性挂载全部核心几何贡献者、植被风动、瀑布/河流与反射、角色 SDF/描边、区域/蒙皮 VSM 与对应材质；
   - 调用 `lighting::install_world_modules(world, &mut modules, &LightingInstallOptions::default())` 直接填充单轨 `PipelineModules` 的 5 个光照/光追槽位；
   - 调用 `geometry.finish(modules, hooks)` 产出 `SceneRenderer` 并完成 `prewarm`。
3. **实验宿主轨 — [ExperimentWorldLoader](../../src/experiments/mod.rs) + [SceneConfiguration::prepare_with_pager](../../src/experiments/assembly.rs)**：
   - 复用同一套 `RenderFeatureRegistry::builtin()`，不再重复维护渲染特性的硬编码装配；
   - [experiments/assembly.rs::MODULES](../../src/experiments/assembly.rs) 仅保留实验玩法/演示脚本/相机路线（如 `motion::silver::MODULE` 与 4 大场景的玩法/相机壳），光照装配仅通过 `LightingInstallOptions::with_light_bank(restir::HALL_LIGHT_BANK)` 注入 65k 基准灯库。

### 2.3 单轨 12 槽 `PipelineModules`（零 `LightStack` / `Producer` 双轨）

`SceneRenderer`（[composition.rs](../../src/render/pipeline/composition.rs)）现已彻底移除 `lights: Option<LightStack>`，直接且唯一地持有 `modules: PipelineModules`（[modules.rs](../../src/render/pipeline/modules.rs)）；`LightStack` 简化为仅用于独立光照场景的轻量 `Technique` 包装，`Producer`/`Layer`/`Registration` 私有双轨已全部删除。

| 槽位（`RenderModuleKind`） | 接口 Trait | 生产默认实现与落点 | 覆盖 / 扩展方式 |
| --- | --- | --- | --- |
| `geometry` | `Vec<Arc<dyn GeometryContributor>>` | 按 `priority` 排序的多贡献者集合：`ClusterLodGeometry`、`Effects`、`Cartoon`、`OrdinaryMeshGeometry`（[geometry/interface.rs](../../src/render/geometry/interface.rs)） | `PipelineModules::add_geometry(...)` 叠加、`with_geometry(...)` 整槽替换，或经 `GeometryModules::{clustered, route, ordinary}` 注入 |
| `accel` | `AccelAlgorithm`（含 `surface_stage` / `prepare_feature`） | `SceneRayAccel`（[restir.rs](../../src/render/lighting/restir.rs)）直接持有 `Arc<Restir>`，响应 `engine.lighting.accel` / `lab.restir`，支持 Mega Geometry `combined_masked` 与 `material_hits` | `PipelineModules::with_accel(...)` |
| `material` | `MaterialAlgorithm` | `VisibilityBinMaterialShading`（[material/interface.rs](../../src/render/material/interface.rs)）统一绑定 ABI v2 `0..14` + 8 B Push 并按 Bin 并发着色 | `PipelineModules::with_material(...)` 或向 `MaterialPrograms` 注册自定义计算着色器 |
| `shadows` | `Vec<Arc<dyn ShadowAlgorithm>>` | `RegionalVsmShadowAlgorithm`、`SkinnedVsmShadowAlgorithm`（[shadows/interface.rs](../../src/render/lighting/shadows/interface.rs)），多阴影经 `shadow_mask_combine.comp` 按 `min()` 合并至 `ShadowMaskSlot` | `GeometryModules::install_shadow` / `PipelineModules::add_shadow` |
| `direct_lighting` | `DirectLightAlgorithm` | `SceneDirectLighting`（[restir.rs](../../src/render/lighting/restir.rs)），优先读取 `engine.lighting.direct` + `lab.composition["direct"]`，回退 `lab.restir` | `PipelineModules::with_direct_lighting(...)` |
| `denoiser` | `DenoiserAlgorithm` | `SceneDenoiser`（[restir.rs](../../src/render/lighting/restir.rs)），优先读取 `engine.lighting.denoiser` + `lab.composition["denoiser"]`，回退 `lab.restir` | `PipelineModules::with_denoiser(...)` |
| `global_illumination` | `GlobalIlluminationAlgorithm` | `SceneDiffuseGi`（[restir.rs](../../src/render/lighting/restir.rs)），优先读取 `engine.lighting.gi` + `lab.composition["gi"]`，可无 `lab.restir` 独立驱动 GI-1.2 | `PipelineModules::with_global_illumination(...)` |
| `environment` | `EnvironmentAlgorithm` | `SceneLayerEnvironment`（[ibl.rs](../../src/render/lighting/ibl.rs)），直持 `OnceLock<BakedIblEnvironment>` 并响应 `lab.ibl` / `lab.composition["ibl"]` | `PipelineModules::with_environment(...)` |
| `effects` | `Vec<Arc<dyn EffectAlgorithm>>` | `AerialPerspectiveEffect`（[composition.rs](../../src/render/pipeline/composition.rs)）、`RiverReflectionsEffect`（[features/effects.rs](../../src/render/features/effects.rs)） | `GeometryModules::install_effect` / `PipelineModules::add_effect`（按 `EffectStage` 排序去重） |
| `particles` | `ParticleAlgorithm` | `GpuComputeParticleAlgorithm`（[particles.rs](../../src/render/particles.rs)） | `PipelineModules::with_particles(...)` |
| `post_override` | `Option<Arc<dyn PostProcessAlgorithm>>` | 默认 `None`（走 `post::resolve` 按 `engine.post_mode` 选择 TAA / DLSS / DLAA / Off） | `PipelineModules::with_post(...)`（校验 `supports_upscaling`） |
| `tone_map` | `ToneMapAlgorithm` | `AcesToneMapAlgorithm`（[post/tone_map.rs](../../src/render/post/tone_map.rs)） | `PipelineModules::with_tone_map(...)` |

### 2.4 多贡献者几何模型（`GeometryContributor`）

所有几何提交统一通过 [geometry/interface.rs](../../src/render/geometry/interface.rs) 的 `submit_contributors(...)` 写入共享 64 位 Visibility Buffer（`RG32UI`）与 `D32_SFLOAT` Reverse-Z 深度：
- 每个贡献者声明 `priority() -> i32`（`ClusterLod` 默认 `-100`、自定义路由 `0`、`Ordinary`/`Cartoon` `100`）和可选 `claims_instance(s, inst) -> bool`；
- `partition_instances` 统一对每帧实例分区并严格检测路由冲突（同一实例被两个贡献者同时认领即 `bail!`），再交由各贡献者消费自己认领的子集及未认领实例；
- `skinned_shadow_views` 由 `build_frame_with_staged_modules` 直接从 `modules.shadows` 自动汇总，不再手工透传给几何层；
- 独立调用方也可直接对 `PipelineModules` 调用 `add_geometry(contributor)` 叠加任意自定义几何贡献者，不再被单槽 `ComposedGeometry` 限制。

### 2.5 统一材质着色器光照 ABI v2（`lighting_abi.slang`）

所有材质着色器现已收口为单一固定布局（[shaders/materials/lighting_abi.slang](../../shaders/materials/lighting_abi.slang) + [src/render/material/shading.rs](../../src/render/material/shading.rs)）：

| Binding / Push | 类型与语义 | 未启用对应通道时的默认绑定 |
| --- | --- | --- |
| Binding `0..7` | 现有可见性解析槽（`visibilityImage`、`ShadeItem[]`、像素表、地址表、相机、图集、输出 HDR、`bins`） | 同现行 ABI |
| Binding `8` / `9` | `Environment`（IBL 贴图表）/ `EnvironmentControls`（`IblControlsData`, 144 B） | 独立 16 B / 144 B 零哑缓冲 |
| Binding `10` / `11` | `Direct`（`Radiance[]`）/ `DirectControls`（`RestirConfigData`, 144 B） | 独立 16 B / 144 B 零哑缓冲 |
| Binding `12` | `IndirectDiffuse`（`float4[]`） | 独立 16 B 零哑缓冲 |
| Binding `13` | `SceneLights`（打包场景光源表） | 独立 16 B 空灯表 |
| Binding `14` | `ShadowMask`（Pre-shade 合并后的逐像素 `[0, 1]` 太阳可见性 `float[]`） | 独立 16 B `[1.0]` 常量缓冲 |
| Push `offset 60..68` | `[uint materialBin, uint lightingFlags]`（6 个全帧一致标量标志位） | 0 额外描述符槽，GPU Wave 内 100% Uniform 分支 |

直接收益：
- 材质解析 SPIR-V 目标从 **23 个收敛至 12 个**（`pbr.comp`、`toon.comp`、`character.comp`、`vegetation_material.comp`、`vegetation_bark.comp`、`vegetation_ground.comp`、`river_ground.comp`、`gi_woodland_soil.comp`、`gi_limestone.comp`、`water_material.comp`、`stone_material.comp`、`river_material.comp`），彻底删除 `mixed_material.slang`、`indirect_diffuse.slang`、`*_scene.comp`、`character_gi.comp`、`gi_foliage.comp` 等重复变体；
- 删除 `scene_consumes_shadow_mask` 全票否决降级逻辑：`citadel`、`mistwood`、`highlands`、`windward-reach` 全部稳定走 **Pre-shade `ShadowMaskSlot`**，仅调制直接太阳光，不再把 GI、IBL 与自发光一起压暗；
- 任意材质注册只需调用 `MaterialPrograms::register(name, code)` / `register_if_absent(name, code)`，无需为是否带灯、是否带 IBL/ReSTIR/GI 维护多份着色器变体。

### 2.6 多阴影合并、特效黑板、覆盖层与运行时热切

1. **多 Pre-shade 阴影掩码共存合并**：
   - [pipeline.rs](../../src/render/pipeline.rs) 遍历 `modules.shadows` 中所有返回 `Some(mask)` 的 `build_shadow_mask(...)` 生产者：首个生产者发布 `ShadowMaskSlot`，后续每个生产者自动派发 [shadow_mask_combine.slang](../../shaders/lighting/shadows/shadow_mask_combine.slang) 执行 `dst[i] = min(dst[i], src[i])`，使 `RegionalVsm`（远景静态地形/树冠）与 `SkinnedVsm`（近景高精度动态角色）可在同一帧着色前无缝共存。
2. **场景特效与黑板通信**：
   - 场景空间后处理按固定顺序执行：`Post-shade Shadows (若回退) → Sky Backdrop (BackdropSlot) → Effects(Reflections) → Scene Hook → Particles → Effects(Atmosphere) → Transparency`；
   - 自定义特效通过零大小 `BlackboardSlot` 标记类型通信（如核心 [RiverReflectorsSlot](../../src/render/features/effects.rs)）。
3. **运行时热切**：
   - **参数与光照槽快路径（零重建）**：对 `ibl`、`restir`、`direct`、`denoiser`、`gi`、`accel` 全部 6 个可热切层（[lighting::is_hot_switchable_feature](../../src/render/lighting.rs)），先通过 `Technique::prepare_feature` 扇出至 `PipelineModules::prepare_feature` 懒初始化对应算法，再原地更新 `World` 组件并刷新 `default_color_revision`（同时哈希 `engine.lighting.*`、`lab.restir`、`lab.ibl`、`lab.composition`），TAA/SVGF 自动重置颜色历史，`Technique` 与 `Schedule` 零重建；
   - **几何/模拟拓扑层路径**：切换 `forest`/`water`/`actor` 等几何路由或模拟层时，仍走克隆 `World` 与重配 `ConfiguredWorld`。

---

## 三、现存接口问题状态总览（前 5 项已解决，剩余 5 项待演进）

此前梳理的 10 个结构性问题中，**前 5 项核心痛点已全部解决落地**，当前**剩余 5 项长期演进问题**如下：

### 3.1 已解决的 5 项核心问题（2026-12-08 已落地）

| 原 # | 已解决的核心问题 | 落地实现与代码位置 |
| --- | --- | --- |
| **1** | ✅ `geometry` 升级为平等的多贡献者模型（消除单槽 `ComposedGeometry`） | `PipelineModules::geometry: Vec<Arc<dyn GeometryContributor>>`、`partition_instances` 统一冲突校验、`submit_contributors`、`skinned_shadow_views` 从 `modules.shadows` 自动推导（[geometry/interface.rs](../../src/render/geometry/interface.rs) · [modules.rs](../../src/render/pipeline/modules.rs)） |
| **2** | ✅ 统一双加载器与 `RenderFeatureRegistry`，5 项实用渲染技术核心化 | 新增 [src/render/features.rs](../../src/render/features.rs) 与 `features/{cartoon,effects,vegetation}` 及 `engine.vsm.skinned`；`DefaultWorldLoader` 与实验加载器共享 `RenderFeatureRegistry::builtin()` 与自动聚合 `SnapshotRegistry`；`src/experiments/` 瘦身为场景与演示壳 |
| **3** | ✅ 统一材质着色器光照 ABI v2，消除变体爆炸与 VSM 全票否决降级 | 新增 [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 固定 Binding `0..14` + 8 B Push `[bin, flags]` 与逐通道独立中性哑缓冲；材质解析目标由 23 降至 12，彻底移除 `scene_consumes_shadow_mask` 退化分支（[shading.rs](../../src/render/material/shading.rs)） |
| **4** | ✅ 解除 `ShadowMaskSlot` 单写者限制，支持多阴影着色前合并 | 新增 [shadow_mask_combine.slang](../../shaders/lighting/shadows/shadow_mask_combine.slang) 与 `combine_shadow_masks`（`dst = min(dst, src)`），`RegionalVsm` 与 `SkinnedVsm` 可在着色前共存合并（[shadows/interface.rs](../../src/render/lighting/shadows/interface.rs) · [pipeline.rs](../../src/render/pipeline.rs)） |
| **5** | ✅ 消除 `LightStack` / `Producer` 双轨，4 个光追/GI 槽拆分独立配置 | 删除 `Producer`/`Layer`/`Registration`/`BUILTIN_LIGHT_REGISTRY`/`LIGHT_REGISTRY` 与 `SceneRenderer::lights`；新增一等组件 `engine.lighting.{accel,direct,denoiser,gi}` 并兼容回退 `lab.restir`，`PipelineModules::prepare_feature` 统一懒初始化，支持 6 层热切（[lighting.rs](../../src/render/lighting.rs) · [restir.rs](../../src/render/lighting/restir.rs) · [ibl.rs](../../src/render/lighting/ibl.rs)） |

### 3.2 剩余 5 项尚未改造的演进问题

| # | 尚未解决的接口问题 | 当前代码落点 | 实际影响 |
| --- | --- | --- | --- |
| **6** | **显示覆盖层（Overlay）未纳入 `PipelineModules`，仍依赖函数指针与静态常量** | [composition.rs](../../src/render/pipeline/composition.rs) · [experiments/mod.rs](../../src/experiments/mod.rs) · [pipeline.rs](../../src/render/pipeline.rs) | `Cartoon::overlay` 挂在 `DisplayLayers::display: Vec<fn(...)>`，调试覆盖层挂在 `RenderHooks::overlays` + `VISIBILITY_OVERLAYS` 常量，选中轮廓硬编码在 `pipeline.rs`；尚不能通过 `PipelineModules` 统一枚举、预热、排序或外部替换显示阶段覆盖层。 |
| **7** | **缺乏声明式 `RenderProfile`、集中式硬件能力协商与跨模块冲突仲裁** | [transition.rs](../../src/engine/transition.rs) · [features.rs](../../src/render/features.rs) · [restir.rs](../../src/render/lighting/restir.rs) | 渲染配置仍分散在多个组件中（`engine.clusters.*`、`engine.vsm.*`、`engine.lighting.*`、`lab.*`）；`RayCapabilities` / NGX 检查分散在各特性与后处理中，缺少统一“请求配置 → 硬件降级链 → `ResolvedProfile` 诊断报告”的决策点与跨模块冲突仲裁（如 `IBL (sky: true)` 与 `AerialPerspectiveEffect` 天空覆写）。 |
| **8** | **拓扑级运行时热切仍需同步克隆整棵 `World`，参数级与拓扑级热切割裂** | [experiments/composition.rs](../../src/experiments/composition.rs) | 光照 6 层（`ibl`/`restir`/`direct`/`denoiser`/`gi`/`accel`）已支持 `prepare_feature` + `color_revision` 零重建热切；但增删几何贡献者、阴影或特效时，主线程仍需深克隆 `World` 并同步执行 `reconfigure_world`，尚未复用 `engine/transition.rs` 的后台异步编译与帧边界原子替换，也缺少统一的控制台 `render feature` / `render profile` 命令。 |
| **9** | **多视图（Multi-View `ViewId`）共用唯一 `Technique`，无法按视图定制渲染管线** | [engine.rs](../../src/engine.rs) · [pipeline.rs](../../src/render/pipeline.rs) | 底层 RDG/RHI 已完整支持任意 N 视图 `ViewId` 独立跨帧历史，但 `Engine` 仅持有单一 `Arc<dyn Technique>`，无法让主视口运行完整 ReSTIR + GI-1.2 + TAA 而让副视口（小地图 / 反射 / 画中画）运行轻量化 Direct + VSM 管线。 |
| **10** | **`FrameBlackboard` 缺乏装配期读写契约验证，跨帧历史键缺少强制命名空间隔离** | [modules.rs](../../src/render/pipeline/modules.rs) | 黑板槽位（如 `RiverReflectorsSlot`、`ShadowMaskSlot`）仅在逐帧 `build()` 时读写，装配期无法提前校验“缺少生产者”或“重复覆盖写”；同时自定义算法调用 `g.history_buffer` / `ClusterCache` 时由各模块手工拼接键名，接口层尚未强制按 `hash(feature_id, buffer_name, view_id)` 隔离以杜绝跨特性碰撞。 |

---

## 四、演进路线速查

| 能力维度 | 当前状态 | 对应路线 |
| --- | --- | --- |
| `PipelineModules` 全部 12 槽位单轨驱动 + 多 `GeometryContributor` + 多 `ShadowMask` 合并 + 独立 `engine.lighting.*` 配置 | ✅ **已完成**（2026-12-08） | Phase 1 全部核心项已收口 |
| 统一 `RenderFeatureRegistry`、核心化 `cartoon`/`effects`/`vegetation`/`SkinnedVsm`、打通 `DefaultWorldLoader` | ✅ **已完成**（2026-12-08） | Phase 2 已收口 |
| 统一着色器光照 ABI v2（`lighting_abi.slang` 固定 Binding `0..14` + 8 B Push）消除变体爆炸与 VSM 退化 | ✅ **已完成**（2026-12-08） | Phase 3 已收口 |
| `OverlayAlgorithm` 槽位、声明式 `RenderProfile`、`CapabilityNegotiator`、异步拓扑热切、多视图独立 Profile、黑板与历史键契约加固 | ⏳ **待推进**（剩余问题 6、7、8、9、10） | [模块化架构方案 Phase 4](modular-rendering-architecture.md#5-分阶段零破坏演进路线) |
