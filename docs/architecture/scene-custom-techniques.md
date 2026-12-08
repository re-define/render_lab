# 场景自定义渲染技术实现机制与接口现存问题

本文基于当前代码库（已打通 `PipelineModules` 全部 12 槽真实生产接线）说明两件事：
1. **现状实现**：Render Lab 当前如何为一个场景装配自定义几何、材质、阴影、光照、特效、后处理、覆盖层与伴随模拟系统；
2. **现存问题**：这套自定义扩展接口在完成 12 槽接线后，**还有哪些真实架构与接口问题尚未解决**，以及每个问题的代码落点与影响。

关于面向全场景零侵入复用的长期演进方案（`RenderFeature` / `RenderProfile` / `lighting_abi.slang` v2），见[渲染技术盘点与统一模块化渲染架构设计方案](modular-rendering-architecture.md)。

---

## 一、总览：从场景数据到自定义 RDG 帧图

当前引擎遵循**“纯数据声明（`World` 组件） → 加载器装配（`WorldLoader` → `ConfiguredWorld`） → 12 槽 `PipelineModules` + `FrameBlackboard` 建图”**的三段式架构：

```mermaid
flowchart TD
    subgraph S1["1. 场景声明（scene::World）"]
        COMP["World 组件键\nengine.clusters.* / engine.vsm.regional / engine.post_mode\nlab.restir / lab.ibl / lab.composition\nlab.citadel / lab.surface-effects / lab.cartoon"]
        MAT["Entity.material.shading\nPbr / Toon / Shading::Custom(name)"]
    end

    subgraph S2["2. 双加载器装配（ConfiguredWorld）"]
        DWL["DefaultWorldLoader（无实验核心轨）\nGeometryModules::from_world_core\n+ LightStack::open_modules(BUILTIN_LIGHT_REGISTRY)\n+ SceneModuleRegistry 核心模拟"]
        EWL["ExperimentWorldLoader（实验宿主轨）\nGeometryModules::from_world_core\n+ 扫描 experiments::assembly::MODULES\n+ LightStack::open_modules(LIGHT_REGISTRY)\n+ experiments::snapshot_registry()"]
    end

    subgraph S3["3. 渲染器与 12 槽 PipelineModules"]
        GM["GeometryModules::finish()\n合并 LightStack 默认 5 槽\n封装 ComposedGeometry → modules.geometry"]
        TECH["SceneRenderer / LightStack / VisibilityRenderer\n持有独立 PipelineModules（全部 12 槽真实执行）"]
    end

    subgraph S4["4. 帧图编排（build_frame_with_staged_modules）"]
        G["modules.geometry.submit()\nCluster LOD / Ordinary / SurfaceRoute / Supplemental"]
        VIS["Visibility Resolve → FrameBlackboard\nVisibilitySlot / DepthSlot / MotionSlot"]
        PRE["Pre-shade Shadow\nmodules.shadows[].build_shadow_mask() → ShadowMaskSlot"]
        LIG["Lighting DAG（collect_module_stages + stages::order）\nmodules.{accel, direct_lighting, denoiser, global_illumination, environment}"]
        SHADE["modules.material.shade()\n按 MaterialPrograms 分箱并发着色 → HdrColorSlot"]
        EFF["Post-shade Shadows → Backdrop → Effects(Reflections)\n→ Particles → Effects(Atmosphere) → Transparency"]
        POST["modules.post_override / post::resolve → modules.tone_map\n→ Display Overlays & Selection Ink → RDG Output"]
    end

    COMP --> DWL
    COMP --> EWL
    MAT --> DWL
    MAT --> EWL
    DWL --> GM
    EWL --> GM
    GM --> TECH
    TECH --> G --> VIS --> PRE --> LIG --> SHADE --> EFF --> POST
```

核心所有权规则：
- `scene::World` 仅保存可序列化的纯数据组件、实体与资产句柄，对 `render` 与 `experiments` 保持零反向依赖；
- `Engine` 通过 `WorldLoader` 在打开或切换世界时生成不可变的 `ConfiguredWorld`（包含 `Technique`、`MaterialPrograms`、`SnapshotRegistry`、`Schedule`、`MovementControls`、`Camera` 与 `PostMode`）；
- 每一帧主线程用 `SceneExtractor`（按 `SnapshotRegistry`）提取不可变 `Snapshot`，构建线程调用 `Technique::build(&Snapshot)` 产出 `FrameGraph`。

---

## 二、当前引擎如何实现一个场景自定义技术

要把一项自定义渲染技术接入到某个场景，目前沿着 **6 个固定扩展点**完成接线。

### 2.1 在 `World` 中声明组件键与快照提取规则

1. **写入场景配置组件**：场景建场时将 JSON 配置或类型化组件写入 `World` 实体，决定该场景会激活哪些渲染/模拟模块：
   - **核心引擎直接识别的键**：
     - `engine.clusters.pixel_error`（[clusters.rs](../../src/render/geometry/clusters.rs)）与 `engine.clusters.plants`（[clusters/plant.rs](../../src/render/geometry/clusters/plant.rs)）：启用 Cluster LOD 与体素植被大气；
     - `engine.vsm.regional`（[shadows.rs](../../src/render/lighting/shadows.rs)）：启用区域太阳 VSM；
     - `lab.restir`（[restir.rs](../../src/render/lighting/restir.rs)）与 `lab.ibl`（[ibl.rs](../../src/render/lighting/ibl.rs)）：启用核心 ReSTIR DI / SVGF / GI-1.2 与 Studio HDR IBL；
     - `lab.composition`（[lighting.rs](../../src/render/lighting.rs#L18)）：声明可独立热切的层开关（`forest`、`water`、`actor`、`ibl`、`restir`）及 `color_revision`；
     - `engine.post_mode`（[post.rs](../../src/render/post.rs)）：声明默认时域后处理（如 `"taa"`）；
     - `PARTICLE_EMITTER`（[scene/keys.rs](../../src/scene/keys.rs)）：纯数据驱动 GPU 计算粒子系统，无需任何额外装配代码。
   - **实验场景专有键**：如 `lab.citadel`、`lab.mistwood`、`lab.surface-effects`、`lab.cartoon` 等。
2. **注册快照提取（`SnapshotRegistry`）**：构建线程不能直接读 `World`，所有渲染阶段需要读取的自定义组件都必须在 `SnapshotRegistry` 中登记 `SnapshotComponent`：
   - 核心组件默认已内置于 `SnapshotRegistry::default()`；
   - 实验自定义组件集中登记在 [experiments/mod.rs](../../src/experiments/mod.rs#L118-L133) 的 `snapshot_registry()` 中。除了透传原始 JSON setting（`SnapshotComponent::setting(key)`），还可以定义 `extract` 回调在主线程提取派生快照数据——例如 [cartoon::SNAPSHOT](../../src/experiments/cartoon.rs#L36-L47) 在提取阶段从头部实体 ID 解析世界矩阵供着色的面部 SDF 消费。

### 2.2 通过 `WorldLoader` 装配 `ConfiguredWorld`

引擎当前存在两条加载装配轨：

1. **核心无实验轨 — [DefaultWorldLoader](../../src/engine/transition.rs#L99-L168)**：
   - 调用 `engine::assembly::install_simulation`（基于 [SceneModuleRegistry](../../src/engine/assembly.rs#L30-L83)）安装核心模拟与物理/移动/UAF 动画系统；
   - 调用 [GeometryModules::from_world_core](../../src/render/pipeline/composition.rs#L73-L100) 自动按组件挂载 `ClusterLod`、`AerialPerspectiveEffect` 与 `RegionalVsmShadowAlgorithm`；
   - 调用 [LightStack::open_modules](../../src/render/lighting.rs#L191-L254) 扫描 `BUILTIN_LIGHT_REGISTRY`（`restir::REGISTRATION` + `ibl::REGISTRATION`），打开对应生产者并填充 `PipelineModules` 的 5 个光照/光追槽位；
   - 调用 `geometry.finish(lights, RenderHooks { color_revision: default_color_revision, overlays: ... })` 生成最终 `Arc<dyn Technique>` 并执行 `prewarm`。
2. **实验宿主轨 — [ExperimentWorldLoader](../../src/experiments/mod.rs#L67-L89) + [SceneConfiguration::prepare_with_pager](../../src/experiments/assembly.rs#L91-L153)**：
   - 同样先用 `GeometryModules::from_world_core` 初始化核心几何与区域 VSM，并安装核心模拟；
   - 再按顺序遍历静态表 [experiments/assembly.rs::MODULES](../../src/experiments/assembly.rs#L33-L44)（包含 `vegetation::MODULE`、`effects::MODULE`、`cartoon::MODULE`、`vegetation::WIND_SYSTEM`、`motion::silver::MODULE` 以及 4 大场景各自的 `MODULE`），对世界上存在对应 `m.key` 的模块执行 `(m.install)(world, &mut assembly)`；
   - 每个模块的 `install` 可以向 `Assembly` 注入：自定义材质（`a.materials`）、伴随模拟系统（`a.schedule`）、几何路由/普通绘制覆写/阴影/特效/显示覆盖层（`a.visibility`）、自定义相机与巡游路径（`a.camera` / `a.camera_route`）；
   - 最后由 [experiments::composition::assemble](../../src/experiments/composition.rs#L48-L82) 打开 `LIGHT_REGISTRY`（其中 ReSTIR 带 65k 基准灯库）并调用 `geometry.finish(lights, hooks)` 生成 `SceneRenderer`。

### 2.3 12 槽 `PipelineModules`（现已全部在生产路径驱动执行）

[PipelineModules](../../src/render/pipeline/modules.rs#L225-L375) 定义了全部 **12 类 `RenderModuleKind`** 算法槽位，所有槽位均已真实接入生产建图（`SceneRenderer`、`LightStack`、`VisibilityRenderer`），并支持调用方通过 `with_*` / `add_*` 显式覆写：

| 槽位（`RenderModuleKind`） | 接口 Trait | 生产默认实现与落点 | 覆盖 / 扩展方式 |
| --- | --- | --- | --- |
| `geometry` | `GeometryAlgorithm` | `ComposedGeometry`（[composition.rs](../../src/render/pipeline/composition.rs#L269-L374)）整合 Cluster LOD、普通/蒙皮、`SurfaceRoute` 与 `supplemental` | `PipelineModules::with_geometry(...)` 整槽替换，或经 `GeometryModules::{clustered, route, ordinary}` 组合 |
| `accel` | `AccelAlgorithm` | `SceneRayAccel`（[restir.rs](../../src/render/lighting/restir.rs#L424-L484)）按快照解析 Hardware Pipeline / Inline / Software BVH，支持 `combined_masked` Mega Geometry 路径与 `material_hits` | `PipelineModules::with_accel(...)` 替换整帧光线场景构建；`SceneRenderer` 仅在解析为 `Traversal::Software` 时准备软件表面 |
| `material` | `MaterialAlgorithm` | `VisibilityBinMaterialShading`（[material/interface.rs](../../src/render/material/interface.rs)）按 `MaterialPrograms` 分箱并发着色 | `PipelineModules::with_material(...)` 或向 `MaterialPrograms` 注册自定义计算着色器 |
| `shadows` | `Vec<Arc<dyn ShadowAlgorithm>>` | `RegionalVsmShadowAlgorithm` / `SkinnedVsmShadowAlgorithm`（[shadows/interface.rs](../../src/render/lighting/shadows/interface.rs)） | `GeometryModules::install_shadow` / `PipelineModules::add_shadow` |
| `direct_lighting` | `DirectLightAlgorithm` | `SceneDirectLighting`（[restir.rs](../../src/render/lighting/restir.rs#L495-L534)），包装 `RestirDirectAlgorithm` 并响应 `lab.restir` / `lab.composition` 热切 | `PipelineModules::with_direct_lighting(...)` |
| `denoiser` | `DenoiserAlgorithm` | `SceneDenoiser`（[restir.rs](../../src/render/lighting/restir.rs#L538-L574)），按配置分发 SVGF / Spatial À-trous / Passthrough，并声明 `needs_motion` | `PipelineModules::with_denoiser(...)` |
| `global_illumination` | `GlobalIlluminationAlgorithm` | `SceneDiffuseGi`（[restir.rs](../../src/render/lighting/restir.rs#L578-L620)），按配置分发 GI-1.2 `Multi`/`Single`/`Uncached`/`Direct` | `PipelineModules::with_global_illumination(...)`，可脱离 `Restir`/`LightStack` 独立运行 |
| `environment` | `EnvironmentAlgorithm` | `SceneLayerEnvironment`（[lighting.rs](../../src/render/lighting.rs#L128-L166)），延迟绑定 `BakedIblEnvironment` 并响应 `lab.composition["ibl"]` 热切 | `PipelineModules::with_environment(...)` |
| `effects` | `Vec<Arc<dyn EffectAlgorithm>>` | `AerialPerspectiveEffect`（[composition.rs](../../src/render/pipeline/composition.rs#L18-L38)）、`RiverReflectionsEffect`（[effects.rs](../../src/experiments/effects.rs#L10-L35)） | `GeometryModules::install_effect` / `PipelineModules::add_effect`（按 `EffectStage` 排序去重） |
| `particles` | `ParticleAlgorithm` | `GpuComputeParticleAlgorithm`（[particles.rs](../../src/render/particles.rs)） | `PipelineModules::with_particles(...)`（支持 `NullParticleAlgorithm` 关闭） |
| `post_override` | `Option<Arc<dyn PostProcessAlgorithm>>` | 默认 `None`（走 `post::resolve` 按 `engine.post_mode` 选择 TAA / DLSS / DLAA / Off） | `PipelineModules::with_post(...)`（强制校验 `supports_upscaling`） |
| `tone_map` | `ToneMapAlgorithm` | `AcesToneMapAlgorithm`（[post/tone_map.rs](../../src/render/post/tone_map.rs)） | `PipelineModules::with_tone_map(...)` |

当外部代码脱离 `LightStack` 独立构造 `Forward::default().with_modules(...)` 并仅挂载例如 `Gi12ScreenProbeGi` 或 `RestirDirectAlgorithm` 时，[lighting::collect_module_stages](../../src/render/lighting.rs#L382-L440) 会检查所有活跃阶段声明的 `inputs()`：
- 若有阶段需要 `Signal::Surfaces` 但尚无生产者，自动通过 `modules.accel` 调用 [restir::standalone_surfaces_stage](../../src/render/lighting/restir.rs#L625-L663) 补齐表面重建与光线加速结构；
- 若没有任何阶段消费 `Signal::Surfaces`，则自动裁剪掉未消费的表面重建阶段。

### 2.4 自定义几何的 3 种挂接方式

场景自定义几何统一写入共享的 64 位 Visibility Buffer（`RG32UI`）与 `D32_SFLOAT` Reverse-Z 深度（[DrawContext](../../src/render/pipeline.rs#L32-L39)）：

1. **按实例认领的 `SurfaceRoute`**（[composition.rs](../../src/render/pipeline/composition.rs#L42-L46)）：
   - 适合程序化/特殊网格子集，如 [effects::MODULE](../../src/experiments/effects.rs#L48-L63) 通过 `a.visibility.route(Arc::new(Effects), SurfaceRoute { name, owns, draw })` 认领瀑布与河流实体；
   - `ComposedGeometry::partition` 会校验**任意实例不能被两条路由同时认领**（冲突即 `bail!`）；
   - `draw` 回调在写完可见性表面后，可通过 `g.blackboard.get_mut_or_default::<RiverReflectorsSlot>()` 将本帧辅助几何信息发布给下游 `EffectAlgorithm`。
2. **接管普通表面绘制 `GeometryModules::ordinary`**（[composition.rs](../../src/render/pipeline/composition.rs#L119-L131)）：
   - 适合对普通/蒙皮几何统一追加前置或伴随提交，如 [cartoon::MODULE](../../src/experiments/cartoon.rs#L18-L22) 安装 `Cartoon::draw`，在绘制角色的同时向 `DrawContext::outlines` 注入 `Edges`/`Hull`/`Quad` 轮廓任务；全局只允许注册一个 `ordinary` 绘制器。
3. **补充几何 `layers.geometry` 或整槽替换 `modules.with_geometry`**（[composition.rs](../../src/render/pipeline/composition.rs#L255-L260)）：
   - 可无条件追加程序化几何提交闭包，或直接实现 `GeometryAlgorithm` 接管整帧几何前端。

### 2.5 自定义材质与光照信号对接

1. **注册材质计算着色器（[MaterialPrograms](../../src/render/material.rs#L35-L130)）**：
   - 场景实体的 `Material.shading` 使用 `Shading::Custom("名称")` 引用自定义程序，GPU bin 编号由当帧 `MaterialPrograms` 动态分配且不落盘序列化；
   - 提供三种注册接口：
     - `register(name, spirv)`：仅消费 Binding `0..7` 共享可见性解析输入（如固定光向的瀑布水材质 `water_material.comp`）；
     - `register_scene_lit(name, shader, scene_lit)`：声明普通版与带场景灯/阴影掩码的双着色器变体（如植被 `vegetation_material.comp` / `vegetation_scene.comp`），当 `s.scene.lights.present` 为真时自动切换；
     - `register_lighting(name, shader, inputs)`：显式声明 `LightingInput` 序列（如 `DIRECT_DIFFUSE`、`INDIRECT`、`IBL`、`MIXED`），[lighting::evaluate](../../src/render/lighting.rs#L445-L491) 会按声明顺序将对应 `Signal` 产物绑定到 Binding `8..`。
2. **内置 `Pbr` / `Toon` 升级**：当场景包含 `LightStack` 且存在 `Pbr`/`Toon` 实体时，[LightStack::register_builtin](../../src/render/lighting.rs#L265-L270) 会把内置材质替换为 `mixed_material.comp` / `mixed_toon.comp`（声明 `LightingInput::MIXED` 可选全套输入；未启用的光照信号自动绑定 16 B / 144 B 中性哑缓冲）。
3. **光照阶段拓扑排序**：`collect_module_stages` 收集所有 `AddLight` 阶段后，由 [lighting::order](../../src/render/lighting/stages.rs) 按 `inputs -> output` 的 `Signal` 依赖关系拓扑排序并检测环路与缺失依赖；任何材质若声明了必选 `LightingInput` 但对应生产者缺失，构图直接返回显式错误。

### 2.6 自定义阴影、特效、覆盖层与运行时热切

1. **阴影双路径与屏外投影体保护**：
   - `ShadowAlgorithm::caster_coverage()` 向 `DrawContext` 声明需要保持蒙皮/几何存活的世界范围（[composition.rs](../../src/render/pipeline/composition.rs#L134-L139)）；
   - [build_frame_with_staged_modules](../../src/render/pipeline.rs#L328-L360) 先在材质着色前尝试 `shadow.build_shadow_mask(...)` 写入 `ShadowMaskSlot`；由 [scene_consumes_shadow_mask](../../src/render/lighting/shadows/interface.rs#L17-L37) 检查场景内是否**全部活跃材质**均消费 `ShadowMask`，满足时走着色前仅调制直接太阳光，否则自动回退至材质着色后的 `shadow.apply(...)`。
2. **场景特效与黑板通信**：
   - 场景空间后处理严格按固定顺序执行：`Post-shade Shadows → Sky Backdrop (BackdropSlot) → Effects(Reflections) → Scene Hook → Particles → Effects(Atmosphere) → Transparency`（[pipeline.rs](../../src/render/pipeline.rs#L354-L391)）；
   - 自定义特效通过定义零大小 `BlackboardSlot` 标记类型实现类型安全通信（例如 [RiverReflectorsSlot](../../src/experiments/effects.rs#L4-L35)）。
3. **显示覆盖层**：
   - 经 `post_override` / `post::resolve` 与 `tone_map` 输出 `DisplayColorSlot` 后，依次执行 `GeometryModules::layers.display`（如 `Cartoon::overlay` 屏幕空间墨线）、`RenderHooks::overlays`（`experiments::VISIBILITY_OVERLAYS`）、以及内核内置的物体作者描边与选中高亮轮廓（[pipeline.rs](../../src/render/pipeline.rs#L435-L465)）。
4. **运行时热切换**：
   - **快路径（零重建）**：对 `lab.restir`、`lab.ibl`、`lab.composition` 中的光照层开关与参数（如 [experiments/composition.rs::command](../../src/experiments/composition.rs#L108-L130)），先调用 `technique.prepare_feature(layer, world, tasks)` 懒初始化对应生产者，再原地更新 `World` 组件并递增 `color_revision`（[lighting::default_color_revision](../../src/render/lighting.rs#L44-L53)），TAA/SVGF 自动感知代次变化并重置颜色历史，`Technique` 与 `Schedule` 指针零变更；
   - **重配路径（整图重建）**：切换 `forest`/`water`/`actor` 等几何/路由/模拟层时，克隆 `World`、增删 `HIDDEN` 组件并重新调用 `SceneConfiguration::for_engine` 生成新的 `ConfiguredWorld` 替换 `engine.technique` / `engine.materials` / `engine.schedule`（[experiments/composition.rs](../../src/experiments/composition.rs#L131-L150)）。

### 2.7 典型场景装配实例对照

| 场景 / 方式 | 触发组件 | 装配出的自定义技术组合 |
| --- | --- | --- |
| **Citadel**（[citadel.rs](../../src/experiments/citadel.rs#L48-L66)） | `lab.citadel` + `engine.clusters.plants` + `lab.surface-effects` + `lab.cartoon` + `lab.restir` + `lab.ibl` + `engine.post_mode="taa"` | `ClusterLod` + 瀑布 `SurfaceRoute` + `Cartoon`（关闭 image 描边、注册 `character_gi.comp`）+ `GI_*` 4 种植被/石材着色器 + `SkinnedVsmShadowAlgorithm` + `SceneRayAccel`(Mega Geometry) + `SceneDirectLighting`(ReSTIR DI) + `SceneDenoiser`(SVGF) + `SceneDiffuseGi`(GI-1.2) + `SceneLayerEnvironment`(IBL) + `AerialPerspectiveEffect` + TAA |
| **Mistwood**（[mistwood.rs](../../src/experiments/mistwood.rs#L94-L120)） | `lab.mistwood` + `engine.clusters.plants` + `lab.surface-effects` + `lab.cartoon` + `engine.vsm.regional` + `lab.ibl` + `engine.post_mode="taa"` | `ClusterLod` + 河流 `SurfaceRoute` + `RiverReflectionsEffect` + `Cartoon` + 植被/河岸着色器 + `RegionalVsmShadowAlgorithm` + `SceneLayerEnvironment`(IBL) + `AerialPerspectiveEffect` + TAA |
| **无实验宿主 / 代码直挂**（[modules.rs](../../src/render/pipeline/modules.rs#L670-L805)） | 纯核心世界或 `Forward::default().with_modules(...)` | `DefaultWorldLoader` 自动启用 Cluster LOD / Regional VSM / ReSTIR / IBL / Particles；或调用方直接通过 `PipelineModules::with_{geometry,accel,environment,direct_lighting,denoiser,global_illumination}` 自由拼装任意自定义算法（如独立 `Gi12ScreenProbeGi`） |

---

## 三、这套自定义接口目前还有哪些问题还没改

虽然 2026-12-08 已完成 `PipelineModules` 全部 12 槽的真实生产接线（消除此前 6 个槽位仅预热不执行的问题），但从代码实测来看，这套场景自定义接口仍有 **10 个明确尚未改造的结构性问题**：

| # | 尚未解决的接口问题 | 当前代码落点 | 实际影响 |
| --- | --- | --- | --- |
| **1** | **`geometry` 仍是单槽位（`Option<Arc<dyn GeometryAlgorithm>>`），内部拼装机制仍未统一为多贡献者模型** | [modules.rs](../../src/render/pipeline/modules.rs#L226) · [composition.rs](../../src/render/pipeline/composition.rs#L269-L374) | 外部通过 `with_geometry` 只能整块覆盖 `ComposedGeometry`，无法像 `shadows`/`effects` 一样叠加多个平等的 `GeometryContributor`；`cluster`、`ordinary`（全局限 1 个）、`routes` 与 `supplemental` 仍是 4 种不同形态的私有字段，扩展几何仍需依赖 `GeometryModules` 内部拼装。 |
| **2** | **双加载器与双模块注册体系割裂，5 项实用渲染技术仍困在 `src/experiments/`** | [transition.rs](../../src/engine/transition.rs#L99-L168) · [engine/assembly.rs](../../src/engine/assembly.rs#L10-L83) · [experiments/assembly.rs](../../src/experiments/assembly.rs#L6-L44) · [experiments/mod.rs](../../src/experiments/mod.rs#L118-L133) | 核心模拟已有 `engine::assembly::SceneModuleRegistry`，但实验渲染装配仍走独立的静态数组 `experiments/assembly.rs::MODULES` 与 `experiments::snapshot_registry()`。结果导致 `cartoon`（面部 SDF/描边）、`effects`（瀑布/河流/反射）、`vegetation` 自定义材质与 `WindSystem`、`SkinnedVsm` 安装全部无法通过 `DefaultWorldLoader` 在任意导入的 `.glb`/`.json` 场景中直接使用。 |
| **3** | **材质着色器 ABI 碎片化，引发着色器变体爆炸与 VSM 全票否决降级（最大痛点）** | [material.rs](../../src/render/material.rs#L7-L99) · [shadows/interface.rs](../../src/render/lighting/shadows/interface.rs#L17-L37) | 不同材质硬编码各自的 Binding 8..15 布局，迫使维护 `pbr`/`pbr_scene`/`mixed_material`、`vegetation_*`、`character`/`character_gi` 等大量重复着色器变体。更严重的是，`scene_consumes_shadow_mask` 采取“一票否决”：场景中只要出现**任意一个**未声明 `ShadowMask` 的自定义材质（如 `citadel` 的 GI 材质/瀑布、`mistwood` 的河流/角色），整帧 VSM 就退回着色后 `resolve`，错误地把 GI、IBL 和自发光一起压暗。 |
| **4** | **`ShadowMaskSlot` 单写者限制，多个阴影算法无法在着色前共存合并** | [pipeline.rs](../../src/render/pipeline.rs#L328-L336) | 循环 `if g.blackboard.get::<ShadowMaskSlot>().is_none()` 导致只有第一个 `ShadowAlgorithm` 能写入 `ShadowMaskSlot`，其余阴影被迫退回着色后 `apply`。因此同一场景无法在着色前合并 `RegionalVsm`（远景静态地形/树冠）与 `SkinnedVsm`（近景高精度动态角色）。 |
| **5** | **`LightStack` / `Producer` 与 `PipelineModules` 仍双轨并存，4 个光追/GI 槽仍隐式共享 `lab.restir` 配置** | [lighting.rs](../../src/render/lighting.rs#L106-L254) · [restir.rs](../../src/render/lighting/restir.rs#L424-L620) | `LightStack` 仍持有 `Vec<Layer>` + `Producer` 负责懒加载（`prepare_feature`）、`Restir` 刚体软件 BVH 缓存与 65k 基准灯库；同时 `SceneRayAccel`、`SceneDirectLighting`、`SceneDenoiser`、`SceneDiffuseGi` 仍共同读取 `lab.restir` 与 `lab.composition["restir"]`，尚未拆分为彼此独立配置与独立开关的一等模块。 |
| **6** | **显示覆盖层（Overlay）未纳入 `PipelineModules`，仍依赖函数指针与静态常量** | [composition.rs](../../src/render/pipeline/composition.rs#L250-L265) · [experiments/mod.rs](../../src/experiments/mod.rs#L97-L115) · [pipeline.rs](../../src/render/pipeline.rs#L441-L465) | `Cartoon::overlay` 挂在 `layers.display: Vec<fn(...)>`，调试覆盖层挂在 `RenderHooks::overlays` + `VISIBILITY_OVERLAYS` 常量，选中轮廓硬编码在 `pipeline.rs`；无法通过 `PipelineModules` 统一枚举、预热、排序或外部替换显示阶段覆盖层。 |
| **7** | **缺乏声明式 `RenderProfile`、集中式硬件能力协商与跨模块冲突仲裁** | [transition.rs](../../src/engine/transition.rs#L121-L128) · [experiments/assembly.rs](../../src/experiments/assembly.rs#L99-L112) · [restir.rs](../../src/render/lighting/restir.rs) | 渲染配置散落在十余个命名空间各异的组件中；`RayCapabilities` / NGX 检查分散在多处，缺少统一“请求配置 → 硬件降级链 → `ResolvedProfile` 诊断报告”的决策点；跨模块冲突（如 `IBL (sky: true)` 与 `AerialPerspectiveEffect` 天空覆写、开启 ReSTIR 后区域视锥裁剪策略等）缺乏显式仲裁规则。 |
| **8** | **拓扑级运行时热切仍需同步克隆整棵 `World`，参数级与拓扑级热切割裂** | [experiments/composition.rs](../../src/experiments/composition.rs#L108-L150) | 只有 `lab.restir`/`lab.ibl` 能走 `prepare_feature` + `color_revision` 零重建热切；增删几何路由、材质程序、阴影或特效时，主线程必须深克隆 `World` 并同步执行 `SceneConfiguration::for_engine` 重编管线，尚未复用 `engine/transition.rs` 的后台异步编译与帧边界原子替换，也缺少统一的控制台 `render feature` / `render profile` 命令。 |
| **9** | **多视图（Multi-View `ViewId`）共用唯一 `Technique`，无法按视图定制渲染管线** | [engine.rs](../../src/engine.rs) · [pipeline.rs](../../src/render/pipeline.rs) | 底层 RDG/RHI 已完整支持任意 N 视图 `ViewId` 独立跨帧历史，但 `Engine` 仅持有单一 `Arc<dyn Technique>`，无法让主视口运行完整 ReSTIR + GI-1.2 + TAA 而让副视口（小地图 / 反射 / 画中画）运行轻量化 Direct + VSM 管线。 |
| **10** | **`FrameBlackboard` 缺乏装配期读写契约验证，跨帧历史键缺少强制命名空间隔离** | [modules.rs](../../src/render/pipeline/modules.rs#L69-L114) | 黑板槽位（如 `RiverReflectorsSlot`、`ShadowMaskSlot`）仅在逐帧 `build()` 时读写，装配期无法提前校验“缺少生产者”或“重复覆盖写”；同时自定义算法调用 `g.history_buffer` / `ClusterCache` 时由各模块手工拼接键名，接口层尚未强制按 `hash(feature_id, buffer_name, view_id)` 隔离以杜绝跨特性碰撞。 |

---

## 四、已打通 vs 待推进速查

| 能力维度 | 当前状态 | 对应后续阶段 |
| --- | --- | --- |
| `PipelineModules` 全部 12 槽位驱动生产 RDG 建图与外部覆写 | ✅ **已完成**（2026-12-08，含无 `LightStack` 独立 GI-1.2） | Phase 1 核心已完成 |
| 多 `GeometryContributor` + 多 `ShadowMask` 合并 + `OverlayAlgorithm` 槽位 | ⏳ **未改**（问题 1、4、6） | [模块化架构方案 Phase 1 后续](modular-rendering-architecture.md#5-分阶段零破坏演进路线) |
| 统一 `RenderFeatureRegistry`、核心化 `cartoon`/`effects`/`vegetation`/`SkinnedVsm`、打通 `DefaultWorldLoader` | ⏳ **未改**（问题 2、5） | [Phase 2](modular-rendering-architecture.md#5-分阶段零破坏演进路线) |
| 统一着色器光照 ABI v2（`lighting_abi.slang` 固定 Binding 8..15）消除变体爆炸与 VSM 退化 | ⏳ **未改**（问题 3） | [Phase 3](modular-rendering-architecture.md#5-分阶段零破坏演进路线) |
| 声明式 `RenderProfile`、`CapabilityNegotiator`、异步拓扑热切、多视图独立 Profile、黑板与历史键契约加固 | ⏳ **未改**（问题 7、8、9、10） | [Phase 4](modular-rendering-architecture.md#5-分阶段零破坏演进路线) |
