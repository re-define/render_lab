# Render Lab 渲染技术盘点、模块化现状评估与统一插拔架构设计方案

本文基于当前代码库（提交 `822c590`）完成三项工作：
1. **全景盘点** Render Lab 已经实现的全部渲染技术及其源码落点；
2. **现状诊断** 当前哪些技术已经模块化、哪些实存卡点仍阻碍“任意渲染技术即插即用到所有场景”；
3. **架构设计与引擎交互方案** 提出基于 `RenderFeature` + `RenderProfile` + `PipelineComposer` + 统一着色器 `FrameLightingBlock` 的模块化渲染方案，并逐层说明它与现有 `scene` / `config` / `engine` / `render` / `rdg` / `rhi` / `console` / `ui` / `experiments` 模块的精确交互协议与分阶段零破坏演进路线。

---

## 1. 当前引擎已实现的渲染技术全景

截至当前版本，引擎已在纯 Rust 2024 + Vulkan 1.4 + 168 份 Slang 着色器（159 个 SPIR-V 目标，ABI v2 将材质解析目标由 23 个收敛至 12 个）上实现了 **8 大领域、28 项具体渲染技术**：

| 领域 | 已实现渲染技术 | 源码落点 | 当前适用场景 |
| --- | --- | --- | --- |
| **1. 可见性与几何前端** | 64 位统一 Visibility Buffer（`RG32UI` + `D32_SFLOAT` Reverse-Z）与统一表面重建（`surfaceTriangle`） | [visibility.rs](../../src/render/visibility.rs) · [surface.slang](../../shaders/materials/surface.slang) | 全场景 |
| | Mesh Shader 普通几何与按批次连续池化 GPU 线性混合蒙皮 + 屏幕像素级 `SkinnedLod` | [geometry.rs](../../src/render/geometry.rs) · [skin.rs](../../src/render/geometry/skin.rs) · [skinned_lod.rs](../../src/render/geometry/skinned_lod.rs) | 全场景 |
| | Cluster LOD 虚拟几何（类 Nanite DAG + 64 KiB 虚拟细页池 + GPU 优先级反馈流送） | [clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs) · [paging.rs](../../src/render/geometry/clusters/paging.rs) | 全部 4 大场景 + `--experiment clusters` |
| | 两阶段 Hi-Z 遮挡剔除（历史 Hi-Z 首轮 + 中间 Hi-Z 补绘 + 浮动原点 `hiz_shift` 偏移补偿） | [occlusion.slang](../../shaders/geometry/occlusion.slang) · [hiz.slang](../../shaders/geometry/hiz.slang) | Cluster LOD 场景 |
| | `4×4×4` 稀疏体素砖混合植被 + GPU 骨骼风动 + 256 对数深度桶 Compute DDA / 硬件 Mesh 双路径光栅 | [bricks.rs](../../src/render/geometry/clusters/gpu/bricks.rs) · [plant.rs](../../src/render/geometry/clusters/plant.rs) | 全部 4 大场景 |
| | 大世界区域代理展开 + `REGIONAL_HLOD` 远景剪影（抖动交接）+ 屏幕可见区域像素计数（`COUNTED_REGION_TAGS`） | [regions.rs](../../src/render/geometry/clusters/gpu/regions.rs) · [count_visible.rs](../../src/render/geometry/clusters/count_visible.rs) | `highlands` / `windward-reach` / `mistwood` / `citadel` |
| | 全几何类型统一表面运动向量（刚体、蒙皮、风动植被、程序流体） | [visibility/motion.rs](../../src/render/visibility/motion.rs) · [surface_motion.slang](../../shaders/geometry/surface_motion.slang) | 开启 TAA / ReSTIR / GI 时 |
| **2. 加速结构与硬件光追** | 三后端统一光线场景（Hardware RT Pipeline / Inline Ray Query / GPU 软件重拟合 BVH） | [accel/interface.rs](../../src/render/accel/interface.rs) · [scene_ray_query.slang](../../shaders/lighting/accel/scene_ray_query.slang) | 开启 ReSTIR / 光追检查时 |
| | 原生 5 操作 `VK_NV_cluster_acceleration_structure`（CLAS、模板、实例化、Multi-CBLAS、`MOVE_OBJECTS`）+ `VK_NV_partitioned_acceleration_structure` PTLAS | [rhi/clusters.rs](../../src/rhi/clusters.rs) · [accel/templates.rs](../../src/render/accel/templates.rs) | `citadel`（支持设备自动启用） |
| | 阴影簇持久化显式 `TriangleClusterTemplates` + 全帧率风动 `INSTANTIATE_TRIANGLE_CLUSTER` + 8 路显式 CLAS 缓存池 + 双池 CBLAS + 64 档预算准入 | [mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) · [mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) | `citadel` |
| **3. 阴影系统** | 接收面驱动 5 级 × 8×8 虚拟阴影图（VSM），支持 `VsmAnchor` 浮动原点零脏页复用与跨级连续淡出滤波 | [shadows.rs](../../src/render/lighting/shadows.rs) · [vsm_sample.slang](../../shaders/lighting/shadows/vsm_sample.slang) | 全部 4 大场景 |
| | 区域静态/代理轮廓 VSM（`RegionalVsmShadowAlgorithm`，自动简化轮廓 + `6×5×6` 体素树冠包络） | [shadows/regional.rs](../../src/render/lighting/shadows/regional.rs) | `highlands` / `windward-reach` / `mistwood` |
| | 动态蒙皮角色 VSM（`SkinnedVsmShadowAlgorithm`，按需 `SkinnedJobs` + 世界高度带） | [shadows/skinned.rs](../../src/render/lighting/shadows/skinned.rs) | `citadel` |
| | VSM 着色前多掩码合成 `ShadowMaskSlot`（`shadow_mask_combine.comp` 按 `min()` 合并，无一票否决降级） | [shadows/interface.rs](../../src/render/lighting/shadows/interface.rs) · [shadow_mask_combine.slang](../../shaders/lighting/shadows/shadow_mask_combine.slang) | 全场景（含 `citadel` / `mistwood` / `highlands` / `windward-reach` 全部着色前） |
| | 光追软阴影（方向光太阳盘角半径采样 + 点光源遮挡射线） | [restir_visibility.slang](../../shaders/lighting/restir/restir_visibility.slang) | `citadel` |
| **4. 光照、GI 与降噪** | 稳定实体 ID 64 字节 GPU 场景灯表（平行光 + 点/球形光源 + 聚光灯 + 矩形/圆形/管状面光源 + 半球天光，解析面积分 + ReSTIR/GI 蒙特卡洛软影） | [scene/light.rs](../../src/scene/light.rs) · [lights.rs](../../src/render/lights.rs) · [scene_lights.slang](../../shaders/common/scene_lights.slang) | 全场景 |
| | ReSTIR DI（时域重投影 + RIS 候选 + 空间复用 + 可见性追踪） | [restir.rs](../../src/render/lighting/restir.rs) · [restir/graph.rs](../../src/render/lighting/restir/graph.rs) | `citadel` |
| | 独立时空降噪模块：原生 Slang NVIDIA NRD ReLAX（Direct 漫反射+高光 + GI-1.2 间接漫反射 5 阶段 Ping-Pong 双历史降噪）、SVGF 2.0 与纯空域 À-trous | [denoise.rs](../../src/render/denoise.rs) · [denoise/relax.rs](../../src/render/denoise/relax.rs) | `citadel` / `solstice` |
| | GI-1.2 多反弹漫反射全局光（8×8 屏幕探针 × 8 路径 + 屏幕空间预追踪 + 世界辐射哈希缓存延迟二次反弹） | [diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs) | `citadel` |
| | Studio HDR IBL（漫反射辐照度、GGX 预过滤、BRDF LUT 与可选天空背景） | [ibl.rs](../../src/render/lighting/ibl.rs) | `citadel` / `mistwood` |
| **5. 材质、虚拟纹理与透明** | Visibility-Buffer 分箱着色（`groupshared` 局部直方图 + `ComputeDisjointWrite` 并发写 + 零使用 Bin 跳过） | [material/shading.rs](../../src/render/material/shading.rs) | 全场景 |
| | 统一 ABI v2 着色模型：PBR（含 SurfacePalette 与叶漫反射透射）、Toon、GI 植被/石材/林地、角色面部 SDF 赛璐璐 | [material.rs](../../src/render/material.rs) · [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) · [features/vegetation.rs](../../src/render/features/vegetation.rs) · [features/cartoon.rs](../../src/render/features/cartoon.rs) | 全场景核心 `RenderFeatureRegistry` 自动注册 |
| | 64 KiB 虚拟纹理分页流送（常驻尾级 Mip + GPU UV 足迹反馈） | [material/streamed.rs](../../src/render/material/streamed.rs) | 任意带虚拟纹理资产的场景 |
| | `AlphaMode::Mask` 丢弃与 `AlphaMode::Blend` 16×16 瓦片深度排序线性 HDR 透明合成 | [pipeline/transparency.rs](../../src/render/pipeline/transparency.rs) | 全场景 |
| **6. 特效、粒子、描边与大气** | 4-Pass GPU Compute 粒子系统（模拟/3D Curl 噪声/深度碰撞、PCG 发射、16×16 分块双调排序、软深度 HDR 合成、浮动原点平移） | [particles.rs](../../src/render/particles.rs) | 核心已挂接，但 4 大场景尚未投放发射器 |
| | 程序 GPU 流体曲面（阶梯瀑布粒子积分、弯曲河道平流与历史回溯、河面屏幕空间岸景反射） | [features/effects.rs](../../src/render/features/effects.rs) · [water.rs](../../src/render/features/effects/water.rs) · [river.rs](../../src/render/features/effects/river.rs) | 核心 `SurfaceEffectsFeature`（全场景可用，`citadel` 瀑布 / `mistwood` 河流+反射） |
| | 4 模式描边与选中轮廓（`edges`、`hull` 外扩、`quad` 轮廓边四边形、`image` 屏幕空间） | [outline.rs](../../src/render/outline.rs) · [features/cartoon.rs](../../src/render/features/cartoon.rs) | 核心 `CartoonFeature` 与选中轮廓均全场景可用 |
| | 程序大气天空与距离雾（`vegetation_sky.comp`：`Meadow`/`River`/`Citadel` 三种预设 + `DistanceHaze`） | [clusters/plant.rs](../../src/render/geometry/clusters/plant.rs) · [vegetation_sky.slang](../../shaders/lighting/ibl/vegetation_sky.slang) | 全部 4 大场景 |
| **7. 时域重建与显示** | Ping-Pong 双历史 TAA（零全屏拷贝、按 `ViewId` 隔离）与 NVIDIA NGX DLSS / DLAA（直出图像零拷贝） | [post/taa.rs](../../src/render/post/taa.rs) · [post/ngx.rs](../../src/render/post/ngx.rs) | `citadel` / `highlands` / `mistwood` 默认 TAA；全场景可热切 |
| | ACES Filmic 色调映射 + sRGB 编码 + 调试视图（运动向量/重投影/簇与体素路径/光追检查视图） | [post/tone_map.rs](../../src/render/post/tone_map.rs) · [accel.rs](../../src/render/accel.rs) | 全场景 |
| **8. RDG & RHI 执行基座** | 裁剪后 16 槽 LRU `FrameTemplate`、`AccessMask(u64)`、真 3 硬件队列族、跨帧槽瞬态堆别名、N 视图 `ViewId` 历史 | [rdg/](../../src/rdg.rs) · [rhi/](../../src/rhi/mod.rs) | 全引擎底层 |

---

## 2. 现状评估：现在能否模块化并复用到所有场景？

**结论：截至 2026-12-08，Phase 1、Phase 2 与 Phase 3 已全部落地收口——12 槽单轨 `PipelineModules`、多 `GeometryContributor`、多 `ShadowMaskSlot` 合成、独立 `engine.lighting.*` 配置、核心 `RenderFeatureRegistry`（含 5 项原实验渲染技术核心化）与统一材质着色器光照 ABI v2 均已在全引擎生效，剩余 Phase 4（声明式 `RenderProfile`、集中式硬件协商、`OverlayAlgorithm`、异步拓扑热切与多视图独立 Profile）待后续推进。**

### 2.1 已经具备的良好基础（无需推倒重来）
1. **顶层依赖严格无环（18/18 DAG，0 环）**：`rdg` 零上行依赖，`rhi` 仅依赖 `config`/`rdg`/`streaming`，`render` 对 `engine` 与 `experiments` 零反向依赖。
2. **单轨 12 槽 `PipelineModules` 与 `FrameBlackboard` 全接线**：[render/pipeline/modules.rs](../../src/render/pipeline/modules.rs) 与 [render/geometry/interface.rs](../../src/render/geometry/interface.rs) 已统一驱动多 `GeometryContributor`、多 `ShadowMaskSlot`（`min()` 合并）、独立 5 槽光照 DAG 与全 12 类 `RenderModuleKind`，彻底清除 `LightStack` / `Producer` 私有双轨。
3. **核心 `RenderFeatureRegistry` 与统一着色器 ABI v2 已落地**：[render/features.rs](../../src/render/features.rs) 收拢 `ClusterLod`、`RegionalVsm`、`SkinnedVsm`、`Vegetation`（含 `WindSystem` 与 `AerialPerspectiveEffect`）、`SurfaceEffects`（瀑布/河流/反射）与 `Cartoon`（角色 SDF 与描边），[DefaultWorldLoader](../../src/engine/transition.rs) 与实验加载器共用同一注册表；全部 12 份材质解析着色器共享 [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 固定 Binding `0..14` + 8 B Push `[bin, flags]`，消除变体爆炸与 VSM 着色后降级。

### 2.2 既有 7 个卡点解决进度与剩余项

> 详细拆解当前引擎实现场景自定义技术的完整路径、已解决的前 5 项核心痛点与剩余 5 项待演进问题，见专项文档[场景自定义渲染技术实现机制与接口现存问题](scene-custom-techniques.md)。

1. **~~`PipelineModules` 6 个槽位未驱动执行、单槽 `geometry` 与 `LightStack` 双轨~~（✅ 已落地收口，2026-12-08）**
   - `geometry` 升级为 `Vec<Arc<dyn GeometryContributor>>`（消除单槽 `ComposedGeometry`）；`accel`、`direct_lighting`、`denoiser`、`global_illumination` 拆分独立一等组件 `engine.lighting.{accel,direct,denoiser,gi}`（向后兼容 `lab.restir`）；删除 `Producer`/`Layer`/`Registration` 与 `SceneRenderer::lights`；支持多 Pre-shade 阴影掩码通过 `shadow_mask_combine.comp` 按 `min()` 合并至 `ShadowMaskSlot`。
2. **~~双加载器割裂，5 项实用渲染技术仍困在 `src/experiments/`~~（✅ 已落地收口，2026-12-08）**
   - 新增 [src/render/features.rs](../../src/render/features.rs)（`RenderFeature` / `RenderFeatureRegistry::builtin()`），将 `cartoon`、`effects`（瀑布/河流/反射）、`vegetation`（材质 + `WindSystem` + `AerialPerspectiveEffect`）与声明式 `engine.vsm.skinned` 全部迁入核心并在 `DefaultWorldLoader` 与 `SnapshotRegistry::default()` 自动生效。
3. **~~材质着色器 ABI 割裂导致阴影与光照组合爆炸~~（✅ 已落地收口，2026-12-08）**
   - 落地 [shaders/materials/lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 固定 Binding `0..14` + 8 B Push Constant `[materialBin, lightingFlags]` 与逐通道独立中性哑缓冲，将材质解析目标由 23 个收敛至 12 个并彻底删除 `scene_consumes_shadow_mask` 一票否决降级逻辑，全部 4 大场景稳定走着色前 `ShadowMaskSlot`。
4. **缺乏声明式 `RenderProfile` 与跨模块冲突仲裁（⏳ Phase 4 待推进）**
   - 渲染配置仍分散在多个组件里（`engine.lighting.*`、`engine.clusters.*`、`engine.vsm.*`、`engine.post_mode`、`lab.*`），缺少集中式 Profile 模板与跨模块冲突仲裁（如 `IBL (sky: true)` 与 `AerialPerspectiveEffect` 天空背景覆写）。
5. **硬件能力协商分散，降级策略不透明（⏳ Phase 4 待推进）**
   - `RayCapabilities` 校验散落在 `restir.rs`、`features.rs`、`clusters/gpu.rs` 与 `transition.rs`（DLSS 回退 TAA）中，缺少统一的“请求能力 → 硬件协商 → `ResolvedProfile` 诊断报告”决策点。
6. **拓扑级热切换路径未异步化，显示覆盖层未槽位化（⏳ Phase 4 待推进）**
   - 光照 6 槽（`ibl`/`restir`/`direct`/`denoiser`/`gi`/`accel`）已支持 `PipelineModules::prepare_feature` + `color_revision` 零重建热切；但增删几何/阴影/特效仍需克隆 `World` 同步重配，且显示覆盖层（`DisplayLayers` / `RenderHooks::overlays`）尚未统一为 `OverlayAlgorithm` 槽位。
7. **多视图（Multi-View `ViewId`）无法独立定制渲染管线（⏳ Phase 4 待推进）**
   - 引擎底层已经支持任意 N 视图 `ViewId` 独立历史，但所有视图共用 `Engine::technique`，无法让主视图跑完整 ReSTIR+GI+TAA 而让副视图（小地图/画中画/反射视图）只跑轻量化 Direct+VSM。

---

## 3. 统一模块化渲染架构设计方案

设计目标：**“核心资产与玩法零耦合、渲染技术即插即用、场景声明式装配、着色器 ABI 统一、支持多视图与运行时安全热切，并严格保持现有 18 模块零环 DAG。”**

### 3.1 总体架构分层

```mermaid
flowchart TD
    subgraph L_AUTH["1. 声明与资产层（scene / config / presets）"]
        W["World + Entities + WorldAssets\n仅存场景数据与可选 engine.render_profile"]
        PF["RenderProfile 预设库\nconfig/profiles/*.json（ForwardLite / OpenWorldVsm / FlagshipRt）"]
    end

    subgraph L_COMP["2. 模块注册与装配层（render::features + render::composer）"]
        REG["RenderFeatureRegistry\n自包含注册全部核心与扩展 RenderFeature"]
        NEG["CapabilityNegotiator\n按 rhi::RayCapabilities + NGX + 场景内容自动协商降级"]
        CMP["PipelineComposer\n输出 UnifiedTechnique（完整 12 槽 PipelineModules）\n+ 聚合 SnapshotRegistry + MaterialPrograms + SimulationHooks"]
    end

    subgraph L_EXEC["3. 统一帧编排与着色器契约（render::pipeline + shaders/materials/lighting_abi.slang）"]
        BB["FrameBlackboard\n类型安全 RDG Resource 总线"]
        GEO["GeometryContributors（并行/有序提交）\nOrdinary / Skinned / ClusterLod / Fluid / Custom"]
        LIG["LightingDag（按 Signal 拓扑执行）\nAccel → PreShade Shadows → Direct / GI / Denoiser / Env"]
        MAT["统一 MaterialBin + FrameLightingBlock（ABI v2）\n任意材质无缝消费 VSM ShadowMask / ReSTIR / GI / IBL / SceneLights"]
        POST["SceneEffects → Particles → Transparency → PostProcess → ToneMap → Overlays"]
    end

    subgraph L_LOW["4. 引擎宿主与底层执行（engine / rdg / rhi / ui / console）"]
        ENG["Engine & WorldLoader\n后台异步编排、双级热切（参数级/拓扑级）、按 ViewId 选 Profile"]
        RDG["rdg::FrameGraph & 16 槽 LRU FrameTemplate\n自动推导 AccessMask 屏障、跨帧历史与死 pass 裁剪"]
        RHI["rhi::RhiBackend（Vulkan 1.4 真 3 队列）\nPipelineLibrary 增量预热、按 ViewId^FeatureId 隔离历史与 ClusterCache"]
    end

    W --> CMP
    PF --> CMP
    REG --> CMP
    NEG --> CMP
    CMP --> ENG
    ENG --> GEO
    GEO --> BB
    BB --> LIG
    LIG --> MAT
    MAT --> POST
    POST --> RDG
    RDG --> RHI
```

---

### 3.2 核心抽象一：`RenderFeature`（自包含渲染技术单元）

取代当前散落在 `experiments/assembly.rs::MODULES`、`LIGHT_REGISTRY`、`GeometryModules::from_world_core` 中的多套手工注册表，为每项渲染技术定义唯一自包含插件接口（现已落地于 [src/render/features.rs](../../src/render/features.rs)，以下为含 Phase 4 `FeatureDescriptor` / `RenderProfile` 演进目标的完整形态）：

```rust
/// 渲染技术能力需求与冲突声明
pub struct FeatureDescriptor {
    pub id: &'static str,                      // 如 "render.shadow.regional_vsm"
    pub label: &'static str,
    pub kind: RenderModuleKind,                // 对应 12 类模块 + Overlay
    pub requires: &'static [&'static str],     // 硬依赖（如 GI-1.2 依赖 "render.accel"）
    pub conflicts_with: &'static [&'static str], // 互斥项（如同时声明两个主大气天空）
    pub required_caps: DeviceCapabilityMask,   // 硬件需求位图（RT Pipeline / Inline / CLAS / NGX）
    pub fallback_id: Option<&'static str>,     // 硬件不满足时的自动降级特性 ID
    pub owned_components: &'static [&'static str], // 触发自动激活的 World 组件键
}

/// 所有渲染技术的统一插拔契约
pub trait RenderFeature: Send + Sync {
    fn descriptor(&self) -> FeatureDescriptor;

    /// 1. 声明需要向 SceneExtractor 注册的快照提取组件（替代 experiments::snapshot_registry）
    fn snapshot_components(&self) -> Vec<SnapshotComponent> { vec![] }

    /// 2. 声明需要向 World 注册的还原/水化/原点平移钩子
    fn hydrate_world(&self, _world: &mut World) -> Result<()> { Ok(()) }

    /// 3. 声明伴随渲染技术的模拟时钟系统（如 WindSystem、FluidClock），零依赖 experiments
    fn install_simulation(&self, _world: &World, _schedule: &mut Schedule) -> Result<()> { Ok(()) }

    /// 4. 注册该技术提供的材质着色程序（统一遵循 lighting_abi.slang v2）
    fn register_materials(&self, _world: &World, _programs: &mut MaterialPrograms) -> Result<()> { Ok(()) }

    /// 5. 将具体算法实例安装到 PipelineModules（含几何、光追、阴影、光照、特效、后处理、覆盖层）
    fn install_pipeline(
        &self,
        world: &World,
        profile: &ResolvedProfile,
        ctx: &ComposerContext<'_>,
        modules: &mut PipelineModules,
    ) -> Result<()>;

    /// 6. 可选：运行时热切参数时计算 color_revision（变更即重置 TAA/SVGF 历史，否则保持）
    fn color_revision(&self, _scene: &RenderScene) -> u64 { 0 }
}
```

**直接收益**：将目前困在 `experiments/` 的 5 项通用渲染技术平滑扶正为内置 `RenderFeature`（放入 `src/render/features/`）：
- `render.geometry.cluster_lod`（含风动 `WindSystem` 与 `4×4×4` 稀疏体素砖）
- `render.geometry.fluid_surface`（瀑布粒子曲面 + 弯曲河道平流 + `RiverReflectionsEffect`）
- `render.material.vegetation`（草地、树皮、双面透射树叶着色器）
- `render.material.cartoon_sdf`（赛璐璐着色 + 面部 SDF 生成 + 4 模式描边）
- `render.shadow.regional_vsm` & `render.shadow.skinned_vsm`（均支持多阴影掩码合并）
- `render.accel.mega_geometry` / `render.lighting.restir_di` / `render.lighting.gi12` / `render.lighting.svgf` / `render.lighting.ibl` / `render.particles.gpu_compute` / `render.effect.atmosphere` / `render.post.{taa,dlss,aces}`

---

### 3.3 核心抽象二：声明式 `RenderProfile` 与能力协商器（`CapabilityNegotiator`）

任何场景只需在 `World` 根实体挂接一个标准组件 `engine.render_profile`（或从 `config/profiles/*.json` 继承覆写），即可一键复用任意渲染技术组合：

```json
{
  "base": "open_world_vsm",
  "geometry": { "cluster_lod": true, "pixel_error": 0.35, "foliage_voxels": true, "fluid_surfaces": true },
  "lighting": {
    "direct": { "mode": "restir_di", "candidates": 6 },
    "gi": { "mode": "gi12_multi" },
    "denoiser": "svgf",
    "environment": { "mode": "studio_ibl", "exposure": -0.35, "yaw": 26.0, "sky": false }
  },
  "shadows": {
    "ray_shadows": "auto_mega_geometry",
    "vsm": [{ "kind": "skinned", "base_metres": 1.4, "height_range": [-3.0, 18.0] }]
  },
  "effects": { "atmosphere": { "preset": "citadel" }, "river_reflections": false, "particles": true },
  "post": { "antialiasing": "taa", "tone_map": "aces", "outlines": "selection_only" }
}
```

**内置标准 Profile 模板（可直接套用到任意导入的 `.glb` 或新场景）**：
- `minimal_forward`：普通网格 + 直接光 PBR + ACES（适合资产预览、单元测试、副视图小地图）。
- `open_world_vsm`：Cluster LOD + 体素植被 + 区域太阳 VSM（Pre-shade）+ 山/海雾 + TAA（`highlands` / `windward-reach` 只需微调参数）。
- `forest_ibl_river`：`open_world_vsm` + Studio HDR IBL + 河道流体与岸景反射（`mistwood` 零自定义装配代码）。
- `flagship_rt_mega`：Cluster LOD + 原生 5 操作 Mega Geometry + ReSTIR DI + SVGF + GI-1.2 + IBL + Skinned VSM + TAA（`citadel` 或任何想开启全链路光追的场景）。

**`CapabilityNegotiator` 自动协商与降级链**：
1. 收集 `World` 中实体实际拥有的资产与组件（例如无蒙皮实例时自动静默剪枝 `SkinnedVsm` 准备；无流体实体时不派发河面反射）。
2. 根据 `rhi::RayCapabilities` 与 NGX 状态沿 `FeatureDescriptor::fallback_id` 自动降级：
   - `MegaGeometry`（缺 `VK_NV_cluster_acceleration_structure`）→ `HardwareRayPipeline`（缺管线）→ `InlineRayQuery`（缺内联）→ `SoftwareBvh`。
   - `Dlss` / `Dlaa`（无 NGX）→ `Taa`。
3. 生成不可变 `ResolvedProfile`（同时记录“请求配置、最终生效特性列表、降级原因”），暴露给 UI 检查器与控制台 `render inspect`。

---

### 3.4 核心抽象三：补全 `PipelineModules` 12 槽全接线与统一 `LightingDag`

彻底消除当前 `SceneRenderer` / `LightStack` 绕过 `PipelineModules` 的分裂：

1. **统一几何贡献接口（`GeometryContributor`）**：
   - 将 `PipelineModules::geometry` 从单个 `Option<Arc<dyn GeometryAlgorithm>>` 升级为 `Vec<Arc<dyn GeometryContributor>>`（带 `priority` 与可选 `claims_instance(&Snapshot, &RenderInstance) -> bool` 路由声明）。
   - `ClusterLod`、`OrdinaryMesh + Skinned`、`FluidSurface`、`CartoonSdf` 全部作为平等的 `GeometryContributor` 注册；[SceneRenderer](../../src/render/pipeline/composition.rs#L246) 不再单独硬编码 `cluster` / `ordinary` / `routes` 字段。
   - 每个贡献者在 `prepare_hints(&mut FrameGraph, &Snapshot)` 中声明自身是否需要 `request_ray_proxies`、`skinned_shadow_views` 或关闭 CPU 视锥裁剪（如 Mega Geometry 需保留屏外阴影体），消除散落的硬编码判断。
2. **统一 `LightingDag` 消费 `PipelineModules` 的全部 5 个光照槽位**：
   - `LightStack` 不再自己维护 `Restir`/`Ibl` 私有列表，而是直接读取 `PipelineModules::{accel, direct_lighting, global_illumination, denoiser, environment}`：
     - `SurfaceReconstruction` 独立出 ReSTIR，成为共享核心阶段（写入 `SurfaceViewSlot` 与 `Signal::Surfaces`），使任意未来光照模块（如独立 GI-1.2、屏幕空间 AO/反射）都能脱离 ReSTIR 独立运行！
     - `AccelAlgorithm` 通过 `PipelineModules::accel` 按 `RaySceneRequest` 统一产出 `RaySceneSlot` 存入 `FrameBlackboard`，供直接光阴影射线与 GI-1.2 共享，零重复建树。
     - `DirectLightAlgorithm`、`DenoiserAlgorithm`、`GlobalIlluminationAlgorithm`、`EnvironmentAlgorithm` 各自发布对应 `Signal`，由现有 `stages::order` 拓扑校验并串联进 RDG。
3. **多阴影掩码合成（`ShadowMaskComposer`）**：
   - 取消 `pipeline.rs:305` 只允许第一个 `ShadowAlgorithm` 写 `ShadowMaskSlot` 的限制：当场景同时启用多个太阳阴影源（例如 `RegionalVsm` 负责静态远景 + `SkinnedVsm` 负责近景高精度动态角色）时，后者以 `min(existing_mask, local_mask)` 合并到同一张 `ShadowMaskSlot` 缓冲，使两者首次能在同一场景共存！
4. **新增 `OverlayAlgorithm` 槽位**：
   - 将 `Cartoon::overlay`、`Selection outline`、以及调试覆盖层统一纳入 `PipelineModules::overlays: Vec<Arc<dyn OverlayAlgorithm>>`，取代 `SceneRenderer::layers.display` 函数指针数组与 `VISIBILITY_OVERLAYS` 全局常量。

---

### 3.5 核心抽象四：统一着色器光照 ABI（`lighting_abi.slang` v2）

解决“跨场景复用材质或开关光照/阴影时着色器变体爆炸与 VSM 回退着色后”的根因：

- **现状问题**：当前每个材质着色器声明不同的 binding 列表（`pbr.comp` 9 个、`mixed_material.comp` 15 个、`gi_foliage.comp` 11 个、`water_material.comp` 8 个），Rust 侧靠 `scene_consumes_shadow_mask` 扫描全部材质决定 VSM 走着色前还是着色后。
- **已落地的 ABI v2 方案**：在 [shaders/materials/lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 定义标准光照输入契约（Binding `8..14` 固定语义 + 8 字节 Push Constant `[materialBin, lightingFlags]` 位于 `offset 60..68`，由 `VisibilityBinMaterialShading` 统一绑定，每个未启用通道自动分配独立中性哑缓冲以满足 RDG 绑定唯一性校验）：

| Binding / Push | 资源类型 | 语义 | 未启用对应模块时的中性哑缓冲 |
| --- | --- | --- | --- |
| `0..7` | 现有可见性解析槽 | `visibilityImage`、`ShadeItem[]`、像素表、地址表、相机、图集、输出 HDR、`bins` | 同现行 ABI（100% 兼容） |
| `8` / `9` | `iblTable` / `iblControlsBuf` | Studio HDR IBL 查找表与曝光/旋转控制（144 B） | 独立 16 B / 144 B 零缓冲 |
| `10` / `11` | `directLight` / `restirConfigBuf` | ReSTIR + SVGF 直接漫反射信号（`Radiance[]`）与控制块（144 B） | 独立 16 B / 144 B 零缓冲 |
| `12` | `indirectLight` | GI-1.2 间接漫反射信号（`float4[]`） | 独立 16 B 零缓冲 |
| `13` | `sceneLightsRaw` | 场景光源数组（平行光 + 点光源） | 独立 16 B 空灯表（`count = 0`） |
| `14` | `shadowMask` | Pre-shade 合并后的逐像素 `[0, 1]` 太阳可见性掩码（`float[]`） | 独立 16 B 常量 `[1.0]` |
| Push `60..68` | `[uint materialBin, uint lightingFlags]` | 6 位整帧一致标志位（`SCENE_LIGHTS` / `SHADOW_MASK` / `DEFERRED_STACK` / `HAS_DIRECT` / `HAS_INDIRECT` / `HAS_ENV`） | 0 额外描述符槽，GPU Wave 100% Uniform 分支 |

- **封装统一辅助函数 `evaluateLighting(SurfaceEval surf, uint pixel)`**：
  - 任意材质（PBR、Toon、植被双面透射、角色面部 SDF、河流、瀑布）只需算出自己的 `albedo`、`normal`、`roughness`、`metallic`、`transmission`、`emissive`，再调用 `evaluateLighting(...)`（或按需选择只读其中若干项，如水体读 `IBL + SceneLights + ShadowMask`）。
  - **立刻带来的四大解放**：
    1. **VSM 100% 稳定走 Pre-shade `ShadowMaskSlot`**：`citadel` 与 `mistwood` 不再因为自定义材质回退 Post-shade，彻底消除阴影压暗 GI/IBL/自发光的物理失真。
    2. **着色器变体数量大幅收敛**：`pbr`/`pbr_scene`/`mixed_material` 合并为 1 份 `pbr.comp`；`toon`/`toon_scene`/`mixed_toon` 合并为 1 份 `toon.comp`；`vegetation_material`/`vegetation_scene`/`gi_foliage` 合并为 1 份 `foliage.comp`；`character`/`character_gi` 合并为 1 份 `character.comp`。
    3. **任意场景零成本混搭光照技术**：给 `highlands` 打开 `IBL` 或给 `mistwood` 打开 `ReSTIR + GI-1.2`，只需改 1 行 JSON Profile，**零着色器代码改动**。
    4. **零性能回退**：`FrameLightingHeader.flags` 为整帧统一标量，GPU Wave 内 100% 一致分支（Uniform Control Flow），未启用模块零访存开销；且 RDG 仍只为实际绑定的活跃特性调度前驱 Pass。

---

## 4. 新方案如何与现有引擎各层交互

下面逐层说明新模块化渲染方案如何**无侵入地挂入现有引擎架构**，以及每条数据流与控制流的精确交接点。

```mermaid
sequenceDiagram
    participant App as CLI / Presets / 外部场景
    participant Scene as scene::World
    participant Eng as engine::Engine & WorldLoader
    participant Comp as render::PipelineComposer
    participant Ext as render::SceneExtractor
    participant RDG as rdg::FrameGraph
    participant RHI as rhi::RhiBackend

    App->>Scene: 1. 构建 World + 写入 engine.render_profile（或加载旧存档）
    App->>Eng: 2. Engine::open / replace_world / open <target>
    Eng->>Comp: 3. 后台线程：PipelineComposer::compile(world, registry, ctx)
    Comp->>Scene: 3a. hydrate_world()（各 Feature 水化自身组件与原点钩子）
    Comp->>RHI: 3b. 读取 ctx.ray_caps → CapabilityNegotiator 协商降级
    Comp->>RHI: 3c. prewarm_shaders() → PipelineLibrary 并行预热 SPIR-V
    Comp-->>Eng: 3d. 返回 ConfiguredWorld（Technique + MaterialPrograms + SnapshotRegistry + Schedule）
    Eng->>Ext: 4. 主线程原子切换：安装 SnapshotRegistry / Technique / Schedule
    loop 每一帧 Engine::tick(dt, view_extents)
        Eng->>Scene: 5. 推进 Schedule（含 Feature 安装的风动/流体时钟）+ Residency
        Eng->>Ext: 6. 提取不可变 Snapshot（含各 Feature 的 SnapshotComponent）
        Ext->>Comp: 7. 构建线程按 ViewId 选用主/副视图 Technique::build(snapshot)
        Comp->>RDG: 8. 各 Feature 依次写入 FrameBlackboard 与 RDG Op/Resource
        RDG->>RDG: 9. 16 槽 LRU FrameTemplate 匹配 / 死 pass 裁剪 / AccessMask 屏障推导
        RDG->>RHI: 10. 提交 FrameSubmission（真 3 队列并行录制、历史按 FeatureId^ViewId 隔离）
    end
```

### 4.1 与 `scene`（L1 世界与资产层）的交互
- **保持零反向依赖**：`scene` 不引入任何 `render::features` 代码。
- **组件化数据契约**：在 `src/scene/keys.rs` 新增标准键 `RENDER_PROFILE = "engine.render_profile"`（及细分覆写键）。场景实体只声明纯数据组件（如 `PARTICLE_EMITTER`、`MaterialDefinition`、`PlantGeometry`、`FLUID_SURFACE`、`CARTOON_FACE_SDF`），由 `RenderFeature::hydrate_world` 在打开/还原世界时水化进 `TypedPool`。
- **兼容旧存档**：`PipelineComposer` 若检测到世界未设置 `engine.render_profile`，自动从既有 `lab.restir`、`lab.ibl`、`lab.vegetation`、`lab.cartoon`、`lab.surface-effects`、`engine.vsm.regional`、`engine.post_mode` 推导出等价的 `RenderProfile`，保证全部历史 JSON 存档与现有 4 大预设 100% 向后兼容。
- **浮动原点平移（`World::rebase_regions`）**：各特性只需通过 `Snapshot::region_origin`（已有字段）感知原点偏移（如粒子系统的 `rebase_shift`、Hi-Z 的 `hiz_shift`、VSM 的 `VsmAnchor`、风相位的 `origin_wind_phase`），无需在 `scene` 内部特判渲染模块。

### 4.2 与 `config` 和 `presets`（L0 / L4）的交互
- **新增 `config/profiles/`**：在 L0 `config` 层新增纯数据 `RenderProfileConfig` 加载器（内置 `include_str!` 兜底 + `RENDER_LAB_CONFIG_DIR` 外部覆盖），严格遵循 `#[serde(deny_unknown_fields)]` 与有限性校验。
- **`presets` 保持纯内容构造**：4 大实验场景（`citadel`、`highlands`、`windward-reach`、`mistwood`）不再需要编写 `MODULE` 渲染装配代码，仅在建场时设置对应的 `RenderProfile` 名称与场景参数覆写即可。

### 4.3 与 `engine`（L3 宿主、切图与多视图）的交互
1. **统一 `DefaultWorldLoader` 与 `ExperimentWorldLoader`**：
   - 在 `Engine` 上持有 `Arc<RenderFeatureRegistry>`（默认装载全部内置核心 `RenderFeature`）。
   - `DefaultWorldLoader::configure` 直接调用 `PipelineComposer::compile(world, &registry, ctx)`，使**任何通过 `Engine::open`、CLI `--scene model.glb` 或无头模式加载的场景**自动获得全部渲染技术支持；`ExperimentWorldLoader` 只需额外注册实验专有玩法模拟与预设列表。
2. **两级运行时热切换（零卡顿 / 零黑屏）**：
   - **参数级热切（快路径，0 重编译）**：修改已启用特性的标量参数（如风强、雾距、IBL 曝光、ReSTIR 候选数、VSM 预算、GI 模式开关），仅更新 `World` 组件数据并递增 `Feature::color_revision`（按需重置 TAA/SVGF 历史），当前 `Technique` 与 `PipelineModules` 指针保持不变，下一帧立即可见。
   - **拓扑级热切（后台异步路径）**：运行时通过控制台或 UI 启用/关闭某个未预装的 `RenderFeature`（例如在 `highlands` 中实时开启 `ReSTIR DI + GI-1.2` 或开启 `RiverReflections`），复用 `engine/transition.rs` 已有的后台 `TransitionContext` 在 worker 线程执行 `PipelineComposer::compile` + `PipelineLibrary::warm_shaders`，预热完成后在主线程帧边界原子替换 `engine.technique` 与 `engine.materials`，期间画面不阻塞、不掉帧。
3. **按 `ViewId` 定制副视图渲染配置**：
   - 扩展 `Engine` 的视图表，允许为副 `ViewId`（如小地图、监控摄像头、画中画）绑定可选 `ViewProfileOverride`（例如主视图 `ViewId(0)` 使用 `flagship_rt_mega`，副视图 `ViewId(1)` 使用 `minimal_forward`），共享同一份主线程提取的 `RenderScene`（`Arc` 零拷贝），各自按自己的 `Technique` 构建独立 `FrameGraph`。

### 4.4 与 `render::scene`（提取层与 `SnapshotRegistry`）的交互
- 消除当前 `experiments::snapshot_registry()` 的静态全局列表：`PipelineComposer` 自动遍历所有已注册（或当前激活）`RenderFeature::snapshot_components()` 构建 `SnapshotRegistry`，随 `ConfiguredWorld::apply` 安装到 `engine.extraction`（[transition.rs](../../src/engine/transition.rs#L55)）。
- 提取器 `SceneExtractor` 仍保持纯只读增量提取语义，不需要知道任何具体特性的存在。

### 4.5 与 `rdg`（L1 渲染依赖图）的交互
- **零 RDG 代码耦合**：RDG 继续保持对具体渲染算法的完全无知。
- **跨特性数据传递**：各特性仅通过 `FrameBlackboard` 交换逻辑 `Resource` 句柄（例如 `FluidSurfaceFeature` 发布 `RiverReflectorsSlot`，`RiverReflectionsFeature` 消费它；`AccelFeature` 发布 `RaySceneSlot`，`RestirDiFeature` 与 `Gi12Feature` 共同消费它）。
- **屏障、裁剪与缓存红利**：
  - 某个特性在某帧没有消费者（如 `ShadowMaskSlot` 未被启用、或副视图关闭了 GI），`rdg::liveness::cull` 自动裁剪无副作用的孤立 pass。
  - RDG 现有的 16 槽 LRU `FrameTemplate` 缓存按结构指纹索引，运行时在几种常见 Profile / 特性开关间切换时能够直接命中缓存模板，跳过全图重编译与 SPIR-V 校验。

### 4.6 与 `rhi`（L1 Vulkan 1.4 后端）的交互
- **硬件能力单点输入**：`rhi::RayCapabilities`（已有字段：`pipeline`、`inline`、`clusters`）+ `dlss_unavailable` 作为 `CapabilityNegotiator` 的唯一输入，不再由各渲染模块各自探查设备状态。
- **确定性跨帧历史隔离**：规范所有 `RenderFeature` 调用 `g.history_buffer` 与 `ClusterCache` 时必须使用 `hash(feature_id, buffer_name, view_id)` 作为键。当用户运行时关闭某特性后，对应历史缓冲停止被引用，由 RHI 现有 `HISTORY_GRACE_FRAMES` 宽限期机制自动回收显存，彻底杜绝显存泄漏与键碰撞。
- **管线增量预热**：`PipelineModules::prewarm_shaders` 聚合本帧配置所需全部 SPIR-V，交由 `rhi::PipelineLibrary::warm_shaders` 并行预热并异步落盘至 `PipelineCache`，避免热切特性时首帧编译卡顿。
- **真 3 队列自动并行**：特性声明的纯计算 pass（如 GPU 粒子模拟、GI-1.2 缓存清理、阴影分箱）由现有 RHI 队列调度器按 RDG 依赖自动分配至 Async Compute 队列，与图形队列重叠执行。

### 4.7 与 `console`、`ui` 和 `experiments` 的交互
- **统一控制台命令**（收拢至核心 [src/console.rs](../../src/console.rs)）：
  - `render profiles` — 列出内置与外部 `RenderProfile` 预设。
  - `render profile <name>` — 后台异步预热并原子切换当前场景的整套渲染配置。
  - `render feature <id> on|off` — 动态开关任意单个 `RenderFeature`（自动检查依赖与降级）。
  - `render inspect` — 打印当前视图实际激活的 12 槽模块清单、硬件降级记录与绑定开销。
- **GPUI 桌面检查器联动**：`SceneInspector` 读取 `ResolvedProfile` 与 `FrameBlackboard` 元数据，在检查器中提供“渲染特性开关”与“按 `RenderModuleKind` 分组 GPU 耗时汇总”（如一键对比开/关 GI-1.2、VSM、TAA、Mega Geometry 的毫秒级差值），且 `ui/` 继续保持对 `experiments` 零依赖。
- **`experiments/` 彻底瘦身**：实验模块逐步退回“场景搭建 + 玩法/演示脚本 + 专项验收测试”，不再承担渲染管线胶水职责。

---

## 5. 分阶段零破坏演进路线

为保证现有全部 CPU 测试（375+）、RTX 5070 硬件 GPU 回归测试（50+）和 Citadel/Highlands/Windward/Mistwood 性能基线在每一步都零回退，建议按 4 个独立可验证阶段落地：

| 阶段 | 核心改动 | 涉及文件 | 验收标准 |
| --- | --- | --- | --- |
| **Phase 1 · 补全 `PipelineModules` 12 槽单轨接线、多 `GeometryContributor` 与多阴影合并（✅ 已完成）** | ✅ 打通全部 12 槽单轨生产执行：升级多 `GeometryContributor` 列表（删除单槽 `ComposedGeometry`）、多 `ShadowMaskSlot` `min()` 合并（`shadow_mask_combine.comp`）、删除 `LightStack`/`Producer` 双轨与 `SceneRenderer::lights`、拆分独立 `engine.lighting.{accel,direct,denoiser,gi}` 并支持 6 层零重建热切与脱离 `lab.restir` 的独立 GI-1.2 | `render/geometry/interface.rs` · `render/pipeline/{modules,composition}.rs` · `render/pipeline.rs` · `render/accel/interface.rs` · `render/lighting.rs` · `render/lighting/{direct,denoise,diffuse_gi,ibl,restir,stages,shadows/interface}.rs` | ✅ 18/18 顶层零环 DAG；全量 CPU 与 RTX 5070 硬件 GPU 回归 100% 通过 |
| **Phase 2 · 渲染技术核心化与 `RenderFeatureRegistry`（✅ 已完成）** | ✅ 新增 `RenderFeature` Trait 与 `RenderFeatureRegistry::builtin()`；将 `cartoon`、`effects`（瀑布/河流/反射）、`vegetation`（材质 + `WindSystem` + `AerialPerspectiveEffect`）与声明式 `engine.vsm.skinned` 迁入 `src/render/features/`；`DefaultWorldLoader` 与实验加载器共享同一核心特性注册表与自动 `SnapshotRegistry` | `render/features.rs` · `render/features/{cartoon,effects,vegetation}.rs` · `render/lighting/shadows/skinned.rs` · `engine/transition.rs` · `experiments/assembly.rs` | ✅ 18/18 顶层 0 环；`DefaultWorldLoader` 脱离 `experiments/` 直接装配全部 5 项核心渲染特性与双 VSM 合并通过 |
| **Phase 3 · 统一着色器 ABI v2（`lighting_abi.slang`）（✅ 已完成）** | ✅ 落地固定 Binding `0..14` + 8 B Push `[materialBin, lightingFlags]` 与逐通道独立中性哑缓冲，将材质解析目标由 23 个收敛至 12 个，删除 `mixed_material.slang` / `indirect_diffuse.slang` 及 `scene_consumes_shadow_mask` 退化分支 | `shaders/materials/lighting_abi.slang` · `shaders/materials/*.slang` · `shaders/manifest.toml` · `render/material.rs` · `render/material/shading.rs` | ✅ 159 个 SPIR-V 全部通过 `spirv-val` 与 RDG 反射校验（0 孤立 `.slang`）；4 大场景全部统一走 Pre-shade `ShadowMaskSlot` |
| **Phase 4 · `OverlayAlgorithm`、`RenderProfile`、能力协商、多视图与热切 UI（⏳ 待推进）** | 落地 `OverlayAlgorithm` 槽位、`engine.render_profile` 与 `config/profiles/*.json`（含旧 `lab.*` 自动迁移）、`CapabilityNegotiator`、异步拓扑热切、按 `ViewId` 覆盖、控制台 `render` 命令与 GPUI 特性面板 | `config/profiles/` · `render/composer.rs` · `engine.rs` · `console.rs` · `ui/inspector/` | 任选 4 大场景均可在运行中通过控制台一键切换 `open_world_vsm` / `flagship_rt_mega` / 开关单个特性且零崩溃零泄漏；双视图独立 Profile RTX 5070 实机测试通过 |
