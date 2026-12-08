# 统一 Slang 着色器、模块化 RDG 接口与 GPU 计算粒子系统

本文记录 Render Lab 的三项核心架构升级：全量着色器统一迁移至 Slang、全渲染子系统 RDG 友好算法接口化，以及基于 GPU Compute 的粒子系统实现。

---

## 1. 统一 Slang 着色器目录与构建管线

所有着色器（Compute、Mesh、Fragment、RayGeneration、ClosestHit、AnyHit、Miss）均已从 GLSL 迁移至纯 **Slang (`.slang`)**，按职责统一存放在 `shaders/` 下（共 179 个 `.slang` 源文件，零遗留 GLSL 文件，零孤立源文件）：

```text
shaders/
├── common/             # 共享数学/矩阵约定、视锥裁剪、分页表、流送反馈、可见性、运动矢量、PBR/光源公共函数
├── geometry/           # 普通/蒙皮网格、Cluster LOD、4×4×4 体素砖、植物形变、几何/屏幕描边与可见性片元
├── materials/          # 可见性分箱、统一光照 ABI v2（lighting_abi.slang）、材质解析与着色核（PBR、Toon、角色、植被、水/河道、透明合成）
├── lighting/
│   ├── accel/          # 软件 BVH 构建/Refit、光追索引与射线查询抽象、硬件光追预览
│   ├── restir/         # NVIDIA RTXDI 2-ray ReSTIR DI 表面重构、初始可见性、Boiling Filter 与时空重采样
│   ├── gi/             # GI-1.2 屏幕探针、世界辐射度哈希缓存、硬件/内联/软件光线追踪与命中着色
│   ├── shadows/        # Virtual Shadow Map (VSM) 剪裁图、Shadow Cut、MegaGeometry CLAS 光追阴影
│   └── ibl/            # 烘焙 HDR 环境光（漫反射辐照度、GGX 预过滤、BRDF LUT）与天空背景
├── denoise/            # 独立时空降噪着色器（原生 NVIDIA NRD ReLAX Direct+Indirect 5 阶段管线、SVGF 2.0）
├── post/               # TAA、DLSS 输入准备、ACES 色调映射、运动矢量/轨迹调试视图
├── effects/            # 程序化水瀑积分/表面、河道表面与屏幕空间反射
├── particles/          # GPU 计算粒子（simulate、emit、project & tile bin、soft HDR shade）
└── tests/              # 单元测试探针着色器
```

### 构建与 ABI 约束（[build.rs](../../build.rs)）

- **编译器**：统一使用 `slangc`（可通过环境变量 `SLANGC` 覆盖），以 `-target spirv -profile spirv_1_5 -entry main -stage <stage> -fvk-use-entrypoint-name -matrix-layout-column-major -I shaders -O3 -depfile <d>` 并行编译全部 174 个 SPIR-V 目标（见 [shaders/manifest.toml](../../shaders/manifest.toml)，ABI v2 将材质解析目标由 23 个收敛至 12 个），并通过 SHA-256 依赖摘要缓存跳过未变更目标。
- **矩阵约定**：统一开启 `-matrix-layout-column-major`，与 CPU 侧 `glam::Mat4`/`Mat3` 及 `std430` 列主序内存布局字节对齐；`mul(M, v)` 等价于列向量右乘，列提取统一通过 [common/math.slang](../../shaders/common/math.slang) 的 `matCol` / `mat3FromCols` 完成。
- **描述符堆与统一材质光照 ABI v2**：所有绑定均位于 `[[vk::binding(N, 0)]]`，Push Constant 首字段通过 `[[vk::offset(4 * bindings)]]` 避让 `VK_EXT_descriptor_heap` 索引区间；全部材质解析着色器共享 [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 的固定 Binding `0..14`（`8..9` IBL、`10..11` Direct、`12` Indirect、`13` SceneLights、`14` ShadowMask）与 8 字节 Push Constant `[materialBin, lightingFlags]`（offset 60..68），未启用通道自动绑定独立中性哑缓冲。全部 174 个编译产物均通过 `spirv-val --target-env vulkan1.2` 与 [src/rdg/spirv.rs](../../src/rdg/spirv.rs) 反射校验。
- **`PerPrimitiveEXT` 片元输入修补**：对于与 Mesh Shader 配对的 4 个片元变体（`visibility.frag`、`visibility_plant.frag`、`alpha_mask.frag`、`brick.frag`），`build.rs` 的纯 Rust SPIR-V 修补器自动为声明的按图元输入 Location 注入 `OpCapability MeshShadingEXT`、`OpExtension "SPV_EXT_mesh_shader"` 与 `OpDecorate PerPrimitiveEXT`。

---

## 2. 全模块 RDG 友好算法接口化

为方便在不同 GI、阴影、直接光、降噪、后处理、粒子与几何算法之间自由切换而不破坏 RDG 依赖跟踪，所有子系统均通过统一基础契约 [`RenderAlgorithm`](../../src/render/pipeline/modules.rs) 暴露元数据（`AlgorithmMeta`）、管线预热入口（`prewarm_shaders`）与懒初始化钩子（`prepare_feature`），由各渲染器（`VisibilityRenderer`、`LightStack`、`SceneRenderer`）独立持有单轨 `PipelineModules`（零全局有状态单例，不再保留 `LightStack` 私有 `Producer` 双轨），核心特性通过 [`RenderFeatureRegistry`](../../src/render/features.rs) 统一装配，并通过统一帧骨架 `build_frame_with_staged_modules` 与挂载于 [`FrameGraph`](../../src/render/pipeline/frame_graph.rs) 的类型安全黑板 [`FrameBlackboard`](../../src/render/pipeline/modules.rs) 交换 RDG `Resource` 句柄：

```mermaid
flowchart LR
    G["GeometryContributor[]<br/>Cluster LOD / Fluid / Cartoon / Ordinary"] --> V["Visibility + FrameBlackboard<br/>VisibilitySlot / DepthSlot / MotionSlot"]
    V --> S["Pre-shade ShadowAlgorithm[]<br/>Regional VSM + Skinned VSM → min() ShadowMaskSlot"]
    V --> A["AccelAlgorithm<br/>Hardware RT / Inline / Software BVH"]
    V --> L["Lighting DAG<br/>Direct / GI / Denoiser / Environment"]
    A --> L
    S --> M["MaterialAlgorithm (ABI v2 0..14)<br/>VisibilityBinMaterialShading"]
    L --> M
    M --> E["EffectAlgorithm[] & ParticleAlgorithm<br/>Reflections / GPU Particles / Atmosphere"]
    E --> P["PostProcessAlgorithm<br/>TAA / DLSS / Passthrough"]
    P --> T["ToneMapAlgorithm<br/>ACES Filmic"]
```

| 渲染模块 | 核心 Trait 接口 | 内建具体算法实现 | 源码位置 |
| --- | --- | --- | --- |
| 通用帧总线与特性注册 | `RenderAlgorithm`, `FrameBlackboard`, `PipelineModules`, `RenderFeature`, `RenderFeatureRegistry`, `ViewId` | 强类型 RDG 槽位（`VisibilitySlot`、`DepthSlot`、`MotionSlot`、`ShadowMaskSlot`、`SurfaceViewSlot`、`HdrColorSlot`、`DisplayColorSlot`、`ParticleStatsSlot`、`BackdropSlot`）与 6 项内置 `RenderFeature` | [modules.rs](../../src/render/pipeline/modules.rs) · [features.rs](../../src/render/features.rs) |
| 几何前端（多贡献者） | `GeometryContributor`（`priority` / `claims_instance` / `submit`）与兼容 `GeometryAlgorithm` | `ClusterLodGeometry`、`OrdinaryMeshGeometry`、`SurfaceRoute`、`Cartoon`、`Effects`（统一经 `submit_contributors` 分区校验与提交） | [geometry/interface.rs](../../src/render/geometry/interface.rs) · [composition.rs](../../src/render/pipeline/composition.rs) |
| 光追加速结构 | `AccelAlgorithm`（`resolve_traversal` / `surface_stage` / `build_ray_scene_for` / `build_material_hits_for`） | `SceneRayAccel`（生产默认，响应 `engine.lighting.accel` / `lab.restir`、含 Mega Geometry `combined_masked`）、`HardwareRayPipelineAccel`、`InlineRayQueryAccel`、`SoftwareBvhAccel` | [accel/interface.rs](../../src/render/accel/interface.rs) · [lighting/restir.rs](../../src/render/lighting/restir.rs) |
| 材质着色 | `MaterialAlgorithm`（统一 ABI v2 固定 Binding `0..14` + 8 B Push） | `VisibilityBinMaterialShading` | [material/interface.rs](../../src/render/material/interface.rs) · [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) |
| 阴影（多掩码合并） | `ShadowAlgorithm`（`build_shadow_mask` + `shadow_mask_combine.comp`） | `RegionalVsmShadowAlgorithm`, `SkinnedVsmShadowAlgorithm`, `NullShadowAlgorithm` | [shadows/interface.rs](../../src/render/lighting/shadows/interface.rs) |
| 直接光 | `DirectLightAlgorithm` | `SceneDirectLighting`（响应 `engine.lighting.direct` / `lab.restir`）、`RestirDirectAlgorithm`、`DisabledDirectAlgorithm` | [lighting/direct.rs](../../src/render/lighting/direct.rs) · [lighting/restir.rs](../../src/render/lighting/restir.rs) |
| 全局光照 (GI) | `GlobalIlluminationAlgorithm` | `SceneDiffuseGi`（响应 `engine.lighting.gi` / `lab.restir`，可无 `lab.restir` 独立运行）、`Gi12ScreenProbeGi`、`DisabledGi` | [lighting/diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs) · [lighting/restir.rs](../../src/render/lighting/restir.rs) |
| 降噪 | `DenoiserAlgorithm`（同时支持 `denoise_direct` 与 `denoise_indirect`） | `SceneDenoiser`（响应 `engine.lighting.denoiser` / `lab.restir`）、`RelaxDenoiser`（原生 NRD ReLAX）、`SvgfDenoiser`、`SpatialAtrousDenoiser`、`PassthroughDenoiser` | [denoise.rs](../../src/render/denoise.rs) · [denoise/relax.rs](../../src/render/denoise/relax.rs) · [lighting/restir.rs](../../src/render/lighting/restir.rs) |
| 环境光 / IBL | `EnvironmentAlgorithm` | `SceneLayerEnvironment`（直持 `OnceLock<BakedIblEnvironment>` 并响应 `lab.ibl`）、`BakedIblEnvironment`、`DisabledEnvironment` | [lighting/ibl.rs](../../src/render/lighting/ibl.rs) |
| 后处理与色调映射 | `PostProcessAlgorithm`（含 `supports_upscaling` 校验）, `ToneMapAlgorithm` | `TaaPostAlgorithm`, `DlssPostAlgorithm`, `PassthroughPostAlgorithm`, `AcesToneMapAlgorithm` | [post.rs](../../src/render/post.rs) |
| 场景特效与粒子 | `EffectAlgorithm`, `ParticleAlgorithm` | `AerialPerspectiveEffect`, `RiverReflectionsEffect`, `GpuComputeParticleAlgorithm`（按 `(world_epoch, ViewId)` 隔离时钟与 `geometry_history`）, `NullParticleAlgorithm` | [particles.rs](../../src/render/particles.rs) · [features/effects.rs](../../src/render/features/effects.rs) |

新算法只需实现对应模块的 Trait 并通过 `PipelineModules` / `RenderFeature` 接入，即可自动获得 RDG 屏障、跨帧历史、死 Pass 裁剪与管线预热。关于场景自定义技术的完整装配路径以及现已收口的前 5 项架构问题与剩余 5 项演进项，见[场景自定义渲染技术实现机制与接口现存问题](scene-custom-techniques.md)。

---

## 3. GPU 计算粒子系统

GPU 粒子系统（[src/render/particles.rs](../../src/render/particles.rs)）完全基于 4 个 Slang Compute Pass 与分辨率无关的 `geometry_history` 双缓冲实现（切换视口分辨率或同一 `Backend` 交替渲染主/副 `ViewId` 时均保持在飞粒子不丢失），消费 `Snapshot::delta_time` 与黑板 `DepthSlot`/`HdrColorSlot`，零 CPU 逐粒子循环，默认通过 `ParticleAlgorithm` 接口自动挂入所有渲染场景（位于线性 HDR 着色之后、透明与 TAA/DLSS/ACES 色调映射之前）：

1. **`particle_simulate.slang`**（[源码](../../shaders/particles/particle_simulate.slang)）：读取上一帧存活粒子双缓冲，执行浮动原点重基准位移（`rebaseShift`）、重力、风场耦合、3D 无散度 Curl-Noise 湍流、指数阻力与可选 Reverse-Z 深度缓冲屏幕空间碰撞反弹，丢弃过期粒子并原子压缩写入目标缓冲。
2. **`particle_emit.slang`**（[源码](../../shaders/particles/particle_emit.slang)）：按所有启用发射器（`Point` / `Sphere` / `Box` / `Cone`）的速率与 Burst 切片，使用确定性 PCG 哈希在 GPU 上并行生成粒子并追加至存活列表。
3. **`particle_bin.slang`**（[源码](../../shaders/particles/particle_bin.slang)）：发布当帧存活数至持久历史状态与主机可读 `Op::Counters`（`"Active particles"`），执行视锥裁剪、世界半径到像素半径投影与速度拉伸胶囊计算，将可见粒子写入 16×16 屏幕瓦片列表。
4. **`particle_shade.slang`**（[源码](../../shaders/particles/particle_shade.slang)）：按 8×8 线程组遍历所属瓦片粒子（空瓦片零带宽早退），读取场景 Reverse-Z 深度完成遮挡剔除与线性深度软粒子边缘淡出，将 Additive / Alpha HDR 辐射度直接合入线性 HDR 场景缓冲。

### 场景组件与控制台命令

- **ECS 组件**：在任意实体上挂载组件键 `engine.particles.emitter`（[`ParticleEmitter`](../../src/render/particles/settings.rs)），内置 `fireflies`、`sparks`、`embers`、`snow`、`fountain` 五种预设，支持增量快照提取与实体变换跟踪。
- **控制台命令**（实现于核心 [src/console/particles.rs](../../src/console/particles.rs)，不引入 `render -> engine` 反向依赖）：
  - `particles status` — 查看当前场景活跃发射器数量与总容量
  - `particles preset fireflies|sparks|embers|snow|fountain` — 切换或创建预设粒子发射器
  - `particles burst N` / `particles rate R` / `particles count N` / `particles clear` / `particles on|off`
