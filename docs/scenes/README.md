# 实验场景渲染流程总览

本文档目录针对 Render Lab 中每个已发布的实验场景，给出从快照提取（`Snapshot`）、动画/变形、可见性几何提交、阴影与光追/光照计算、材质分箱着色、场景特效与大气、透明合成到时域重建与显示的**逐阶段、逐 Pass 详细渲染流程**。所有流程均核对自当前核心渲染骨架 [pipeline.rs](../../src/render/pipeline.rs)、[composition.rs](../../src/render/pipeline/composition.rs) 与实验装配入口 [assembly.rs](../../src/experiments/assembly.rs)。关于全引擎已实现渲染技术的盘点与跨场景统一模块化插拔方案，见[统一模块化渲染架构设计方案](../architecture/modular-rendering-architecture.md)。

## 分场景详细渲染流程文档

| 实验预设 | 场景定位 | 详细渲染流程文档 |
| --- | --- | --- |
| `citadel` | 星界植物圣城：全特性旗舰场景（160 NPC 蒙皮、`.clod` 遗迹/体素植被、瀑布流体、原生 5 操作 RTX Mega Geometry、ReSTIR DI + GI-1.2 + NRD ReLAX + IBL + Skinned VSM、6 种着色模型、TAA） | [Citadel 渲染流程详解](citadel-pipeline.md) |
| `highlands` | 翠岭朝圣道：8.2 × 4.1 km 无缝多生态大世界（864 m 区域流送 + 2.8 km `REGIONAL_HLOD`、~5,200 区域行人 + 8 蒙皮守卫、动力广场、着色前 Regional VSM、山雾、TAA） | [Highlands 渲染流程详解](highlands-pipeline.md) |
| `windward-reach` | 潮汐港堤道：12.3 × 1.1 km 跨分区海岸吞吐场景（3,072 居民、320 m 区域流送 + 海岸 HLOD、着色前 Regional VSM、纯场景光 PBR、海雾、无 TAA 直出 ACES） | [Windward Reach 渲染流程详解](windward-reach-pipeline.md) |
| `mistwood` | 雾溪森林：3.1 × 3.1 km 混交林河谷（880 m 全原生树冠/体素砖、扫描树 `.clod`、GPU 河流平流与岸景反射、硬件 Cubemap IBL + 下午太阳、叶透射、着色前 Regional VSM、林雾、TAA） | [Mistwood 渲染流程详解](mistwood-pipeline.md) |
| `solstice` | 至日柱廊中庭：从零构建的综合光照与骨骼植被演示场景（全部 7 类物理光源共 17 盏、程序天空硬件 Cubemap IBL、NVIDIA RTXDI 2-ray ReSTIR DI + GI-1.2 多反弹色溢 + 独立 NRD ReLAX 降噪、UE5 风格 48 B `BonePose` 骨骼风动乔木/灌草、GPU 萤火粒子、TAA） | [场景装配与测试](../../src/experiments/solstice.rs) |

---

## 全实验场景渲染管线横向对照

| 维度 | `citadel` | `highlands` | `windward-reach` | `mistwood` | `solstice` | 内置 `demo` / `--experiment clusters` |
| --- | --- | --- | --- | --- | --- | --- |
| **世界尺寸与流送半径** | 640 × 640 m 区域；`visual_radius = 280 m`（`prefetch = 48 m`） | 8,192 × 4,096 m；`visual_radius = 864 m`（`prefetch = 192 m`）+ `2.8 km` HLOD | 12,288 × 1,056 m；`visual_radius = 320 m`（`prefetch = 128 m`）+ 海岸 HLOD | 3,072 × 3,072 m；`visual_radius = 880 m`（`prefetch = 48 m`，`native_canopy_only: true`） | 单体高密光照柱廊中庭（~38 × 38 m，无 `WorldIndex`） | 单体非分区世界（无 `WorldIndex`） |
| **主几何路径** | Cluster LOD（`0.35 px`）+ 48 B `BonePose` 骨骼风动体素植被（`0.55 px`，风 `1.15`）+ 160 池化蒙皮 NPC + 普通物理体 + 瀑布 `SurfaceRoute` | Cluster LOD（`0.35 px`）+ 骨骼风动体素植被（`0.50 px`，风 `1.05`）+ 8 蒙皮守卫/探险家 + 区域人群/货箱 + 远景 HLOD | Cluster LOD（默认 `1.0 px`）+ 骨骼风动体素植被（`1.35 px`，风 `0.90`）+ 巡检员/风向标 + 3,072 区域居民 + 海岸 HLOD | Cluster LOD（默认 `1.0 px`）+ 骨骼风动体素植被（`2.8 px`，风 `0.45`，叶透射 `0.35`）+ 8 巡逻角色 + 河流 `SurfaceRoute` + 12×12 分区高度场 | Cluster LOD（`0.45 px`）+ 48 B `BonePose` 骨骼风动橡/桦/松与种植槽灌草（`0.55 px`，风 `0.85`）+ 金属反射柱廊与陶土/钴蓝 GI 反射墙 | `demo`：普通网格（`Forward`）；`clusters`：普通 + Cluster LOD |
| **光追加速结构（Mega Geometry）** | **完整启用**：显式 `TriangleClusterTemplates` + 每帧 `INSTANTIATE_TRIANGLE_CLUSTER` + 8 路 CLAS 缓存 + 动态角色 Multi-CBLAS + PTLAS | 关闭（无 ReSTIR / 光追槽位） | 关闭 | 关闭 | **统一 `RayScene` 光追**（硬件内联/光追管线/Mega Geometry 按设备自动选择，共享 16 B `RayInstanceAttr`） | 关闭（除非开启调试视图） |
| **光照模型** | **NVIDIA RTXDI 2-ray ReSTIR DI + GI-1.2（`multi` 8×8 探针 + 世界哈希缓存）+ 独立 NRD ReLAX 降噪 + 硬件 Cubemap Studio IBL**（2 平行光 + 20 点光源） | **直接场景光**（1 太阳平行光 + 圣殿火盆点光源） | **直接场景光**（1 晚午太阳平行光） | **硬件 Cubemap Studio IBL + 直接场景光**（1 下午太阳平行光） | **全部 7 类物理光源（17 盏）+ NVIDIA RTXDI 2-ray ReSTIR DI + GI-1.2（`multi`）+ 独立 NRD ReLAX 降噪 + 硬件 Cubemap 程序天空 IBL（`Source::Sky`，`sky: true`）**（纯 `engine.lighting.*` 组件声明） | 内置默认光照 / 场景灯表 |
| **太阳 VSM 阴影与执行时机** | `SkinnedVsmShadowAlgorithm`（`1.4 m` 最细页，`[-3, 18] m`）→ **着色前** `skinned_vsm_mask.comp` 写 `ShadowMaskSlot` | `RegionalVsmShadowAlgorithm`（`11.0 m` 最细页，`240` 三角轮廓）→ **着色前** `regional_vsm_mask.comp` 写 `ShadowMaskSlot` | `RegionalVsmShadowAlgorithm`（`6.0 m` 最细页，`120` 三角轮廓）→ **着色前** `regional_vsm_mask.comp` 写 `ShadowMaskSlot` | `RegionalVsmShadowAlgorithm`（`7.0 m` 最细页，`144` 三角轮廓）→ **着色前** `regional_vsm_mask.comp` 写 `ShadowMaskSlot` | 关闭（全场景阴影由 ReSTIR DI / GI-1.2 光追软影承担） | 无 |
| **活跃材质 Bin（ABI v2）** | `pbr` / `toon`、`vegetation_ground` / `vegetation_bark` / `vegetation`、`character`、`water_material`（全部统一走固定 Binding `0..14` 光照 ABI v2） | `pbr`、`toon`、`vegetation_ground`、`vegetation_bark`、`vegetation` | `pbr`（单一材质 Bin） | `pbr`、`river_material`、`character`（`patrols > 0`） | `pbr`、`vegetation_bark`、`vegetation` | `pbr` / `toon` |
| **场景特效与大气** | 瀑布 2-Pass GPU 粒子积分；`vegetation_sky.comp`（`Preset::Citadel`，无距离雾） | `vegetation_sky.comp`（`Preset::Meadow`，山雾 `250–920 m` / `0.88`） | `vegetation_sky.comp`（`Preset::River`，海雾 `120–540 m` / `0.86`） | 河流 GPU 平流 + **`river_reflections.comp` 岸景反射**；`vegetation_sky.comp`（`Preset::Meadow`，林雾 `75–774.4 m` / `0.76`） | GPU Compute 粒子（`Fireflies` 萤火点缀）+ IBL 硬件程序天空背景（`ibl_sky.comp`） | 无（纯 `0xff090d13` 背景底色） |
| **默认后处理 (`engine.post_mode`)** | **TAA**（Catmull-Rom + Karis-YCoCg 双历史 + 8-bit 响应掩码）+ ACES 色调映射 | **TAA** + ACES 色调映射 | **Off**（默认关闭 TAA，线性 HDR 直入 ACES） | **TAA** + ACES 色调映射 | **TAA** + ACES 色调映射 | **Off**（可控制台切换 `taa`/`dlss`/`dlaa`） |
| **可见区域计数 (`COUNTED_REGION_TAGS`)** | 无 | 启用（统计屏幕内可见行人实例与像素数） | 启用（统计屏幕内可见居民实例与像素数） | 无 | 无 | 无 |

---

## 共享核心 RDG 渲染骨架

全部 5 个实验场景均通过统一 `RenderFeatureRegistry::builtin()`（[features.rs](../../src/render/features.rs)）、[SceneConfiguration::prepare_with_pager](../../src/experiments/assembly.rs) 与 [composition::assemble](../../src/render/pipeline/composition.rs) 装配为单轨 `SceneRenderer`，并在每帧调用 [build_frame_with_staged_modules](../../src/render/pipeline.rs) 按固定阶段契约声明 RDG Pass（具体是否插入某 Pass 由各场景声明的 `engine.lighting.*` / `lab.*` 组件与 `PipelineModules` 12 槽决定）：

```mermaid
flowchart TD
    S0["Snapshot 提取与流式驻留（主线程）"] --> S1["1. 帧前变形与多贡献者几何可见性\n统一 48 B BonePose（池化蒙皮 / 簇骨骼 / 32 相位共享物种风动银行）\nCluster LOD 两阶段 Hi-Z + 稀疏体素砖 / 普通网格 / SurfaceRoute 流体"]
    S1 --> S2["2. 可见性解析与运动向量\nvisibility::resolve（ShadeItem 表 + 地址表 + 表面运动向量与 8-bit 响应掩码）"]
    S2 --> S3["3. Pre-shade 多阴影掩码\n各 VSM 写入 ShadowMaskSlot，多阴影经 shadow_mask_combine.comp 取 min() 合并"]
    S3 --> S4["4. 单轨 PipelineModules 5 槽光照 DAG\nAccel（统一 RayScene）→ Direct（NVIDIA RTXDI 2-ray ReSTIR DI）\nGI-1.2（多反弹探针 + 哈希缓存）→ 独立 Denoiser（NRD ReLAX / SVGF 2.0）\n硬件 TextureCube IBL（Studio 或 Sky）"]
    S4 --> S5["5. 材质分箱与 ABI v2 并行着色\nclassify → allocate → scatter → 各活跃 Bin 经固定 Binding 0..14 并行着色"]
    S5 --> S6["6. Post-shade 场景阶段（固定 7 步序）\n可选后置阴影 → 天空背景（ibl_sky / vegetation_sky）→ 河面反射 → GPU 粒子 → 大气雾 → 透明合成"]
    S6 --> S7["7. 时域重建与显示输出\nCatmull-Rom TAA / FP16 HDR DLSS（含 BiasMask） / Off → ACES 色调映射 → 抖动对齐描边与选中轮廓"]
```

### 关键分流机制说明

1. **统一材质光照 ABI v2 与多 Pre-shade 阴影掩码共存**：
   所有材质着色器均经 [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 绑定固定 Binding `0..14` 与 8 B Push `[materialBin, lightingFlags]`，并支持逐通道中性哑缓冲。`RegionalVsmShadowAlgorithm` 与 `SkinnedVsmShadowAlgorithm` 统一在材质着色前输出 `[0, 1]` 太阳可见性掩码 `ShadowMaskSlot`（多阴影并存时由 `shadow_mask_combine.comp` 按 `min(dst, src)` 合并），材质着色器仅用其调制直接太阳光，**不压暗 GI、IBL、其他局部光源与自发光**。[多阴影接口](../../src/render/lighting/shadows/interface.rs)
2. **Cluster LOD 两阶段遮挡剔除与稀疏体素砖**：
   只要世界声明了 `engine.clusters.pixel_error` 或包含簇层级实体，`RenderFeatureRegistry::builtin()` 就会挂载 `ClusterLod` 几何贡献者：第 1 阶段用上帧历史 Hi-Z 剔除被遮挡簇并光栅可见三角与对数深度分桶的 `4×4×4` 稀疏体素砖；中段生成当帧 Hi-Z 后，第 2 阶段复查暂缓簇并补绘，最后合并解析回统一的 64 位可见性附件（`RG32UI`）与 Reverse-Z 深度（`D32_SFLOAT`）。
3. **内置 `demo` 与 `--experiment clusters --scene <file>` 的最小渲染路径**：
   - 无参数启动内置 `demo` 时，世界仅含普通网格与内置 `Pbr`/`Toon` 材质，不挂载 `ClusterLod`、光追/IBL 槽位、VSM、大气与 TAA；执行流简化为：`Forward` 网格光栅写可见性/深度 → `visibility::resolve` → 材质分箱着色（`pbr.comp` / `toon.comp`）→ `transparency::composite` → `tone_map.comp` → 可选选中轮廓。
   - 使用 `--experiment clusters --scene <path>` 加载外部模型/JSON 时，[presets.rs](../../src/presets.rs#L37-L49) 会自动对网格构建簇层级，从而在 `demo` 基础上启用 `ClusterLod` 两阶段 Hi-Z 光栅与虚拟页池。
