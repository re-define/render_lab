# 实验场景渲染流程总览

本文档目录针对 Render Lab 中每个已发布的实验场景，给出从快照提取（`Snapshot`）、动画/变形、可见性几何提交、阴影与光追/光照计算、材质分箱着色、场景特效与大气、透明合成到时域重建与显示的**逐阶段、逐 Pass 详细渲染流程**。所有流程均核对自当前核心渲染骨架 [pipeline.rs](../../src/render/pipeline.rs)、[composition.rs](../../src/render/pipeline/composition.rs) 与实验装配入口 [assembly.rs](../../src/experiments/assembly.rs)。关于全引擎已实现渲染技术的盘点与跨场景统一模块化插拔方案，见[统一模块化渲染架构设计方案](../architecture/modular-rendering-architecture.md)。

## 分场景详细渲染流程文档

| 实验预设 | 场景定位 | 详细渲染流程文档 |
| --- | --- | --- |
| `citadel` | 星界植物圣城：全特性旗舰场景（160 NPC 蒙皮、`.clod` 遗迹/体素植被、瀑布流体、原生 5 操作 RTX Mega Geometry、ReSTIR DI + SVGF + GI-1.2 + IBL + Skinned VSM、6 种着色模型、TAA） | [Citadel 渲染流程详解](citadel-pipeline.md) |
| `highlands` | 翠岭朝圣道：8.2 × 4.1 km 无缝多生态大世界（864 m 区域流送 + 2.8 km `REGIONAL_HLOD`、~5,200 区域行人 + 8 蒙皮守卫、动力广场、着色前 Regional VSM、山雾、TAA） | [Highlands 渲染流程详解](highlands-pipeline.md) |
| `windward-reach` | 潮汐港堤道：12.3 × 1.1 km 跨分区海岸吞吐场景（3,072 居民、320 m 区域流送 + 海岸 HLOD、着色前 Regional VSM、纯场景光 PBR、海雾、无 TAA 直出 ACES） | [Windward Reach 渲染流程详解](windward-reach-pipeline.md) |
| `mistwood` | 雾溪森林：3.1 × 3.1 km 混交林河谷（880 m 全原生树冠/体素砖、扫描树 `.clod`、GPU 河流平流与岸景反射、IBL + 下午太阳、叶透射、着色后 Regional VSM、林雾、TAA） | [Mistwood 渲染流程详解](mistwood-pipeline.md) |

---

## 全实验场景渲染管线横向对照

| 维度 | `citadel` | `highlands` | `windward-reach` | `mistwood` | 内置 `demo` / `--experiment clusters` |
| --- | --- | --- | --- | --- | --- |
| **世界尺寸与流送半径** | 640 × 640 m 区域；`visual_radius = 280 m`（`prefetch = 48 m`） | 8,192 × 4,096 m；`visual_radius = 864 m`（`prefetch = 192 m`）+ `2.8 km` HLOD | 12,288 × 1,056 m；`visual_radius = 320 m`（`prefetch = 128 m`）+ 海岸 HLOD | 3,072 × 3,072 m；`visual_radius = 880 m`（`prefetch = 48 m`，`native_canopy_only: true`） | 单体非分区世界（无 `WorldIndex`） |
| **主几何路径** | Cluster LOD（`0.35 px`）+ 植被体素砖（`0.55 px`，风 `1.15`）+ 160 池化蒙皮 NPC + 普通物理体 + 瀑布 `SurfaceRoute` | Cluster LOD（`0.35 px`）+ 植被体素砖（`0.50 px`，风 `1.05`）+ 8 蒙皮守卫/探险家 + 区域人群/货箱 + 远景 HLOD | Cluster LOD（默认 `1.0 px`）+ 植被体素砖（`1.35 px`，风 `0.90`）+ 巡检员/风向标 + 3,072 区域居民 + 海岸 HLOD | Cluster LOD（默认 `1.0 px`）+ 植被体素砖（`2.8 px`，风 `0.45`，叶透射 `0.35`）+ 8 巡逻角色 + 河流 `SurfaceRoute` + 12×12 分区高度场 | `demo`：普通网格（`Forward`）；`clusters`：普通 + Cluster LOD |
| **光追加速结构（Mega Geometry）** | **完整启用**：显式 `TriangleClusterTemplates` + 每帧 `INSTANTIATE_TRIANGLE_CLUSTER` + 8 路 CLAS 缓存 + 动态角色 Multi-CBLAS + PTLAS | 关闭（无 ReSTIR / 光追生产者） | 关闭 | 关闭 | 关闭（除非开启调试视图） |
| **光照模型** | **ReSTIR DI（6 候选）+ SVGF + GI-1.2（`multi` 8×8 探针 + 世界哈希缓存）+ Studio HDR IBL**（2 平行光 + 20 点光源） | **直接场景光**（1 太阳平行光 + 圣殿火盆点光源） | **直接场景光**（1 晚午太阳平行光） | **Studio HDR IBL（`LightStack`）+ 直接场景光**（1 下午太阳平行光） | 内置默认光照 / 场景灯表 |
| **太阳 VSM 阴影与执行时机** | `SkinnedVsmShadowAlgorithm`（`1.4 m` 最细页，`[-3, 18] m`）→ **着色后** `skinned_vsm_resolve.comp`（因含无 `ShadowMask` 自定义材质） | `RegionalVsmShadowAlgorithm`（`11.0 m` 最细页，`240` 三角轮廓）→ **着色前** `regional_vsm_mask.comp` 写 `ShadowMaskSlot` | `RegionalVsmShadowAlgorithm`（`6.0 m` 最细页，`120` 三角轮廓）→ **着色前** `regional_vsm_mask.comp` 写 `ShadowMaskSlot` | `RegionalVsmShadowAlgorithm`（`7.0 m` 最细页，`144` 三角轮廓）→ **着色后** `regional_vsm_resolve.comp`（因含河流/角色自定义材质） | 无 |
| **活跃材质 Bin** | `mixed_material` / `mixed_toon`、`GI woodland soil/limestone/foliage/bark`、`character_gi`、`water_material` | `pbr_scene`、`toon_scene`、`vegetation_ground_scene`、`vegetation_bark_scene`、`vegetation_scene` | `pbr_scene`（单一材质 Bin） | `mixed_material`（经 IBL `LightStack` 替换）、`river_material`、`character`（`patrols > 0`） | `pbr` / `toon`（或 `pbr_scene` / `toon_scene`） |
| **场景特效与大气** | 瀑布 2-Pass GPU 粒子积分；`vegetation_sky.comp`（`Preset::Citadel`，无距离雾） | `vegetation_sky.comp`（`Preset::Meadow`，山雾 `250–920 m` / `0.88`） | `vegetation_sky.comp`（`Preset::River`，海雾 `120–540 m` / `0.86`） | 河流 GPU 平流 + **`river_reflections.comp` 岸景反射**；`vegetation_sky.comp`（`Preset::Meadow`，林雾 `75–774.4 m` / `0.76`） | 无（纯 `0xff090d13` 背景底色） |
| **默认后处理 (`engine.post_mode`)** | **TAA**（Ping-Pong 双历史）+ ACES 色调映射 | **TAA**（Ping-Pong 双历史）+ ACES 色调映射 | **Off**（默认关闭 TAA，线性 HDR 直入 ACES） | **TAA**（Ping-Pong 双历史）+ ACES 色调映射 | **Off**（可控制台切换 `taa`/`dlss`/`dlaa`） |
| **可见区域计数 (`COUNTED_REGION_TAGS`)** | 无 | 启用（统计屏幕内可见行人实例与像素数） | 启用（统计屏幕内可见居民实例与像素数） | 无 | 无 |

---

## 共享核心 RDG 渲染骨架

所有 4 个实验场景均通过 [SceneConfiguration::prepare_with_pager](../../src/experiments/assembly.rs#L91-L153) 与 [composition::assemble](../../src/experiments/composition.rs#L56-L92) 装配为统一的 `SceneRenderer`，并在每帧调用 [build_frame_with_staged_modules](../../src/render/pipeline.rs#L241-L445) 按固定阶段契约声明 RDG Pass（具体是否插入某 Pass 由各场景安装的模块决定）：

```mermaid
flowchart TD
    S0["Snapshot 提取与流式驻留（主线程）"] --> S1["1. 帧前变形与几何可见性\nCluster LOD 两阶段 Hi-Z + 稀疏体素砖 / 池化 GPU 蒙皮 / 普通网格 / SurfaceRoute 流体"]
    S1 --> S2["2. 可见性解析与运动向量\nvisibility::resolve（ShadeItem 表 + 地址表 + 表面运动向量）"]
    S2 --> S3{"3. Pre-shade 阴影掩码\nscene_consumes_shadow_mask?"}
    S3 -- "是（Highlands / Windward）" --> S3A["VSM 标记/分配/光栅 → regional_vsm_mask.comp\n写入 ShadowMaskSlot（仅调制直接太阳光）"]
    S3 -- "否（Citadel / Mistwood）" --> S4
    S3A --> S4["4. LightStack 光照生产者\nReSTIR DI + SVGF + GI-1.2（Citadel） / Studio HDR IBL（Citadel, Mistwood）"]
    S4 --> S5["5. 材质分箱与着色\nclassify → allocate → scatter → 各活跃 Bin ComputeDisjointWrite 并行着色"]
    S5 --> S6["6. Post-shade 场景阶段（固定 7 步序）\nPost-shade VSM → 天空背景 → 河面反射 → 粒子 → 大气雾（vegetation_sky）→ 透明合成"]
    S6 --> S7["7. 时域重建与显示输出\nPing-Pong TAA / DLSS / Off → ACES 色调映射 → 屏幕描边与选中轮廓"]
```

### 关键分流机制说明

1. **VSM 的着色前（Pre-shade）与着色后（Post-shade）自动判定**：
   [ShadowAlgorithm::build_shadow_mask](../../src/render/lighting/shadows/interface.rs#L17-L37) 在构图前调用 `scene_consumes_shadow_mask(s)` 检查当前场景中**每一个活跃材质**是否满足 `LightingInput::ShadowMask` 或“存在 `scene_lit` 变体且场景有活动光源”。
   - 若全部材质支持（如 `highlands`、`windward-reach`），VSM 在材质着色前运行 `*_vsm_mask.comp` 输出逐像素 `[0, 1]` 太阳可见性掩码 `ShadowMaskSlot`，材质着色器仅用其调制直接太阳光，**不压暗天空环境光、点光源与自发光**。
   - 若场景包含未声明 `ShadowMask` 的自定义着色器（如 `citadel` 中的 `GI foliage/bark/soil/limestone`、`character_gi`、`water_material`，或 `mistwood` 中的 `river_material`、`character`），则自动回退到着色后步骤 `ShadowAlgorithm::apply`，运行 `*_vsm_resolve.comp` 统一调制已着色场景色。
2. **Cluster LOD 两阶段遮挡剔除与稀疏体素砖**：
   只要世界声明了 `engine.clusters.pixel_error` 或包含簇层级实体，[GeometryModules::from_world_core](../../src/render/pipeline/composition.rs#L73-L100) 就会挂载 `ClusterLod`：第 1 阶段用上帧历史 Hi-Z 剔除被遮挡簇并光栅可见三角与对数深度分桶的 `4×4×4` 稀疏体素砖；中段生成当帧 Hi-Z 后，第 2 阶段复查暂缓簇并补绘，最后合并解析回统一的 64 位可见性附件（`RG32UI`）与 Reverse-Z 深度（`D32_SFLOAT`）。
3. **内置 `demo` 与 `--experiment clusters --scene <file>` 的最小渲染路径**：
   - 无参数启动内置 `demo` 时，世界仅含普通网格与内置 `Pbr`/`Toon` 材质，不挂载 `ClusterLod`、`LightStack`、VSM、大气与 TAA；执行流简化为：`Forward` 网格光栅写可见性/深度 → `visibility::resolve` → 材质分箱着色（`pbr.comp` / `toon.comp`）→ `transparency::composite` → `tone_map.comp` → 可选选中轮廓。
   - 使用 `--experiment clusters --scene <path>` 加载外部模型/JSON 时，[presets.rs](../../src/presets.rs#L37-L49) 会自动对网格构建簇层级，从而在 `demo` 基础上启用 `ClusterLod` 两阶段 Hi-Z 光栅与虚拟页池。
