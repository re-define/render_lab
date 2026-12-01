# 文档总览

本目录按**实验入口、系统架构、核心算法、场景专题与虚幻引擎对照**五个层次组织，所有文档直接反映当前工作区代码实现。

## 按阅读目标索引

- **运行预设、相机与控制台命令**：[实验目录与控制台参考](experiment-catalog.md) · [顶层快速开始](../README.md) · [资产与许可署名](../assets/README.md)
- **引擎管线与运行时架构**：[三线程与模块边界](architecture/README.md) · [世界数据结构、修改模型与多频时钟](architecture/world-runtime.md) · [Mover、UAF 动画与物理协同架构](architecture/character-motion.md) · [增量提取、蒙皮空间与子步插值](architecture/extraction.md) · [RDG 渲染图与 Vulkan RHI](architecture/render-graph.md) · [CPU 区域与 GPU 资源流式加载](architecture/entity-resource-streaming.md) · [音频混音与事件触发](architecture/audio.md)
- **渲染、动画与物理算法**：[算法索引](algorithms/README.md) · [Mover、UAF 虚拟机与共享物理算法](algorithms/animation-physics.md) · [Reverse-Z 可见性缓冲、ReSTIR 与 GI-1.2](algorithms/visibility-lighting.md) · [通用虚拟阴影图（VSM）](algorithms/virtual-shadow-maps.md) · [混合网格簇与稀疏体素光栅](algorithms/cluster-voxels.md) · [流式虚拟几何与虚拟纹理](algorithms/virtual-resources.md) · [120 Hz GPU 发丝模拟](algorithms/hair-simulation.md) · [水体、破碎与神经/Gaussian 纹理](algorithms/effects-textures.md)
- **大型综合场景专题**：[星象植物圣城边界压测与引擎诊断](citadel-benchmark.md) · [城市街区漫游与 GI-1.2](city-tour.md) · [流式森林驻留与人群巡逻](forest-library.md)
- **行业引擎架构对照**：[与 Unreal Engine 5.8 / UE6 架构对照](unreal/README.md)

## 两条核心数据流走读

1. **流式森林与阴影/间接光管线**：程序化橡树与地表页包由 [streaming/cook.rs](../src/experiments/vegetation/streaming/cook.rs) 烘焙，Citadel 高模资产由 [assets/citadel.rs](../src/assets/citadel.rs) 烘焙为 `CLOD` 与流式页包，运行期经 [regions.rs](../src/scene/regions.rs) 与 [streaming.rs](../src/streaming.rs) 执行三级驻留调度；可见性缓冲与 Reverse-Z Hi-Z 驱动簇/体素混合光栅（[clusters/gpu.rs](../src/render/clusters/gpu.rs)）和五级 Clipmap 虚拟阴影图（[render/vsm.rs](../src/render/vsm.rs)），最终汇入 [lighting.rs](../src/render/lighting.rs) 完成 ReSTIR DI、GI-1.2 屏幕预追踪 + 世界辐射度缓存、Studio HDR IBL 及 TAA/DLSS 重建。
2. **Mover + 共享物理 + UAF 角色动画管线**：输入经 [movement.rs](../src/movement.rs) 解析相机参考系与朝向模式；60 Hz `character` 固定时钟按依赖顺序驱动旋转台与扫掠 BVH（[physics/world.rs](../src/physics/world.rs)）、动作匹配与零延迟翻越支撑请求（[contact/stage.rs](../src/experiments/motion/silver/contact/stage.rs)）、引擎核心 `CharacterMover` 胶囊体滑移/弹簧踏板归约/`PlanarGrid` 人群分离（[movement/character.rs](../src/movement/character.rs)）以及两阶段 UAF `PoseProgram::update -> IEvaluate` 虚拟机与开放 `PoseOperator` 注册表（[animation/vm.rs](../src/animation/vm.rs)），最终由 [render/scene.rs](../src/render/scene.rs) 按固定时钟剩余相位执行高刷子步渲染插值与角色空间蒙皮提取。
