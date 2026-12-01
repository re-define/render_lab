# 引擎运行时与渲染架构总览

Render Lab 将一帧生命周期划分为 **ECS 世界模拟（主线程 + Rayon 工作池）→ 增量场景提取与 RDG 图编译（构建线程）→ Vulkan 1.4 RHI 录制与多队列提交（设备线程）** 三级异步流水线，通过有界槽位（[engine/pipeline.rs](../../src/engine/pipeline.rs)）解耦逻辑步长与显示器刷新率。

```mermaid
flowchart LR
    A["主线程: Residency + Schedule 多频时钟"] -->|"Arc&lt;World&gt; 快照 + clock_alpha"| B["提取与编译线程: SceneExtractor + RDG Plan"]
    B -->|"编译后 Plan + 瞬态别名表"| C["RHI 线程: Descriptor Heap + 多队列录制/提交"]
    C -->|"时间线信号量 + PassReport"| A
```

## 单帧推进五阶段

1. **世界驻留与模拟步进**（[src/engine.rs](../../src/engine.rs)）：`Engine::advance_world` 先根据相机与受控实体推进区域驻留（`Residency`），按需更新共享 `SimLodConfig` 资源，再调用 `Schedule::tick` 按截止时间顺序交错执行所有到期的固定频率子步（60 Hz `movement` / `character` / `silver-motion`，120 Hz `hair`）与每帧系统（`wind` / `effects`），记录固定时钟上一子步局部 TRS 位姿与剩余相位 `clock_alpha`。
2. **增量提取与子步插值**（[src/render/scene.rs](../../src/render/scene.rs)）：`SceneExtractor` 消费 `Entities` 变更日志，按 `TransformTRS::blend(prev, curr, alpha)` 插值高刷帧局部矩阵，在角色根空间增量更新蒙皮调色板（`PoseSpace`）并执行 `VisualBudget` 轮转节流，生成不可变 `Snapshot`。
3. **材质与主技术建图**（[src/render.rs](../../src/render.rs)）：选定的渲染技术（前向混合、可见性缓冲 + `LightStack`（[src/render/lighting.rs](../../src/render/lighting.rs)）、高斯或光线检视）向 `FrameGraph` 声明计算/图形/网格着色器/光追 Pass 及缓冲与图像读写访问。
4. **RDG 验证、调度与内存别名规划**（[src/rdg.rs](../../src/rdg.rs)）：编译器基于纯 Rust SPIR-V 反射（`rdg/spirv.rs`）校验描述符绑定与 Push Constants，追踪缓冲字节区间与图像 `(mip, layer)` 二维子资源范围，计算存活周期并缓存拓扑计划（`Plan`）。
5. **RHI 准备、异步计算分流与提交**（[src/rhi/mod.rs](../../src/rhi/mod.rs)）：在帧槽内复用容量兼容缓冲与 `ImageArena` 瞬态别名图像，按 `PassCostHistory` 实测 GPU 时间戳评估异步计算队列收益，插入精确屏障与时间线信号量后提交显示或离线回读。

## 核心模块职责与入口

| 模块 | 核心职责与所有权边界 | 代码入口 |
| --- | --- | --- |
| 世界与组件池 | `World`/`Entities` CoW 内存布局、8B `ComponentSet`、`TypedPool` 稀疏集、8 纪元 `Journal`、直接/暂存修改与原子回滚。 | [src/scene.rs](../../src/scene.rs) · [world-runtime.md](world-runtime.md) |
| 调度器与时钟 | 多频固定时钟债务上限、组件/资源/实体级变换冲突分批、两级并行暂存提交与性能剖析。 | [src/engine/schedule.rs](../../src/engine/schedule.rs) · [world-runtime.md](world-runtime.md) |
| Mover、UAF 与物理 | 输入空间解析、根运动权限（`MotionPolicy`）、扫掠碰撞 BVH、弹簧/旋转台、RVO 人群与 UAF 姿态虚拟机。 | [src/movement.rs](../../src/movement.rs) · [src/animation.rs](../../src/animation.rs) · [src/physics.rs](../../src/physics.rs) · [character-motion.md](character-motion.md) |
| 增量提取与蒙皮 | 变换脏传播、子步 TRS 插值、角色空间蒙皮调色板与 GPU 几何图集增量同步。 | [src/render/scene.rs](../../src/render/scene.rs) · [extraction.md](extraction.md) |
| RDG 与 Vulkan RHI | 子资源依赖图、SPIR-V 反射、管线磁盘缓存、描述符堆、瞬态别名与多队列时间线同步。 | [src/rdg.rs](../../src/rdg.rs) · [src/rhi/mod.rs](../../src/rhi/mod.rs) · [render-graph.md](render-graph.md) |
| 流式驻留与音频 | CPU 32 m 区域/迟滞碰撞流式、GPU 64 KiB 虚拟页（Host/DirectStorage、早发布、显存背压）、`UploadAtlas`/`Rows` 与音频混音。 | [src/scene/regions.rs](../../src/scene/regions.rs) · [src/streaming.rs](../../src/streaming.rs) · [entity-resource-streaming.md](entity-resource-streaming.md) · [audio.md](audio.md) |

旗舰场景 `citadel`（[src/experiments/citadel.rs](../../src/experiments/citadel.rs)）复用合成装配层（[src/experiments/composition.rs](../../src/experiments/composition.rs)）在同一世界中同时挂载森林、水体、多动作角色群、IBL 与 ReSTIR 模块，支持通过控制台 `feature <模块> on|off` 热切换，验证参见 [tests/render_pipeline.rs](../../tests/render_pipeline.rs)。
