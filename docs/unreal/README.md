# 与 Unreal Engine 5.8 / UE6 的架构对照

本文对照 Unreal Engine 5.8（含实验性 Mover 2.0、UAF / AnimNext、Nanite Foliage 与 MegaLights / Lumen 路线）梳理 Render Lab 在同类问题上的架构取舍与代码入口。

## 子系统逐项对照

| 领域 | Unreal Engine 5.8 / UE6 方案 | Render Lab 当前实现 | 代码入口 |
| --- | --- | --- | --- |
| **运动框架（Mover）** | Mover 2.0：输入生产 `FMoverInputCmdContext` → 模式模拟生成 `FProposedMove` → 后端提交 `FMoverSyncState`，支持相机相对与重力方向任意化。 | `MovementControls`（`InputSpace::CameraRelative` + `FacingMode::{OrientToMovement, Strafe}`）→ 60 Hz `Prepare` 产出带单调步号的 `ProposedMotion`（含零跨步延迟扶手 `GripSupport`）→ 物理求解器提交 `ResolvedMotion`；`MotionPolicy` + `RootWriter` 编译/装配期静态杜绝双源写根冲突。 | [src/movement.rs](../../src/movement.rs) · [movement/character.rs](../../src/movement/character.rs) |
| **动画系统（UAF / AnimNext）** | UAF：以可组合 `TraitStack`（`Base` / `Additive` / `Override`）取代传统状态机蓝图，经 `IUpdate` 遍历生成任务计划再在 `TransformArray` 上执行 `IEvaluate`，通过 `MoverDataInterface`、`SyncGroup` 与 `InjectionSite` 通信。 | `src/animation/` 原生实现声明式 `PoseGraph { parameters, base, traits }`，编译融合相邻旋转层；运行期 `PoseProgram::update` 读取 `MoverDataInterface`、`ParameterBag`、`SyncGroupTable`、`InjectedPose` 与三级 `SimLod` 输出字节码 `EvaluationPlan`，在 `TransformTRS` 空间执行稀疏子树 FK、1D BlendSpace、局部叠加与 C1 惯性化。 | [src/animation/graph.rs](../../src/animation/graph.rs) · [src/animation/vm.rs](../../src/animation/vm.rs) |
| **物理、人群与次级肢体** | Chaos 刚体/角色约束、MassCrowd 避障、Chaos Cloth / RigidBody AnimNode（RBAN）次级物理骨骼。 | 共享 `CollisionWorld` 扫掠盒体 BVH、任意六面 `SupportFace`、`SpringSet` 多占据者确定性踏板归约、`AngularBody` 李群中点陀螺积分、`CrowdSnapshot` RVO 避障 + 胶囊体分离，以及含 `TorsoCapsule` 自碰撞与保扭转回写的 120 Hz XPBD `LimbIsland`。 | [src/physics.rs](../../src/physics.rs) · [physics/articulation.rs](../../src/physics/articulation.rs) |
| **层级簇、体素植被与流式** | Nanite 网格簇 DAG + Nanite Foliage 远景体素立体表示 + 虚拟纹理流式池。 | 近景 `VK_EXT_mesh_shader` 三角形簇 + 远景保叶面积法线分布的 4³ 稀疏体素砖块 Compute DDA 光栅；三级区域/碰撞/GPU 页流式驻留确保角色在未就绪区块前自动挂起时钟而不穿地。 | [experiments/clusters.rs](../../src/experiments/clusters.rs) · [src/streaming.rs](../../src/streaming.rs) |
| **全局光照与虚拟阴影** | Lumen（屏幕空间追踪 + 表面缓存 / 硬件光追）+ 16×16 Clipmap VSM（静态与动态页分离缓存）。 | Reverse-Z 64 位可见性缓冲 + ReSTIR DI + GI-1.2（7 步 `intersectScreen` 屏幕深度预追踪 + 硬件 `rayQueryEXT` 世界哈希辐射度缓存）+ 共享 5 级 Clipmap VSM（同时支持森林代理与动态蒙皮角色脏页增量光栅）。 | [experiments/light_stack.rs](../../src/experiments/light_stack.rs) · [render/vsm.rs](../../src/render/vsm.rs) |
| **ECS、RDG 与 Groom** | MassEntity 原型块存储、UE RDG 子资源屏障与瞬态别名、Niagara Groom XPBD Cosserat 杆发丝。 | `TypedPool` CoW 稀疏集稠密列 + 高刷 `clock_alpha` 子步渲染插值；RDG 字节区间与 `(mip, layer)` 子资源追踪、`ImageArena` 瞬态图像别名、SPIR-V 反射与基于实测 GPU 时间戳的异步计算分流；120 Hz GPU XPBD 引导发丝模拟。 | [scene/pool.rs](../../src/scene/pool.rs) · [src/rdg.rs](../../src/rdg.rs) · [experiments/hair.rs](../../src/experiments/hair.rs) |

## 核心设计取舍总结

- **确定性与可回滚优先**：相比通用商业引擎允许脚本在任意回调中直接改写 Actor 变换，Render Lab 通过 `SystemContext` 暂存写入、固定时钟截止时间排序与单子步失败原子回滚，使多线程调度、存档续跑与离线录制在单 worker 与 16 worker 下保持严格可复现。
- **按实验复杂度裁剪抽象**：保留 UAF `TraitStack` 两阶段 VM、Mover 请求/决议契约、RDG 子资源别名与通用 VSM 等决定扩展上限的核心机制，同时避免引入重量级编辑器反射或复杂凸多面体 GJK/EPA 求解器，保持全栈代码精炼可验证。
