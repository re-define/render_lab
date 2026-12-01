# ECS 世界、类型化组件池与多频时钟调度

引擎将所有持久化与模拟状态统一保存在写时复制（Copy-on-Write）的 `Arc<World>` 中（[src/scene.rs](../../src/scene.rs)），模拟线程推进新快照的同时，提取与渲染线程可无锁读取在途帧快照。

## `World` 存储模型与 `TypedPool`

- **实体与稀疏组件表**：`Entities`（[src/scene/changes.rs](../../src/scene/changes.rs)）维护持久化实体（`< regions::FIRST`）与区域流式实体。实体的原始 JSON 扩展属性使用空指针优化的 `ComponentSet`（空实体仅占 8 字节，见 [component_set.rs](../../src/scene/component_set.rs)）。
- **水合稠密列 `TypedPool`**：场景加载或装配恢复（`SceneConfiguration::restore`）时，`World::hydrate_components::<T>(key)` 将高频组件解码至 [src/scene/pool.rs](../../src/scene/pool.rs) 的稀疏集稠密列 `TypedColumn<T>`（内含 `Vec<Id>` 与 `Vec<Arc<T>>`）。稳态模拟通过 `Arc::make_mut` 原地更新组件值，零 JSON 编解码开销；保存场景时按需投影回 JSON，保证存档结构稳定。
- **细粒度变更日志**：每次位姿写入（`set_pose` / `publish_pose`）、组件增删改或层级调整都会追加带单调游标的变更记录，供增量提取器（`SceneExtractor`）精确消费；叶节点物理组件（如流式碰撞盒、`LinearBody`、`AngularBody`）的变更自动跳过无关渲染重绑。

## 根运动所有权契约（`MotionPolicy` 与 `RootWriter`）

为防止动画播放器、刚体求解器与角色动力学同时竞争同一个实体的局部根矩阵 `entity.local`，引擎通过 [src/scene/motion_policy.rs](../../src/scene/motion_policy.rs) 强制执行**单写入者契约**：
1. **`MotionPolicy = { mobility: Static | Movable, physics: Off | QueryOnly | Simulated }`**：正交表达“根部能否移动”与“是否参与物理查询或动力学积分”，提供 `STATIC`、`FIXED_COLLIDER`、`MOVING_COLLIDER`、`KINEMATIC` 与 `DYNAMIC` 五种预设组合。
2. **模块所有权与委托（`RootWriter`）**：模块注册时由 `World::install_motion_providers` 统一校验冲突（两个活跃 `RootWriter` 声明同一实体立即报错）。银狼动作播放器（`PLAYER`）通过 `.delegates_to(contact::SETTING)` 将挂载了接触控制器的角色根运动所有权显式移交给接触物理求解器；未挂载物理求解器的独立角色若被设为 `Simulated` 则拒绝运行。
3. **平滑权限切换**：运行期调用 `World::set_motion_policy` 在 `KINEMATIC` 与 `DYNAMIC` 间切换 `LinearBody` 时，自动在运动学 `target_velocity` 与动力学 `momentum = m * v` 之间无损交接父空间速度。

## 多频固定步长调度器（`Schedule`）

[src/engine/schedule.rs](../../src/engine/schedule.rs) 支持任意数量独立命名的固定频率时钟域（`FixedDomain`）与每帧系统交错运行：

| 时钟名称 | 步长与频率 | 最大追赶步数 `max_steps` | 挂载的核心系统 |
| --- | --- | --- | --- |
| `movement` | `1/60 s` (60 Hz) | `8` | `Linear body collision BVH` → `Linear motion`（含 `SpringSet` 与 `AngularBody`） |
| `silver-motion` | `1/60 s` (60 Hz) | `8` | 独立角色的 `Silver Wolf motion matcher` |
| `character` | `1/60 s` (60 Hz) | `8` | `Turntables` → `Shared character collision BVH` → `Prepare` → `Character mover` → `DisplayPose` |
| `hair` | `1/120 s` (120 Hz) | `16` | GPU/CPU 引导发丝状态推进与风场参数同步 |
| *每帧域* | 随帧 `dt` | — | 植被风场（`wind`）、破碎与溶解时间轴（`effects`） |

- **确定性截止时间排序与防雪崩**：`Schedule::tick` 将外部 `dt` 累加进各时钟余量（超出 `max_steps * step` 的整步债务被丢弃但保留小数相位），每次总是挑选**最早到期**的子步推进世界时间，结果与帧率无关。
- **自动冲突分批、逐系统剖析与原子回滚**：计划编译器根据每个系统声明的组件、资源及精确实体变换读写集（`TransformTargets`）自动划分无冲突并行批次；开启 `Schedule::set_profiling(true)` 后可通过 `tick_profile()` 与 `system_profile()` 采集各系统求值与提交耗时。系统通过 `SystemContext` 暂存写入，子步末尾统一校验有限性并提交（`substep_history` 仅惰性保存原始 `Mat4`，零提交期 TRS 分解）；任一系统报错时，当前子步对 `World`、`substep_history` 与时钟游标的修改全部原子回滚，详见 [tests/simulation_schedule.rs](../../tests/simulation_schedule.rs)。
