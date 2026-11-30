# 增量场景提取、角色空间蒙皮与高刷子步插值

`SceneExtractor`（[src/render/scene.rs](../../src/render/scene.rs)）运行在构建线程，负责把 `Arc<World>` 的变更日志增量转换为渲染图可直接消费的不可变 `Snapshot`，避免每帧全量遍历十万级实体树。

## 增量同步与叶节点快速路径

- **游标驱动增量更新**（[incremental.rs](../../src/render/scene/incremental.rs)）：提取器持有上一帧的世界变更游标 `ChangeCursor`。常规帧仅重算脏子树的世界变换、脏材质/光源表与受影响的蒙皮实例；若发生游标失步或世界替换，则自动回退至冷启动全量提取，两者输出由 [tests/ecs_extraction.rs](../../tests/ecs_extraction.rs) 严格断言一致。
- **叶节点物理编辑隔离**（[leaf_edits.rs](../../src/render/scene/leaf_edits.rs)）：流式区域装卸碰撞盒或刚体模拟仅修改无子节点的叶实体时，提取器走叶节点快速路径，不触发全树拓扑重排。
- **扩展快照组件（`SnapshotComponent`）**：实验模块可注册自定义快照提取器，与核心提取共享增量脏集；网格、簇层级与逆绑定矩阵由 GPU 几何图集（`GeometryAssets`）按资产实体 ID 去重驻留。

## 固定步长时钟的高刷子步渲染插值

当物理与角色模拟运行在 60 Hz 固定时钟而显示器运行在 120/144/165 Hz 时，若直接渲染离散子步矩阵会产生周期性拍频卡顿。引擎通过 `substep_history` 与 `clock_alpha` 提供零延迟感官抖动的渲染插值：

1. **子步前位姿捕获**：固定时钟 $C$ 开始执行子步时清理该时钟旧记录；子步内首次通过 `set_pose` 或 `publish_pose` 改写某实体的 `local` 矩阵时，自动将改写前的位姿分解为 `TransformTRS` 存入 `world.substep_history[id] = (C, prev_trs)`（[schedule/context.rs](../../src/engine/schedule/context.rs)）。
2. **剩余相位发布与瞬移保护**：`Schedule::tick` 结束时为每个固定时钟写入归一化剩余相位 $\alpha_C = \text{clamp}(\text{remainder} / \text{step}, 0, 1)$；任何通过 `World::set_local` 执行的显式瞬移都会立即清除该实体的插值历史（[scene/changes.rs](../../src/scene/changes.rs)），杜绝跨空间拉扯残影。
3. **跨无步进渲染帧的平滑提取**：启用 `SceneExtractor::set_substep_interpolation(true)`（交互窗口默认开启，可通过控制台 `interp on|off` 切换；离线锁步录制默认关闭以保持精确帧对齐）后，`World::interpolated_local` 对位移与缩放做线性插值、对旋转做最短弧 `Quat::slerp`。即使某渲染帧未触发新的 60 Hz 物理子步，只要 `clock_alpha` 推进，提取器也会自动重算受插值实体的世界矩阵与蒙皮调色板。

## 角色空间蒙皮（`PoseSpace`）与视觉预算（`VisualBudget`）

- **根空间解耦**（[pose_space.rs](../../src/render/scene/pose_space.rs)）：每个蒙皮实例记录其所属 `MOTION_POLICY` 运动根 `palette_root`。关节矩阵在相对于 `palette_root` 的角色局部空间中求值并乘以逆绑定矩阵；当远景角色仅发生根部平移或转向而关节局部变换未变时，调色板直接复用缓存，零矩阵重算。
- **远景人群轮转预算**：通过控制台 `motionbudget N` 配置每帧最多重算的非聚焦纯视觉角色数时，聚焦受控角色与启用物理接触 IK 的角色始终每帧精确更新，其余远景装饰角色按轮转游标分摊重算并在数帧内追平最新姿态。
