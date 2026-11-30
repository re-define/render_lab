# Mover、UAF 动画与物理系统协同架构

Render Lab 将**运动意图（Mover）、共享物理世界（Physics）与面向数据的虚幻风格动画框架（UAF / AnimNext）**解耦为单向数据流闭环，在同一 60 Hz 固定时钟内完成零跨步延迟的运动、碰撞与骨骼求值。

## 全局交互拓扑与阶段顺序

在 `character` 60 Hz 固定时钟域（[contact.rs](../../src/experiments/motion/silver/contact.rs)）中，每个子步严格按以下 4 个拓扑阶段执行 5 个模拟系统：

```mermaid
flowchart TD
    I["UI / 控制台输入: MovementControls (InputSpace + FacingMode)"] --> P
    subgraph Clock60["60 Hz 固定子步 (character_clock)"]
        T["阶段 1: Turntables (旋转支撑驱动)"] --> C["阶段 2: Shared character collision BVH (CHARACTER_COLLISION)"]
        RPrev["上一子步 ResolvedMotion + CROWD_SNAPSHOT"] --> P["阶段 1/2 并行: Prepare (动作匹配 + RVO 转向 + 零延迟翻越 palm_load)"]
        P -->|"ProposedMotion (step, RootMotionRequest, GripSupport)"| D["阶段 3: Character Dynamics (胶囊体扫掠 + 斜坡牵引 + SpringSet 归约 + 人群分离)"]
        C --> D
        D -->|"提交 actor 根位姿 + ResolvedMotion + CROWD_SNAPSHOT"| U["阶段 4: DisplayPose (MoverDataInterface -> UAF IUpdate -> EvaluationPlan -> IEvaluate)"]
        C -->|"Solid 障碍盒"| U
    end
    U -->|"publish_pose + substep_history"| E["渲染提取: TransformTRS 子步插值 + 角色空间蒙皮调色板"]
```

## 跨模块交换状态与所有权边界

| 数据契约 / 资源键 | 生产者 → 消费者 | 坐标空间与职责 |
| --- | --- | --- |
| `MoveContext`（`InputSpace` + `FacingMode`） | [movement.rs](../../src/movement.rs) → `LinearControl` / `silver::State` | 将键盘或摇杆意图从父局部空间或相机水平参考系（`CameraRelative { yaw }`）投影至受控实体父空间，区分朝向速度方向（`OrientToMovement`）与锁定镜头横移（`Strafe`）。 |
| `ProposedMotion`（`engine.character.proposed_motion`） | `Prepare` → `dynamics::Integrate` | 携带单调递增步号 `step`、目标父空间根变换 `RootMotionRequest`、模式切换继承速度及当前子步实时计算的扶手支撑载荷 `Option<GripSupport>`；动画阶段**绝不直接写根矩阵**。 |
| `CollisionWorld`（`CHARACTER_COLLISION` / `LINEAR_COLLISION`） | [physics/world.rs](../../src/physics/world.rs) → 角色与刚体求解器 | 缓存世界盒体 BVH、上一子步扫掠历史（`history.rs`）、六面最优可走支撑面（`SupportFace`）与旋转台角速度。 |
| `SpringSet`（`lab.physics.spring_plate`） | [physics/platforms.rs](../../src/physics/platforms.rs) | 每个子步预积分世界中所有弹簧踏板一次，并行收集刚体或角色接触冲量后按实体 ID 确定性归约，消除多占据者顺序依赖。 |
| `ResolvedMotion`（`engine.character.resolved_motion`） | `dynamics::Integrate` → `DisplayPose` & 下一子步 `Prepare` | 发布本子步真实落地的父空间根矩阵、速度、支撑体 ID、支撑面速度、阻挡法线与局部 `SupportFace` 切片。 |
| `MoverDataInterface` + `ParameterBag` + `SyncGroupTable` | `DisplayPose` → `PoseProgram::update`（UAF `IUpdate`） | 将物理求解真值（平面速度、转速、着地标志、落地冲量、`SimLod`）与黑板参数、步态主相位（`gait_phase`）传入 UAF 虚拟机生成 `EvaluationPlan`。 |

## 三条运动路径的统一协同

1. **通用刚体路径（`movement` 时钟）**：[movement/linear/integrate.rs](../../src/movement/linear/integrate.rs) 驱动所有挂载 `LinearBody` 的实体。受控动力学刚体仅更新 `target_velocity`，保留外部爆炸/撞击冲量并按 `max_acceleration * dt` 施加有界水平牵引，与 `LINEAR_COLLISION` 世界碰撞体、`SpringSet` 弹簧踏板及 `AngularBody` 陀螺进动耦合。
2. **独立运动学角色路径（`silver-motion` 时钟）**：未挂载接触控制器的角色由 [silver/playback.rs](../../src/experiments/motion/silver/playback.rs) 在 60 Hz 固定时钟上运行临界阻尼局部轨迹积分、24 维 PCA/KD 动作匹配检索与 C1 惯性化过渡，经 `RootMotionRequest::resolve` 直接提交运动学根变换与关节位姿。
3. **物理接触角色路径（`character` 时钟）**：挂载 `contact::SETTING` 的角色将根运动委托给 `dynamics::Integrate`，展示骨架由 [display_pose.rs](../../src/experiments/motion/silver/contact/display_pose.rs) 在 `TransformTRS` 空间执行 UAF `TraitStack` 字节码（遮罩混合、1D 混合空间、局部叠加、运行时槽位注入、XPBD 物理肢体与解析手足 IK），详见算法手册 [animation-physics.md](../algorithms/animation-physics.md)。
