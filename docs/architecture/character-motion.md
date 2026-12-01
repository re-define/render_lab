# Mover、UAF 动画与物理系统协同架构

Render Lab 将**运动意图与角色移动器（Mover）**、**共享物理世界（Physics）**与**对齐虚幻 UAF（AnimNext）的面向数据动画框架（Animation）**解耦为单向无环数据流，在同一 60 Hz 固定时钟内完成意图生成、刚体/角色动力学求解与后物理骨骼求值。

核心能力全部沉淀在引擎核心层，**不依赖任何实验场景代码**：

| 引擎核心层 | 目录与入口 | 职责 | 场景层扩展方式 |
| --- | --- | --- | --- |
| **Mover** | [src/movement.rs](../../src/movement.rs)、[movement/character/](../../src/movement/character.rs)、[movement/linear/](../../src/movement/linear.rs) | 输入参考系投影、根运动权限裁决、普通刚体积分器与通用物理角色求解器（`CharacterMover`）。 | 任意场景编写生产者系统写入 `ProposedMotion` 即可接入。 |
| **Physics** | [src/physics.rs](../../src/physics.rs)、[physics/world.rs](../../src/physics/world.rs)、[physics/kinematic.rs](../../src/physics/kinematic.rs)、[physics/platforms.rs](../../src/physics/platforms.rs)、[physics/crowd.rs](../../src/physics/crowd.rs)、[physics/articulation.rs](../../src/physics/articulation.rs) | 扫掠盒体 BVH、六面可走支撑面、共享胶囊体滑移内核、逐块可配弹簧踏板与旋转台、均匀空间网格人群避障/分离、陀螺刚体与质量加权 XPBD 肢体岛。 | 纯组件驱动（`BoxCollider`、`Capsule`、`Spring`、`TURNTABLE`、`AngularBody`）。 |
| **UAF Animation** | [src/animation.rs](../../src/animation.rs)、[animation/vm.rs](../../src/animation/vm.rs)、[animation/ik.rs](../../src/animation/ik.rs)、[animation/physical.rs](../../src/animation/physical.rs) | `TransformTRS` 无分解骨骼求值、`TraitStack` 姿态图编译、两阶段 `IUpdate/IEvaluate` 虚拟机、连续相位 1D 混合空间、真 C1 惯性化、通用双骨骼手足 IK、XPBD 物理肢体层与开放 `PoseOperator` 注册表。 | JSON 姿态资产 + 宿主向 `ProceduralRegistry` 注册自定义程序化节点。 |

`Silver Wolf` 接触场景（[contact.rs](../../src/experiments/motion/silver/contact.rs)）仅作为上层玩法适配层，负责动作匹配检索、障碍场翻越策略与控制台命令，不持有物理求解或通用 IK 代码。

---

## 1. 多频时钟与帧循环时序

重力、动量与动画不在渲染帧或窗口输入事件里直接推进，而由多频固定时钟调度器 [src/engine/schedule.rs](../../src/engine/schedule.rs) 统一驱动：

```mermaid
flowchart LR
    F["主循环每帧 dt"] --> A["按时钟累加余量<br/>超过 max_steps×step 丢弃整步防雪崩"]
    A --> B["按最早到期截止时间交错派发子步"]
    B --> C1["60 Hz movement 时钟<br/>普通刚体 LinearBody + AngularBody"]
    B --> C2["60 Hz character 时钟<br/>物理角色 Mover + UAF 动画"]
    B --> C3["60 Hz silver-motion 时钟<br/>无物理独立运动学角色"]
    B --> C4["120 Hz hair / 每帧 effects & wind"]
    C1 & C2 & C3 --> D["记录本子步前原始 Mat4 到 substep_history<br/>写入各时钟剩余相位 clock_alpha ∈ [0, 1)"]
    D --> E["渲染提取线程 SceneExtractor<br/>按 clock_alpha 做 TransformTRS 插值"]
```

- **高刷显示（如 144 Hz）**：未攒够 `1/60 s` 的渲染帧不跑物理与动画子步；提取器仅在开启子步插值时，惰性将 `substep_history` 中的起始 `Mat4` 与当前 `entity.local` 分解为 `TransformTRS` 并按 `clock_alpha` 插值，消除 60 Hz 模拟在 144 Hz 屏幕上的拍频抖动，且在未插值或模拟提交阶段零矩阵分解开销。
- **低帧率追赶（如 30 Hz）**：单帧内连续执行多个固定 `dt = 1/60 s` 子步（上限 `max_steps = 8`），重力、动量与跳跃轨迹与渲染帧率完全无关。
- **确定性回滚与并批**：每个固定子步被视作一次事务；同一子步内按读写声明自动切分无冲突并行批次，任一系统失败时原子回滚实体变换、组件、资源与 `substep_history`。

---

## 2. 单个 60 Hz 角色子步的精确时序

在一个 60 Hz `character` 子步中，**动画被物理求解切分为“物理前意图”与“物理后最终姿态”两段**，整个子步严格按 4 个拓扑阶段执行：

```mermaid
flowchart TD
    IN["UI / 控制台输入<br/>MovementControls (InputSpace + FacingMode)"] --> P
    PREV["上一子步反馈（滞后 1 步 = 16.7 ms）<br/>ResolvedMotion + CROWD_SNAPSHOT"] --> P

    subgraph STEP["单个 60 Hz 固定子步（CharacterPhysics）"]
        direction TB
        T["阶段 1: Turntables<br/>推进运动学旋转台偏航角"] --> BVH["阶段 2: Shared character collision BVH<br/>发布 CHARACTER_COLLISION 扫掠快照"]
        P["阶段 1/2 并行: 生产者（如 Prepare）<br/>① 读输入与上一子步真实速度/阻挡法线<br/>② RVO 人群转向 + 24D 动作匹配采样基础姿态 c.source<br/>③ 算期望根目标、起跳 Launch、当步弹道预估扶栏 palm_load<br/>④ 发布 ProposedMotion（绝不写根与骨骼）"]

        BVH --> M
        P -->|"ProposedMotion (step, root, launch, grip)"| M

        M["阶段 3: 核心 CharacterMover（唯一算重力、动量与写根矩阵）<br/>① SpringSet 预积分全部弹簧板<br/>② 并行求解全员根动力学：载体冲量 → 起跳/斜坡牵引 → 重力/升力积分<br/>   → 扫掠撞墙 → 支撑面/落板冲量 → 落地事件<br/>③ 确定性归约弹簧板冲量 + PlanarGrid 人群胶囊分离<br/>④ 仅刷新局部接触弹簧面 → 提交 actor 根变换、ResolvedMotion、CROWD_SNAPSHOT"]

        M -->|"ResolvedMotion（本子步物理真值 + MotionEvents）"| U
        BVH -->|"附近 Solid 障碍盒"| U
        P -.->|"基础姿态底稿 c.source & gait_phase"| U

        U["阶段 4: UAF 显示求值（如 DisplayPose）<br/>① 用 MotionEvents 同步起跳/空中跳帧拉伸/落地对齐<br/>② 填充 MoverDataInterface 与 SyncGroupTable<br/>③ UAF IUpdate：BlendSpace1D 连续相位 LayerPhases + SimLod 裁剪 → EvaluationPlan<br/>④ UAF IEvaluate（TransformTRS 空间）：遮罩/叠加 → C1 惯性化 → XPBD 物理肢体（吃本步重力）<br/>   → 双脚锁死与骨盆 IK（吃本步支撑面）→ 手部/扶栏 IK → 自定义 PoseOperator<br/>⑤ publish_pose_with 一次性提交全套骨骼"]
    end

    U -->|"substep_history + PublishedPose"| R["渲染提取（增量蒙皮调色板 + 子步插值）"]
```

### 2.1 重力、动量与动画的精确发生时刻

1. **物理前（阶段 1–2）**：
   - 输入回调只写入控制意图（如 `LinearBody.target_velocity` 或 `silver::State.world_drive`），不改写动量。
   - 生产者只产出 `ProposedMotion`（含严格递增步号 `step = prev.step + 1`）与内部基础动画底稿 `c.source`；此时还没有本子步重力与碰撞结果，因此绝不直接修改实体根矩阵。
2. **物理中（阶段 3，`CharacterMover`）**：
   - **唯一**改写角色根 `particle.momentum` 与实体根变换 `entity.local` 的阶段。
   - 内部严格按 **载体速度同步 → 起跳或有界牵引 → 重力（与扶栏升力）解析积分 → 撞墙法向动量裁剪 → 地面/弹簧板接触冲量 → 人群胶囊分离法向清零** 的顺序推进动量。
3. **物理后（阶段 4，`DisplayPose`）**：
   - 角色根位置与根动量已经冻结，只通过 `ResolvedMotion` → `MoverDataInterface` 只读传入动画系统。
   - 次级物理肢体（`PhysicalLimbs` / `LimbIsland`）在此阶段读取 `ResolvedMotion.gravity` 和本子步局部 `surfaces`、`solid_boxes`，以内部 $\ge 120\text{ Hz}$ 小步求解手臂/腿部次级动力学，但不反向改写角色根动量。

### 2.2 零延迟通道 vs 刻意滞后 1 子步的反馈环

| 数据流 | 延迟 | 设计原因 |
| --- | --- | --- |
| 根位姿 / 速度 / 重力 / 支撑面 / 落地冲量 → 同子步 UAF 参数、足 IK、物理肢体 | **0 子步** | 保证脚掌贴地、骨盆高度、碰撞推手与物理胶囊体在同一渲染帧严格对齐，无错位漂移。 |
| 起跳 / `landing_eta` / 落地事件 → 同子步跳跃动画拉伸与着地帧对齐 | **0 子步** | 避免起跳或着地晚一帧触发导致视觉浮空或穿地。 |
| 扶栏手掌承重 `palm_load` → 同子步重力减载 `GripSupport` | **0 子步** | 物理前用求解器自身 `m.gravity.y` 做弹道预估构建临时姿态，消除跨步高度漂移（手掌误差 $< 1\text{ mm}$）。 |
| 真实速度 / 撞墙法线 / 脚锚定状态 → 下一子步动作匹配与转向 | **1 子步（16.7 ms）** | 打破“选帧 ↔ 物理结果”循环依赖，保持单向无环 DAG。 |
| `CROWD_SNAPSHOT`（全员世界位置与速度）→ 下一子步 RVO 避障 | **1 子步（16.7 ms）** | 避免角色间互相读写竞争，使 `Prepare` 与 `CharacterMover` 主体均可全员无锁并行。 |

---

## 3. 跨模块数据契约与所有权边界

| 组件 / 资源键 | 所在模块 | 生产者 → 消费者 | 坐标空间与持久化说明 |
| --- | --- | --- | --- |
| `MoveContext`（`InputSpace` + `FacingMode`） | [src/movement.rs](../../src/movement.rs) | UI / 控制台 → `MovementDriver` | 将 `(side, forward)` 从父空间或相机偏航系投射至受控实体父空间。 |
| `MotionPolicy`（`engine.motion.policy`） | [motion_policy.rs](../../src/scene/motion_policy.rs) | 场景装配 / 运行时切换 → 全局校验与各求解器 | 强制单写入者：`Static/Movable × Off/QueryOnly/Simulated`，持久化至场景 JSON。 |
| `LinearBody`（`engine.motion.linear_body`） | [movement/linear.rs](../../src/movement/linear.rs) | 场景 / `LinearControl` ↔ `Linear motion` | 父空间质量、动量、目标速度、恒定加速度、恢复系数 `restitution`、上步支撑 `support`，持久化。 |
| `CharacterBody`（`engine.character.body`） | [movement/character/body.rs](../../src/movement/character/body.rs) | 场景 / 命令 ↔ `CharacterMover` | 父空间质点、重力、起跳冲量、胶囊体、人群分离开关、可配 `MoverSettings` 与上步面历史，持久化。 |
| `ProposedMotion`（`engine.character.proposed_motion`） | [movement/character.rs](../../src/movement/character.rs) | 任意角色生产者 → `CharacterMover` | 编号 `step` 强制每子步消费一次（重复或过期直接报错），含 `RootMotionRequest`、`inherited_velocity`、`Launch`、`GripSupport`、`track_landing`。 |
| `ResolvedMotion`（`engine.character.resolved_motion`） | [movement/character.rs](../../src/movement/character.rs) | `CharacterMover` → UAF 求值 & 下一步生产者 | 本子步实际根矩阵、速度、重力、支撑体与支撑速度、阻挡法线、`MotionEvents`（持久化）以及重建后的局部 `surfaces`（跳过序列化）。 |
| `CollisionWorld`（`CHARACTER_COLLISION` / `LINEAR_COLLISION`） | [physics/world.rs](../../src/physics/world.rs) | 碰撞发布器 → `kinematic` 扫掠内核 & 物理肢体 | 瞬态共享 `Arc` 资源；跨结构重绑时按实体 ID + `incarnation` 保留移动平台历史。 |
| `Spring` / `SpringSet`（`lab.physics.spring_plate`） | [physics/platforms.rs](../../src/physics/platforms.rs) | 角色时钟（优先）或刚体时钟独占提交 | 逐块配置质量/刚度/阻尼/行程；角色存在时 `movement` 时钟将其视作运动学支撑，杜绝跨时钟双写。 |
| `CROWD_SNAPSHOT`（`engine.physics.crowd_snapshot`） | [physics/crowd.rs](../../src/physics/crowd.rs) | `CharacterMover` → 下一步转向 | 世界空间角色代理列表 + `PlanarGrid` XZ 均匀哈希网格。 |
| `SIM_LOD_CONFIG` / `PROCEDURAL_REGISTRY` | [animation/data_interface.rs](../../src/animation/data_interface.rs)、[animation/vm.rs](../../src/animation/vm.rs) | `Engine` / 宿主 → UAF `IUpdate` & `IEvaluate` | 相机位置、焦点角色、LOD 距离阈值与自定义 `PoseOperator` 注册表。 |

---

## 4. 三条运动路径的职责分工

1. **普通刚体路径（`movement` 60 Hz 时钟）**：[movement/linear/integrate.rs](../../src/movement/linear/integrate.rs) 驱动所有挂载 `LinearBody`（及可选 `AngularBody`、`LinearControl`）的实体，经共享 `physics::kinematic::slide_capsule` 与世界盒体及弹簧板交互；`World::install_motion_providers` 禁止同一实体同时挂载 `LinearBody` 与 `CharacterBody`。
2. **独立运动学角色路径（`silver-motion` 60 Hz 时钟）**：未启用物理接触的角色由 [silver/playback.rs](../../src/experiments/motion/silver/playback.rs) 独立运行临界阻尼轨迹、动作匹配与 C1 惯性化，直接通过 `RootMotionRequest::resolve` 提交根与骨骼；与接触模式切换时自动无损交接父空间速度（见 [contact/modes.rs](../../src/experiments/motion/silver/contact/modes.rs)）。
3. **通用物理角色路径（`movement::character`）**：任何拥有 `CharacterBody` 的实体均可直接接入核心 `CharacterMover`（若场景需要支持热分离至另一时钟，可通过 `CharacterPhysics::with_actor_component` 指定活跃标记组件，否则默认直接以 `CHARACTER_BODY` 为成员集合）。

---

## 5. 最小独立接入示例（不依赖实验模块）

以下代码展示如何在任意新场景中装配一个自定义物理角色 + 自定义 UAF 程序化算子（完整可运行版本见 [tests/uaf_mover_physics.rs](../../tests/uaf_mover_physics.rs) 中的 `standalone_character_mover_works_without_scene_specific_modules` 与 `blend_space_phase_is_continuous_and_custom_pose_operator_runs_by_lod`）：

```rust
// 1. 生成带可配物理参数的通用角色实体
let mut body = CharacterBody::new(Vec3::new(0., 0.01, 0.));
body.particle.mass = 80.0;
body.jump_impulse = 80.0 * 2.8;
body.settings = MoverSettings {
    walkable_normal_y: 0.82, // 约 35° 真实人类可行走坡度上限
    air_control: 0.25,
    ..Default::default()
};
world.set_character_body(actor, body)?;
world.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;

// 2. 在任意 60 Hz 时钟安装自定义生产者 + 引擎核心 CharacterMover
let domain = FixedDomain { name: "custom-char", step: Duration::from_secs_f64(1. / 60.), max_steps: 4 };
schedule.add_fixed_system(domain, Arc::new(MyMotionProducer { actor }))?;
movement::character::install(&world, &mut schedule, CharacterPhysics::new(domain, &[MY_PRODUCER_KEY]))?;

// 3. 在 UAF PoseGraph 中通过名称挂载自定义程序化算子，并注册至 ProceduralRegistry
let mut registry = ProceduralRegistry::default();
registry.register("head_nod", Arc::new(MyHeadNodOperator));
world.simulation_resources.insert(PROCEDURAL_REGISTRY, Arc::new(registry));
```

有关各模块的数学公式、数据结构、参数选型与性能剖面，详见 [animation-physics.md](../algorithms/animation-physics.md)。
