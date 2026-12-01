# Mover、UAF 动画虚拟机与共享物理算法详解

本文是 Render Lab 运动、动画与物理三大核心子系统的完整技术参考，覆盖数学公式、数据结构、数值积分特性、物理参数依据与实测性能剖面。系统级时序与架构边界参见 [character-motion.md](../architecture/character-motion.md)。

---

## 1. Mover 系统（`src/movement/`）

### 1.1 输入空间投影与朝向模式（[src/movement.rs](../../src/movement.rs)）
原始平面移动输入 `AnalogMove { side, forward }` 首先被截断至单位圆盘 $\|\mathbf{u}\| \le 1$，再结合 `MoveContext { space, facing }` 投射到受控实体的父坐标系：

- **`InputSpace::ParentLocal`**：直接使用 `(u.x, u.y)` 作为父空间 XZ 意图。
- **`InputSpace::CameraRelative { yaw }`**：相机位于 $+\text{distance}\cdot(\sin\psi, \cdot, \cos\psi)$，水平前向与右向为：
  $$\mathbf{f}_{\text{cam}} = (-\sin\psi,\, 0,\, -\cos\psi), \quad \mathbf{r}_{\text{cam}} = (\cos\psi,\, 0,\, -\sin\psi)$$
  世界平面向量 $\mathbf{v}_w = u_x \mathbf{r}_{\text{cam}} + u_y \mathbf{f}_{\text{cam}}$ 沿祖先链累积变换 $M_{\text{parent}}$ 的逆矩阵变换到父局部坐标系并保持原输入模长；同时输出父空间相机前向 $\hat{\mathbf{f}}_{\text{local}}$ 供横移模式锁定朝向。
- **`FacingMode`**（在每个 60 Hz 子步根据实时偏航角 $\theta$ 刷新，见 [silver.rs](../../src/experiments/motion/silver.rs) `State::refresh_world_drive`）：
  - `OrientToMovement`：目标偏航 $\theta^* = \operatorname{atan2}(v_x, v_z)$，转角速率 $\dot{\theta} = \operatorname{clamp}(4.2\Delta\theta, -3.8, 3.8)\text{ rad/s}$；前向目标速度乘以对齐因子 $\max(\cos\Delta\theta, 0)$，180° 折返时先就地转身再加速，避免反向倒退滑步。
  - `Strafe`：角色朝向持续对准 $\hat{\mathbf{f}}_{\text{local}}$，输入向量正交分解到角色当前正前向与正右向，支持纯侧移与后退步态。

### 1.2 根运动权限裁决（`RootMotionRequest::resolve_body`）
所有根运动生产者（动画、AI、控制器）只能提交期望矩阵 `RootMotionRequest(Mat4)`，由 `MotionPolicy` 决定最终写入实体变换矩阵的来源：
- `PhysicsParticipation::Simulated`：必须由物理求解器提交 `SolvedRoot { position, rotation }`，平移强制采用物理解（可选采用角动量求解器旋转），否则直接报错。
- `PhysicsParticipation::Off | QueryOnly`：严禁物理求解器写入平移；`Mobility::Static` 保持原矩阵，`Mobility::Movable` 直接采用提议矩阵。

### 1.3 普通刚体控制与积分（[movement/linear/](../../src/movement/linear.rs)）
`LinearBody` 独立保存运动学目标 `target_velocity` 与动力学动量 `momentum`，并追踪上步支撑体 `support: Option<Id>` 及碰撞恢复系数 `restitution` $\in [0, 1]$：
1. **输入不覆盖冲量**：`LinearControl`（[control.rs](../../src/movement/linear/control.rs)）仅设置 `target_velocity` 的水平分量，外部爆炸或偏心撞击注入的动量完整保留。
2. **地面/空中牵引授权**：[integrate.rs](../../src/movement/linear/integrate.rs) 计算控制权限 $\alpha_{\text{ctrl}}$（有支撑或零重力时为 $1$，受重力悬空时为 `air_control` $\in [0, 1]$，默认 `0`），按有界牵引更新水平动量：
   $$\Delta\mathbf{v}_{xz} = \operatorname{clamp\_len}\!\left(\mathbf{v}_{\text{target},xz} - \mathbf{v}_{xz},\; \alpha_{\text{ctrl}}\, a_{\max}\,\Delta t\right), \quad \mathbf{p} \leftarrow \mathbf{p} + m\,\Delta\mathbf{v}_{xz}$$
3. **碰撞与旋转耦合**：先调用 `Particle::advance(body.acceleration, dt)` 推进质心，再经 [collide.rs](../../src/movement/linear/collide.rs) 复用共享 `physics::kinematic::slide_capsule` 与 `support_faces` 解析墙面、地面与弹簧板接触（支持弹性反弹 `restitution`），最后推进可选 `AngularBody`。

### 1.4 通用角色根求解器（[movement/character/solve.rs](../../src/movement/character/solve.rs) & [system.rs](../../src/movement/character/system.rs)）
`CharacterBody` 以质点动量 + 竖直胶囊体代理建模，所有行为均可通过逐角色 `MoverSettings` 配置：

1. **载体速度同步**：若上步站在移动平台或旋转台上，首先补充平台速度变化带来的载体冲量 $\Delta\mathbf{p}_{\text{carrier}} = (\mathbf{v}_{\text{base}} - \mathbf{v}_{\text{base,prev}}) m$（弹簧板竖向起伏速度不计入载体冲量，交由接触冲量严格守恒处理）。
2. **起跳或有界牵引**（`apply_drive_and_launch`）：
   - 若着地且 `ProposedMotion.launch` 非空：按目标相对水平速度与 `jump_impulse * vertical_scale` 施加一次性起跳冲量，同时将反作用冲量 $-J_y / m_{\text{plate}}$ 记录到脚下弹簧板，并置 `events.launched = true`。
   - 否则计算期望水平速度 $\mathbf{v}_{\text{des}} = (\mathbf{x}_{\text{goal}} - \mathbf{x}_0)_{xz} / \Delta t$：
     - **斜坡着地**（$n_y < 0.9999$）：通过 `SupportFace::project_horizontal_velocity` 将 $\mathbf{v}_{\text{des}}$ 沿竖直方向投影至斜坡切平面以保持水平步速，且最大牵引冲量按斜坡法向支持力缩放为 $\mu\,m g\,n_y\,\Delta t$；
     - **平地着地**：牵引上限为 $\mu\,m g\,\Delta t$；
     - **悬空**：牵引上限为 `air_control` $\cdot \mu\,m g\,\Delta t$（默认 `0`，纯弹道）。
3. **重力与扶栏升力积分**：
   $$\mathbf{a} = (0,\, -g + f_{\text{grip}}\,g\,w_{\text{palm}},\, 0), \quad \text{调用 } \texttt{Particle::advance}(\mathbf{a}, \Delta t)$$
   若起跳或载体加速导致胶囊体超出初始查询包围盒，自动扩展 AABB 二次查询 `CollisionWorld::near` 防止高速穿薄墙。
4. **实心障碍滑移**：调用共享 `kinematic::slide_capsule`（按 `settings.walkable_normal_y` 与 `settings.wall_friction`），对阻挡面解除重叠并执行最多 4 次连续扫掠裁剪法向动量。
5. **支撑获取与落地冲量**（`resolve_support_contact`）：
   - 着地状态下允许在 $[y_0 - h_{\text{step}},\, y_0 + h_{\text{step}}]$ 内平滑上下台阶（默认 `max_step = 0.16 m`）；未命中或原本悬空时对全部候选面执行连续扫掠 `SupportFace::sweep` 取最早撞击时刻 $t \in [0, 1]$。
   - 命中瞬间施加两体有效质量接触冲量（落地摩擦 `landing_friction`，稳态行走摩擦 `0`），若为活动弹簧板则累加 $(-J_y / m_{\text{plate}},\, \Delta v\,\Delta t_{\text{rem}})$ 至 `SpringSet`。
   - 空中且请求 `track_landing` 时，为每个候选面求解二次方程 $y_0 + v_y t - \tfrac{1}{2}gt^2 = y_{\text{face}}$ 得到最早落地余时 `events.landing_eta`。
6. **全局归约与人群分离**（[system.rs](../../src/movement/character/system.rs)）：
   - 全员并行求解完成后按实体 ID 排序，确定性归约弹簧板冲量。
   - 调用 `physics::separate_capsules`（基于 `PlanarGrid` 均匀空间哈希）按质量反比推开水平重叠的角色胶囊体，并清零指向对方的法向动量分量。
   - 仅遍历每个角色**本地实际采样到的支撑面**刷新弹簧板最新高度（$O(\text{局部面})$，彻底消除 $O(N \times M)$ 膨胀），提交根变换、`ResolvedMotion` 与下一子步的 `CROWD_SNAPSHOT`。

---

## 2. UAF（AnimNext 对齐）动画系统（`src/animation/`）

### 2.1 `TransformTRS` 与通用人形骨架（[pose.rs](../../src/animation/pose.rs)、[rig.rs](../../src/animation/rig.rs)）
- **无矩阵分解管线**：关节全程以 `TransformTRS { translation: Vec3, rotation: Quat, scale: Vec3 }` 存储，避免高频四元数混合时反复执行极分解。
- **快速前向运动学与稀疏刷新**：对等比缩放节点采用 `mul_trs`（一次四元数乘法 + 向量旋转缩放），跳过 `Mat4` 乘法；局部旋转层或叠加层修改骨骼后，通过 `HumanoidRig::affected` 预计算受影响后代拓扑有序索引，调用 `RigPose::refresh` 仅刷新脏子树，最后统一调用一次 `RigPose::publish_matrices` 输出 `Vec<Mat4>`。
- **任意骨骼数与轴系重定向**：`HumanoidRig` 不限制骨骼数量（支持任意辅助骨、可选副手臂 `secondary_arm` 与自定义指尖 `FingerOverride`），通过 `RigMap` 中的 `ChannelBasis { parent, child }` 完成源动作库与目标骨骼的局部坐标系转换。

### 2.2 声明式 `PoseGraph`（`TraitStack`）与编译优化（[traits.rs](../../src/animation/traits.rs)、[graph.rs](../../src/animation/graph.rs)）
一份姿态资产由 1 个底层 `BaseTrait` 和有序叠加的 `StackedTrait` 列表构成，支持声明黑板默认参数 `parameters`：

```json
{
  "parameters": { "lean_weight": 0.5 },
  "base": {
    "trait": "blend_space1_d",
    "parameter": "mover.speed",
    "samples": [
      { "clip": "idle", "position": 0.0, "speed": 1.0 },
      { "clip": "walk", "position": 1.5, "speed": 1.0 },
      { "clip": "run",  "position": 3.5, "speed": 1.2 }
    ]
  },
  "traits": [
    { "trait": "additive_layer", "clip": "lean_add", "weight_param": "lean_weight", "mask": { "spine": 1.0 } },
    { "trait": "injection_site", "slot": "upper_hit" },
    { "trait": "inertialize" },
    { "trait": "procedural", "node": "head_nod", "max_lod": "medium" },
    { "trait": "physical_limbs" },
    { "trait": "foot_placement" },
    { "trait": "hand_ik" }
  ]
}
```

编译期（`PoseGraph::compile → PoseProgram`）完成 4 项静态优化与校验：
1. **名称到整数槽绑定**：所有片段名、骨骼遮罩通道名、程序化算子名在编译期校验并映射为 `usize` 索引，求值期零字符串查找。
2. **相邻局部混合层融合**：连续的 `MaskedOverlay` / `BlendSpaceOverlay` 合并为单个 `Operation::Blend(Vec<RotationLayer>)`，在 `PoseProgram.blend_op_indices` 预建 $O(1)$ 槽位索引，求值期零临时 `Vec` 分配且只刷新一次受影响子树。
3. **混合空间相位槽分配**：每个 `BlendSpace1D` 分配独占的 `phase_slot: usize`，用于 `LayerPhases` 持久化相位积分。
4. **单写入者校验**：重复声明 `Inertialize` 或同名程序化节点（包括简写 `PhysicalLimbs` / `FootPlacement` / `HandIk` 与显式 `Procedural`）在编译期直接拒绝。

### 2.3 两阶段虚拟机：`IUpdate → EvaluationPlan → IEvaluate`（[vm.rs](../../src/animation/vm.rs)）
- **数据接口与黑板**（[data_interface.rs](../../src/animation/data_interface.rs)）：
  - `MoverDataInterface` 暴露物理真值并自动提供内置参数：`mover.speed`（或 `speed`）、`mover.forward_speed`、`mover.side_speed`、`mover.yaw_rate`、`mover.grounded`、`mover.airborne`、`mover.landing_impulse`。
  - 参数解析优先级：`ParameterBag` 实例覆盖 → `PoseGraph.parameters` 资产默认值 → `MoverDataInterface` 内置物理量。
  - `SyncGroupTable`（[sync.rs](../../src/animation/sync.rs)）维护主从归一化步态相位 $[0, 1)$，使上身覆盖层或混合空间与底盘步态锁相。
- **阶段 1 — `IUpdate`（`PoseProgram::update`）**：
  - **连续相位 `BlendSpace1D`（`LayerPhases`）**：在区间 $[x_{\text{lo}}, x_{\text{hi}}]$ 计算插值权重 $\alpha$、等效周期长度 $L_{\text{eff}} = \operatorname{lerp}(L_{\text{lo}}, L_{\text{hi}}, \alpha)$ 与等效速率 $v_{\text{eff}}$。若绑定同步组则锁定主相位并写入槽位；否则按每子步增量连续推进：
    $$\phi_{k+1} = \left(\phi_k + \frac{\Delta t \cdot f_{\text{hz}} \cdot v_{\text{eff}}}{\max(L_{\text{eff}}, 1)}\right) \bmod 1$$
    彻底消除旧版按绝对时间 $\text{seconds}/L_{\text{eff}}$ 计算在速度突变时引起的脚步相位跳变，且 `LayerPhases` 支持随存档序列化恢复。
  - **三级 `SimLod` 任务裁剪**：
    - `SimLod::Full`（默认距离 $\le 28\text{ m}$ 或当前受控焦点角色）：60 Hz 全频动作检索、全部叠加/注入层以及 `max_lod >= Full` 的全部程序化节点。
    - `SimLod::Medium`（$\le 65\text{ m}$）：检索步幅降频至 `2×`，保留混合/叠加层与 `max_lod >= Medium` 节点（如 `foot_placement`），裁剪 `physical_limbs` 与 `hand_ik`。
    - `SimLod::Coarse`（$> 65\text{ m}$）：检索步幅 `4×`，骨架发布节流至 30 Hz（根运动仍保持 60 Hz），仅保留基础层、`Inertialize` 与显式标注 `max_lod: Coarse` 的节点。
- **阶段 2 — `IEvaluate`**：
  - 顺序执行 `EvaluationPlan` 字节码：`MaskedOverlay`、`BlendRun`（配合 2 槽 MRU 帧对旋转缓存 `SampleCache` 避免相邻层重复 slerp）、`Additive`（局部叠加 $\mathbf{q}_{\text{base}}\,(\mathbf{q}_{\text{ref}}^*\mathbf{q}_{\text{anim}})^w$）、`Inertialize` 与 `Procedural { node }`。
  - **开放扩展点**：除内置人形算子外，任何未知名称的 `Procedural` 节点自动委托至 `ProceduralRegistry::apply(name, pose, &ProceduralContext)` 调用宿主实现的 `PoseOperator::apply`。

### 2.4 真 C1 临界阻尼惯性化（[inertialize.rs](../../src/animation/inertialize.rs)）
对于切变瞬间关节最短弧轴角旋转差 $\mathbf{o}_0 = \operatorname{log}(\mathbf{q}_{\text{prev}}\mathbf{q}_{\text{dst}}^*)$（以及骨盆位置差）和切变前瞬间角/线速度 $\dot{\mathbf{o}}_0$，惯性偏移按解析临界阻尼方程在 `DEFAULT_DECAY_RATE` $k = 24\text{ s}^{-1}$ 下平滑归零（最长地平线 `0.4 s`）：
$$\mathbf{o}(t) = \bigl(\mathbf{o}_0 + (\dot{\mathbf{o}}_0 + k\,\mathbf{o}_0)\,t\bigr)\,e^{-kt}, \qquad \mathbf{o}(0) = \mathbf{o}_0, \quad \dot{\mathbf{o}}(0) = \dot{\mathbf{o}}_0$$
- **动作匹配切帧**（[silver/playback.rs](../../src/experiments/motion/silver/playback.rs)）：直接利用帧间前后差分计算真实 $\dot{\mathbf{o}}_0$。
- **LOD 升级平滑**（`InertialState::from_pose_cut_c1`）：角色处于 `Medium/Coarse` 时缓存上一发布姿态快照及间隔 `age`（`Full` LOD 下保持 `None`，零分配开销），升级瞬间估算真实出射角速度（钳制 $\le 12\text{ rad/s}$）与骨盆线速度（钳制 $\le 6\text{ m/s}$），做到位置与一阶导数同时连续。

### 2.5 引擎级通用 IK 与物理肢体层（[ik.rs](../../src/animation/ik.rs)、[physical.rs](../../src/animation/physical.rs)）
- **双脚贴地锁死与骨盆自适应（`animation::ik::place_feet`）**：
  - 当脚尖距支撑面净空小于 `lock_clearance`（`3.4 cm`）时，将支撑点变换至支撑体**局部坐标系**锚定，随移动/旋转/下沉平台同步移动而零滑步；当更换支撑体、抬脚净空 $> 5.2\text{ cm}$ 或水平漂移 $> 8.5\text{ cm}$ 时平滑释放权重。
  - 骨盆高度按指数滤波（$1 - e^{-18\Delta t}$）跟随双脚高低差均值，并受双腿伸直可达几何上限 `ceiling` 与 `[-0.15, 0.24] m` 约束，再对双腿调用解析余弦定理双骨骼 IK（`RigPose::solve`）并按支撑法线倾斜脚踝。
- **手部可达 IK（`animation::ik::reach_hand`）**：按肩到目标点距离在 `[0.58 m, 0.77 m]` 区间平滑启停（变化率限制 $3.2\text{ s}^{-1}$），通过指尖偏置反推腕部目标位姿与肘部极向量后求解双骨骼 IK。
- **部分物理肢体层（`animation::PhysicalLimbs`）**：以动画肩/髋为固定锚点，为单臂与双腿各维护一个 `LimbIsland`；默认躯干自碰撞胶囊半径 `torso_radius = 0.105 m`（可配置），求解后调用 `RigPose::aim_preserving_twist` 沿原始局部骨轴平行输运摆动四元数，保留前臂与小腿轴向扭转。

---

## 3. 共享物理系统（`src/physics/`）

### 3.1 扫掠盒体 BVH、跨重绑历史与六面 `SupportFace`
- **`CollisionWorld`（[world.rs](../../src/physics/world.rs)、[history.rs](../../src/physics/world/history.rs)）**：
  - 缓存活跃 `BoxCollider` 的世界/局部矩阵，以“当前帧 $\cup$ 上一子步”扫掠 AABB 构建或增量 `refit` BVH（[collision.rs](../../src/physics/collision.rs)）。
  - 场景增删无关碰撞体或修改层级导致数组索引重排时，`History::Remap` 通过实体 ID、父链拓扑与再生代数 `incarnation` 精确映射旧位姿，避免移动平台速度清零或复用实体 ID 产生虚假瞬移速度。
- **六面可走支撑选取（[support.rs](../../src/physics/support.rs)）**：
  - `SupportFace::from_box` 遍历单位盒 `±X / ±Y / ±Z` 全部 6 个局部面，选取世界法线朝上分量 $n_y$ 最大者；旋转盒体翻面后自动切换新顶面，并通过 `prior_pose_on` 在旧矩阵上追踪**同一材质面**计算中心线速度与角速度。
  - `SupportFace::with_min_normal_y` 支持在不重建 BVH 的情况下按逐角色 `MoverSettings::walkable_normal_y` 覆盖可走坡度上限。
- **共享胶囊体退穿模与连续扫掠（[kinematic.rs](../../src/physics/kinematic.rs)、[sweep.rs](../../src/physics/sweep.rs)）**：
  - `slide_capsule` 先对所有阻挡盒调用 `depenetrate_capsule`（浅层壳面最近点与深层 3 轴 SAT 分离轴）解除初始穿模，再执行最多 4 次连续 Minkowski 扫掠 `sweep_capsule` 逐面截断剩余位移与法向动量。

### 3.2 恒定加速度积分、弹性/摩擦接触与逐块可配 `SpringSet`
- **恒定加速度精确步进（`Particle::advance`，[src/physics.rs](../../src/physics.rs)）**：
  $$\mathbf{x}_{k+1} = \mathbf{x}_k + \left(\frac{\mathbf{p}_k}{m} + \frac{1}{2}\mathbf{a}\Delta t\right)\Delta t, \qquad \mathbf{p}_{k+1} = \mathbf{p}_k + m\mathbf{a}\Delta t$$
  恒定重力下自由抛体轨迹解析精确，无步长截断漂移。
- **两体有效质量弹性与摩擦冲量（`Particle::contact_with_restitution`）**：
  设相对速度 $\mathbf{v}_{\text{rel}} = \mathbf{v} - \mathbf{v}_{\text{sup}}$、法向分量 $v_n = \mathbf{v}_{\text{rel}}\cdot\mathbf{n} < 0$。当 $-v_n \le 0.35\text{ m/s}$ 时自动将有效恢复系数 $e_{\text{eff}}$ 归零以抑制静置微弹跳，否则取 $e_{\text{eff}} = \operatorname{clamp}(e, 0, 1)$：
  $$j_n = \max\!\left(\frac{-(1 + e_{\text{eff}})\,v_n}{m^{-1} + n_y^2\,m_{\text{sup}}^{-1}},\, 0\right), \qquad \mathbf{J} = j_n\mathbf{n} - \min\!\left(\frac{\|\mathbf{v}_t\|}{m^{-1} + \hat{t}_y^2\,m_{\text{sup}}^{-1}},\, \mu\,j_n\right)\hat{\mathbf{t}}$$
  对支持竖直自由度移动的弹簧板（$m_{\text{sup}} = m_{\text{plate}}$），施加反冲量 $-J_y / m_{\text{plate}}$，保证竖直方向两体总动量严格守恒。
- **逐块可配弹簧板 `Spring` 与确定性归约 `SpringSet`（[platforms.rs](../../src/physics/platforms.rs)）**：
  - 每块弹簧板通过半隐式 Euler 积分独立演化：
    $$v \leftarrow v + \frac{-k\,(y - y_{\text{rest}}) - c\,v}{m_{\text{plate}}}\,\Delta t, \qquad y \leftarrow \operatorname{clamp}(y + v\,\Delta t,\, y_{\text{rest}} + d_{\min},\, y_{\text{rest}} + d_{\max})$$
  - 默认参数（$m_{\text{plate}} = 22\text{ kg},\, k = 7200\text{ N/m},\, c = 670\text{ N}\cdot\text{s/m}$）对应固有角频率 $\omega_0 = 18.1\text{ rad/s}$（$2.88\text{ Hz}$）、阻尼比 $\zeta = 0.84$、稳定指标 $\omega_0\Delta t = 0.30 \ll 2$；重载场景可按块覆写更大刚度、质量与行程（例如 80 kg 角色配 40 kg / 14 kN·m⁻¹ / 15 cm 行程踏板）。
  - 同一子步中，所有并行求解的角色或刚体按实体 ID 排序累加冲量后统一钳位并修正站立实体竖向位置，消除多线程竞争与顺序依赖。

### 3.3 刚体无扭矩进动与偏心冲量（[angular.rs](../../src/physics/angular.rs)）
`AngularBody` 在父空间保存角动量 $\mathbf{L}$ 与外部力矩 $\boldsymbol{\tau}$，在局部主轴系保存对角惯量张量 $\mathbf{I} = (I_x, I_y, I_z)$。子步按估算最大转角每 $0.25\text{ rad}$ 自适应细分为最多 256 个小步，执行李群中点法：
$$\boldsymbol{\omega}(q, \mathbf{L}) = q\bigl((q^*\mathbf{L}) \oslash \mathbf{I}\bigr), \qquad q_{1/2} = \exp\!\left(\tfrac{h}{2}\boldsymbol{\omega}(q, \mathbf{L}_{1/2})\right)q, \qquad q' = \exp\!\left(h\,\boldsymbol{\omega}(q_{1/2}, \mathbf{L}_{1/2})\right)q$$
自由飞行下精确守恒角动量模长与转动动能（可完整复现非对称刚体贾尼别科夫翻转）；`World::apply_body_impulse` 施加偏心冲量时同步更新 $\Delta\mathbf{p} = \mathbf{J}$ 与 $\Delta\mathbf{L} = (\mathbf{r}_{\text{app}} - \mathbf{r}_{\text{cm}}) \times \mathbf{J}$。

### 3.4 均匀空间哈希人群避障与分离（[crowd.rs](../../src/physics/crowd.rs)）
- **`PlanarGrid`**：在 XZ 平面构建均匀哈希网格，查询时按升序索引返回候选集以保持确定性，复杂度从 $O(N^2)$ 降至稀疏人群下的 $O(N)$。
- **RVO 避障**（[traversal/steering.rs](../../src/experiments/motion/silver/contact/traversal/steering.rs)）：查 `2.6 m` 邻域，计算最近接近时间 $t_{\text{CPA}} = \operatorname{clamp}(\Delta\mathbf{p}\cdot\Delta\mathbf{v} / \|\Delta\mathbf{v}\|^2, 0, 2\text{ s})$，按右手通行约定施加平滑偏航与侧移。
- **硬胶囊体分离**（`separate_capsules`）：网格单元宽度取 $4 r_{\max}$，按升序对 $(i, j)$ 执行质量反比加权 Gauss-Seidel 水平推离，保证任意密集人群零穿插。

### 3.5 质量加权 XPBD 二连杆肢体岛（[articulation.rs](../../src/physics/articulation.rs)、[drive.rs](../../src/physics/articulation/drive.rs)）
`LimbIsland` 模拟 3 节点（固定根部 `0` + 近端 `1` + 远端 `2`）的二连杆链，内部按 $\ge 120\text{ Hz}$ 分步（60 Hz 下拆 2 步，每步 8 次投影迭代）：
- **广义逆质量 XPBD 柔度驱动**：令 $w_i = m_i^{-1}$（$m_i$ 取自 `LimbDrive::masses`，提供 `human_arm()` `[1.3, 1.0] kg` 与 `human_leg()` `[4.8, 2.4] kg` 预设），有效柔度 $\tilde{\alpha} = \alpha / h^2$：
  $$\Delta\lambda_i = \frac{(\mathbf{g}_i - \mathbf{x}_i) - \tilde{\alpha}\boldsymbol{\lambda}_i}{w_i + \tilde{\alpha}}, \qquad \mathbf{x}_i \leftarrow \mathbf{x}_i + w_i\Delta\lambda_i, \qquad \boldsymbol{\lambda}_i \leftarrow \boldsymbol{\lambda}_i + \Delta\lambda_i$$
  此时柔度 $\alpha$ 严格对应真实物理单位 $\text{m/N}$（$k = \alpha^{-1}$，静载重力下垂正比于 $m_i g \alpha$）。
- **质量加权定长连杆与多约束投影**：依次投影躯干胶囊自碰撞 `TorsoCapsule`（节点半径 `2.5 cm`）、邻近 `Solid` 盒体推出 `push_out_of_box`、质量反比定长约束（远端按 $w_1/(w_1+w_2)$ 与 $w_2/(w_1+w_2)$ 分摊误差）、肘膝屈曲角区间 `BendRange` 及单向可走面接触（安全间隙 `1.5 cm`），步末由 $(\mathbf{x} - \mathbf{x}_{\text{prev}}) / h$ 导出速度。

---

## 4. 动作匹配与零跨步延迟翻越（`src/experiments/motion/silver/`）

- **临界阻尼局部轨迹积分**（[silver/locomotion.rs](../../src/experiments/motion/silver/locomotion.rs)）：起步阻尼率 $k = 14\text{ s}^{-1}$，急停 $17\text{ s}^{-1}$，预测 $t \in \{6, 14, 23\} / 30\text{ s}$ 弧线并与真实步进共享同一闭式积分器：
  $$\mathbf{v}(t) = \mathbf{v}_{\text{target}} + (\mathbf{g} + \mathbf{s}t)e^{-kt}, \quad \Delta\mathbf{x}(t) = \mathbf{v}_{\text{target}}t + \mathbf{g}\frac{1 - e^{-kt}}{k} + \mathbf{s}\frac{\frac{1 - e^{-kt}}{k} - t e^{-kt}}{k}$$
  结合 24 维查询特征与 6 维 PCA 包围盒 KD 树（[silver/search.rs](../../src/experiments/motion/silver/search.rs)）实时选帧，并向 `SyncGroupTable` 发布步态主相位 `gait_phase`。
- **零延迟扶栏撑越**（[contact/stage.rs](../../src/experiments/motion/silver/contact/stage.rs)、[traversal/rail.rs](../../src/experiments/motion/silver/contact/traversal/rail.rs)）：预物理阶段使用求解器自身 `m.gravity.y` 预测本子步弹道高度 $y_0 + v_y\Delta t + \tfrac{1}{2}g_y\Delta t^2$ 并当场评估手掌可达载荷 `palm_load`，同子步交由 `CharacterMover` 抵消至多 $35\%$ 体重。

---

## 5. 物理参数参考与实测 CPU 性能剖面

### 5.1 默认 SI 物理参数一览

| 参数 | 默认值 | 物理含义与可配位置 |
| --- | --- | --- |
| 重力加速度 $g$ | `9.81 m/s²` | `CharacterBody::gravity` / `LinearBody::acceleration` |
| 默认角色质量 / 胶囊 | `48 kg`，`r = 0.18 m`，`h = 1.45 m` | `CharacterBody::particle.mass` / `capsule` |
| 起跳冲量 | `137.34 N·s`（起跳 $2.86\text{ m/s}$，纵跳高 $0.42\text{ m}$） | `CharacterBody::jump_impulse` |
| 台阶高度 / 可走坡度 | `0.16 m` / `walkable_normal_y = 0.65`（约 49.5°） | `MoverSettings::{max_step, walkable_normal_y}` |
| 地面牵引 / 空中控制 | `traction = 1.4`（斜坡乘 $n_y$） / `air_control = 0.0` | `MoverSettings`、`LinearControl` |
| 弹簧踏板 | `22 kg`，`7200 N/m`，`670 N·s/m`，`[-7.5, +1.0] cm` | `Spring::{mass, stiffness, damping, min_travel, max_travel}` |
| 刚体恢复系数 | `0.0`（支持 `[0.0, 1.0]`） | `LinearBody::restitution` |
| XPBD 肢体 / 躯干半径 | 默认 `[1.0, 1.0] kg`（附 `human_arm` / `human_leg`），躯干 `0.105 m` | `LimbDrive::masses`、`PhysicalLimbs::torso_radius` |

### 5.2 人群 CPU 性能剖面（Ryzen 7 9700X · 16 线程 · 60 Hz 单子步 · `--release`）

通过 `Schedule::system_profile()` 与 [contact/bench.rs](../../src/experiments/motion/silver/contact/bench.rs) 实测（每角色含独立车道、完整 60 Hz 物理求解、弹簧踏板、UAF 姿态图、双脚与手部 IK 及约 100 关节提交）：

| 规模 | 实体总数 | 单子步均值 | p95 | 均摊单角色 | 关键分项（均值） |
| --- | ---: | ---: | ---: | ---: | --- |
| **50 角色** | 17,742 | **0.619 ms** | 0.827 ms | 12.4 µs | Mover 0.13 ms · DisplayPose 0.09 ms · Pose 提交 0.07 ms |
| **300 角色** | 106,242 | **3.081 ms** | 3.881 ms | 10.3 µs | Pose 提交 0.65 ms · Mover 0.63 ms · DisplayPose 0.36 ms · BVH 0.30 ms |
| **1000 角色** | 354,042 | **13.338 ms** | 14.702 ms | 13.3 µs | Pose 提交 3.25 ms · Mover 2.39 ms · BVH 1.47 ms · DisplayPose 1.21 ms |

---

## 6. 验证与性能复现命令

```powershell
# 运行 UAF 虚拟机、独立核心 CharacterMover、连续 BlendSpace 相位、自定义 PoseOperator、真 C1 惯性化、刚体空中控制/弹性反弹、质量加权 XPBD 与 144 Hz 插值集成测试
cargo test --release --locked --test uaf_mover_physics -- --nocapture

# 运行运动运行时权威性、模式切换与偏心冲量集成测试
cargo test --release --locked --test movement_runtime -- --nocapture

# 运行完整障碍场（跳跃、零延迟撑杆翻越、钻行、弹簧踏板与指尖亚毫米触碰）单元测试
cargo test --release --locked --lib walks_loads_plate_and_touches_with_the_skinned_vertex -- --nocapture

# 运行 50 / 300 / 1000 角色逐系统 CPU 性能剖面基准
cargo test --release --locked --lib crowd_simulation_profile -- --ignored --nocapture
```
