# Mover、UAF 动画虚拟机与共享物理算法

本文详细说明引擎中 **Mover 运动意图层、对齐虚幻 UAF（AnimNext）的面向数据动画系统、以及共享物理碰撞与接触动力学**的运行公式、数据结构与实验验证入口。系统级协同拓扑参见 [character-motion.md](../architecture/character-motion.md)。

---

## 1. Mover：输入参考系投影与朝向解耦

[src/movement.rs](../../src/movement.rs) 将原始移动输入 `AnalogMove { side, forward }`（模长截断至 $\|\mathbf{u}\| \le 1$）与上下文 `MoveContext { space, facing }` 解耦为父空间平面向量：

- **相机水平参考系（`InputSpace::CameraRelative { yaw }`）**：设相机水平偏航角为 $\psi$，世界水平前向为 $\mathbf{f}_{\text{cam}} = (-\sin\psi, 0, -\cos\psi)$，右向为 $\mathbf{r}_{\text{cam}} = (\cos\psi, 0, -\sin\psi)$。世界意图 $\mathbf{v}_w = u_x \mathbf{r}_{\text{cam}} + u_y \mathbf{f}_{\text{cam}}$ 经受控实体祖先链矩阵逆变换 $M_{\text{parent}}^{-1}$ 投射至父空间 XZ 平面并保持原模长。
- **两种朝向模式（`FacingMode`）**：在每个 60 Hz 固定子步内（[silver.rs](../../src/experiments/motion/silver.rs) `State::refresh_world_drive`），根据角色实时偏航角 $\theta$ 重投影局部前后与横移分量：
  - `OrientToMovement`：角色转向目标运动方向 $\theta^* = \operatorname{atan2}(v_x, v_z)$，角速度 $\dot{\theta} = \operatorname{clamp}(4.2\Delta\theta, -3.8, 3.8)$，前向速度乘以对齐因子 $\max(\cos\Delta\theta, 0)$，保证 180° 折返时原地转身而不向反方向倒退滑步。
  - `Strafe`：角色躯干锁定朝向相机视线 $\hat{\mathbf{f}}_{\text{cam}}$，同时将目标平面速度正交分解到角色当前正右向与正前向（支持纯横移与倒退步态匹配）。
- **刚体冲量保持牵引**：`LinearControl`（[movement/linear/control.rs](../../src/movement/linear/control.rs)）仅改写 `LinearBody.target_velocity` 而不覆盖 `momentum`；积分器每个子步施加有界水平速度修正 $\|\Delta\mathbf{v}_{xz}\| \le a_{\max}\Delta t$，使外部爆炸或撞击冲量自然衰减。

---

## 2. 动作匹配、零跨步延迟接触反馈与 C1 惯性化

### 2.1 临界阻尼轨迹与 24 维 PCA/KD 检索
[silver/locomotion.rs](../../src/experiments/motion/silver/locomotion.rs) 使用闭式二阶临界阻尼弹簧同时预测未来轨迹（$t \in \{6, 14, 23\} / 30\text{ s}$）与推进真实根速度（移动阻尼率 $k = 14\text{ s}^{-1}$，急停 $17\text{ s}^{-1}$）：
$$\mathbf{v}(t) = \mathbf{v}_{\text{target}} + (\mathbf{g} + \mathbf{s}t)e^{-kt}, \quad \Delta\mathbf{x}(t) = \mathbf{v}_{\text{target}}t + \mathbf{g}\frac{1 - e^{-kt}}{k} + \mathbf{s}\frac{\frac{1 - e^{-kt}}{k} - t e^{-kt}}{k}$$
其中 $\mathbf{g} = \mathbf{v}_0 - \mathbf{v}_{\text{target}}$，$\mathbf{s} = \mathbf{a}_0 + k\mathbf{g}$。结合预提取的双脚落地标志 `planted: [bool; 2]`（落地踝关节在旋转根系下求导速度）构成 24 维查询向量，在 6 维主成分（PCA）包围盒 KD 树（[silver/search.rs](../../src/experiments/motion/silver/search.rs)）中检索最优帧，并输出归一化步态相位 `gait_phase` $\in [0, 1)$。

### 2.2 零跨步延迟扶手支撑（Zero-Tick-Lag Rail Grip）
在翻越障碍杆（`Section::Rail`）时，预物理阶段 `Prepare`（[contact/stage.rs](../../src/experiments/motion/silver/contact/stage.rs)）结合当前子步推进后的动作帧、平面目标点与弹道预测空中根高度 $y_{\text{pred}} = y_0 + v_y\Delta t - \tfrac{1}{2}g\Delta t^2$ 构建临时 `RigPose`，当场计算手掌距扶手顶面的可达度 `grip_load`（[traversal/rail.rs](../../src/experiments/motion/silver/contact/traversal/rail.rs)），随 `ProposedMotion` 交由**同一子步**的物理求解器抵消部分重力加速度 $a_{\text{lift}} = f_{\text{grip}}\,g\,w_{\text{palm}}$，消除跨子步滞后导致的高度漂移（实测扶手支撑期手掌最大位置误差 $< 1\text{ mm}$）。

### 2.3 C1 五次/临界阻尼惯性化（`InertialState`）
当动作匹配跳帧或角色从远景 `SimLod::Coarse` 升级回近景时，[animation/inertialize.rs](../../src/animation/inertialize.rs) 在局部 `TransformTRS` 空间记录切变瞬间的位置差与最短弧轴角旋转差 $\mathbf{o}_0$ 及其一阶导数 $\dot{\mathbf{o}}_0$，按 $\mathbf{o}(t) = (\mathbf{o}_0 + (\dot{\mathbf{o}}_0 + k\mathbf{o}_0)t)e^{-kt}$ 平滑衰减，无需同时驻留并求值两套源动画。

---

## 3. UAF 面向数据动画框架（`src/animation/`）

### 3.1 `TransformTRS` 与通用人形绑定 `HumanoidRig`
- **无极分解求值**：所有关节变换以 `TransformTRS { translation, rotation, scale }`（[animation/pose.rs](../../src/animation/pose.rs)）流转；等比缩放骨骼树直接走 `mul_trs` 快速前向运动学，仅在子树被修改时经 `RigPose::refresh` 稀疏刷新受影响后代，并在管线末尾调用一次 `RigPose::publish_matrices` 生成局部 `Mat4`。
- **任意骨骼拓扑重定向**：`HumanoidRig`（[animation/rig.rs](../../src/animation/rig.rs)）不限制骨骼总数，支持可选副手臂（`secondary_arm`）、父子轴系修正四元数 `ChannelBasis` 与自定义指尖挂点 `FingerOverride`。

### 3.2 `TraitStack` 编译与两阶段 `IUpdate -> EvaluationPlan -> IEvaluate` 虚拟机
声明式姿态资产 `PoseGraph`（[animation/graph.rs](../../src/animation/graph.rs)）由一个底层 `BaseTrait`（`InputPose`、`ClipPlayer`、`BlendSpace1D`）和有序叠加的 `StackedTrait` 列表（`MaskedOverlay`、`BlendSpaceOverlay`、`AdditiveLayer`、`InjectionSite`、`Inertialize`、`PhysicalLimbs`、`FootPlacement`、`HandIk`）组成。编译期自动校验单写入者所有权并将相邻局部旋转层融合为单次子树刷新的 `Operation::Blend`。

运行期每个子步分为两个严格分离的阶段（[animation/vm.rs](../../src/animation/vm.rs)）：
1. **`IUpdate`（`PoseProgram::update`）**：读取实例黑板 `ParameterBag`、物理反馈接口 `MoverDataInterface`（内置 `mover.speed`、`mover.forward_speed`、`mover.side_speed`、`mover.yaw_rate`、`mover.grounded`、`mover.landing_impulse` 等）、同步组相位表 `SyncGroupTable` 与运行时注入槽 `InjectedPose`，完成 1D BlendSpace 区间查找与主从相位对齐，并根据三级 **`SimLod`** 裁剪任务写入紧凑字节码 `EvaluationPlan`：
   - `SimLod::Full`（默认 $\le 28\text{ m}$ 或当前受控角色）：60 Hz 全频动作检索 + 全部叠加层/注入槽 + XPBD 物理肢体 + 双脚与手部 IK。
   - `SimLod::Medium`（$\le 65\text{ m}$）：检索步幅 `2x`，保留叠加层与双脚地形 IK，裁剪物理肢体与手部 IK。
   - `SimLod::Coarse`（$> 65\text{ m}$）：检索步幅 `4x`，骨架发布节流至 30 Hz，裁剪叠加层、注入槽、物理肢体与全部 IK；靠近镜头升级时自动触发 `InertialState::from_pose_cut` 平滑消隐跳变。
2. **`IEvaluate`（[display_pose.rs](../../src/experiments/motion/silver/contact/display_pose.rs)）**：顺序遍历 `EvaluationPlan` 中的 `EvalTask`，配合 2 槽 MRU 帧对旋转缓存 `SampleCache` 执行遮罩球面插值、局部叠加旋转（$\mathbf{q}_{\text{base}}(\mathbf{q}_{\text{ref}}^*\mathbf{q}_{\text{anim}})^w$）、物理肢体与解析手足 IK。

---

## 4. 共享物理世界、碰撞、人群与次级肢体动力学（`src/physics/`）

### 4.1 扫掠盒体 BVH、任意六面 `SupportFace` 与退穿模
- **`CollisionWorld` 与跨重绑历史**（[physics/world.rs](../../src/physics/world.rs)、`world/history.rs`）：缓存所有活跃 `BoxCollider` 的世界/局部矩阵，以“当前帧 $\cup$ 上一子步”扫掠包围盒构建/更新 BVH，按稳定实体 ID 与再生代数（`incarnation`）保留移动平台历史，避免无关实体增删重置碰撞速度。
- **材质面一致的六面支撑选取**（[physics/support.rs](../../src/physics/support.rs)）：`SupportFace::from_box` 检查单位盒全部 `±X / ±Y / ±Z` 六个局部面，选取世界法线朝上分量最大（$n_y \ge 0.65$）的面作为可走支撑面，并通过 `prior_pose_on` 在上一帧矩阵上追踪**同一个局部面**计算支撑点线速度与角速度；角色在斜坡上的水平牵引速度通过 `project_horizontal_velocity` 投射至支撑切平面。
- **胶囊体退穿模与连续扫掠**（[physics/sweep.rs](../../src/physics/sweep.rs)）：先通过 `depenetrate_capsule`（浅层壳面最近点与深层 SAT 分离轴）解除初始重叠，再执行最多 4 次连续 Minkowski 扫掠裁剪阻挡墙面法向动量。

### 4.2 动量守恒接触、`SpringSet` 归约与李群刚体旋转
- **非弹性摩擦冲量**（`Particle::contact`，[src/physics.rs](../../src/physics.rs)）：对法向相对速度 $\mathbf{v}_{\text{rel}} = \mathbf{v} - \mathbf{v}_{\text{sup}}$ 计算耦合踏板有效逆质量 $m_{\text{sup}}^{-1}$ 的冲量：
  $$j_n = \max\!\left(\frac{-\mathbf{v}_{\text{rel}}\cdot\mathbf{n}}{m^{-1} + n_y^2 m_{\text{sup}}^{-1}}, 0\right), \quad \mathbf{J} = j_n\mathbf{n} - \min\!\left(\frac{\|\mathbf{v}_t\|}{m^{-1} + \hat{t}_y^2 m_{\text{sup}}^{-1}}, \mu j_n\right)\hat{\mathbf{t}}$$
- **多踏板确定性归约 `SpringSet`**（[physics/platforms.rs](../../src/physics/platforms.rs)）：弹簧踏板（$m_p = 22\text{ kg}, k = 7200\text{ N/m}, c = 670\text{ N}\cdot\text{s/m}$）每个子步先统一预积分一次；所有并行求解的刚体或角色按 ID 排序后将 $(-J_y / m_p)$ 累加进 `SpringSet`，最后统一钳位高度并修正站在踏板上的实体根部高度。
- **无扭矩陀螺进动与偏心冲量**（[physics/angular.rs](../../src/physics/angular.rs)）：`AngularBody` 在世界空间保存角动量 $\mathbf{L}$，自适应子步执行李群中点积分 $\boldsymbol{\omega}(q, \mathbf{L}) = q((q^*\mathbf{L}) / \mathbf{I})$，精确再现非对称刚体的贾尼别科夫翻转；偏心冲量同时更新线动量 $\Delta\mathbf{p} = \mathbf{J}$ 与角动量 $\Delta\mathbf{L} = \mathbf{r} \times \mathbf{J}$。

### 4.3 RVO 人群前瞻避障与胶囊体分离
- 预物理转向阶段（[traversal/steering.rs](../../src/experiments/motion/silver/contact/traversal/steering.rs)）查询 `CrowdSnapshot` 中 $2.6\text{ m}$ 内的邻近角色，计算最近接近时间 $t_{\text{CPA}} = \operatorname{clamp}(\Delta\mathbf{p}\cdot\Delta\mathbf{v} / \|\Delta\mathbf{v}\|^2, 0, 2\text{ s})$ 与错开距离，按右手通行约定施加平滑偏航与横移偏置；物理阶段（[contact/dynamics.rs](../../src/experiments/motion/silver/contact/dynamics.rs)）再执行按质量反比分配的水平胶囊体硬推离，确保零重叠。

### 4.4 双骨骼手足 IK 与保扭转 XPBD 物理肢体
- **双脚锁死与骨盆自适应**（[contact/ik.rs](../../src/experiments/motion/silver/contact/ik.rs)）：脚掌接近支撑面时在支撑实体局部坐标系记录锚点，使角色站在移动/旋转台或下沉踏板上时脚底不滑移；骨盆高度带可达上限钳位平滑跟随双脚高低差，再执行解析双骨骼 IK。
- **XPBD 二连杆 `LimbIsland`**（[physics/articulation.rs](../../src/physics/articulation.rs)、[physical_pose.rs](../../src/experiments/motion/silver/contact/physical_pose.rs)）：以 $\ge 120\text{ Hz}$ 内部子步求解柔度驱动、等长连杆、肘膝屈曲角区间（`BendRange`）、单向台面支撑、**躯干胶囊体自碰撞（`TorsoCapsule`）**以及邻近 `Solid` 盒体防穿模；回写骨骼时通过 `RigPose::aim_preserving_twist` 沿原始局部骨轴平行输运摆动四元数，完整保留前臂与小腿的纵向轴向扭转。

## 5. 验证与复现命令

```powershell
# 运行 UAF 虚拟机、非 21 骨骼重定向、刚体碰撞/弹簧平衡、相机横移、躯干自碰撞与 144Hz 插值专项测试
cargo test --release --locked --test uaf_mover_physics -- --nocapture

# 运行完整障碍场（跳跃、零延迟撑杆翻越、钻行、弹簧踏板与指尖亚毫米触碰）单元测试
cargo test --release --locked --lib walks_loads_plate_and_touches_with_the_skinned_vertex -- --nocapture
```
