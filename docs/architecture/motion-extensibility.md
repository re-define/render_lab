# Mover、动画与物理的通用性审查

判断标准是能否把新角色、新交互和新素材接到正常的建场、更新、保存与恢复流程。以下能力按当前仓库的公开接口和正式场景装配核查。“缺少”指调用方目前没有端到端的实现；表中的验收场景是后续开发目标。

## 已经能复用什么

- **根运动交接与障碍物穿越**。输入驱动可注册，角色生产者发带步号的 `ProposedMotion`，Mover 拥有模拟根并发布 `ResolvedMotion`。动画可读实际速度、支撑、滞空时间与落地预测。已有移动平台、台阶、墙面滑移、跳跃（含土狼时间与预输入缓冲）、`VAULT_MANTLE` 障碍物翻越/攀爬、几何射线/胶囊障碍探测、抬手承重和人群分离。[输入驱动](../../src/movement.rs) · [角色协议](../../src/movement/character.rs) · [求解器](../../src/movement/character/solve.rs) · [障碍物探测](../../src/movement/traversal.rs)
- **姿态组合、Motion Warping 与离主线程 UAF**。已有剪辑、1D 混合、遮罩、加法层、同步组、惯性过渡、注入点、通用 `MotionWarpSolver`（多时间窗、移动平台锚点与浮动原点重基）和自定义程序化节点。`UafAsyncRuntime` 支持在 Rayon 工作线程并行求值角色姿态，并经 `RenderPoseOverrides` 直接注入增量场景提取（主线程零 `World` 写回）。[图节点](../../src/animation/traits.rs) · [Motion Warping](../../src/animation/warping.rs) · [UAF 异步运行时](../../src/animation/runtime/async_eval.rs) · [求值与扩展](../../src/animation/vm.rs)
- **碰撞查询、空间重力体与 Chaos 风格独立流式物理线程**。已有碰撞层掩码、可更新的盒体 BVH、胶囊连续扫掠、初始穿透修正、支撑面历史、基于 `BoxSurface::Sensor` 的 `GravityVolume` 空间重力场（统一作用于角色与刚体）、弹簧与角动量积分。运行期通过零 `unsafe` 三缓冲 `TripleBuffer` 与 `SnapshotBroadcast` 将物理推进解耦至独立 `lab-physics` 线程，持有专用连续 SoA（`PhysicsStorage` + `CharacterSoA`）、按 32 m 单元分区的两级流式 BVH（`PartitionedSpatialSnapshot`，支持 `Arc` 零拷贝结构共享与增量单格流式加载/卸载）、持久化接触热启动与刚体休眠，并支持与确定性 `Lockstep` 模式无缝切换。[SoA 存储](../../src/physics/solver/soa.rs) · [分区空间加速](../../src/physics/solver/spatial.rs) · [物理求解世界](../../src/movement/physics_scene.rs) · [独立物理线程](../../src/engine/physics_thread.rs) · [安全缓冲](../../src/sim/exchange.rs)

## 哪些能力还缺，先补什么

| 优先级与模块 | 当前边界及对使用者的影响 | 最小可验收场景 |
| --- | --- | --- |
| 动画资产播放 | glTF 导入为该资产的片段建立一个播放器；STEP、LINEAR、CUBICSPLINE 可驱动节点 TRS 和逐实例 morph 顶点/法线，随后进入已有蒙皮与渲染路径。 | 双片段 GLB 覆盖暂停、速率、循环、淡化中断和存取档。morph 当前在 CPU 上生成几何，大量高顶点角色需独立测量其上传开销。[接口及控制台命令](../algorithms/clip-playback.md) · [回归](../../src/animation/playback/tests.rs) |
| Mover 模式与恢复 | 固定步协议通过 `ModeChange` 进入或释放模式。角色保存模式键、附着对象、局部轴、参数和上一附着变换。注册的进入、更新和释放回调取得已有速度，模式输出仍经过胶囊碰撞。内置梯子支持平移和旋转载体。 | 回归覆盖上梯、保存、换 worker 数恢复、梯子平移和释放时保留水平速度。默认走跳和站立支撑仍使用父空间 Y 轴。 [模式接口](../../src/movement/character/modes.rs) · [接入](../../src/movement/character/solve.rs) · [回归](../../src/movement/character/mode_tests.rs) |
| 刚体与角色双向接触 | 固定步内按世界空间包围盒生成普通刚体候选对，对盒与胶囊施加质量、惯量和摩擦约束。角色接触模拟盒时归约反向线冲量及偏心角冲量。每个调度器只指定一个时钟积分弹簧，各时钟的接触求解都能给同一板施加载荷。 | 回归检查偏心双箱线动量守恒、非零角动量和有无远处角色时踏板位移一致。普通动态物体间的接触使用子步末端重叠；高速小道具和密集堆叠需要独立验证。 [动态对](../../src/movement/linear/pairs.rs) · [角色反作用](../../src/movement/character/contact.rs) · [验收](../../src/movement/character/mode_tests.rs) |
| 骨架与姿态宿主 | 场景播放器直接以目标节点 ID 发布局部 TRS，同一宿主可播放普通物件、带蒙皮的骨架或三关节机械臂。 | Silver 的 30 Hz 动作库、混合图执行、人形重定向和手足 IK 仍有自己的绑定与宿主。通用播放器目前不能直接执行 Silver 的分层姿态图。[场景播放器](../../src/animation/playback.rs) · [Silver 执行器](../../src/experiments/motion/silver/contact/display_pose.rs) |
| 碰撞形状、查询和事件 | `CollisionWorld` 对场景盒与静态高度场提供世界空间射线、直立胶囊扫掠和重叠查询。命中包含实体、点、法向、行程比例和穿透深度。启用角色的 `SensorTracker` 可读取进入、持续与退出事件，重载期间保留重叠集。高度场逐格取真实三角面，支撑与射线共用层掩码和格子对角线。 | 回归比较斜坡脚下高度、射线命中法线、胶囊扫掠与掩码；另有触发器进入、恢复后的持续与退出。自由拓扑碰撞网格、凸包与复合体尚无通用资产入口。 [世界查询](../../src/physics/world/queries.rs) · [高度场](../../src/physics/heightfield.rs) · [回归](../../src/movement/character/mode_tests.rs) |
| 动画状态和事件 | 资产可配置片段状态、一次/循环、速率以及按具名信号触发的过渡。切换时可对齐相邻具名标记；每次动画更新发布各标记的越界次数。 | 回归覆盖 idle → walk → stop、不同步幅、跨多圈和中途加载。信号由调用方提供；标记结果按最近更新读取，持久订阅与逐事件绝对时间戳仍是后续扩展。[状态机](../../src/animation/playback/machine.rs) · [采样测试](../../src/animation/playback/tests.rs) |
| 物理动画与根交接 | 显式配置父节点在前的关节树和盒碰撞体后，位置约束布娃娃可以接管角色根、继承速度、碰撞并落地；回收时按骨盆交还根位置与速度，从物理姿态淡入片段。 | 关节用球代理，骨长由质量加权约束保持。旋转保留基准扭转，主子骨决定摆动方向；角度限位、自碰撞、动力刚体的双向冲量及自动站起动作仍待扩展。[布娃娃与恢复](../../src/animation/playback/ragdoll.rs) · [接口约束](../algorithms/clip-playback.md) |

## 当前实现中的三个边界条件

**转动盒体的连续碰撞。** 对平移盒保留原有窄相快路径。盒体姿态变动时，宽相覆盖形状围绕实体枢轴的运动范围，窄相在子步内插值 TRS，并按相对运动速度上界推进。接触响应使用接触点的表面速度。测试覆盖起止两端都离开胶囊、偏心门扇中途击中胶囊的 90° 转动。当前按相邻采样之间的最短旋转弧求解；一个采样间隔内超过半圈的驱动需要更高固定步频。[宽相](../../src/physics/world.rs) · [旋转扫掠及测试](../../src/physics/sweep.rs) · [滑移](../../src/physics/kinematic.rs)

自定义姿态图的 `procedural` 节点在 Silver 绑定时验证，缺失时返回带节点名的错误。想允许插件缺席可以使用 `optional_procedural`。运行时再次检查必需节点，以便注册表在绑定后发生变化时仍有诊断。[图编译](../../src/animation/graph.rs) · [装配](../../src/experiments/motion/silver/contact/pose_graph.rs) · [执行](../../src/experiments/motion/silver/contact/display_pose.rs)

人群避让读取上一子步的平面网格，根求解后再做一次质量加权的胶囊分离。密集通道内的残余重叠和被推回墙体是需要独立验证的行为。可在窄门两侧对向放行人群，记录每步最大穿透、滞留时间和候选对数。若产品需要任意目的地寻路，还需提供导航数据与路径查询；当前巡逻主要使用预制航点和跑道。[人群分离](../../src/physics/crowd.rs) · [巡逻转向](../../src/experiments/motion/silver/contact/traversal/steering.rs)

动画回归通过程序生成的双片段 GLB 验证正式导入路径。持续评估分别参见 [Citadel 渲染实测](../citadel-benchmark.md) 和 [模拟子步实测](../algorithms/animation-physics.md)。

## 按目标决定的功能

| 适用目标 | 已有基础、待补功能与验证 |
| --- | --- |
| 自定义重力、游泳或飞行 | 已支持沿父空间 Y 轴缩放或覆写重力的空间 `GravityVolume`（覆盖角色跳跃/滞空、空气阻力、空中操控与刚体落体，见 [motion-gym](../../src/experiments/motion_gym.rs)）。若目标扩展到任意倾斜上方向或水中升潜，需把任意上方向、三维意图和支撑判定一起纳入模式环境，并验证旋转重力后角色沿新地面移动、跳起与着陆。 |
| 大量静止道具 | 原生 Chaos 物理求解世界（`DynamicRigidSoA` + `WarmContactCache`）已实现持久化接触热启动、8 步对称 Gauss-Seidel + Shock Propagation 堆叠收敛、刚体自动休眠与冲量/卸载唤醒（见 [physics_scene.rs](../../src/movement/physics_scene.rs)）。若需万级以上刚体大规模并行，可在此基础上进一步增加显式约束分岛（Island Graph）按岛休眠与并行求解。 |
| 联机预测或回放编辑器 | `step` 序号、时钟检查点和失败子步回滚已有覆盖。联机用途还需要按输入序号保存历史、接收权威状态后回放后续输入、去重事件、平滑显示误差。用延迟到达的输入验证同一落地事件只触发一次。 |

单机角色观察器可用通用播放器控制素材，用角色运动协议提供输入和接收碰撞结果。跨模块测试应同时核对存档恢复、根所有权和速度连续性。[角色状态](../../src/movement/character/body.rs) · [支撑求解](../../src/physics/kinematic.rs) · [时钟与回滚](../../src/sim.rs)
