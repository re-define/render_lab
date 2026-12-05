# Citadel 的角色更新与碰撞边界

Citadel 从同一套 Silver Wolf 骨骼、蒙皮网格和动作库生成角色。默认 160 名 NPC 分成 32 名跑酷者、32 名弹簧桥行人和 96 名广场巡逻者。广场队列中的部分角色叠加上身动作或改用另一份骨架映射，两种标记可以落在同一人身上。把 NPC 数设为零会跳过角色构造，场景仍有 40 个带线动量和角动量的落体、8 块滑道弹簧板与 6 个旋转驱动实体。[队列分配](../../src/experiments/citadel/crowd.rs) · [角色和道具实例化](../../src/experiments/motion/silver/contact/population.rs) · [物理滑道](../../src/experiments/citadel/physics_arena.rs)

## 一个角色子步

默认的 `character` 时钟以 60 Hz 执行，每次外层更新最多追赶 8 步。在同一时钟内，系统依靠组件读写声明和显式依赖排序。没有接触组件的独立角色交给 `silver-motion` 时钟，Citadel 的接触角色会从那条路径中过滤掉。普通刚体由 `movement` 时钟处理。每个时钟的周期、累计余量和步数各自独立。[时钟注册](../../src/experiments/motion/silver.rs) · [场景装配](../../src/experiments/assembly.rs) · [时钟调度](../../src/engine/schedule.rs)

| 阶段 | 输入与输出 | 对 Citadel 的含义 |
| --- | --- | --- |
| 平台与碰撞快照 | 旋转台先写局部变换，碰撞发布器随后根据盒体当前位置和上一位置生成可查询的 `CollisionWorld`。 | 移动支撑面可以携带角色，角色查询同一子步已发布的快照。[碰撞发布器](../../src/physics/world/publishers.rs) |
| 行走、跑酷和巡逻意图 | 生产者读取上一步的 `ResolvedMotion` 与人群快照，更新轨迹和动作帧，写 `ProposedMotion`。起跳、扶栏承重和期望根位移也通过该组件传递。 | 寻路来自场景的手工路线与航点。人群转向能看到上一步邻居的位置和速度。[意图系统](../../src/experiments/motion/silver/contact/stage.rs) · [巡逻与避让](../../src/experiments/motion/silver/contact/traversal/steering.rs) |
| 根运动与接触 | `CharacterMover` 预积分弹簧，按角色并行求解根位移和动量，按角色 ID 排序归约踏板冲量，执行一次水平胶囊分离，再提交 `ResolvedMotion` 和新的人群快照。 | 同一块踏板可以接收多名角色的载荷。接触、落地、支撑面和真实速度在当步可供姿态求值使用。[角色求解器](../../src/movement/character/system.rs) · [根动力学](../../src/movement/character/solve.rs) |
| 显示姿态 | `DisplayPose` 根据已解决的根、支撑面、动作素材与 `SimLod` 构建求值任务，运行骨骼层、足手 IK 与已启用的次级物理，最后发布关节局部矩阵。 | 物理根控制位置，最终骨骼决定各部位变形。上身叠加和手 IK 由姿态图选择。[姿态发布](../../src/experiments/motion/silver/contact/display_pose.rs) · [姿态图执行](../../src/animation/vm.rs) |

## 降低人群成本时需要区分的工作

`Engine::advance_world` 更新主相机位置与当前受控对象。模拟 LOD 可减少动作匹配查询，三个档使用 1、2、4 的搜索步幅。粗档还会跳过部分姿态图任务。所有档位仍逐子步采样移动基础姿态、推进根和碰撞。粗档在已有基础姿态时隔一个角色子步跳过显示姿态求值与骨骼提交，默认 60 Hz 时钟下约为 30 Hz。显示阶段在低档保存前一姿态以便升档时过渡，这会复制局部姿态数组。GPU 蒙皮另外根据网格投影像素、相机可见性和阴影需求选择几何档。减少 GPU 顶点数不会自动减少 CPU 骨骼提交量。[模拟资源更新](../../src/engine.rs) · [模拟 LOD](../../src/animation/data_interface.rs) · [搜索步幅](../../src/experiments/motion/silver/contact/stage.rs) · [蒙皮网格选择](../../src/render/geometry/skinned_lod.rs)

| 优先处理的问题 | 可观察的结果 | 验证方式 |
| --- | --- | --- |
| 混合场景的弹簧归属 | `movement` 与 `character` 时钟通过 `claim_shared_integrator(SPRING)` 共享弹簧踏板积分，角色与普通刚体同踩一块踏板时各自施加的载荷均会作用于踏板，且每步保持单次积分归约。跨时钟顺序差异与不同步频下的反冲分配仍需按需压测。 | 记录同一弹簧在零 NPC、存在远处 NPC 及角色与落体同踩一块板时的位移和冲量。[普通刚体积分](../../src/movement/linear/integrate.rs) · [刚体接触](../../src/movement/linear/collide.rs) |
| 落体之间与接触转动 | 滑道上的球和箱支持盒体 SAT 与胶囊双体接触对，接触冲量会按接触力臂自动施加偏心角冲量（角色与刚体接触同样如此）；但仍缺少多点接触流形与密集刚体堆叠求解，滑道道具的碰撞代理与视觉网格也存在简化差异。 | 对照两个相向运动的落体、旋转方块的角点撞台与多层堆叠回归，验证恢复系数、角动量守恒与稳定性。[滑道构造](../../src/experiments/citadel/physics_arena.rs) · [双体接触](../../src/movement/linear/pairs.rs) · [角色接触](../../src/movement/character/contact.rs) · [角动量积分](../../src/physics/angular.rs) |
| 密集交叉口 | 水平网格加速邻居搜索，但每对只处理一次。在拥挤处，后来处理的角色可能把先前已分开的角色推回重叠位置。并行根求解也会逐人锁定结果队列，随后排序与串行提交。 | 分别记录最深重叠、候选对数、求解和提交耗时，再决定是否增加迭代或采用每个 worker 的结果缓冲。[人群分离](../../src/physics/crowd.rs) · [结果归约](../../src/movement/character/system.rs) |
| 低档的基础姿态采样 | 开场镜头的 160 名角色每子步调用 `sample_pose_trs` 160 次，构造发布矩阵平均 80.5 次。粗档隔步发布已经生效；物理前的基础采样仍按角色子步执行。 | 先拆分根轨迹、动作事件与显示所需的骨骼采样；用升档首帧、起跳和踩板接触验证延后骨骼工作的误差。[显示姿态](../../src/experiments/motion/silver/contact/display_pose.rs) · [姿态事务](../../src/engine/schedule/context.rs) |

## 配置与复现

`config/movement.json` 设定新角色的质量、起跳冲量、台阶高度、牵引、坡度阈值与人群避让半径，并单独设置普通刚体的墙面和支撑摩擦。`config/physics.json` 设定公共重力、默认胶囊尺寸、弹簧板质量、刚度与行程、肢体约束精度。`config/animation.json` 设定模拟 LOD 的启用状态、距离、姿态惯性化的衰减速率和持续时间，以及 Silver Wolf 轨迹响应。角色自身的组件值、场景自定义的平台参数和运行时 `simlod` 命令仍可覆盖相应默认值。项目可将完整的模块 JSON 放在 `RENDER_LAB_CONFIG_DIR` 指定的目录，重新启动后生效。[运动配置](../../config/movement.json) · [物理配置](../../config/physics.json) · [动画配置](../../config/animation.json)

### 哪些对象会响应项目默认值

| 调整项 | Citadel 里会发生什么 |
| --- | --- |
| 角色质量、重力、起跳冲量 | 三个队列共享按配置初始化的角色原型。跑酷角色从地面起跳时将角色基础冲量乘以动作档中的系数，默认跳跃为 1、撑越为 1.16。控制台可覆盖指定角色的重力或冲量。滑道落体使用项目重力，质量和胶囊半径由每个滑道道具提供。动作素材中的参考抛物线用于抵消素材自带的骨盆高度，独立于实际根运动的重力。[动作档](../../assets/motion/character-profile.json) · [起跳求解](../../src/movement/character/solve.rs) · [素材高度](../../src/experiments/motion/silver/contact/traversal.rs) |
| 人群避让半径 | `crowd_neighbor_radius_m` 同时控制人群快照的网格尺寸和移动巡逻者的邻居查询范围。弹簧桥与广场巡逻经过此分支；水平硬分离另按一对胶囊的实际半径执行。跑酷动作窗口、静止角色和没有自动巡逻航点的角色不会持续运行局部避让。[巡逻意图](../../src/experiments/motion/silver/contact/traversal/steering.rs) · [人群快照](../../src/physics/crowd.rs) |
| 弹簧板与次级肢体 | 跑酷踏板继承项目弹簧参数。桥板另设刚度、阻尼和向下行程，仍继承向上行程。8 块滑道弹簧板独立指定质量、刚度、阻尼和上下限。默认角色的 `physical_pose` 为空，调整 XPBD 迭代只影响启用了肢体层且姿态图准许运行该节点的角色。[跑酷配置](../../src/experiments/motion/silver/contact/setup.rs) · [桥板](../../src/experiments/motion/silver/contact/population.rs) · [滑道踏板](../../src/experiments/citadel/physics_arena.rs) |
| 速度响应与动画 LOD | 三个速率的单位均为每秒；前进、制动、偏航使用同一轨迹函数推进和预测。选择由动作素材提供根位移时，根轨迹改用采样位移；已录制动作帧的时间也保留素材节奏。模拟 LOD 作用于搜索步幅与姿态任务，受控角色保持全档；`simlod on FULL_M MEDIUM_M` 可临时改变两个距离。[预测](../../src/experiments/motion/silver/prediction.rs) · [播放](../../src/experiments/motion/silver/playback.rs) · [控制台](../../src/console.rs) |

用以下命令分别验证场景装配、通用求解契约和含场景道具的人群 CPU 子步。性能数据和采样范围见[动画与物理算法](../algorithms/animation-physics.md)。

```powershell
cargo test --locked --lib citadel_scene_validates_and_prepares_across_npc_scales
cargo test --locked --test movement_runtime --test uaf_mover_physics
cargo test --release --locked --lib citadel_cpu_simulation_profile -- --ignored --nocapture
```