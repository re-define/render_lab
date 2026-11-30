# Mover、物理与动画如何共享一次运动

本页对照 Render Lab 的银狼、人行道和移动平台，以及 Epic 的 UE 5.8 公开 API 与示例。UE 的 Mover 在这个版本仍属实验性插件。运动学 Mover、由 Chaos 参与的物理运动、Pose Search 和物理动画可以分别采用。下面的改进顺序面向本仓库的单机动画研究，不要求先实现联网或更换 ECS。[Epic Mover](https://dev.epicgames.com/documentation/unreal-engine/mover-in-unreal-engine?application_version=5.8) · [本引擎的子步协议](../architecture/character-motion.md)

## 现行代码的一步

| 时机 | 实际生产者与输出 | 消费者和所有权 |
| --- | --- | --- |
| 收集输入 | `MovementControls` 按实体选择注册的驱动，驱动把模拟摇杆值写入角色状态。城市的巡逻控制还会从刚体根位置计算转向和减速。 | 银狼的准备系统读取输入、上一子步的实际根速度、支撑点速度、阻挡法线与脚锁。键盘和 AI 都能控制角色，具体怎样生成轨迹属于角色程序。[输入路由](../../src/movement.rs) · [人行道控制](../../src/experiments/motion/silver/contact/patrol/sidewalk.rs) |
| 固定子步开始 | 默认 60 Hz。准备系统从预测轨迹与足部特征选择动作，采样基础骨架，写出带步号的 `ProposedMotion`。跳跃和翻越可改写期望根目标；扶栏能携带支撑实体和承重比例。 | 动力学系统检查步号，读取运动策略，只有获得权限的系统提交根变换。通用请求表达一个目标局部矩阵；起跳时机、跳跃冲量和翻越状态仍由银狼的接触系统解释。[准备与依赖](../../src/experiments/motion/silver/contact/stage.rs) · [交换类型](../../src/movement/character.rs) · [根写入权](../../src/scene/motion_policy.rs) |
| 物理求解 | 预计根目标和胶囊扫掠范围，从共享 BVH 查支撑面与实体。站立时按质量、重力、牵引系数和步长限制水平冲量；起跳施加一次冲量，空中积分重力。支持点速度包含平台运动。 | 求解器写出 `ResolvedMotion` 的实际根、速度、支撑、重力和阻挡法线。与弹簧板相连的角色按板分组，反作用累加后提交。胶囊接触、翻越片段状态和特定弹簧板仍出现在同一个求解流程里。[根动力学](../../src/experiments/motion/silver/contact/dynamics/root.rs) · [平台分组](../../src/experiments/motion/silver/contact/dynamics.rs) |
| 物理后 | 显示姿态图按编译顺序做分层、物理骨链和手脚 IK；机械承重与视觉手部对齐可以独立设置。每个角色发布一次局部姿态。 | 当步的 IK 使用当步结果；下一步检索使用扣除平台速度后的实际运动。姿态图指令和动作数据库跨角色共享，脚锁、相位及骨链积分状态归角色。当前编译器的基础输入仍由外部角色程序采样。[姿态程序](../../src/animation/program.rs) · [物理反馈进入检索](../../src/experiments/motion/silver/prediction.rs) · [扶栏解耦测试](../../src/experiments/motion/silver/contact/exchange_tests.rs) |

因此可以替换实体驱动、运动策略、骨链参数和显示图，也可以单独禁用视觉手部 IK。要让另一种角色实现游泳、在旋转物体上撑起身体或用第二种动画源驱动根，目前还要修改角色专用 Rust 代码。最值得保留的是单一根写入权、同一步的提案与结果配对，以及跨角色共享的只读资产。

## 与 Unreal 对照后值得改的五处

### 1. 把移动模式、附加根运动与后端分开

Epic Mover 让一个活动模式执行移动。多个有生命周期的 layered move 可以产生附加或覆盖的运动提案，模式转换有独立条件。模拟侧还能从片段数据提取 root motion，在工作线程上执行。Render Lab 的 `RootMotionRequest` 已经集中根变换写入，但步行意图、片段根位移、翻越目标及特殊承重在准备和求解代码里合成。再加一个攀爬或击退行为，优先级和结束速度很容易散落到多个分支。[Epic 模式与叠加](https://dev.epicgames.com/documentation/unreal-engine/mover-features-and-concepts-in-unreal-engine?application_version=5.8) · [Epic 片段驱动与模拟线程](https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/Mover/FLayeredMove_AnimRootMotion?application_version=5.8) · [本地动作状态](../../src/experiments/motion/silver/contact/traversal.rs)

建议先让步行、空中两个模式接收同一子步的控制命令；动画输出附有坐标系、生效区间和混合规则的位移与朝向增量。水平牵引、起跳冲量、带时间窗的目标对齐分别声明由谁执行。合成后的提案必须由后端消费一次。先用同一条路线分别接运动学步行和动力学步行，再叠加一次短推力，验证切换时根连续、速度交接和推力持续时间。

### 2. 用通用支撑约束表达角色与平台的双向作用

Chaos 的角色地面约束可以接收目标平移和脸朝向、最大可行走坡度、切向力上限与转矩上限。地面平移目标约束在接触平面内，起跳可通过刚体冲量完成。Render Lab 已有限制牵引力、支撑相对速度和落地冲量，但水平驱动显式使用父坐标的 XZ 平面，机械反作用对弹簧板有专用归约逻辑。[Epic 地面约束](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Chaos/FCharacterGroundConstraint?application_version=5.8) · [Epic 目标位移](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Chaos/FCharacterGroundConstraint/SetTargetDeltaPosition?application_version=5.8) · [本地求解](../../src/experiments/motion/silver/contact/dynamics/root.rs)

建议将接触点、局部锚、两端刚体、法线、目标切向速度及最大冲量作为物理输入。先处理根和支撑体的线动量，再加入作用点偏离质心产生的角冲量。让移动支撑和角色进入同一批相互依赖的刚体，共用支撑的工作最后一次归约。姿态只能读取已解算接触；手掌要承重，应从下个子步提交约束请求。验收用斜坡、转台边缘和双人同时起跳的平台，记录接触相对滑动、穿透、总动量以及 1 与多 worker 的结果差。

### 3. 让运动预测与姿态图可以分别替换

Epic 的动画示例从 Pose History 和轨迹构造查询，Chooser 选择候选数据库；姿态扭转与步幅调整可以消费胶囊已经发生的位移。Render Lab 的检索已考虑实际速度、支撑、阻挡和转身时支撑脚的相对速度。当前轨迹积分与数据库选择位于银狼代码，姿态图从已经采样的输入开始，因而更换基础动画来源还会牵动准备系统。[Epic 动画示例](https://dev.epicgames.com/documentation/en-us/unreal-engine/game-animation-sample-project-in-unreal-engine) · [Epic Pose Warping](https://dev.epicgames.com/documentation/unreal-engine/pose-warping-in-unreal-engine?application_version=5.8) · [本地预测](../../src/experiments/motion/silver/prediction.rs) · [图编译器](../../src/animation/program.rs)

建议让 Mover 暴露按时间采样、带参考坐标系的预测轨迹；实际速度、实际角速度与平台相对轨迹来自最近的求解结果。动画图绑定可替换的姿态源，让 Motion Matching 或普通步行循环都能消费同一份轨迹。手碰目标的动作将目标、动作窗口和可伸展范围交给根对齐，物理解算剩余位移后再由 IK 消除可达误差。用同一段目标移动、急停和 180° 转身回放两种姿态源，记录横滑、锁脚误差、手部命中误差与查询开销。

### 4. 为局部物理动画建立骨架资产绑定与权重交接

UE 的 Physics Control 用弹簧阻尼驱动一个刚体相对世界或另一个刚体运动，Body Modifier 可控制模拟状态等属性；物理动画也支持按骨骼子树混合动画与物理姿态。本引擎已有独立的骨链求解、柔度、阻尼和屈曲限制，银狼适配器目前固定为右臂与双腿。[Epic Physics Control](https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/PhysicsControl/UPhysicsControlComponent?application_version=5.8) · [Epic 物理姿态混合](https://dev.epicgames.com/documentation/unreal-engine/physics-driven-animation-in-unreal-engine?application_version=5.8) · [本地骨链配置](../../src/experiments/motion/silver/contact/physical_pose/controls.rs)

建议把骨骼到刚体的绑定、两端关节框架、角度限制和身体区域权重移到骨架资产。物理前写目标姿态和目标速度，物理后按权重读回。切换到模拟时继承动画的线速度和角速度，恢复时用惯性化接回目标。先对单臂做侧推与松手，检查腕部误差、关节限位、过渡速度和角色根的唯一写入者，再决定是否扩展全身布娃娃。

### 5. 给三个模块一条可回放的子步记录

Epic Mover 区分输入命令、同步状态与辅助状态，支持运动历史、校正和重演。Pose Search 调试器还可解释为何继续当前姿态或选择另一姿态。本地已有步号校验、存档重绑、上一碰撞快照和调度失败回滚；其中可用表面在存档时跳过，由下一次查询重建。它们足以继续运行，不能单独解释数十步之前某次转身为何发生。[Epic Mover 状态与回调](https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/Mover?application_version=5.8) · [Epic 选姿调试](https://dev.epicgames.com/documentation/unreal-engine/motion-matching-debugging-in-unreal-engine) · [碰撞历史](../../src/experiments/motion/silver/contact/collision/history.rs)

建议先做单机环形记录。每个固定步记录实体代次、命令、目标锚、模式、提案、平台变换、实际运动和选中姿态；共享资产只记版本。求解后发布一次脚步或起跳事件，用步号去重。恢复检查点后重放同一段移动平台输入，比较根姿态、平台冲量、落脚序号和关节误差。复现正确后，再让远景角色降频评估显示姿态；保留物理步频，测 32 与 500 人时每个阶段的 P95 和每角色历史字节数。

## 建议的实施顺序

先为现有城市掉头和银狼翻越各录一条最小子步记录，再迁移步行和空中模式。这能在替换求解器以前对照每次变化。第二步推广支撑约束，第三步开放基础姿态源，第四步用第二个骨架验证物理绑定。完整回滚和显示姿态降频可以在这些接口稳定之后独立验收。上述五项均为架构建议，本次城市阴影修复不改变角色行为。[现有交换回归](../../src/experiments/motion/silver/contact/exchange_tests.rs) · [现有多人基准](../architecture/measurements/npc-threads.csv)
