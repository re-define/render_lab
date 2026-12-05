# 动作匹配、角色接触与次级物理

## 从期望轨迹到显示姿态

Silver Wolf 把目标前进、侧移与转向转换为角色朝向坐标系中的速度。平移响应使用临界阻尼解，同时得到位移、速度和加速度；转弯轨迹将短步局部位移转进当前朝向。构造查询时预测未来 3 个时间点，数据库内的特征是 24 维。树索引使用 6 维投影下界剪枝，保留的候选仍按完整特征代价打分。可用扫描模式作为对照。动作素材采用 30 Hz 采样，模拟时钟默认 60 Hz。[轨迹预测](../../src/experiments/motion/silver/locomotion.rs) · [匹配与剪枝](../../src/experiments/motion/silver/search.rs) · [采样定义](../../src/experiments/motion/silver.rs)

控制器与预测器共用这套速度响应。项目配置中 `drive_rate_per_s`、`brake_rate_per_s`、`turn_rate_per_s` 分别控制移动、制动与偏航收敛速度。改变素材帧率、特征定义或预测时点会改变数据库的含义，需要重新准备匹配数据。每个动作的起跳、落地与手掌接触窗口由角色动作档描述。[Silver 运动配置](../../config/silver-motion.json) · [素材档](../../assets/motion/character-profile.json)

惯性化的 `inertial_decay_per_s` 以 1/s 控制姿态差和速度差衰减，`inertial_horizon_s` 以秒指定停止应用过渡的时刻。可走坡度的 `walkable_normal_y` 是表面法线在竖直方向的分量，等于最大坡角的余弦。普通刚体的 `linear_wall_friction` 和 `linear_support_friction` 均为无量纲库仑系数。角色另有自身的牵引、墙面和着地摩擦。[动画参数](../../config/animation.json) · [运动参数](../../config/movement.json)

显示阶段先取同一子步解出的根和支撑面，再由姿态图据此生成任务。粗档会跳过部分叠加、注入与程序化任务。程序节点的 `max_lod`、当前图和角色次级肢体的权重共同决定运行内容。脚底、扶栏动作与手部约束依赖场景适配器。通用求值器提供采样、混合与操作接口。[求值计划](../../src/animation/vm.rs) · [场景求值与发布](../../src/experiments/motion/silver/contact/display_pose.rs) · [IK](../../src/animation/ik.rs)

## 角色与滑道刚体如何接触世界

| 算法 | 具体求解 | 精度或成本边界 |
| --- | --- | --- |
| 碰撞候选 | `CollisionWorld` 以盒体当前和上步的包围盒并集构建或更新 BVH。在角色父坐标系中查询附近候选，按实体 ID 返回。支撑面在盒子的六个面中选择最朝上的一面，再应用可走坡度。 | 支撑与胶囊使用父坐标系的 Y 轴。经过倾斜父级、缩放或移动支撑时，应测试该坐标系下的重力、阈值与载体速度。[世界查询](../../src/physics/world.rs) · [支撑面](../../src/physics/support.rs) |
| 根动力学 | 角色将冲量写入线动量，起跳由质量和起跳冲量决定；求解器处理重力、载体速度、墙面滑移和着地响应。胶囊扫掠会处理旋转盒和初始重叠。 | 在平地、初速为零且无其他约束时，跃起高度可用 `(J/m)²/(2g)` 验算。当前默认数值约为 0.42 m。改变质量后，如需同样的跳高，起跳冲量也要按比例改变。[根求解](../../src/movement/character/solve.rs) · [胶囊扫掠](../../src/physics/sweep.rs) |
| 线性与角运动 | 平动以动量积分，可在支撑面加入恢复系数；角运动用当前姿态把惯性矩从局部变换到世界，并用旋转中点估计更新姿态。动态刚体双体接触与角色-刚体盒体碰撞均按接触力臂自动施加偏心角冲量，也支持显式偏心冲量。 | 时间积分有数值误差；滑道道具的碰撞代理与视觉网格存在简化，目前仍缺少多点接触流形与密集刚体堆叠求解。[线性接触](../../src/movement/linear/collide.rs) · [双体接触](../../src/movement/linear/pairs.rs) · [角运动](../../src/physics/angular.rs) |
| 人群 | 广场巡逻读取上一子步邻居快照，依据预计最近接近时间调整侧移与朝向；根求解后按稳定顺序推离竖直相交的胶囊，位移按双方质量分配。 | 稀疏分布能减少候选对数；大量角色聚集在同一网格时仍可能接近平方复杂度。单轮分离后可能残留重叠。[避让](../../src/experiments/motion/silver/contact/traversal/steering.rs) · [分离](../../src/physics/crowd.rs) |
| 二连杆 XPBD | 根节点跟随已采样姿态，另两个节点使用质量和柔度向目标收敛；定长、屈曲范围、躯干、附近盒和支撑面参与投影。步末由位置差恢复速度，动画层将结果写回骨骼。 | 项目配置控制每秒子步频率与每子步迭代数。增加两者会提高 CPU 成本，影响只在节点启用时发生。肢体层不会向角色根回传等量反冲。[约束求解](../../src/physics/articulation.rs) · [骨骼回写](../../src/animation/physical.rs) · [物理配置](../../config/physics.json) |

## 测量人群 CPU 成本

`citadel_cpu_simulation_profile` 建立实际城堡世界，用正式场景注册表安装角色、平台、运动与碰撞系统，按开场镜头和当前受控对象注入模拟 LOD。使用 4 个 worker、固定 1/60 秒、预热 30 步并测量 120 步，分别运行 0、16 和 160 NPC。测量对象是 `Schedule::tick` 的墙钟时间，区域文件 I/O、渲染提取、GPU 和场景构建均在计时范围之外。每系统计数是系统执行墙钟，调度批次可并行，分项不能直接相加。[基准代码](../../src/experiments/citadel.rs)

下表采自 AMD Ryzen 7 9700X，使用 release 构建，与 GPU 基准分开计时。在 160 NPC 时，角色根求解器占单步墙钟约 30%，其次是事务提交、意图和姿态求值。评估 CPU 优化应优先比较根求解与提交耗时。以下为单次采样，不代表相机移动、冷启动和其他机器上的帧时。

| Citadel NPC | 实体数 | 单步均值（ms） | 单步 p95（ms） | 角色根求解（ms） | 全部事务提交（ms） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,338 | 0.070 | 0.100 | — | 0.011 |
| 16 | 7,989 | 0.259 | 0.363 | 0.030 | 0.026 |
| 160 | 58,642 | 1.539 | 1.805 | 0.461 | 0.199 |

经典障碍跑道的 `crowd_simulation_profile` 使用 `populated_world`，在单独建成的角色场景上执行 30 步预热和 180 步采样。已有 Ryzen 7 9700X、16 个 worker、release 的历史记录如下。该组数据只说明旧版障碍跑道的规模趋势，当前城堡具有不同的角色队列、平台密度、显示 LOD 和调度内容。[障碍场基准](../../src/experiments/motion/silver/contact/bench.rs)

| 历史障碍跑道人数 | 50 | 300 | 1000 |
| --- | ---: | ---: | ---: |
| 子步均值（ms） | 0.619 | 3.081 | 13.338 |
| 子步 p95（ms） | 0.827 | 3.881 | 14.702 |

```powershell
cargo test --release --locked --lib citadel_cpu_simulation_profile -- --ignored --nocapture
cargo test --release --locked --lib crowd_simulation_profile -- --ignored --nocapture
cargo test --locked --test uaf_mover_physics --test movement_runtime
cargo test --locked --lib walks_loads_plate_and_touches_with_the_skinned_vertex
```

## 角色子步的函数级计时

在同一台 Ryzen 7 9700X 上，对 16 人和 160 人场景分别使用开场相机；另对 160 人强制全精度或全粗档。每种配置使用 4 个 worker、30 步预热、120 步采样，独立运行 3 次。下表取三次均值的中位数。系统一栏为调度墙钟，函数一栏为各线程函数内经过时间之和。函数时间包含嵌套调用，不能相加，也不能把它直接除以系统墙钟。探针只在单元测试编译中启用。[测量入口](../../src/experiments/citadel.rs) · [计时与计数实现](../../src/cpu_probe.rs)

| 人数与模拟档位 | 子步墙钟 ms | 显示系统墙钟 ms | 角色根 solve / 其中 near（worker-ms） | 每人候选数 | 每步基础采样 / 显示矩阵发布 / 足部 IK 次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16，开场 | 0.263 | 0.020 | 0.037 / 0.014 | 3.45 | 16 / 8.5 / 1 |
| 160，开场 | 1.585 | 0.145 | 0.988 / 0.630 | 20.50 | 160 / 80.5 / 1 |
| 160，全精度 | 1.905 | 0.305 | 1.000 / 0.639 | 20.50 | 160 / 160 / 160 |
| 160，全粗档 | 1.586 | 0.142 | 0.983 / 0.629 | 20.50 | 160 / 80 / 0 |

- **角色碰撞查询随场景密度上升。** 人数扩大十倍时，每步收集的候选盒从 55.25 增至 3,279.48，`CollisionWorld::near` 所占根求解函数时间从约 38% 升至 64%。这个函数包括 BVH 查询、过滤、将候选盒变换到角色父坐标系、上步支撑面追踪和按 ID 排序。本轮未分别计时 BVH 遍历、候选坐标转换、结果 Vec 分配与排序，0.630 worker-ms 只能归给整个查询。要定位下一步，可记录访问节点数、跨父级候选数、Vec 容量增长次数并分别计时。[根查询](../../src/movement/character/solve.rs) · [候选转换](../../src/physics/world.rs)
- **粗档降低显示成本，保留根求解和基础采样。** 全精度改为全粗档后，显示系统墙钟下降 53%，整个子步下降 17%。全精度足部 IK 每步累计 0.311 worker-ms；开场相机只有 1 次，约 0.002 worker-ms。开场基础姿态采样为 0.134 worker-ms，其中动作近邻搜索仅 3.88 次、约 0.015 worker-ms。下一步可验证粗档是否能延后未发布子步的部分骨骼采样，同时保持接触事件、根轨迹和升档速度连续。[动作采样](../../src/experiments/motion/silver/playback.rs) · [显示求值与半速发布](../../src/experiments/motion/silver/contact/display_pose.rs)
- **整帧轨迹提供另一种口径。** 已有 `target/citadel-benchmark/bindings/profile.json` 的索引 32–127、共 96 帧，在 1280×720、外层 `dt=1/30 s` 下，每帧 Mover、显示和意图分别为 0.879、0.420 和 0.374 ms。该记录含模拟与渲染并行时的调度开销；对照这里的结果时还需考虑一个外层更新通常覆盖两个固定子步。[整帧记录复现](../citadel-benchmark.md)

```powershell
$env:CITADEL_CPU_DETAIL = '1'
cargo test --release --locked --lib citadel_cpu_simulation_profile -- --ignored --nocapture --test-threads=1
Remove-Item Env:CITADEL_CPU_DETAIL
```

场景动画轨道与角色姿态图共用关键帧区间和四元数插值。glTF 轨道按时间戳定位，角色动作库按采样频率和同步相位定位。轨道播放器分批复用关节姿态暂存区，可写关节由调度绑定声明；变形权重、片段事件、状态机和姿态图的程序节点各按自身语义执行。[采样](../../src/animation/sampling.rs) · [轨道播放](../../src/animation/playback.rs) · [姿态图](../../src/animation/vm.rs)


角色移动、线性刚体和通用查询各自保留时间步与运动历史。多个发布者得到相同包围盒序列时共用空间索引。包围盒发生变化时，索引先 refit，再按包围盒面积增长决定是否重建。人群邻居查询可复用调用方的结果缓冲，XPBD 与布娃娃在接触迭代中复用碰撞盒的世界变换及逆矩阵。[碰撞发布](../../src/physics/world.rs) · [包围盒索引](../../src/physics/collision.rs) · [人群查询](../../src/physics/crowd.rs) · [接触盒](../../src/physics/articulation.rs)
