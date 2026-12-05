# Unreal 术语与 Render Lab 实现对照

当需求用 Mover、Motion Matching 或 RDG 描述时，可以用下表定位本仓库的调用链与验证入口。Epic 文档解释术语，本仓库的源码和测试决定可依赖的行为。

| 要解决的问题 | Render Lab 中实际运行的路径 | 对接时需要验证的边界 |
| --- | --- | --- |
| 角色移动与反馈 | 意图生产者写 `ProposedMotion`，`CharacterMover` 在固定子步求解支撑、位移和动量，动画读取 `ResolvedMotion`。本地调度器支持子步事务和时钟状态恢复。 | Epic 的 Mover 文档还讨论网络回滚。需要做联机预测时，应单独设计输入序号、远端状态校正与重放测试。[Epic Mover](https://dev.epicgames.com/documentation/unreal-engine/mover-in-unreal-engine?lang=en-US) · [本地角色契约](../../src/movement/character.rs) |
| 动作匹配与组合姿态 | Silver Wolf 的查询在已烘焙特征库中选帧，场景把结果交给本地 JSON 姿态图。图可叠加动作、按权重与 LOD 选择 IK 或程序化节点。 | 移植内容需要骨骼语义映射、匹配特征连续性和动作相位对齐。文件格式与数据校验由本仓库定义。[Epic Pose Search 调试](https://dev.epicgames.com/documentation/unreal-engine/motion-matching-debugging-in-unreal-engine) · [本地查询](../../src/experiments/motion/silver/search.rs) · [求值器](../../src/animation/vm.rs) |
| 角色、刚体与人群接触 | 胶囊对场景盒进行扫掠，动态刚体间与角色-刚体间求解盒体 SAT / 胶囊双体接触并施加基于接触力臂的角冲量；网格处理角色水平分离；可选二连杆岛处理肢体的次级摆动。 | 多点接触流形与密集刚体堆叠求解仍需实现。广场使用预设航点和局部避让。[物理查询](../../src/physics/world.rs) · [双体接触](../../src/movement/linear/pairs.rs) · [人群分离](../../src/physics/crowd.rs) · [行为边界](../architecture/character-motion.md) |
| 虚拟几何、纹理与区域驻留 | 簇层级选取细节，页池处理 GPU 几何数据；CPU 的世界索引与驻留器处理相机、角色周围的区域文件。 | 城市与森林采用不同数据产品。比较时应记录实际请求、驻留页与回退几何，避免把源三角数当作每帧绘制量。[Epic 图形专题](https://dev.epicgames.com/documentation/en-us/unreal-engine/designing-visuals-rendering-and-graphics-with-unreal-engine) · [本地虚拟资源](../algorithms/virtual-resources.md) · [区域驻留](../architecture/entity-resource-streaming.md) |
| 动态照明与虚拟阴影 | 本地可见性路径可组合 IBL、ReSTIR 与 VSM，Citadel 中的蒙皮几何还可参与阴影与光追。 | 比较输出时记录相机、阴影范围、遮挡物和光追设备能力，分别验证历史页与姿态的更新。[Epic 阴影](https://dev.epicgames.com/documentation/unreal-engine/shadowing-in-unreal-engine?lang=en-US) · [本地可见性与照明](../algorithms/visibility-lighting.md) |
| 渲染图与执行 | 本地 RDG 收集资源访问和 Pass，编译依赖、资源生命期与同步，再由 Vulkan 后端录制命令。 | 跨队列、瞬态复用与着色器资源访问需要以实际图和设备测试验证。[Epic RDG](https://dev.epicgames.com/documentation/unreal-engine/render-dependency-graph-in-unreal-engine) · [本地 RDG](../architecture/render-graph.md) |
| 实体与扩展组件 | 世界维护类型化组件和增量快照；实验场景通过 `SnapshotRegistry` 与模块装配接入扩展系统。 | 角色发布的骨骼布局、渲染快照和实验资源有各自的寿命。移植新效果时应先声明各自的生产者、时钟和渲染图读写。[组件池](../../src/scene/pool.rs) · [实验装配](../../src/experiments/assembly.rs) |