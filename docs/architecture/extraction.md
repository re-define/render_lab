# 场景提取与蒙皮

`SceneExtractor::snapshot` 把可编辑世界变成构建线程可以读取的场景。快照包含相机、分辨率、材质程序和共享的 `RenderScene`。网格、材质、灯光、实例以及模块登记的派生数据在这一层交接。[提取入口](../../src/render/scene.rs) · [组件注册](../../src/render/scene/components.rs)

普通 `SceneExtractor::default()` 和 `Snapshot::new` 登记渲染器内建组件。实验宿主在创建、重新装配和切换世界时通过 `ConfiguredWorld.snapshot_registry` 提供扩展。离线构建实验快照可调用 `SceneExtractor::from_registry(experiments::snapshot_registry())`。自定义宿主用 `SnapshotRegistry::with_extensions` 在内建项上增加贡献，重复键会在注册时返回错误。[注册接口](../../src/render/scene/components.rs) · [实验贡献](../../src/experiments/mod.rs) · [配置安装](../../src/engine/transition.rs)

发丝组件同时登记提取函数与变形准备函数。只有当提取函数返回派生数据时，该不可变快照才持有准备函数。场景技术通过 `FrameGraph::for_scene` 在表面消费者之前执行它，时序处理据此保留前帧数据。只需要空图的计算任务仍可使用 `FrameGraph::new`。注册表切换后重建提取缓存，已提交快照仍使用自己的贡献；变形历史只在同一技术与注册表之间沿用。[发丝贡献](../../src/experiments/hair/gpu.rs) · [帧图](../../src/render/pipeline/frame_graph.rs) · [时序处理](../../src/render/post.rs)

1. 首次提取建立层级、实例、蒙皮与依赖索引，并记录实体日志游标。后续帧先尝试按变更更新。游标失效或修改超出增量路径时，执行完整重建。失败后的重试也能重建。
2. 局部矩阵的修改沿层级传播。开启控制台 `interp on` 后，可按固定子步的剩余相位混合上一步与当前局部 TRS，再计算显示位姿。普通交互窗口与可见巡游默认开启，基准窗口和独立提取器默认关闭。插值结果属于渲染数据，碰撞和 Mover 使用模拟提交的变换。
3. 同一可动根下的骨架可以建立 `PoseSpace`。角色根移动时可单独更新根矩阵；关节变化时重算相关子树与调色板槽位。跨越多个独立可动根的皮肤使用通用路径。
4. 视觉姿态预算决定本次提取更新哪些角色。投影尺寸决定绘制使用的蒙皮几何 LOD；距离还会影响光追几何。动画求值频率、视觉调色板更新频率和最终三角形数是三个独立指标。[增量更新](../../src/render/scene/incremental.rs) · [骨架空间](../../src/render/scene/pose_space.rs) · [蒙皮几何 LOD](../../src/render/geometry/skinned_lod.rs)

Highlands 巡游在取得帧槽后记录提取耗时 `extract_ms`。开启 `RENDER_LAB_PROFILE_MAIN` 可将本帧的全量重建标志、访问实体数、更新变换数和调色板数，与同一 tick 的放置激活及休眠数对应起来。

排查卡顿可先读 `ExtractionStats` 中的重建标志、访问实体数、更新的实例/调色板、检查的关节数和延期角色数。镜头切换、加载和连续运动应分别比较。[计数器定义](../../src/render/scene.rs) · [模块参数](../configuration.md)
