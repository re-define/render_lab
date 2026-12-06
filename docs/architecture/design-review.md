# 全引擎分模块设计审查与遗留问题清单

本文基于当前代码实现，对 `src/` 下全部核心与实验模块进行逐模块设计审查。所有问题均对应当前代码中的真实数据结构、控制流或性能热点，并按影响范围给出改进方向与全局优先级。关于多几何表示的统一机制与 10 处管线接缝，另见[多几何统一管线](unified-geometry.md)。

## 全局优先级总览

| 优先级 | 核心主题 | 涉及模块 |
| --- | --- | --- |
| **P0** | ~~完成 `WorldAssets` 与 RLRP v3 依赖管理生产接入，消除 `VisualStream` 每扇区日志失效，瘦身 `Entity` 结构体~~（✅ 已完成） | `scene` · `scene::regions` · `assets` · `import` |
| **P0** | ~~治理大世界 RSS 泄漏与主线程尖峰：`EntityRows` 空组回收与 `incarnations` 分轨、`regions::changed()` 零 JSON 脏检查、`rebase_regions()` 就地平移、`Schedule` 子步 `UndoArena` 零 `Arc::new` 热路径~~（✅ 已完成） | `scene` · `scene::regions` · `engine` |
| **P0** | ~~RDG 开放 Storage Image 写入，消除 DLSS 与 Compute 体素全屏缓冲↔图像拷贝，并补齐 Post 阶段体素深度种子合并~~（✅ 已完成） | `rdg` · `render::post` · `render::geometry` · `rhi` |
| **P0** | ~~将核心引擎能力从 `experiments/` 内化至核心层：废弃 `forest_stream`、ReSTIR DI 运行时迁入 `render::lighting::restir`、通用 UAF 动画运行时宿主迁入 `animation::runtime`、核心 Cluster LOD + VSM 装配迁入 `DefaultWorldLoader`~~（✅ 核心能力已完成；卡通/水面/植被等特定演示内容留在 `experiments/`） | `experiments` · `render::lighting` · `animation` · `engine` |
| **P0** | ~~解耦跨层依赖环与渲染管线双骨架/有状态单例：全仓顶层生产双向环由 17 组降至仅余 1 组（`assets <-> scene` 数据模型对），消除 `DEFAULT_MODULES` 全局单例、统一单编排骨架并接通全部 12 类 `RenderModuleKind` 算法接口，将多视图泛化为任意 N 视图 `ViewId(u32)`~~（✅ 已完成） | `scene` · `assets` · `config` · `sim` · `rdg` · `rhi` · `render` · `engine` · `console` |
| **P0** | ~~统一流送磁盘服务与预算仲裁、增量 VT 注册、批量拷页，将 DirectStorage Vulkan 互操作下沉至 `rhi/directstorage.rs`，引入 `RootId(u64)`、IEEE CRC32 与背压计数~~（✅ 已完成） | `streaming` · `rhi` · `render::pipeline` |
| **P1** | ~~消除渲染/RHI 热点串行与卡顿：地址表 $O(1)$ 去重、`buffer_ranges`、`outline.rs` 常驻边、容量迟滞、批量描述符写入、零停顿 NGX/交换链退役、合并查询池、结构化 `SlotKey`、非着色器资源描述符槽紧凑化、连续 `Op::Draw` 合批、多队列族发现与动态 AS Scratch 帧槽池化~~（✅ 已完成） | `render` · `rhi` |
| **P1** | ~~拆分 `movement` 与 `physics` 循环职责：提取 L0 `sim`、`PhysicsBackend` 与 `physics/rigid.rs` 刚体解算，解耦 `physics <-> movement` 与 `animation <-> movement`，泛化 `RigMap`/`PhysicalLimbs`/`MovementInput`；VSM 接入预着色 `ShadowMaskSlot`~~（✅ 框架解耦完成；迭代多点接触流形/XPBD 求解器升级列为后续算法项） | `sim` · `movement` · `physics` · `animation` · `render::lighting` |
| **P1** | ~~修复 `console.rs` 链式 `CommandOutcome`/引号分词/异步任务与英文输出；将 `ui.rs` 引擎推进移出 `Render::render()`、移除逐帧 JSON 反射与字符串抓取，抽象 `ViewportSurface` 与 `SceneInspector`~~（✅ 已完成；剩余 `render::scene` 自由槽位增量提取优化） | `render::scene` · `console` · `ui` |
| **P2** | ~~泛化 RDG（统一 `ResourceMeta`、`VertexFragment`/`TaskMesh`、`GraphicsPipelineDesc`、`VALIDATE_CACHE`、`Arc<Template>`、裁剪后屏障重建）与 RHI（`RhiBackend`/`NullRhiBackend`、类型化 `WindowHandle`）；去除全部双视图硬编码、修复 FreeFly TAA 误重置、清理 `config`/`cli`/`audio`/`recording`/`lib.rs` 工程债~~（✅ 已完成；剩余 `build.rs` 矩阵自动化与 `render::scene` 光源相对坐标优化） | `rdg` · `rhi` · `render` · `config` · `cli` · `audio` · `recording` |

---

## 1. `scene`（ECS 存储、`Entity`、`TypedPool`、变更日志）

- **P0 · ~~`WorldAssets` 接入生产链路~~（✅ 视觉扇区与簇网格已接入）**：[src/assets/registry.rs](../../src/assets/registry.rs) 已扩展 `ClusterMesh` 池并分配独立高位命名空间（`ASSET_MESH_BASE = 0xb000...`、`ASSET_CLUSTER_BASE = 0xe000...`）；[src/scene/regions/visual.rs](../../src/scene/regions/visual.rs) 与 [src/render/scene/incremental.rs](../../src/render/scene/incremental.rs) 已全面接入 `WorldAssets` 增量同步（保留旧资源实体反序列化兼容）。
- **P0 · ~~`Entity` 巨型结构体瘦身~~（✅ 已完成：736 B → ≤ 288 B）**：[src/scene.rs](../../src/scene.rs) 已将 4 个冷重字段（`material`、`material_instance`、`light`、`skin`）装箱为 `Option<Box<T>>`，`Chunk<Entity>::CAPACITY` 由 21 提升至 54 且完全兼容旧 JSON 存档往返。
- **P0 · ~~`EntityRows` 元数据与 `incarnations` 单调增长（大世界 RSS 爬升根因之一）~~（✅ 已修复）**：[src/scene/entity_rows.rs](../../src/scene/entity_rows.rs) 已实现 `free_groups` 空组回收复用与 `maybe_shrink_index()` 分片负载缩容，[src/scene/changes.rs](../../src/scene/changes.rs) 已拆分 `highest_global_id` 与 `highest_regional_id` 避免区域摆放 ID 锁存全局 `incarnations`。
- **P0 · ~~`scene` 上行依赖环与 `EntityRows` 脏位/反序列化缺陷~~（✅ 已修复）**：新增 [src/scene/keys.rs](../../src/scene/keys.rs) 统一承载核心组件键与可扩展叶白名单，新增 [src/scene/hooks.rs](../../src/scene/hooks.rs) 提供 `SpatialResource`、`ClusterLoader`、`WorldValidator`、`MotionPolicyHook`、`WorldRebaseHook`、`PlacementRebaseHook`，彻底消除非测试 `src/scene/**` 对 `render` 与 `animation` 的上行引用及 `CollisionWorld`/`CrowdSnapshot` 硬编码下转型；同步修复 [src/scene/entity_rows.rs](../../src/scene/entity_rows.rs) 中 `detach_from_chunk` 在 `swap_remove` 时丢失末行脏位且残留尾位、以及 `EntityRows::deserialize` 未按实体签名重建 `StorageGroup` 的两处缺陷。
- **P1 · `TypedPool` + `ComponentSet` 双轨存储与日志失效陷阱**：`Entities::clone()` 重置 `journal` 身份，任何克隆后替换 `World` 的操作（`import`、`rebase_regions`、`reconfigure_world`）都迫使下游提取全量重建；`get_mut()` / `values_mut()`（`editable_rows()`）会将类型化组件降级回 JSON `ComponentSet` 并作废 `journal` 与 `proxy_edits`；`TypedPool::has_any_for_entity` / `entity_keys`（[src/scene/pool.rs](../../src/scene/pool.rs)）每次签名或序列化都线性扫描全部列槽位。**方向**：为每实体维护活跃列位图，逐步淘汰核心引擎组件的 JSON 双轨存根，以就地事务编辑替代克隆替换。

## 2. `scene::regions`（大世界分区驻留、包格式、浮动原点）

- **P0 · ~~RLRP v3 依赖表与 `PackageDependencyManager` 接入实际流送~~（✅ 已完成）**：[src/scene/regions/archive.rs](../../src/scene/regions/archive.rs) 已切换为 `pack::decode_with_deps`，[src/scene/regions.rs](../../src/scene/regions.rs) 的 `Residency::service_pages` 已接入 `PackageDependencyManager`（`begin_load`/`commit_load`/`cancel_load`/`unload`）。
- **P0 · ~~`VisualStream` 绕过 `WorldAssets` 与每扇区作废 ECS 日志~~（✅ 已修复）**：[src/scene/regions/visual.rs](../../src/scene/regions/visual.rs) 移除私有缓存与假网格实体，直接向 `WorldAssets` 发布网格并通过 `discard_batch` 卸载；[src/scene/changes.rs](../../src/scene/changes.rs) 将 `RECEIVER_ONLY`/`REGIONAL_HLOD`/`HIDDEN` 纳入 `plain_leaf`，视觉扇区装卸全程保持 `Entities::journal` 有效与增量提取。
- **P0 · ~~休眠与存档脏检查依赖完整 JSON 序列化比对~~（✅ 已修复）**：[src/scene/regions.rs](../../src/scene/regions.rs) 与 [src/scene/regions/prefab.rs](../../src/scene/regions/prefab.rs) 已改为 `unchanged_fields` + `unchanged_with_pool` 结构化与 `TypedPool::raw_json` 零序列化快路径，未修改预制体成员跳过 `export_entity()`。
- **P0 · ~~`rebase_regions()` 整世界深克隆造成 RSS 翻倍~~（✅ 已修复）**：[src/scene/regions/origin.rs](../../src/scene/regions/origin.rs) 在无自定义可失败 `rebase_hooks` 时执行就地平移，并通过 `Entities::shift_animation_tracks()` 避开 `get_mut()` 降级与日志重置（保留自定义 hook 的原子回滚护栏）。
- **P1 · ~~全局双线程 I/O 队列不可取消，滞留暂存预算~~（✅ 已修复）**：[src/scene/regions/io.rs](../../src/scene/regions/io.rs) 与 [src/scene/regions/staging.rs](../../src/scene/regions/staging.rs) 已接入原子取消令牌并在 `visual.rs` / `coarse.rs` 中取消越界任务，短路读盘、LZ4 与 SHA-256 并即刻返还预算。
- **P2 · ~~`WorldIndex::object_cell()` 每次同步开文件做磁盘二分~~（✅ 已缓解，句柄已复用）**：[src/scene/regions/archive.rs](../../src/scene/regions/archive.rs) 已在 `WorldIndex` 上复用文件句柄与长度缓存，消除每次查询的 `File::open` 系统调用（后续可进一步常驻稀疏块索引）。

## 3. `assets` 与 `import`

- **P1 · `AssetRegistry` 暴露位命名空间约束（✅ 5 池独立 `Arc` CoW 已完成）**：[src/assets/registry.rs](../../src/assets/registry.rs) 已将 `WorldAssets` 5 张池表分别 `Arc` 包装以实现细粒度 CoW；仍保留 `0x0fff_ffff` 槽位代数上限以兼容 `visual.rs` 命名空间，且尚未覆盖 `SurfaceVertices`、`GeometryAssets`、`TexturePages`、`PlantGeometry`、`Meshlet`/`ClusterNode`。**方向**：解耦句柄与 `Id` 命名空间，补全缺失资产类型。
- **P2 · `cooked_bytes()` 磁盘缓存无上限且同步全量 SHA-256**：[src/assets.rs](../../src/assets.rs) 向临时目录写入最高 256 MiB 的 `.blob` 且永不淘汰，命中时在调用线程同步读取并计算整文件 SHA-256，写盘失败则静默丢弃。**方向**：引入基于容量/LRU 的缓存清理策略与更轻量的本地校验和。
- **P1 · `import::import()` 克隆整世界、无去重且遗留孤立实体**：[src/import.rs](../../src/import.rs) 入口克隆整个 `World` 并全量 `validate()` 后替换原世界（重置 `journal`）；对重复导入的 glTF 零去重；同时生成未挂入默认场景的孤立节点与纹理实体；`texture_from_image` 静默将 16/32 位浮点图压成 8 位 RGBA8，并忽略 `occlusionTexture`、`KHR_texture_transform` 与采样器参数。**方向**：先在独立子图校验再就地合并，按可达节点裁剪资源并经 `WorldAssets` 去重。

## 4. `engine`（主循环、调度器、渲染管线交接、地图切换）

- **P0 · ~~`Schedule` 子步回滚在热路径逐实体 `Arc::new`~~（✅ 已修复）**：[src/scene/pool.rs](../../src/scene/pool.rs) 将 `TypedColumn<T>::dense_values` 改为内联 `Vec<T>`（列级 `Arc` 负责快照 CoW），[src/scene/changes.rs](../../src/scene/changes.rs) 增加 `apply_typed_existing_in_place` 消除无回滚批的 `Vec<Id>` 分配，[src/sim/context.rs](../../src/sim/context.rs) 将 `PreviousTyped` 内联并按 `TypeId` 复用 `UndoTypedBatch<T>` 缓冲，子步高频更新实现零 `Arc::new` 分配。
- **P1 · `pipeline.rs` 准入释放过早与轮询等待**：[src/engine/pipeline.rs](../../src/engine/pipeline.rs) 的单 `AtomicBool` 准入槽在构图线程取出快照瞬间即释放（早于构图和 GPU 提交），叠加两段 `sync_channel(1)` 与 GPU 队列可堆积 3–4 帧延迟；交互模式下 `Completions::full()` 恒返回 `false` 并静默覆盖未消费帧；`run_rhi()` 依赖超时轮询推进 GPU 退休，[src/engine.rs](../../src/engine.rs) 的 `refine_view()` 以 1 ms `sleep` 忙等，且所有异步退休帧硬编码标记为主视图 `false`。**方向**：将准入信号量与实际 GPU 退休绑定以封顶端到端延迟，用条件变量/事件替代 1 ms 轮询，按真实视图标签报告退休。
- **P1 · `transition.rs` 分离后台线程且切换世界未清理 `cluster_pager`**：[src/engine/transition.rs](../../src/engine/transition.rs) 的 `begin_preload()` 派生游离 OS 线程 `"lab-map-load"` 且不保存 `JoinHandle`，取消或销毁 `Engine` 后线程仍继续运行并持有管线库和页池引用；`prepare_background()` 内部以 1 ms 循环轮询驻留；`commit_prepared()` 切换世界时不清空 `engine.cluster_pager` 中的旧世界页；`reconfigure_world()` 替换 `self.world` 后未同步更新 `residency`/`extraction`/`world_epoch`；`step_portals()` 每 tick 重新分配并求逆全部传送门矩阵。**方向**：托管预加载线程并支持析构等待/取消，切世界时重置旧世界流送页，按 `hierarchy_revision` 缓存静态传送门逆矩阵。
- **P2 · `engine/assembly.rs` 依赖隐式注册分支顺序**：[src/engine/assembly.rs](../../src/engine/assembly.rs) 通过 `eager_linear` / `external_turntables` / `planar` 等条件分支维持系统执行次序，而非用 `SystemOrder::after` 显式声明。**方向**：改为声明式依赖边，消除顺序脆弱性。

## 5. `movement` 与 `physics`

- **P1 · `movement` 与 `physics` 职责循环交叉且刚体公式重复**：
  - [src/physics.rs](../../src/physics.rs) 校验物理组件时反向读取 `movement::linear::LinearBody`；
  - [src/movement/linear.rs](../../src/movement/linear.rs) 负责水化所有 `physics` 组件；
  - [src/movement/linear/pairs.rs](../../src/movement/linear/pairs.rs) 在 `movement` 模块内实现了 OBB-OBB SAT、盒-胶囊、胶囊-胶囊窄相检测与刚体冲量求解；
  - [src/movement/character/contact.rs](../../src/movement/character/contact.rs) 再次重复实现 `inverse_inertia` / 有效质量 / 库仑摩擦冲量计算；
  - 组件键前缀混用 `lab.physics.*`（[src/physics/platforms.rs](../../src/physics/platforms.rs)）与 `engine.physics.*`（[src/physics/collision.rs](../../src/physics/collision.rs)）。
  - **方向**：将刚体动力学、窄相检测与统一接触冲量收敛进 `src/physics/`，令 `src/movement/` 专注输入驱动、`MovementControls` 与角色运动策略，并统一组件前缀为 `engine.physics.*`。
- **P1 · 刚体接触求解与扫掠的保真度局限**：
  - `pairs.rs` 仅求单接触点且只做单轮非迭代冲量求解，无热启动、无睡眠、无接触岛，堆叠刚体无法稳定静止；
  - [src/movement/linear/collide.rs](../../src/movement/linear/collide.rs) 的 `body_proxy()` 将动态 `BoxCollider` 替换为内切直立胶囊去碰撞静态世界，丢失盒体角点且对静态地面/斜坡产生**零角动量力矩**；
  - 角色与线性刚体交互不对称（角色单向推刚体，刚体窄相忽略角色）；
  - [src/physics/sweep.rs](../../src/physics/sweep.rs) 固定 24 步保守前进不收敛时返回 `None`（静默穿透），非直立盒回退全测 12 三角 + 12 棱；[src/physics/support.rs](../../src/physics/support.rs) 仅取单一最朝上面并以零半径点扫掠支撑面。
  - **方向**：升级为多点接触流形 + 迭代序贯冲量（或 XPBD）求解器并支持直接盒-世界碰撞与接触睡眠。
- **P1 · 三份重复 `CollisionWorld` 发布与隐藏缓存副作用**：[src/physics/world.rs](../../src/physics/world.rs) 与 [src/physics/world/publishers.rs](../../src/physics/world/publishers.rs) 维护三份独立碰撞世界快照；`DynamicPublisher` 依赖 `transform_targets()` 偷偷填充 `Mutex<Option<Cache>>` 供 `run()` 消费，且 `publish_snapshot()` 每次有碰撞体移动就重新分配多组 `Vec`；`BoxIndex`（[src/physics/collision.rs](../../src/physics/collision.rs)）使用中位数划分而非 SAH，超阈值后整树重建；[src/physics/articulation.rs](../../src/physics/articulation.rs) 硬编码 2 节链与 `0.025 m` 半径并每步分配 `Vec`。**方向**：同一固定时钟域共享一份增量更新的动态 BVH（DBVT）与复用暂存缓冲，消除 `transform_targets` 副作用依赖。

## 6. `animation`

- **P0 · ~~UAF 通用运行时宿主滞留实验目录~~（✅ 已扶正至 `src/animation/runtime/`，剩余与 `playback` 深度融合）**：[src/animation/runtime.rs](../../src/animation/runtime.rs) 已整合通用 `PoseGraphCache`、`EvalScratch`、`MotionSearchIndex`（24-D/6-D PCA KD-tree 与扫描检索）、参数化 `LocomotionRates`/`travel`、`describe/edit/configure_physical_limbs`、`execute_evaluation_plan`、`apply_lod_transition` 与独立核心组件 `UafPoseGraphActor` / `UafPoseGraphSystem`，并接入 `engine/assembly.rs` 水化与装配；[src/experiments/motion/silver/](../../src/experiments/motion/silver/) 已瘦身为角色专有状态机与资产配置薄壳。**后续方向**：与 [src/animation/playback.rs](../../src/animation/playback.rs) 统一播放调度桥接。
- **P1 · 核心骨骼与物理肢体硬编码银狼规格**：[src/animation/rig.rs](../../src/animation/rig.rs) 的 `HumanoidRig::bind()` 强制要求手部存在唯一 `fingertip_name` 与 `PalmMarker`，导致任意普通人形骨架无法绑定；[src/animation/physical.rs](../../src/animation/physical.rs) 硬编码 `[LimbIsland; 3]`（忽略 `secondary_arm`）和躯干胶囊高度 `hip + 0.06..0.36 m`；`vm.rs` 仅支持旋转通道与 1D 混合空间。**方向**：令指尖/掌心标记可选，由骨架元数据驱动物理肢体链与躯干包围体，并扩展完整 TRS 通道。
- **P1 · `morph.rs` 与 `ragdoll.rs` 扩展性不足**：[src/animation/playback/morph.rs](../../src/animation/playback/morph.rs) 权重变化时在 CPU 克隆整份 `Mesh` 并触发全量 GPU 重传，且缺少显式 `SystemOrder::after`；[src/animation/playback/ragdoll.rs](../../src/animation/playback/ragdoll.rs) 要求手填静态 `colliders: Vec<Id>` 而非查询 `CollisionWorld`（直接穿过大世界流送地形与区域盒体），且跑在可变步长帧时钟上。**方向**：morph 改由 GPU Compute/蒙皮阶段叠加；ragdoll 迁至固定物理时钟并接入 `CollisionWorld`。

## 7. `render::scene`（场景提取、增量更新、快照与浮动原点）

- **P1 · 增量提取对簇/蒙皮增删与未注册组件过于保守**：
  - [src/render/scene/leaf_edits.rs](../../src/render/scene/leaf_edits.rs) 拒绝一切涉及蒙皮实例、Cluster LOD 实例（且插入与删除判定条件不对称）、非叶节点或同帧父子同生的增量编辑，导致流送激活或 NPC 生成频繁回退 `SceneExtractor::rebuild`；非尾部普通叶增删也会重排全部 `GeometryRoutes` 与 `InstancePages`；
  - [src/render/scene/incremental.rs](../../src/render/scene/incremental.rs) 遇到任何未在 `SnapshotRegistry` 注册的原始组件写操作即回退全量重建，且空闲帧为了清零 `ExtractionStats` 还会多克隆一次 `RenderScene`，并硬编码特判 `clusters::REGION_BINDINGS_SETTING`。
  - **方向**：用自由槽表解耦 GPU 绘制索引与排序实体 ID，支持簇与蒙皮的增量槽位增删；仅对白名单渲染组件响应变更；将 `ExtractionStats` 移出 `RenderScene` 相等判断。
- **P2 · `TransformCache` 空洞不回收与 `VisualBudget` 盲区**：[src/render/scene/transforms.rs](../../src/render/scene/transforms.rs) 为保护稠密 DFS 区间从不复用 `0..dense_len` 内的空洞；`VisualBudget` 仅节流带 `PoseSpace` 的蒙皮，世界空间蒙皮完全绕过预算；Rayon 派发前仍遍历全部调色板。
- **P1 · `RenderScene::rebased` 全量深拷贝且漏移光源**：[src/render/scene.rs](../../src/render/scene.rs) 与 [src/render/scene/pages.rs](../../src/render/scene/pages.rs) 在浮动原点平移时深拷贝所有实例并重建模型缓冲（`Sequence::rebase` 最多调用两次），且未平移 `self.lights` 里的点光源位置。**方向**：以世界原点偏移量驱动着色器相对相机坐标，免去全量克隆并统一光源平移。
- **P2 · `Snapshot` 上帝结构与副作用 I/O**：[src/render/scene/view.rs](../../src/render/scene/view.rs) 的 `Snapshot` 混杂场景、设备能力、区域流送、时序状态与环境变量开关；`SceneExtractor::snapshot()` 内部按需读盘加载配置 JSON；`SnapshotComponent` 持有 `FrameGraph` 回调造成反向耦合。**方向**：拆分为 `RenderView` / `DeviceContext` / `RegionVisibility` 并由初始化显式注入配置。

## 8. `render::geometry` 与 `render::visibility`

- **P0 · ~~`forest_stream` 平行几何路径冗余~~（✅ 已退役）**：原 `experiments/vegetation/streaming.rs`、`config/woodland.json`、`examples/world_residency.rs` 与 19 个专用着色器已整体移除，森林与远景树冠统一归口 `ClusterLod` + `material::streamed`。
- **P1 · ~~可见性与运动地址表的 $O(S^2)$ 线性去重~~（✅ 已修复）**：[src/render/visibility.rs](../../src/render/visibility.rs) 的 `SurfaceRecords` 与 [src/render/visibility/motion.rs](../../src/render/visibility/motion.rs) 的 `motion::Table` 已配对 `HashMap<AddressEntry, u32>` 实现 $O(1)$ 去重。
- **P1 · ~~`SkinBatches` 缺 `buffer_ranges` 导致 RDG 假串行~~（✅ 已修复）**：[src/render/geometry/skin.rs](../../src/render/geometry/skin.rs) 的 `SkinBatches::finish` 已按合并后的连续字节区间调用 `g.buffer_ranges()`，多蒙皮网格现并行执行。
- **P1 · 最坏上界工作列表与双视图硬编码**：[src/render/geometry/clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs) 对 BVH 节点、簇队列与砖任务按常驻最坏上界静态预分配，且逐 BVH 层级发射独立 `ComputeIndirect` 产生多层屏障；[src/render/geometry/clusters.rs](../../src/render/geometry/clusters.rs) 的 `region_tables` 与 `hiz_origin` 硬编码长度 2 的数组，仅支持主/副两视图。**方向**：改用有界自适配工作池与按 `ViewId` 索引的视图状态。
- **P1 · 体素 64 位原子限制与 2× 全屏拷贝（✅ `brick_resolve_job.comp` 已补入预热列表）**：[src/render/geometry/clusters/gpu/bricks.rs](../../src/render/geometry/clusters/gpu/bricks.rs) 受限于 RDG 禁写 Storage Image，Compute 体素额外占 20 B/px 中间缓冲并做两次全屏 `Op::WritePixels`；总命中槽超 32 位时退化为 `brick_resolve_job.comp` 二次 DDA；此外 `brick_seed.comp` 仅在 Main 阶段执行而未在 Post 三角后合并深度，使 Post 体素无法对 Post 三角执行 DDA 早期深度剔除；[shaders/materials/surface.slang](../../shaders/materials/surface.slang) 逐像素/逐顶点求 `transpose(inverse(mat3(...)))`。**方向**：开放 Storage Image 写入，在 Post 三角后合并 `winners` 深度，预存法线矩阵或四元数。

## 9. `render::material`、`lighting`、`accel`、`post`、`pipeline`、`outline`

- **P1 · 材质分箱 RDG 假串行与空 bin 冗余派发**：[src/render/material/shading.rs](../../src/render/material/shading.rs) 每个材质 bin 都对同一 `Linear HDR scene color` 声明 `ComputeReadWrite` 导致全部分箱串行，且对当前场景未使用的已注册着色核照样发射间接派发与计数器回读；[src/render/material.rs](../../src/render/material.rs) 的 `replace_builtin` 原地篡改内置 PBR/Toon 程序，`bin()` 线性扫描核表。**方向**：支持 RDG 不相交散射写标注，跳过零使用核，分离光照模式程序表。
- **P1 · VSM 三套分裂、着色后乘暗失真与静态太阳方向**：[src/render/lighting/shadows.rs](../../src/render/lighting/shadows.rs) 与 [src/render/lighting/shadows/regional.rs](../../src/render/lighting/shadows/regional.rs) 存在区域、蒙皮和 `forest_stream` 三套 VSM 装配；`VirtualShadowMap::resolve` 在 `material::shade` 之后直接乘暗 `layers.color`，错误压暗环境光、GI 与自发光；太阳方向仅在建场时固化；[src/render/lighting/shadows/skinned.rs](../../src/render/lighting/shadows/skinned.rs) 无条件分配 4 MiB 蒙皮作业缓冲；CPU 每帧 $O(\text{instances})$ 扫描且硬编码双视图。**方向**：统一各类投影体并将 VSM 作为 `LightingInput::ShadowMap` 接入光照栈仅调制直射太阳项，逐帧读取场景光源太阳方向并按需定容。
- **P0 · ~~核心光照与 `experiments` 层次倒挂、渲染管线双骨架与有状态全局单例、`render -> engine` 控制台依赖环~~（✅ 已完成）**：ReSTIR DI 核心运行时（`RestirDirectAlgorithm`、`geometry.rs`、`graph.rs`、`ray_scene.rs`）已完整迁入 [src/render/lighting/restir.rs](../../src/render/lighting/restir.rs) 与 [src/render/lighting/restir/graph.rs](../../src/render/lighting/restir/graph.rs)，并接入 `BUILTIN_LIGHT_REGISTRY` 与 `DefaultWorldLoader`；移除 [src/render/pipeline.rs](../../src/render/pipeline.rs) 中的全局 `DEFAULT_MODULES` 单例，合并统一帧骨架 `build_frame_with_staged_modules`（含 `BackdropSlot` 与 `ViewId`），修复 `GeometryModules::finish()` 丢弃自定义模块与粒子跨视图/缩容丢失问题；将 `ibl`/`restir`/`particles` 控制台命令迁入 `src/console/`，解除 `render` 对 `Engine` 控制台命令的反向依赖（仅余 `clusters/plant.rs` 实现 `engine::SimulationSystem`）。
- **P1 · CLAS 世界空间重建成本（✅ `accel::gather` 已启用 `buffer_ranges` 并行化）**：[src/render/accel.rs](../../src/render/accel.rs) 的 `gather()` 已通过 `buffer_ranges` 声明不相交字节区间恢复 GPU 并行收集；但 [src/render/geometry/clusters/gpu/mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) 仍每帧把 CLAS 顶点变换到世界空间并构建单一巨型 `Forest cluster BLAS`（上限 ~80 MiB，原点平移击穿缓存），静态索引缓存 `RESIDENT_RAY_INDICES` 仍为全局指针哈希表。**方向**：静态刚体 CLAS 改为对象/格局部空间 + TLAS 变换复用。
- **P0 · DLSS 3× 全屏拷贝与 FreeFly TAA 误重置**：[src/render/post/ngx.rs](../../src/render/post/ngx.rs) 因 RDG 不支持 Storage Image，每帧额外执行 `dlss_input.comp` → `WritePixels`（颜色）→ `WritePixels`（运动）→ `Op::Dlss` → `ReadPixels`（输出）；[src/render/post.rs](../../src/render/post.rs) 用轨道臂长 `camera.distance` 判断切镜，在 `FreeFly` 模式下造成误重置；[src/render/post/taa.rs](../../src/render/post/taa.rs) 使用全局固定键 `b"TAAcolor"` / `b"TAAtags "`。**方向**：开放 RDG Storage Image 消除 3× 拷贝，改用瞬移标记与视锥重叠判定切镜，历史键纳入 `ViewId`。
- **P1 · ~~`outline.rs` 静态边拓扑每帧重传~~（✅ 已修复常驻缓存，剩余批处理绘制）**：[src/render/outline.rs](../../src/render/outline.rs) 已将 `"Silhouette edges"` 与 `"Incident faces"` 切换为 `g.resident_input(...)` 接入常驻缓存（后续可进一步批处理多物体描边绘制）。

## 10. `streaming`（虚拟页流送与 DirectStorage）

- **P0 · ~~四套割裂流送体系与贪心预算饿死~~（✅ 已完成统一与治理）**：
  - ✅ 退役 `forest_stream` 独立流送与图集；
  - ✅ [src/streaming/disk.rs](../../src/streaming/disk.rs) 将全部 `Streamer` 收敛至全局唯一 `DiskIoService::shared()` 后台线程与共享 8 MiB `PageSlabPool`；
  - ✅ [src/render/material/streamed.rs](../../src/render/material/streamed.rs) 与 [src/streaming.rs](../../src/streaming.rs) 通过 `Streamer::replace_packages` 与 `Library::reuse` 实现增量纹理注册，保留存活物理页租约；
  - ✅ [src/render/pipeline/stream_resources.rs](../../src/render/pipeline/stream_resources.rs) 实现 Cluster-LOD 与虚拟纹理间的公平 work-conserving 预算仲裁，并将每帧多页上传合并为单个 `Op::CopyImportedBuffers` RDG 传输 pass。
- **P0 · ~~`Streamer::select` $O(N)$ 扫描与 `disk.rs` 错退 panic~~（✅ 已修复；剩余非核心优化）**：
  - ✅ [src/streaming.rs](../../src/streaming.rs) 已改为单次预扫 + $O(1)$ 空槽弹出；
  - ✅ [src/streaming/disk.rs](../../src/streaming/disk.rs) 已修复 DirectStorage 错退 panic 并封顶宿主块缓存；
  - 剩余：[src/streaming/feedback.rs](../../src/streaming/feedback.rs) 硬上限 `MAX_UNITS = 16384` 与双视图硬编码；DirectStorage 轮询仍用 1 ms 睡眠（可换 Win32 事件）；[src/streaming/texture.rs](../../src/streaming/texture.rs) 未压缩 RGBA8 虚拟纹理瓦片（可引入 BC7/BC5）。

## 11. `rdg`（渲染依赖图编译、裁剪与缓存）

- **P0 · SPIR-V 校验器显式禁止 Storage Image 写入**：[src/rdg/spirv/descriptors.rs](../../src/rdg/spirv/descriptors.rs) 的 `Kind::Image { sampled: false, .. } => false` 直接拒绝计算着色器 `imageStore`（尽管 [src/rhi/heap.rs](../../src/rhi/heap.rs) 已实现 `STORAGE_IMAGE` 描述符），是导致 DLSS 3× 拷贝与体素 2× 拷贝的系统性根源。**方向**：在 `rdg::types`、`validate.rs`、`descriptors.rs` 与 `rhi/record.rs` 贯通 `ComputeImageWrite` / `ComputeImageReadWrite` 与 `GENERAL` 布局转换。
- **P1 · 调度缓存脆弱、命中仍深拷贝且裁剪晚于屏障计算**：
  - [src/rdg/schedule_cache.rs](../../src/rdg/schedule_cache.rs) 4 槽缓存要求 pass 数、资源数与全部 `Resource` 下标完全一致，任意单页流送拷贝即令所有后续下标偏移而全盘未命中；
  - [src/rdg/compile.rs](../../src/rdg/compile.rs) 即使命中模板仍深拷贝 `steps`、`written`、`images`、`uses`，随后 [src/rdg/liveness.rs](../../src/rdg/liveness.rs) 才做死 pass 裁剪（既无法缓存裁剪结果，又可能在裁剪后留下已删 pass 引入的陈旧屏障）；
  - 每帧（含缓存命中）重复执行 `spirv::validate_bindings`（加 `RwLock` 读锁并分配 `Vec`）；
  - [src/rdg.rs](../../src/rdg.rs) 的 `expanded_uses` 将 `AddressTable` 内全部流送页展开进每个读者的 `pass_uses`，极易突破 65,536 上限（静默禁用模板缓存）并诱发 RHI 跨队列二次扫描。
  - **方向**：先裁剪再算屏障并缓存不可变 `Arc<Template>`；将完整 SPIR-V 绑定校验下沉至调试构建或按 `(Shader, 绑定签名)` 缓存；对只读页表用代次组句柄替代逐页展开。

## 12. `rhi`（Vulkan 执行、描述符堆、内存池、队列与呈现）

- **P0 · ~~帧路径中的同步停顿~~（✅ 核心停顿已消除；剩余未预热变体同步编译）**：
  - ✅ [src/rhi/ngx.rs](../../src/rhi/ngx.rs) 与 [src/rhi/ngx_bridge.cpp](../../src/rhi/ngx_bridge.cpp) 拆分 NGX 句柄所有权并按队列时间线延迟退役，彻底移除 `evaluate()` 中的两处 `device_wait_idle()`；
  - ✅ [src/rhi/present.rs](../../src/rhi/present.rs)、[src/rhi/queues.rs](../../src/rhi/queues.rs) 与 [src/rhi/mod.rs](../../src/rhi/mod.rs) 移除 `Surface::recreate()` 的 `queue_wait_idle`，旧交换链延迟 4 帧退役；并将全部并行场景命令缓冲录制前移至 `acquire_next_image_khr` 之前与 WSI 获取重叠；
  - ✅ [src/rhi/device.rs](../../src/rhi/device.rs)、[src/rhi/slot.rs](../../src/rhi/slot.rs) 与 [src/rhi/retire.rs](../../src/rhi/retire.rs) 启用 Vulkan 1.2 `host_query_reset`，每帧槽合并单一查询池并在退役时通过单次 `WITH_AVAILABILITY` 批量读回（仅在未就绪时回退 `WAIT`）；
  - 剩余：[src/rhi/mod.rs](../../src/rhi/mod.rs) 遇未预热变体仍在 RHI 线程同步编译管线。
- **P1 · ~~精确字节复用震荡与慢速流送页退役~~（✅ 已修复；剩余独占 AS Scratch）**：
  - ✅ [src/rhi/prepare.rs](../../src/rhi/prepare.rs) 已对非精确缓冲与 `reuse.groups` 启用容量迟滞（`bytes <= cap <= max(2 * bytes, 256)`）并在 `Rows::upload` 使用 `mapped_prefix`；
  - ✅ [src/rhi/retire.rs](../../src/rhi/retire.rs) 已将每帧退役流送页上限由 8 提升至 256；
  - 剩余：[src/rhi/ray.rs](../../src/rhi/ray.rs) 为每个动态 `Acceleration` 永久保留独占 `scratch` 缓冲，未按帧内瞬态复用。
- **P1 · ~~`rhi -> render` 依赖环、`FrameSlot` 字符串键与多视图历史互踩~~（✅ 核心已解耦；剩余非着色器资源槽紧凑化）**：新增 [src/rdg/execution.rs](../../src/rdg/execution.rs) 与 [src/rhi/execution.rs](../../src/rhi/execution.rs)（`FrameSubmission` / `FrameResidency`），使 `src/rhi/` 生产代码对 `crate::render` 引用归零；[src/rhi/heap.rs](../../src/rhi/heap.rs) 通过 `Heap::flush` 单次批量写入脏描述符；[src/rhi/slot.rs](../../src/rhi/slot.rs) 已用零分配静态结构键 `SlotKey` 替代 `(String, owner, occurrence)` 字符串匹配；[src/rhi/prepare.rs](../../src/rhi/prepare.rs) 与 [src/rhi/queues.rs](../../src/rhi/queues.rs) 引入 `HISTORY_GRACE_FRAMES = 4` 宽限保留，防止交替多视图驱逐暖历史。**后续方向**：为非着色器资源跳过描述符槽分配。
- **P2 · ~~`queues.rs` 逐帧字符串克隆与 $O(U^2)$ 跨队列等待扫描~~（✅ 已修复；剩余双视图硬编码）**：[src/rhi/queues.rs](../../src/rhi/queues.rs) 的 `PassCostHistory` 已改为 `[HashMap<Box<str>, f64>; 16]` 零分配 `&str` 查询，`Timelines::submit` 大 pass 跨队列扫描已优化至 $O(U)$；[src/rhi/mod.rs](../../src/rhi/mod.rs) 仍硬编码双视图历史停放并维护两份管线缓存映射。**方向**：以 `HashMap<ViewId, ViewState>` 取代双槽数组。

## 13. `experiments`、`presets`、`console`、`ui`、`config`、`cli`、`audio`、`recording` 与 `build.rs`

- **P0 · 剩余通用场景装配与材质基础能力仍在 `experiments/`（✅ ReSTIR 与 UAF 运行时宿主已迁入核心）**：当前核心库对 `experiments`/`presets` 保持零反向引用，ReSTIR DI（[src/render/lighting/restir.rs](../../src/render/lighting/restir.rs)）、通用 UAF 动画运行时宿主（[src/animation/runtime.rs](../../src/animation/runtime.rs)）以及 `ibl`/`restir`/`particles` 控制台命令已内化至核心并接入 `DefaultWorldLoader`；但 `ClusterLod` + `REGIONAL_VSM` 通用场景装配（[src/experiments/assembly.rs](../../src/experiments/assembly.rs)、[src/experiments/composition.rs](../../src/experiments/composition.rs)）、卡通/面部 SDF（[src/experiments/cartoon.rs](../../src/experiments/cartoon.rs)）、水面/河道（[src/experiments/effects.rs](../../src/experiments/effects.rs)）及植被风动材质（[src/experiments/vegetation.rs](../../src/experiments/vegetation.rs)）仍在 `src/experiments/` 下，[src/experiments/assembly.rs](../../src/experiments/assembly.rs) 硬编码了 `assets/citadel/` URI 解析，[src/experiments/inspect.rs](../../src/experiments/inspect.rs) 硬编码 `"lab.windward_reach"` / `"lab.highlands"` / `cartoon` / `silver`。**方向**：继续将通用材质与场景装配提升至 `engine` / `render`，用能力注册表替代 `inspect.rs` 与 `presets.rs` 中的场景名硬编码，`src/experiments/` 仅保留地图与基准装配。
- **P1 · `console.rs` 扩展返回值语义与参数解析（✅ `lod`/`lodview` 全世界降级已修复）**：[src/console.rs](../../src/console.rs) 中 `lod` / `lodview` 已改用 `first_raw_component` + `set_setting`，不再触发 `editable_rows()` 降级全世界 `TypedPool`；仍遗留 `import` 命令二次克隆 `World`、引号剥离不支持带空格路径加选项，以及 `CommandExtension::execute` 用 `Result<Option<String>>` 混用语义。**方向**：引入 shell 风格参数分词与显式 `CommandOutcome` 枚举。
- **P1 · `ui.rs` 在 `Render::render` 中驱动引擎与 Win32 强绑定**：[src/ui.rs](../../src/ui.rs) 直接在 GPUI `Render::render()` 内推进输入、`engine.tick()`、帧消费和 `hud.update()`，任何按键或点击触发的 `cx.notify()` 都会在同一刷新周期内多跑一次 `tick()`；直接依赖 `experiments::inspect`，且靠匹配 pass 名称字符串判断 TAA/DLAA/DLSS；[src/ui/viewport.rs](../../src/ui/viewport.rs) 直接调用 Win32 `WS_POPUP` 子类化窗口且无平台抽象。**方向**：将引擎步进迁出 `Render::render` 到独立帧调度回调，通过宿主扩展 trait 解耦 `inspect`，在 `FrameProfile` 暴露类型化后处理状态。
- **P2 · `config` / `cli` / `audio` / `recording` / `build.rs` 工程债**：
  - [src/config.rs](../../src/config.rs) 与 [src/config/simulation.rs](../../src/config/simulation.rs) 将物理/运动/动画设为全局不可变 `LazyLock`（无法热重载或进程内单测），却在 `rhi`/`streaming`/`WorldIndex` 反序列化中反复读盘解析 JSON，且发布版仍回退编译主机路径 `CARGO_MANIFEST_DIR/config`；
  - [src/cli.rs](../../src/cli.rs) 在参数校验期即调用 `create_dir_all`，且未拦截 `--capture` 混用 `--fps`/`--duration`；
  - [src/audio.rs](../../src/audio.rs) 首次播放时在主线程同步打开音频设备、无声部抢占、无 3D 空间化与模拟事件总线；
  - [src/recording.rs](../../src/recording.rs) 硬编码 `LIVE_FPS = 30`、相对 CWD 查找 `target/tools/ffmpeg.exe`、未捕获 FFmpeg `stderr` 且 `Drop` 阻塞 UI 线程；
  - [build.rs](../../build.rs) 维护 170+ 手工着色器矩阵、单独为 `citadel.json` 生成 `builtin_presets.rs`，并跨越 `OUT_DIR` 祖先路径直接向 `target/` 拷贝 DirectStorage DLL。
