# 全引擎分模块设计审查与遗留问题清单

本文基于当前代码实现，对 `src/` 下全部核心与实验模块进行逐模块设计审查。所有问题均对应当前代码中的真实数据结构、控制流或性能热点，并按影响范围给出改进方向与全局优先级。关于多几何表示的统一机制与 10 处管线接缝，另见[多几何统一管线](unified-geometry.md)。

## 全局优先级总览

| 优先级 | 核心主题 | 涉及模块 |
| --- | --- | --- |
| **P0** | 完成（或清理）半迁移的 `WorldAssets` 与 RLRP v3 依赖管理，消除 `VisualStream` 注入网格实体导致的每扇区日志失效，瘦身 `Entity` 巨型结构体 | `scene` · `scene::regions` · `assets` · `import` |
| **P0** | 治理大世界 RSS 泄漏与主线程尖峰：`EntityRows` 空组不回收与 `incarnations` 锁存、`regions::changed()` JSON 序列化脏检查、`rebase_regions()` 全量克隆 `World`、`Schedule` 子步 `UndoArena` 逐实体 `Arc::new` | `scene` · `scene::regions` · `engine` |
| **P0** | RDG 开放 Storage Image 写入，消除 DLSS 3× 与 Compute 体素 2× 全屏缓冲↔图像拷贝 | `rdg` · `render::post` · `render::geometry` · `rhi` |
| **P0** | 将核心引擎能力从 `experiments/` 内化至核心层（场景装配 `composition`、ReSTIR、UAF 运行时宿主、卡通/水面/植被基础模块），并废弃 `forest_stream` 平行管线 | `experiments` · `render::lighting` · `animation` |
| **P0** | 统一四套割裂流送池，修复 `Streamer::select` $O(N)$ 扫描、`disk.rs` 错退 panic 与 `retire.rs` 每帧仅退役 8 页的显存滞留 | `streaming` · `rhi` · `render::pipeline` |
| **P1** | 消除渲染/RHI 热点串行与卡顿：`SurfaceRecords`/`motion::Table` $O(S^2)$ 地址去重、`SkinBatches`/`accel::gather` 缺 `buffer_ranges`、`outline.rs` 每帧重传静态边、`ngx.rs` `device_wait_idle`、`prepare.rs` 精确字节震荡、`slot.rs` 尾部描述符失效 | `render` · `rhi` |
| **P1** | 拆分 `movement` 与 `physics` 循环职责，升级刚体接触求解器（摆脱盒体退化为胶囊及单轮单点求解），将 VSM 纳入 `FrameLighting` 修复着色后乘暗与固定太阳方向 | `movement` · `physics` · `render::lighting` |
| **P1** | 增量提取支持簇/蒙皮增删并停止因未注册组件触发全量重建；修复 `console.rs` `lod`/`lodview` 全世界降级与 `ui.rs` 在 `Render::render` 内推进模拟 | `render::scene` · `console` · `ui` |
| **P2** | 强化 RDG 调度缓存（先裁剪再缓存、零拷贝共享模板、避免 `expanded_uses` 展开页表）、去除多处双视图硬编码、修复 FreeFly TAA 误重置、清理 `config`/`cli`/`audio`/`recording`/`build.rs` 工程债 | `rdg` · `rhi` · `render` · `config` · `build.rs` |

---

## 1. `scene`（ECS 存储、`Entity`、`TypedPool`、变更日志）

- **P0 · `WorldAssets` 尚未接入生产链路**：[src/scene.rs](../../src/scene.rs) 与 [src/assets/registry.rs](../../src/assets/registry.rs) 定义了 5 类带代数资产池 `WorldAssets`，但 `World::assets` 带有 `#[serde(skip)]`，目前仅在单元测试中被读写；`Entity`、`import.rs`、`VisualStream` 与渲染提取仍把网格、纹理、材质、蒙皮和动画存作普通实体行。**方向**：补齐序列化/内容摘要回填并将资产实体逐步迁移至 `AssetHandle<T>`，避免长期维护两套并行的资产模型。
- **P0 · `Entity` 巨型结构体拉低 16 KiB 块密度并在 `LiveRow` 中双倍占内存**：[src/scene.rs](../../src/scene.rs) 的 `Entity` 内联 19 个字段（含未装箱的 `MaterialDefinition`、`MaterialInstance`、`Skin`、`Light`、`Instance` 与 10 个 `Option<Arc<...>>`），单行约 650–800 字节，导致 16 KiB `Chunk<Entity>` 仅能容纳约 20–25 个实体（而非设计的 64）；同时 `RegionRuntime::live`（[src/scene/regions.rs](../../src/scene/regions.rs)）为每个活动放置克隆完整 `Entity` 作为 `original` 基线，产生 2× 内存开销。**方向**：将冷资产/材质载荷移入 `WorldAssets` 或稀疏 `TypedPool` 列，让 `Entity` 回归紧凑的变换/层级/实例头。
- **P0 · `EntityRows` 元数据与 `incarnations` 单调增长（大世界 RSS 爬升根因之一）**：[src/scene/entity_rows.rs](../../src/scene/entity_rows.rs) 中 `ensure_group()` 创建的 `(region, signature)` 分组在区域卸载变空后从不回收，16 分片 `index` 与 `slots` 也从不缩容；更严重的是 [src/scene/changes.rs](../../src/scene/changes.rs) 中 `Entities::highest_id` 会被任意激活过的区域放置 ID（`1 << 48`）或预制体成员 ID（`0xc000_...`）永久拉高，导致此后每一次普通 `spawn()` 都因 `id <= highest_id` 而向 `incarnations` 插入记录。**方向**：回收空 `StorageGroup`，将全局实体与区域实体的 `highest_id` 分离追踪，卸载峰值后按负载因子压缩分片。
- **P1 · `TypedPool` + `ComponentSet` 双轨存储与日志失效陷阱**：`Entities::clone()` 重置 `journal` 身份，任何克隆后替换 `World` 的操作（`import`、`rebase_regions`、`reconfigure_world`）都迫使下游提取全量重建；`get_mut()` / `values_mut()`（`editable_rows()`）会将类型化组件降级回 JSON `ComponentSet` 并作废 `journal` 与 `proxy_edits`；`TypedPool::has_any_for_entity` / `entity_keys`（[src/scene/pool.rs](../../src/scene/pool.rs)）每次签名或序列化都线性扫描全部列槽位。**方向**：为每实体维护活跃列位图，逐步淘汰核心引擎组件的 JSON 双轨存根，以就地事务编辑替代克隆替换。

## 2. `scene::regions`（大世界分区驻留、包格式、浮动原点）

- **P0 · RLRP v3 依赖表与 `PackageDependencyManager` 尚未接入实际流送**：[src/scene/regions/pack.rs](../../src/scene/regions/pack.rs) 实现了带内容依赖表的 RLRP v3 与加载/取消/提交事务管理器，但 [src/scene/regions/archive.rs](../../src/scene/regions/archive.rs) 仍固定调用 v1/v2 的 `pack::encode()` / `pack::decode()`，且 `Residency` 与 `VisualStream` 均未实例化 `PackageDependencyManager`。**方向**：将其接入 `WorldIndex` 与 `WorldAssets`，取代 `VisualStream` 私有的实体注入逻辑。
- **P0 · `VisualStream` 绕过 `WorldAssets` 且每次扇区进出都作废 ECS 日志**：[src/scene/regions/visual.rs](../../src/scene/regions/visual.rs) 在主线程与 I/O 线程各维护一套私有资产缓存，加载扇区时向 `world.entities` 写入 `ASSET_BASE | handle` 的带 `mesh: Some(...)` 实体。因为 `Entities::plain_leaf()` 判定其为非纯叶行，`structure_changed()` 会在**每一个远景视觉扇区加载与卸载时调用 `journal.invalidate()`**，强迫 `SceneExtractor` 全量重建；卸载时还逐行调用 `remove()` 而非整块丢弃。**方向**：视觉扇区网格通过 `WorldAssets` 或渲染侧句柄发布，不再写入 `World::entities`。
- **P0 · 休眠与存档脏检查依赖完整 JSON 序列化比对**：[src/scene/regions.rs](../../src/scene/regions.rs) 的 `changed()` 一旦检测到实体含有任意 `TypedPool` 组件（所有碰撞体、刚体、角色、弹簧、动画播放器皆如此），便跳过静态比较，改为执行 `serde_json::to_vec(&projected) == serde_json::to_vec(&row.original)`；[src/scene/regions/prefab.rs](../../src/scene/regions/prefab.rs) 的 `checkpoint()` 同样先导出 JSON 再比字节。**方向**：利用行脏位和类型化列写标记结合结构化 `PartialEq` 判断变更，彻底移除热路径 JSON 序列化。
- **P0 · `rebase_regions()` 整世界深克隆造成 RSS 翻倍**：[src/scene/regions/origin.rs](../../src/scene/regions/origin.rs) 先执行 `let mut next = self.clone()`，随后逐根平移并调用 `get_mut()` 修改动画轨道，导致几乎全部 `Chunk`、`SlotMeta`、`substep_history` 与碰撞结构触发 CoW 复制，同时重置日志并降级动画实体的类型化组件。**方向**：预检后就地平移原点，为动画轨道提供不触发 `get_mut()` 降级的专用平移接口。
- **P1 · 全局双线程 I/O 队列不可取消，滞留暂存预算**：[src/scene/regions/io.rs](../../src/scene/regions/io.rs) 中四个流送子系统共享全局 2 线程 Rayon 池且无取消令牌，镜头快速掠过后过时任务仍执行完整读盘、LZ4 解压和 SHA-256 校验，持续占用 [src/scene/regions/staging.rs](../../src/scene/regions/staging.rs) 预算直至主线程排空。**方向**：为每条请求附带代次/取消原子标志，在读盘和解压前短路放弃并即刻返还预算。
- **P2 · `WorldIndex::object_cell()` 每次同步开文件做磁盘二分**：[src/scene/regions/archive.rs](../../src/scene/regions/archive.rs) 每次查询都重新 `File::open` 并做 $O(\log N)$ 次同步 `seek`+`read_exact`。**方向**：常驻稀疏块索引或内存映射，避免阻塞调用线程。

## 3. `assets` 与 `import`

- **P1 · `AssetRegistry` 暴露位命名空间约束且 CoW 粒度过粗**：[src/assets/registry.rs](../../src/assets/registry.rs) 将槽位代数上限锁死在 `0x0fff_ffff` 以迁就 `visual.rs` 的高 4 位命名空间编码；`WorldAssets` 整体 `#[derive(Clone)]`，单次获取或释放资源会拷贝全部 5 张池表；且尚未覆盖 `SurfaceVertices`、`GeometryAssets`、`TexturePages`、`PlantGeometry`、`Meshlet`/`ClusterNode`。**方向**：各池独立 `Arc` 包装，解耦句柄与 `Id` 命名空间，补全缺失资产类型。
- **P2 · `cooked_bytes()` 磁盘缓存无上限且同步全量 SHA-256**：[src/assets.rs](../../src/assets.rs) 向临时目录写入最高 256 MiB 的 `.blob` 且永不淘汰，命中时在调用线程同步读取并计算整文件 SHA-256，写盘失败则静默丢弃。**方向**：引入基于容量/LRU 的缓存清理策略与更轻量的本地校验和。
- **P1 · `import::import()` 克隆整世界、无去重且遗留孤立实体**：[src/import.rs](../../src/import.rs) 入口克隆整个 `World` 并全量 `validate()` 后替换原世界（重置 `journal`）；对重复导入的 glTF 零去重；同时生成未挂入默认场景的孤立节点与纹理实体；`texture_from_image` 静默将 16/32 位浮点图压成 8 位 RGBA8，并忽略 `occlusionTexture`、`KHR_texture_transform` 与采样器参数。**方向**：先在独立子图校验再就地合并，按可达节点裁剪资源并经 `WorldAssets` 去重。

## 4. `engine`（主循环、调度器、渲染管线交接、地图切换）

- **P0 · `Schedule` 子步回滚在热路径逐实体 `Arc::new`**：[src/engine/schedule.rs](../../src/engine/schedule.rs) 的 `run_substep()` 对除最后一批外的所有批次开启撤销捕获，使 `TypedBatch` 落入 `upsert_existing_capturing()`（[src/engine/schedule/context.rs](../../src/engine/schedule/context.rs) · [src/scene/pool.rs](../../src/scene/pool.rs)），每子步每实体每组件分配新的 `Arc<T>`，令就地零分配快路径失效；不透明 `System` 甚至触发 `world.clone()`。此外 `finish_tick()` 在 `dt == 0` 时仍调用 `Arc::make_mut(world)` 重写时钟；`Schedule::undo` 外层的 `Mutex` 仅在 `&mut self` 下使用，属于冗余封装。**方向**：将细粒度子步回滚改为按需启用或基于轻量差异缓冲，零步长跳过时钟写回，移除冗余 `Mutex`。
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

- **P0 · 两套动画架构割裂，UAF 运行时仍滞留实验目录**：[src/animation/playback.rs](../../src/animation/playback.rs) 提供面向关键帧片段、morph 与布娃娃的帧率播放器，无 `SimLod`、无姿态图、无 IK；而 [src/animation/](../../src/animation/) 中的 UAF 原语（`PoseGraph`、`PoseProgram`、`EvaluationPlan`、`SimLod`、`SyncGroupTable`、`HumanoidRig`、`PhysicalLimbs`）在核心层没有任何宿主系统——真正运行姿态图、动作匹配库、组件键（`lab.animation.pose_graph.asset`）和消费 `SIM_LOD_CONFIG` 的全部逻辑都滞留在 [src/experiments/motion/silver/](../../src/experiments/motion/silver/)。**方向**：将通用 `PoseBank` / `PoseGraph` 资产与 `PoseEvaluator` 宿主系统内化至 `src/animation/`，并统一桥接 `playback`。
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

- **P0 · 五套几何路径冗余（特别是 `forest_stream`）**：详见[多几何统一管线 §5](unified-geometry.md#5-当前尚未统一的-10-处关键接缝)。`experiments/vegetation/streaming.rs` 独立维护约 20 个着色器、私有可见性缓冲与另一套体素编码并破坏 TAA/DLSS。**方向**：将其资产能力合入 `ClusterLod` + `material::streamed` 后废弃。
- **P1 · 可见性与运动地址表的 $O(S^2)$ 线性去重**：[src/render/visibility.rs](../../src/render/visibility.rs) 的 `SurfaceRecords::address` 与 [src/render/visibility/motion.rs](../../src/render/visibility/motion.rs) 的 `motion::Table::address` 用 `Vec::iter().position()` 逐项查重。每个蒙皮实例都生成独立偏移切片，在大规模人群场景下构成 $O(S^2)$ CPU 构图瓶颈。**方向**：配对 `HashMap<AddressEntry, u32>` 实现 $O(1)$ 去重。
- **P1 · `SkinBatches` 缺 `buffer_ranges` 导致 RDG 假串行**：[src/render/geometry/skin.rs](../../src/render/geometry/skin.rs) 将不同网格的蒙皮派发全部以整缓冲 `Access::ComputeReadWrite` 绑到共享池，未调用 `g.buffer_ranges()` 声明互不重叠的字节区间，导致 GPU 蒙皮全部串行化。**方向**：为每批写入区间声明 `buffer_ranges` 恢复并行蒙皮。
- **P1 · 最坏上界工作列表与双视图硬编码**：[src/render/geometry/clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs) 对 BVH 节点、簇队列与砖任务按常驻最坏上界静态预分配，且逐 BVH 层级发射独立 `ComputeIndirect` 产生多层屏障；[src/render/geometry/clusters.rs](../../src/render/geometry/clusters.rs) 的 `region_tables` 与 `hiz_origin` 硬编码长度 2 的数组，仅支持主/副两视图。**方向**：改用有界自适配工作池与按 `ViewId` 索引的视图状态。
- **P1 · 体素 64 位原子限制与 2× 全屏拷贝**：[src/render/geometry/clusters/gpu/bricks.rs](../../src/render/geometry/clusters/gpu/bricks.rs) 受限于 RDG 禁写 Storage Image，Compute 体素额外占 20 B/px 中间缓冲并做两次全屏 `Op::WritePixels`；总命中槽超 32 位时退化为 `brick_resolve_job.comp` 二次 DDA（且漏出预热列表）；[shaders/surface.glsl](../../shaders/surface.glsl) 逐像素/逐顶点求 `transpose(inverse(mat3(...)))`。**方向**：开放 Storage Image 写入，补齐预热，预存法线矩阵或四元数。

## 9. `render::material`、`lighting`、`accel`、`post`、`pipeline`、`outline`

- **P1 · 材质分箱 RDG 假串行与空 bin 冗余派发**：[src/render/material/shading.rs](../../src/render/material/shading.rs) 每个材质 bin 都对同一 `Linear HDR scene color` 声明 `ComputeReadWrite` 导致全部分箱串行，且对当前场景未使用的已注册着色核照样发射间接派发与计数器回读；[src/render/material.rs](../../src/render/material.rs) 的 `replace_builtin` 原地篡改内置 PBR/Toon 程序，`bin()` 线性扫描核表。**方向**：支持 RDG 不相交散射写标注，跳过零使用核，分离光照模式程序表。
- **P1 · VSM 三套分裂、着色后乘暗失真与静态太阳方向**：[src/render/lighting/shadows.rs](../../src/render/lighting/shadows.rs) 与 [src/render/lighting/shadows/regional.rs](../../src/render/lighting/shadows/regional.rs) 存在区域、蒙皮和 `forest_stream` 三套 VSM 装配；`VirtualShadowMap::resolve` 在 `material::shade` 之后直接乘暗 `layers.color`，错误压暗环境光、GI 与自发光；太阳方向仅在建场时固化；[src/render/lighting/shadows/skinned.rs](../../src/render/lighting/shadows/skinned.rs) 无条件分配 4 MiB 蒙皮作业缓冲；CPU 每帧 $O(\text{instances})$ 扫描且硬编码双视图。**方向**：统一各类投影体并将 VSM 作为 `LightingInput::ShadowMap` 接入光照栈仅调制直射太阳项，逐帧读取场景光源太阳方向并按需定容。
- **P0 · 核心光照与 `experiments` 层次倒挂**：[src/render/lighting/denoise.rs](../../src/render/lighting/denoise.rs) 与 [src/render/lighting/diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs) 位于核心 `render/lighting/`，却直接消费只存在于 [src/experiments/restir/graph.rs](../../src/experiments/restir/graph.rs) 的着色器与二进制 ABI。**方向**：将 ReSTIR 引擎迁入 `src/render/lighting/restir/`，仅保留测试场景与命令在 `experiments/`。
- **P1 · CLAS 世界空间重建成本与软件光追串行收集**：[src/render/geometry/clusters/gpu/mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) 每帧把 CLAS 顶点变换到世界空间并构建单一巨型 `Forest cluster BLAS`（上限 ~80 MiB 构建缓冲，原点平移会击穿缓存）；[src/render/accel.rs](../../src/render/accel.rs) 的 `gather()` 对每个动态表面单独发射 `ray_gather.comp` 且以整缓冲 `ComputeReadWrite` 串行化，静态索引缓存 `RESIDENT_RAY_INDICES` 为全局指针哈希表。**方向**：静态刚体 CLAS 改为对象/格局部空间 + TLAS 变换复用；为 `accel::gather` 启用 `buffer_ranges` 或合并为单次批量派发。
- **P0 · DLSS 3× 全屏拷贝与 FreeFly TAA 误重置**：[src/render/post/ngx.rs](../../src/render/post/ngx.rs) 因 RDG 不支持 Storage Image，每帧额外执行 `dlss_input.comp` → `WritePixels`（颜色）→ `WritePixels`（运动）→ `Op::Dlss` → `ReadPixels`（输出）；[src/render/post.rs](../../src/render/post.rs) 用轨道臂长 `camera.distance` 判断切镜，在 `FreeFly` 模式下造成误重置；[src/render/post/taa.rs](../../src/render/post/taa.rs) 使用全局固定键 `b"TAAcolor"` / `b"TAAtags "`。**方向**：开放 RDG Storage Image 消除 3× 拷贝，改用瞬移标记与视锥重叠判定切镜，历史键纳入 `ViewId`。
- **P1 · `outline.rs` 静态边拓扑每帧重传**：[src/render/outline.rs](../../src/render/outline.rs) 的 `InkStyle::Quad` 用 `Storage::Buffer { initial: Some(...) }` 而非 `g.resident_input(...)` 创建 `"Silhouette edges"` 与 `"Incident faces"`，绕过常驻缓存每帧从 CPU 重新上传，且每个描边物体发射独立绘制 pass。**方向**：切换为 `resident_input` 并批处理几何描边绘制。

## 10. `streaming`（虚拟页流送与 DirectStorage）

- **P0 · 四套割裂流送体系与贪心预算饿死**：`ClusterLod::pager`、`material::streamed::Library`、`experiments::vegetation::streaming::Forest` 与 `scene::regions::Residency` 各自拥有独立 I/O 线程、独立页池与预算；[src/render/pipeline/stream_resources.rs](../../src/render/pipeline/stream_resources.rs) 按构图顺序简单扣减配额，导致先构图的簇流送饿死虚拟纹理；[src/render/material/streamed.rs](../../src/render/material/streamed.rs) 一旦场景纹理集合发生任何变化即销毁重建整个 `Streamer` 与 GPU 页池，并每帧全量重建上传页表。**方向**：收敛为单一共享 `PagePool` / `ResidencyManager`，统一 I/O 线程、GPU slab 与跨类型优先级仲裁，支持增量纹理注册。
- **P0 · `Streamer::select` $O(N)$ 扫描与 `disk.rs` 错退 panic**：
  - [src/streaming.rs](../../src/streaming.rs) 在排空读回循环内反复全量扫描 `self.slots` 统计活跃数与找空槽（16K 槽 × 64 页 > 百万次原子读）；
  - [src/streaming/feedback.rs](../../src/streaming/feedback.rs) 硬上限 `MAX_UNITS = 16384`（约 20 张 4K 纹理即触顶）、`LIST = 512` 溢出退化全扫、双视图硬编码；
  - [src/streaming/disk.rs](../../src/streaming/disk.rs) DirectStorage 轮询依赖 1 ms 睡眠，且出错回退路径 `readers.get_mut(&p.file.first).unwrap()` 在源已被 `retain` 裁剪时会 **panic**；`PageSlabPool` 缓存的 64 KiB 宿主内存块只增不减；
  - [src/streaming/texture.rs](../../src/streaming/texture.rs) 虚拟纹理切片为未压缩 RGBA8（每 256×256 瓦片占 4 个 64 KiB 页），带宽与显存浪费 4×–8×；
  - `stream_resources.rs` 每上传一页即发射 1 个独立 `Op::CopyImportedBuffer` pass 与 2 个资源，剧烈膨胀 RDG 规模并击穿调度缓存。
  - **方向**：维护自由槽栈/位图；持有 `Arc<Source>` 修复回退 panic 并改用 Win32 事件等待；限制主机 slab 峰值；将单帧页拷贝合并为单一批处理 pass；引入 BC7/BC5 块压缩。

## 11. `rdg`（渲染依赖图编译、裁剪与缓存）

- **P0 · SPIR-V 校验器显式禁止 Storage Image 写入**：[src/rdg/spirv/descriptors.rs](../../src/rdg/spirv/descriptors.rs) 的 `Kind::Image { sampled: false, .. } => false` 直接拒绝计算着色器 `imageStore`（尽管 [src/rhi/heap.rs](../../src/rhi/heap.rs) 已实现 `STORAGE_IMAGE` 描述符），是导致 DLSS 3× 拷贝与体素 2× 拷贝的系统性根源。**方向**：在 `rdg::types`、`validate.rs`、`descriptors.rs` 与 `rhi/record.rs` 贯通 `ComputeImageWrite` / `ComputeImageReadWrite` 与 `GENERAL` 布局转换。
- **P1 · 调度缓存脆弱、命中仍深拷贝且裁剪晚于屏障计算**：
  - [src/rdg/schedule_cache.rs](../../src/rdg/schedule_cache.rs) 4 槽缓存要求 pass 数、资源数与全部 `Resource` 下标完全一致，任意单页流送拷贝即令所有后续下标偏移而全盘未命中；
  - [src/rdg/compile.rs](../../src/rdg/compile.rs) 即使命中模板仍深拷贝 `steps`、`written`、`images`、`uses`，随后 [src/rdg/liveness.rs](../../src/rdg/liveness.rs) 才做死 pass 裁剪（既无法缓存裁剪结果，又可能在裁剪后留下已删 pass 引入的陈旧屏障）；
  - 每帧（含缓存命中）重复执行 `spirv::validate_bindings`（加 `RwLock` 读锁并分配 `Vec`）；
  - [src/rdg.rs](../../src/rdg.rs) 的 `expanded_uses` 将 `AddressTable` 内全部流送页展开进每个读者的 `pass_uses`，极易突破 65,536 上限（静默禁用模板缓存）并诱发 RHI 跨队列二次扫描。
  - **方向**：先裁剪再算屏障并缓存不可变 `Arc<Template>`；将完整 SPIR-V 绑定校验下沉至调试构建或按 `(Shader, 绑定签名)` 缓存；对只读页表用代次组句柄替代逐页展开。

## 12. `rhi`（Vulkan 执行、描述符堆、内存池、队列与呈现）

- **P0 · 帧路径中的同步停顿**：
  - [src/rhi/ngx.rs](../../src/rhi/ngx.rs) 在命令录制期间遇分辨率/HDR 变化或错误直接调用 `device_wait_idle()`；
  - [src/rhi/present.rs](../../src/rhi/present.rs) 在 `prepare` 完成后以 `u64::MAX` 阻塞调用 `acquire_next_image_khr`，且窗口缩放时 `queue_wait_idle`；
  - [src/rhi/mod.rs](../../src/rhi/mod.rs) 遇未预热变体在 RHI 线程同步编译管线；
  - [src/rhi/retire.rs](../../src/rhi/retire.rs) 按每个录制分片顺序阻塞调用 `get_query_pool_results(..., WAIT)`。
  - **方向**：NGX 句柄改走时间线延迟退役；提前或异步获取交换链图像；每帧槽合并单一查询池读回。
- **P1 · 精确字节复用震荡、慢速流送页退役与独占 AS Scratch**：
  - [src/rhi/prepare.rs](../../src/rhi/prepare.rs) 要求 `b.size == *bytes` 才复用 `Physical::Buffer` 且 `< 256 KiB` 排除出 `transient_heaps`，导致逐帧波动的绘制/间接缓冲频繁重建销毁；
  - [src/rhi/retire.rs](../../src/rhi/retire.rs) 每帧仅 `.take(8)` 退役流送页，场景卸载或瞬移释放上千页时需 125+ 帧才松手，长时间钉住显存 slab；[src/rhi/stream_pool.rs](../../src/rhi/stream_pool.rs) 每 16 帧全扫并至多搬迁 8 页；
  - [src/rhi/ray.rs](../../src/rhi/ray.rs) 为每个动态 `Acceleration` 永久保留独占 `scratch` 缓冲，未按帧内瞬态复用。
  - **方向**：缓冲复用采用容量迟滞（`bytes <= cap <= 2 * bytes`）或统一走瞬态子分配；放宽/按时间预算排空退役流送页；跨 BLAS/TLAS 复用单一瞬态构建暂存缓冲。
- **P1 · `FrameSlot` 字符串重排失效尾部描述符堆与逐个写入**：[src/rhi/slot.rs](../../src/rhi/slot.rs) 按 `(String, owner, occurrence)` 线性匹配资源，前端插入一个流送页即导致尾部全部重哈希并清零描述符槽；[src/rhi/heap.rs](../../src/rhi/heap.rs) 对每个脏描述符单独调用一次 `vkWriteResourceDescriptorsEXT`，且为非着色器资源（如上传源、AS）浪费描述符槽。**方向**：为实际绑定着色器的资源独立分配紧凑/持久描述符槽，使用持久映射单次批量写入全部脏描述符。
- **P2 · `queues.rs` 逐帧字符串克隆、$O(U^2)$ 跨队列等待扫描与双视图硬编码**：[src/rhi/queues.rs](../../src/rhi/queues.rs) 估算 pass 耗时每次克隆 `pass.name`（且满 2,048 项直接整表清空），跨队列依赖对 `uses[step] × uses[parent]` 做二次嵌套扫描；[src/rhi/mod.rs](../../src/rhi/mod.rs) 硬编码双视图历史停放并维护两份管线缓存映射。**方向**：用 `&str` 借用查询，直接基于已过滤的 `step.barriers` 计算跨队列等待阶段，以 `HashMap<ViewId, ViewState>` 取代双槽数组。

## 13. `experiments`、`presets`、`console`、`ui`、`config`、`cli`、`audio`、`recording` 与 `build.rs`

- **P0 · 核心引擎装配与基础渲染能力仍留在 `experiments/`**：当前虽已彻底消除核心库对 `experiments`/`presets` 的反向引用，但 `ClusterLod` + `REGIONAL_VSM` + `IBL` + `LightStack` 的通用渲染装配（[src/experiments/assembly.rs](../../src/experiments/assembly.rs)、[src/experiments/composition.rs](../../src/experiments/composition.rs)）、ReSTIR（[src/experiments/restir.rs](../../src/experiments/restir.rs)）、卡通/面部 SDF（[src/experiments/cartoon.rs](../../src/experiments/cartoon.rs)）、水面/河道（[src/experiments/effects.rs](../../src/experiments/effects.rs)）、植被风动材质（[src/experiments/vegetation.rs](../../src/experiments/vegetation.rs)）以及 UAF 动作匹配宿主（[src/experiments/motion/silver.rs](../../src/experiments/motion/silver.rs)）仍在 `src/experiments/` 下，导致 `Engine::open` 仅能以 `Forward` 打开普通世界；[src/experiments/assembly.rs](../../src/experiments/assembly.rs) 还硬编码了 `assets/citadel/` URI 解析，[src/experiments/inspect.rs](../../src/experiments/inspect.rs) 硬编码 `"lab.windward_reach"` / `"lab.highlands"` / `cartoon` / `silver`。**方向**：将通用能力提升至 `engine` / `render` / `animation`，用能力注册表替代 `inspect.rs` 与 `presets.rs` 中的场景名硬编码，`src/experiments/` 仅保留地图与基准装配。
- **P1 · `console.rs` 全世界降级陷阱与扩展返回值语义**：[src/console.rs](../../src/console.rs) 中 `lod` / `lodview` 调用 `entities.values_mut()` 触发 `editable_rows()`，为了改一个配置项将整个世界的 `TypedPool` 降级为 JSON 并失效日志（同文件 `rays` 已正确使用 `first_raw_component` + `set_setting`）；`import` 命令会克隆一次 `World`，随后 `import::import` 又二次克隆；引号剥离仅剥整个尾串，不支持带空格路径加选项；此外 `CommandExtension::execute` 用 `Result<Option<String>>` 同时表示“无文本返回的操作成功”和潜在的“未识别命令”，不利于串联多个扩展。**方向**：`lod`/`lodview` 改用 `first_raw_component` + `set_setting`，引入 shell 风格参数分词与显式 `CommandOutcome` 枚举。
- **P1 · `ui.rs` 在 `Render::render` 中驱动引擎与 Win32 强绑定**：[src/ui.rs](../../src/ui.rs) 直接在 GPUI `Render::render()` 内推进输入、`engine.tick()`、帧消费和 `hud.update()`，任何按键或点击触发的 `cx.notify()` 都会在同一刷新周期内多跑一次 `tick()`；直接依赖 `experiments::inspect`，且靠匹配 pass 名称字符串判断 TAA/DLAA/DLSS；[src/ui/viewport.rs](../../src/ui/viewport.rs) 直接调用 Win32 `WS_POPUP` 子类化窗口且无平台抽象。**方向**：将引擎步进迁出 `Render::render` 到独立帧调度回调，通过宿主扩展 trait 解耦 `inspect`，在 `FrameProfile` 暴露类型化后处理状态。
- **P2 · `config` / `cli` / `audio` / `recording` / `build.rs` 工程债**：
  - [src/config.rs](../../src/config.rs) 与 [src/config/simulation.rs](../../src/config/simulation.rs) 将物理/运动/动画设为全局不可变 `LazyLock`（无法热重载或进程内单测），却在 `rhi`/`streaming`/`WorldIndex` 反序列化中反复读盘解析 JSON，且发布版仍回退编译主机路径 `CARGO_MANIFEST_DIR/config`；
  - [src/cli.rs](../../src/cli.rs) 在参数校验期即调用 `create_dir_all`，且未拦截 `--capture` 混用 `--fps`/`--duration`；
  - [src/audio.rs](../../src/audio.rs) 首次播放时在主线程同步打开音频设备、无声部抢占、无 3D 空间化与模拟事件总线；
  - [src/recording.rs](../../src/recording.rs) 硬编码 `LIVE_FPS = 30`、相对 CWD 查找 `target/tools/ffmpeg.exe`、未捕获 FFmpeg `stderr` 且 `Drop` 阻塞 UI 线程；
  - [build.rs](../../build.rs) 维护 170+ 手工着色器矩阵、单独为 `citadel.json` 生成 `builtin_presets.rs`，并跨越 `OUT_DIR` 祖先路径直接向 `target/` 拷贝 DirectStorage DLL。
