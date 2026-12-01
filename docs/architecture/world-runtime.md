# 世界数据结构、修改模型与多频时钟调度

本文档详细说明 Render Lab 的核心世界状态 `World` 与 `Entities` 的底层内存布局、类型化组件池（`TypedPool`）、变更日志（`Journal`）、各种修改路径（直接编辑、并行暂存提交与原子回滚、权限与序列化）以及多频固定步长调度器（`Schedule`）的完整实现。

- 源码入口：[src/scene.rs](../../src/scene.rs) · [src/scene/changes.rs](../../src/scene/changes.rs) · [src/scene/pool.rs](../../src/scene/pool.rs) · [src/scene/component_set.rs](../../src/scene/component_set.rs) · [src/scene/components.rs](../../src/scene/components.rs) · [src/scene/motion_policy.rs](../../src/scene/motion_policy.rs) · [src/engine/schedule.rs](../../src/engine/schedule.rs)
- 相关文档：[三线程与模块边界](README.md) · [区域、碰撞与 GPU 页流式驻留](entity-resource-streaming.md) · [增量提取、蒙皮空间与子步插值](extraction.md) · [Mover、UAF 动画与物理协同架构](character-motion.md)

---

## 1. `World` 顶层数据结构与 CoW 内存布局

`Engine` 将世界持有为 `Arc<World>`（[src/engine.rs](../../src/engine.rs)），使**主线程模拟**、**渲染提取快照**与**失败回滚**之间可以低成本共享不可变快照；只有在真正写入时才通过 `Arc::make_mut` 触发写时复制（Copy-on-Write，CoW）。

```mermaid
flowchart TD
    W["World (Arc CoW 根状态)"]
    W --> E["Entities (有序实体表 + 池 + 日志)"]
    W --> R["regions / region_live / region_changes / region_waiting"]
    W --> T["time_seconds + clocks + clock_alpha + substep_history"]
    W --> M["control_target + motion_writers + binding_edits"]
    W --> SR["simulation_resources (类型擦除全局资源)"]

    E --> ROWS["rows: Arc of BTreeMap(Id -> Entity)"]
    E --> POOL["pool: TypedPool (稀疏集稠密列)"]
    E --> J["journal: Journal (最近 8 个纪元 + PublishedPose)"]
    E --> INC["incarnations + highest_id + hierarchy_revision"]
    E --> IDX["raw_owners / mixed_owners (OnceLock 延迟倒排索引)"]

    ROWS --> ENT["Entity: name, parent, local, 内置资产 Arc, ComponentSet(8B)"]
    POOL --> COL["TypedColumn: dense_ids + dense_values(Arc) + sparse + json_cache"]
```

### 1.1 `World` 核心字段一览

| 字段 | 类型 | 是否持久化 | 职责与不变式 |
| --- | --- | --- | --- |
| `version` | `u32` | 是（固定为 `1`） | 场景存档格式版本，加载与保存时经 `World::validate()` 强制校验。 |
| `entities` | `Entities` | 是（过滤瞬态区域行） | 全部在线实体行、类型化组件列、代次表与变更日志；通过 `Deref<Target = BTreeMap<Id, Entity>>` 提供只读访问。 |
| `regions` | `Option<Arc<WorldIndex>>` | 是 | 静态流式世界索引（32 m 网格、原型表、视觉/预取半径与 `contact_clocks`），详见 [区域与资源流式驻留](entity-resource-streaming.md)。 |
| `region_changes` | `BTreeMap<Id, Option<Override>>` | 是 | 流式安置实体的持久化增量表：`Some(Override)` 表示修改，`None` 表示已销毁。 |
| `region_live` | `BTreeMap<Id, LiveRow>` | 否（`#[serde(skip)]`） | 当前已提升为真实 `Entity` 行的交互式区域安置记录，保存原始原型与初始矩阵供卸载比对。 |
| `region_waiting` | `bool` | 否 | 若任一角色附近 10 m 碰撞页或 7 m 交互实体尚未就绪则为 `true`，调度器据此暂停 `contact_clocks`。 |
| `time_seconds` | `f64` | 是 | 共享模拟时间轴上的当前时刻（单调非负，允许存档恢复）。 |
| `clocks` | `BTreeMap<String, ClockCheckpoint>` | 是 | 各具名时钟的检查点（`rate`、`pending_frame`、`pending_seconds`、`completed`、`dropped_seconds`），支持子步间断点续跑。 |
| `control_target` | `ControlTarget` | 是 | 受控角色选择：`Automatic`（默认首个驱动者）、`Released`（显式释放输入）或 `Entity { id, incarnation }`（绑定具体代次防 ID 复用误控）。 |
| `motion_writers` | `&'static [RootWriter]` | 否 | 应用层注册的根变换写权限声明表（支持动画委托物理接管根位移）。 |
| `binding_edits` | `BTreeMap<&'static str, u64>` | 否 | 每个扩展组件键的单调递增绑定版本号（基于全局 `AtomicU64`），用于 `BoundSystems` 增量检测是否需要重建绑定。 |
| `substep_history` | `Arc<SubstepHistory>` | 否 | 本帧最近一次固定子步前被移动实体的 `(clock_name, prev_local)`，使用斐波那契哈希 `IdMap` 实现 O(1) 无碰撞开销查询。 |
| `clock_alpha` | `BTreeMap<&'static str, f32>` | 否 | 每个固定时钟在本帧末尾的剩余相位 `remainder / step`（钳制在 `[0, 1]`），供渲染提取执行 `TransformTRS::blend`。 |
| `simulation_resources` | `BTreeMap<&'static str, Arc<dyn Any + Send + Sync>>` | 否 | 世界级共享运行期资源（如 `SimLodConfig`、动态物理宽相缓存、场景参数），与组件一样参与调度读写依赖检测。 |

### 1.2 实体 ID 空间与生命周期代次（`Id` 与 `incarnation`）

- **`Id = u64` 的双区间划分**：
  - `1 .. regions::FIRST`（`FIRST = 1 << 48`）：持久化实体空间。`World::spawn` 在 `..regions::FIRST` 区间取最大键加 1 分配，保证确定性递增顺序。
  - `regions::FIRST ..`：流式世界安置实体的临时/稳定映射 ID 区间（由页首 `region.first + row_index` 确定性生成）。`World::validate_regions` 严禁持久实体落入该区间；保存场景时，位于 `region_live` 中的行不会混入普通 `entities` JSON 表，而是归并为 `region_changes` 差量写出。
- **零成本单调分配与复用代次（`incarnations`）**：
  - `Entities` 维护 `highest_id: Id` 与 `incarnations: Arc<HashMap<Id, u64>>`。
  - 正常递增分配的新实体默认代次为 `0`，不占用 `incarnations` 哈希表任何内存。
  - 只有当显式 `insert(id, entity)` 的 `id <= highest_id`（覆盖或复用旧 ID）时，才从全局 `AtomicU64` 分配新代次并写入 `incarnations`。运动历史（`RenderInstance::incarnation`）与输入受控目标（`ControlTarget::Entity`）均比对 `(id, incarnation)`，彻底避免旧实体删除后新实体复用 ID 导致速度矢量跳变或误接管控制权。
- **斐波那契哈希 `IdMap<V>`**：
  - [src/scene.rs](../../src/scene.rs) 为整数 `Id` 定义了轻量哈希器 `IdHasher`（乘以黄金比例常量 `0x9e37_79b9_7f4a_7c15` 并右移 32 位异或），供 `SubstepHistory` 等高频单帧小表使用，避免 SipHash 在每子步记录上千实体旧变换时的 CPU 开销。

### 1.3 `Entity` 行布局与 8 字节空组件优化

`Entity` 采用**“高频内置字段 + 共享不可变大资产 `Arc` + 稀疏 JSON 扩展 `ComponentSet`”**的混合设计：

1. **核心变换与标识**：`name: String`、`parent: Option<Id>`、`local: Mat4`。树形层级关系以父指针表示，`World::transform_order()` 按拓扑排序检测循环依赖与缺失父节点，`World::transforms()` 校验最终世界矩阵全有限（`is_finite()`）。
2. **渲染与几何内置槽位**：
   - 轻量值字段：`instance: Option<Instance>`、`material: Option<Material>`、`light: Option<Light>`、`skin: Option<Skin>`、`skin_binding: Option<Id>`。
   - 重资产全部以 `Arc` 包装：`mesh: Option<Arc<Mesh>>`、`geometry_assets: Option<Arc<GeometryAssets>>`、`texture: Option<Arc<Texture>>`、`gaussian_payload: Option<Arc<Vec<u8>>>`、`animation: Option<Arc<Vec<Track>>>`、`meshlets: Option<Arc<Vec<Meshlet>>>`、`hierarchy: Option<Arc<Vec<ClusterNode>>>`、`topology: Option<Arc<Vec<Edge>>>`、`plant: Option<Arc<PlantGeometry>>`。多实例共享同一网格/纹理时仅增减引用计数，且渲染提取与 RHI 驻留缓存可直接用 `Arc::ptr_eq` / 指针地址完成 O(1) 资产变更判定。
3. **8 字节 `ComponentSet`（[src/scene/component_set.rs](../../src/scene/component_set.rs)）**：
   - 原始扩展组件字段 `components: ComponentSet` 内部为 `Option<Box<BTreeMap<String, Value>>>`。
   - 利用 Rust `NonNull` 空指针优化，未携带原始 JSON 组件（或组件全部已水合进 `TypedPool`）的实体仅占用 **8 字节**（`size_of::<usize>()`），而非直接内嵌 `BTreeMap` 的 24 字节；当最后一个键被移除时自动将内部置为 `None` 释放堆分配。

### 1.4 混合双层组件存储：`TypedPool`（稀疏集稠密列）与原始 JSON

为了兼顾 **JSON 场景热编辑/无 schema 插件扩展** 与 **模拟热路径零反序列化、缓存友好遍历**，`Entities` 同时维护行内 `ComponentSet` 与列式 `TypedPool`（[src/scene/pool.rs](../../src/scene/pool.rs)），对任意 `(id, key)` 保证**至多存在一份权威值**（要么在 `TypedPool` 对应列中，要么在 `Entity::components` 中）。

```mermaid
flowchart LR
    subgraph Row["行存: Entity.components (ComponentSet)"]
        RAW["未水合 / 未知插件键 -> serde_json::Value"]
    end
    subgraph Pool["列存: Entities.pool (TypedPool)"]
        MAP["by_key: HashMap(&'static str -> slot_idx)"]
        SLOT["ColumnSlot { key, type_id, Box(ErasedColumn) }"]
        COL["TypedColumn&lt;T&gt; (Arc CoW)"]
        D1["dense_ids: Vec&lt;Id&gt; (严格升序)"]
        D2["dense_values: Vec&lt;Arc&lt;T&gt;&gt;"]
        SP["sparse: HashMap&lt;Id, usize&gt;"]
        JC["json_cache: OnceLock&lt;Vec&lt;CachedJson&gt;&gt;"]
        MAP --> SLOT --> COL
        COL --> D1
        COL --> D2
        COL --> SP
        COL --> JC
    end
    RAW -->|"hydrate_components / set_typed_component"| COL
    COL -->|"get_mut / iter_mut / demote_entity (降级)"| RAW
    COL -.->|"World::save / raw_component (不降级, 按需缓存 JSON)"| JC
```

`TypedColumn<T>` 的关键实现细节：

- **有序稠密 ID 切片**：`dense_ids` 严格按 `Id` 升序排列（尾部追加 O(1)，中间插入用 `partition_point` 定位并更新 `sparse` 索引；删除时保序移除并修正后续槽位索引）。这使得 `Entities::component_owners(key)` 可以直接返回 `&[Id]` 切片而无需每次排序，从而保证所有系统遍历顺序天然确定。
- **热路径零分配更新（`upsert_in_place`）**：当该列 `Arc<TypedColumn<T>>` 且目标槽 `Arc<T>` 引用计数均为 1（无其他快照持有）时，`Arc::make_mut` 直接原地覆写 `*slot = value`，零堆分配；若存在渲染快照或回滚副本共享该值，则仅复制该单个 `T` 而不必复制整列或其他实体的值。
- **零克隆事务捕获（`upsert_capturing`）**：在多批次子步提交需要构造 `Undo` 记录时，直接用 `std::mem::replace(&mut dense_values[idx], Arc::new(value))` 取出旧的 `Arc<T>` 交由 `UndoTypedBatch` 保管，完全免除对旧组件深拷贝。
- **按需延迟 JSON 投影（`json_cache: OnceLock`）**：
  - `World::save()` 与 `World::raw_component()` **不会**将热路径组件降级回 `Entity::components`，而是通过 `EntityWithPool` 与 `TypedColumn::json_at(id)` 按需序列化并缓存 `(Arc::as_ptr(&val), Value)`。
  - 若组件值指针未变，重复检查或再次存档直接命中缓存；一旦调用 `get_mut`、`values_mut`、`iter_mut` 或 `retain` 等非受控原始行编辑接口，`TypedPool::demote_entity` / `demote_all` 会先把相关实体已水合的列序列化写回 `Entity::components`，确保调用方通过 `&mut Entity` 看到的字段与实际状态完全一致。
- **所有权倒排索引（`raw_owners` 与 `mixed_owners`）**：
  - `Entities` 通过两个 `OnceLock<BTreeMap<String, Vec<Id>>>` 延迟构建原始组件拥有者索引。
  - 当某组件完全位于 `TypedPool` 时，`component_owners(key)` 直接零拷贝返回 `pool.owners(key)`；只有当同一键同时存在于部分实体的原始 `ComponentSet` 与部分实体的 `TypedPool` 时，才合并排序去重缓存到 `mixed_owners`。

---

## 2. 变更日志 `Journal`、纪元窗口与 `PublishedPose`

渲染提取器（`SceneExtractor`）与其它消费者通过**只读游标 `Cursor`** 消费世界变更，而不需要对整张 `BTreeMap<Id, Entity>` 做全量扫描（[src/scene/changes.rs](../../src/scene/changes.rs)）。

### 2.1 `Write` 变更分类与全量失效阈值

| `Write` 枚举变体 | 触发来源 | 增量消费语义 |
| --- | --- | --- |
| `Write::Local` | `set_local` / `LocalPose::apply` / 骨架布局变化回退 | 仅标记该实体局部矩阵脏，沿父子子树局部传播世界矩阵。 |
| `Write::Light` | `World::set_light_instance` | 增量更新光源表，不触发网格/材质重建。 |
| `Write::Material` | `World::set_material` | 增量覆写对应材质槽位。 |
| `Write::Texture` | `World::set_texture` | 增量重新上传该纹理句柄对应数据。 |
| `Write::Component(&'static str)` | `set_setting` / `write_raw_capturing` / `remove_extension` | 通知订阅该组件键的渲染快照扩展与绑定检查。 |
| `Write::TypedValue(&'static str)` | `set_typed_if_present`（已有该组件） | 仅值变更，不改变拥有者集合与层级版本号。 |
| `Write::TypedMembership(&'static str)` | `set_typed_if_present`（新增该组件） | 新增拥有者，刷新混合拥有者缓存与绑定版本。 |
| `Write::Structure` | `Entities::insert` / `remove`（仅限 `plain_leaf` 实体） | 叶子实体（仅含 `instance`/`light`/`collider` 及 4 个叶模拟组件）增删走快速增量通道，无需整场景重建。 |
| `Write::Inspect` | `Entities::get_mut`（且满足 `inspectable`） | 仅针对无网格/蒙皮/灯光/纹理/扩展组件的稀疏行，提取器比对其父节点与绑定，未变则跳过重建。 |
| **`journal.invalidate()`** | 非 `plain_leaf` 结构变动、非 `inspectable` 的 `get_mut`、`values_mut` / `iter_mut` / `retain` | 更换 `identity: Arc<()>` 并清空历史，迫使所有游标在下一次提取时安全回退到全量构建。 |

### 2.2 8 纪元环形窗口与多消费者游标

- `Journal` 保存 `identity: Arc<()>`、`epoch: u64`、`sealed: AtomicBool` 与容量上限为 `RETAINED_EPOCHS = 8` 的 `VecDeque<Epoch>`。
- 任意读者调用 `entities.cursor()` 时，将 `sealed` 置为 `true` 并带走 `(identity, epoch)`。
- 在下次发生任何写入前，若 `sealed == true`，`Journal::current()` 会翻转开出新纪元（`epoch += 1`）并复用被淘汰的最老 `Epoch` 容器内存（`clear()` 后重入队尾）。
- 当某读者后续调用 `entities.changes(&cursor)`：
  - 若 `identity` 指针相同且滞后纪元数 `self.epoch - cursor.sequence <= history.len()`，直接返回 `Edits` 切片迭代器，零克隆遍历这段区间内的所有 `writes` 和 `poses`。
  - 若滞后超过 8 个纪元或发生过 `invalidate()`，返回 `None`，读者自动回退全量重建，绝不漏更新。
- 克隆 `Entities`（如制作存档副本或回滚备份）会重置副本的 `journal` 与倒排缓存，避免副本误共享原世界游标身份。

### 2.3 骨骼姿态批量发布：`PublishedPose` 位图合并

如果场景有上千个角色、每个角色几十根骨骼，每帧把每个关节单独写入 `HashSet<(Id, Write)>` 会造成严重的哈希与提取开销。为此 `Entities` 提供了专用批量通道 `publish_pose_with(owner, layout, locals, on_change)`：

1. **零写保护快路径**：先只读扫描 `joints.iter().zip(&locals)`，定位第一个真正发生变化的关节索引 `first`；若整个骨架姿态未变，直接返回，既不触发 `Arc::make_mut(&mut self.rows)` 也不递增版本。
2. **单次遍历写回 + 子步历史回调**：从 `first` 起更新 `row.local`，同时通过 `on_change(id, prior_local)` 在固定时钟提交阶段直接写入 `substep_history`（首次写入胜出，保留子步起始矩阵）。
3. **位图脏掩码合并**：在当前 `Epoch::poses` 中以 `owner` 为键维护 `PublishedPose { revision, joints: Arc<[Id]>, locals: Vec<Mat4>, dirty: Vec<u64> }`。同一纪元内若该角色执行了多次固定子步（例如掉帧追赶 2 步），仅按位或合并 `dirty[index / 64] |= 1 << (index % 64)` 并替换为最新 `locals`，消费者只读一次最新姿态且精准知道全部变脏的关节集合。若同一 `owner` 更换了不同 `joints` 布局，旧 `PublishedPose` 中的脏关节自动降级回 `Write::Local` 保证不丢更新。

---

## 3. `World` 的修改机制全览

在 Render Lab 中，修改世界状态分为**直接修改（编辑/初始化/区域驻留）**与**调度器受控暂存提交（运行期模拟）**两条路径，此外还有**根运动权属协议**与**原子持久化**保驾护航。

### 3.1 路径 A：直接修改 `&mut World`（场景搭建、控制台命令、外部编辑）

| 操作类型 | 推荐 API | 校验与副作用 |
| --- | --- | --- |
| 创建持久实体 | `World::spawn(entity)` | 在 `1..regions::FIRST` 分配新 ID；若为 `plain_leaf` 记录 `Write::Structure`，否则触发 `journal.invalidate()`；递增 `hierarchy_revision`。 |
| 精准更新变换 | `World::set_local(id, mat4)` | 校验 `mat4.is_finite()`；若存在则清除 `substep_history[id]`（避免外部瞬移被子步插值拖尾）；矩阵相等时零拷贝跳过；记录 `Write::Local`。 |
| 批量设置变换 | `LocalPose::prepare(world, iter)?.apply(world)` | 先完整校验所有 ID 存在且矩阵有限，再一次性写回，避免半途失败留下脏状态。 |
| 更新光源/材质/纹理 | `set_light_instance` / `set_material` / `set_texture` | 写入前校验世界方向、调色板 2 行不变量或引用有效性；仅值变化时记录精准 `Write::{Light, Material, Texture}`。 |
| 读写类型化组件 | `set_typed_component` / `remove_typed_component` / `hydrate_components::<T>` | 直接操作 `TypedPool`（清除同键旧原始 JSON），记录 `Write::TypedValue` 或 `TypedMembership`，并推进 `binding_edits[key]`。 |
| 写入原始 JSON 组件 | `set_setting(id, key, value)` | 移除同键 `TypedPool` 项，写入 `Entity::components`，记录 `Write::Component(key)` 并推进 `binding_edits[key]`。 |
| 无约束行修改 | `entities.get_mut(&id)` / `values_mut()` / `iter_mut()` / `retain()` | **最重路径**：自动先降级 `TypedPool` 对应数据回 `Entity::components`，清空倒排缓存，递增 `hierarchy_revision`；除 `inspectable` 稀疏行外均使日志失效。仅建议在场景构建或低频编辑时使用。 |
| 销毁流式安置实体 | `World::destroy_placement(id)` | 校验 `id >= FIRST` 属于合法区域范围；移除实体与 `region_live`，并在 `region_changes` 写入 `None` 墓碑防止重装复活。 |

### 3.2 路径 B：运行期模拟修改（`SystemContext` 暂存、合并与事务回滚）

运行期所有注册在 `Schedule` 中的 `SimulationSystem` **永不直接持有 `&mut World`**，而是接收只读 `&World` 封装的 `SystemContext<'w>`（[src/engine/schedule/context.rs](../../src/engine/schedule/context.rs)）：

```mermaid
sequenceDiagram
    participant Sch as Schedule::run_substep
    participant Pool as Rayon ThreadPool
    participant Sys as 并行 Batch 内多个 System
    participant W as Arc&lt;World&gt;
    participant Undo as Vec&lt;Undo&gt;

    Sch->>W: 清理当前固定时钟上一子步 substep_history (备份供回滚)
    loop 每个 Segment (先动态绑定 scoped transform targets)
        loop Segment 内每个无冲突 Batch
            Sch->>Pool: 并行派发 batch.ids
            Pool->>Sys: System::run(&mut SystemContext(&World), dt)
            Note over Sys: 每次读/写都按 SystemAccess 白名单校验<br/>可内部调用 for_each_parallel_init 再并行<br/>写操作进入私有 Vec&lt;Change&gt; 并做 8 步窗口合并
            Sys-->>Sch: 返回 Result&lt;Vec&lt;Change&gt;&gt;
            alt 任一 System 返回 Err
                Sch->>Undo: 逆序执行 Undo::restore(&mut World)
                Sch->>W: 恢复 prior_substep_history
            else 全批成功
                Note over Sch: 按确定性注册顺序串行提交
                Sch->>W: Change::apply_timed (记录 substep_history + 若后续仍有批次则捕获 Undo)
            end
        end
    end
```

`SystemContext` 的关键设计细节：

1. **运行期访问权限强制校验**：
   - 每个系统必须通过 `SystemAccess { name, reads, writes }` 静态声明读写集合，粒度包括：`SimulationData::World`（独占/未知结构修改）、`LocalTransform`（全局局部变换）、`LocalTransformsById`（受限于 `TransformTargets` 的精确 ID 集合，二分查找校验）、`Component(&'static str)` 与 `Resource(&'static str)`。
   - 任何未声明的读或写都会在 `run()` 阶段立刻返回明确报错并中止当前子步。
2. **两级确定性并行与失败无残留**：
   - **系统间并行**：同一无冲突 `Batch` 内的系统在 Rayon 池上并发读取同一份不可变 `&World`。
   - **系统内数据并行**：系统可调用 `cx.for_each_parallel(items, ...)` 或 `cx.for_each_parallel_init(items, init, ...)`，按 `grain = len.div_ceil(4 * threads).clamp(1, 16)` 切块并行计算，每个块持有独立 `SystemContext` 与私有 scratch 缓冲。若任意元素返回 `Err`，整组暂存变更直接丢弃；若全部成功，按**原始输入顺序**依次归并进父上下文，保证跨核完全确定性。
3. **写命令合并（`push_coalesced`，回看深度 8）**：
   - `Change` 有六种形态：`Pose(LocalPose)`、`PublishedPose(owner, layout, locals)`、`RawComponent(id, key, val)`、`TypedBatch(Box<dyn StagedBatch>)`、`Resource(key, Arc<dyn Any>)`、`Whole(Edit)`（兼容旧式不透明 `System`）。
   - 相邻的 `Change::Pose` 自动拼接，同键同类型的 `Change::TypedBatch<T>` 自动 `append` 为单个连续批次（遇到不同类型写、原始写或 `Whole` 屏障则停止合并，严格保留因果序），大幅减少提交阶段查表与版本号更新次数。
   - `set_bound_state`（动态运行时状态写）与 `set_typed_component`（配置/绑定写）的区别在于 `changes_binding: bool` 标志：前者写入时不推进 `binding_edits[key]`，避免运动中的角色每帧触发绑定缓存失效。
4. **零浪费条件 Undo 与原子子步回滚**：
   - 当本子步后续还有未执行的批次（`more == true`）时，提交阶段会同步构建 `Vec<Undo>`；**如果是当前子步的最后一个批次，直接跳过 Undo 捕获以省去全部额外开销**。
   - `TypedBatch` 提交时直接调用 `TypedColumn::upsert_capturing` 交换出旧 `Arc<T>` 装入 `UndoTypedBatch`，`RawComponent` 经 `write_raw_capturing` 捕获 `(Option<Box<dyn RestorableTyped>>, Option<Value>)`，`Change::Whole` 则通过 O(1) 的 `world.clone()`（CoW `Arc` 计数加一）保留整世界快照。
   - 只要本子步中任意后续批次失败，调度器立刻按**逆序**执行 `Undo::restore` 并还原 `prior_substep_history`，保证一个固定子步要么全量生效、要么原子回滚到子步边界。

### 3.3 根运动写权限（`MotionPolicy` 与 `RootWriter`）

为了防止动画、运动器与物理求解器同时覆写同一实体的根变换，[src/scene/motion_policy.rs](../../src/scene/motion_policy.rs) 定义了与渲染解耦的权威契约：

- **`MotionPolicy { mobility, physics }`** 预设组合：
  - `STATIC`（`Static` + `Off`）
  - `FIXED_COLLIDER`（`Static` + `QueryOnly`）
  - `MOVING_COLLIDER`（`Movable` + `QueryOnly`）
  - `KINEMATIC`（`Movable` + `Off`）
  - `DYNAMIC`（`Movable` + `Simulated`，校验禁止 `Static + Simulated` 非法组合）
- **平滑动量/速度交接**：调用 `World::set_motion_policy` 在 `Movable` 的 `Simulated` 与非 `Simulated` 之间热切换时，若实体带有 `LinearBody`，会自动完成 `momentum = target_velocity * mass` 或 `target_velocity = momentum / mass` 的瞬时换算，杜绝切换瞬间的速度清零或突变。
- **委托链（`RootWriter::delegates_to`）**：应用注册 `world.motion_writers` 声明各模块对根变换的默认拥有权；当某动画根实体同时安装了碰撞/接触求解组件时，动画 `RootWriter` 通过 `delegate` 自动把最终根位移写权限让渡给物理求解器。

### 3.4 原子持久化与检查点恢复（`World::save` / `World::load`）

- `Engine::save_scene(path)` 调用 `World::save_with_clocks(path, &self.schedule.checkpoints(&self.world))`：
  1. 先执行 `World::validate()` 全量完整性校验（版本号、时间有限性、时钟检查点、层级无环、网格/顶点流/骨骼/动画轨道/簇 DAG/拓扑边/植被骨骼权重、区域覆盖范围）。
  2. 若启用了流式区域，先调用 `index.export(dir)` 将内容寻址的 `regions/` 页文件导出到目标目录旁。
  3. 通过 `SavedRows` 跳过 `region_live` 中的瞬态流式实体，用 `EntityWithPool` 将 `TypedPool` 中的组件合并投影进 JSON，并合并输出 `saved_region_changes()`（即 `region_changes` 与当前 `region_live` 差量的并集）。
  4. 写入同目录 `tempfile::NamedTempFile`，调用 `BufWriter::flush` + `File::sync_all()` 落盘后原子 `persist(path)` 替换目标文件，防止断电或中途出错损坏存档。
- 加载 `World::load(path)` 反序列化后自动 `relocate` 区域目录并再次 `validate()`；随后由 `Schedule::restore_clocks(&world)` 恢复每个具名时钟的 `rate`、`pending_seconds`、`pending_frame` 与 `interrupted` 标记，未安装对应插件的时钟检查点（`"parked plugin"`）也会原样保留不丢失。

---

## 4. 多频固定步长调度器 `Schedule`

[src/engine/schedule.rs](../../src/engine/schedule.rs)、[clocks.rs](../../src/engine/schedule/clocks.rs) 与 [plan.rs](../../src/engine/schedule/plan.rs) 共同构成一个**多时钟域、依赖驱动、支持动态成员重绑定的并行调度器**。

### 4.1 时钟域与相位推进规则

`Schedule` 将系统组织为多个 `Phase`，每类阶段对应不同的时间语义：

| 阶段注册方式 | 典型时钟域 | 时间推进方式 | 说明 |
| --- | --- | --- | --- |
| `add_fixed_system` / `BoundSystems::install` | `character` (60 Hz)、`movement` (60 Hz)、`silver-motion` (60 Hz)、`hair` (120 Hz) 等 | 固定步长 `FixedDomain { name, step, max_steps }` | 同一 `name` 共享同一时钟、依赖图与子步原子事务；可在运行期用 `set_tick_rate(name, TickRate::Hertz(hz))` 动态调整频率（固定域禁止降为 `TickRate::Frame`）。 |
| `add_frame_system` | `wind`、`effects`、`camera` 等 | 每帧一次（可变 `dt`），可切换至 `Hertz(hz)` | 默认每模拟 tick 执行一次；相邻的单系统帧阶段若无读写冲突，可由 `bind_frame_wave` 跨时钟合并为同一并行波次（`wave > 1`）。 |
| `add_system` / `stage` / `fixed_stage` | 匿名阶段 | 自动合并连续 `add_system` 或独立显式阶段 | 兼容简单测试与无具名时钟管线。 |

**截止时间交错调度与防死亡螺旋（`bounded_debt`）**：
1. 在 `Schedule::tick(&mut world, dt, pool)` 开头，若上一帧因某个系统报错导致 `interrupted == true`，会先补完未竟的到期阶段再推进新时间。
2. 对每个阶段累加 `dt`：
   - **流式碰撞冻结保护**：若 `world.region_waiting == true` 且该时钟名在 `world.regions.contact_clocks` 中，本 tick 直接跳过累加，暂停该时钟等待附近碰撞页就绪。
   - **有界债务截断**：固定时钟调用 `clocks::bounded_debt(elapsed, step, max_steps)`。当积压步数超过 `max_steps` 时，丢弃整步超额时间并记入 `dropped_seconds`，但**保留小数相位 `steps.fract() * step`**，既防止卡顿后雪崩，又保持多时钟间相位对齐（例如 30 Hz 与 60 Hz 经 `step_seconds` 倒数归一化保持整点重合）。
3. **跨时钟截止时间交错（`next_due`）**：主循环反复挑选**逾期最久（即时间轴上截止时间最早）**的到期阶段执行一步，并在步进前更新 `world.time_seconds` 为该子步精确截止时刻；若多个时钟同时到期，按注册顺序与依赖序确定性执行。
4. **子步插值相位发布**：本 tick 所有到期子步完成后，将 `world.time_seconds` 推进至 `end`，并为每个固定时钟写入 `world.clock_alpha[clock.name] = (remainder / step).clamp(0.0, 1.0)` 及最新 `ClockCheckpoint`。

### 4.2 依赖编译、Segment 分段与动态实体级冲突分批

`Plan::compile`（首次 `tick` 或 `validate` 时经 `OnceLock` 惰性编译）与 `Segment::bind`（子步边界）分两级生成并行执行计划：

1. **拓扑排序与显式依赖**：校验 `SystemOrder { key, after }` 全局唯一且无跨后续时钟的非法依赖、无环路，允许消费者先于生产者注册。
2. **动态绑定边界切分（`Segment`）**：若某个系统声明了 `LocalTransformsById` 且其目标集合来自 `transform_targets` 动态解析，而此前同阶段已有系统写入了它读取的组件或 `SimulationData::World`，编译器会在此处切分出新的 `Segment`；前一个 `Segment` 全部提交完毕后，再对后一个 `Segment` 执行 `segment.bind()`，保证目标选择器看到最新组件数据。
3. **细粒度冲突判定（`SystemAccess::hazards`）**：在每个 `Segment` 内检测两两系统的 `write/write`、`write/read`、`read/write` 与 `World` 独占冲突。如果两个系统都只声明了 `LocalTransformsById` 且它们的读写实体 ID 集合互不相交，即使都写变换也会被分配到**同一个并行 `Batch`** 并发运行！
4. **共享成员重绑定（`BoundSystems<B>` 与 `Membership`）**：
   - 对于高开销绑定（如角色骨架拓扑、物理夹具集合），多个关联系统通过 `BoundSystems::install` 共享同一份只读绑定对象 `B`。
   - 每次子步前 `Phase::refresh_membership` 仅比对四项廉价指纹：`hierarchy_source` 指针、`component_owners(component)` 切片、`hierarchy_revision` 以及自定义回调 `is_current(world)`（通常检查 `world.binding_version(key)`）。只要四项未变即 O(1) 跳过；一旦发生变化，重新构造替换全部关联系统条目并校验新旧 `access`/`order` 不变，保持已编译计划有效。

### 4.3 内置诊断与性能剖析

- `schedule.describe()`：输出完整时钟阶段、每个并行 `Batch` 的读写声明、实测绑定的局部实体读写数量以及每一条产生阶段边界的冲突原因（`write/read component ...: A → B`）。
- `schedule.describe_clocks()`：打印所有具名时钟的当前频率、`max_steps`、累计步数、`pending_seconds` 与 `dropped_seconds`。
- `schedule.set_profiling(true)` 后，可通过：
  - `schedule.tick_profile()` 获取 `TickProfile`：`binding`（成员刷新与目标解析耗时）、`evaluate`（并行计算耗时）、`commit`（扣除回滚准备的纯提交耗时）、`capture_undo`（Undo 捕获耗时）、`rollback`（回滚耗时）以及 `CommitCounts`（写入条数、组件数、姿态矩阵字节数与 Undo 记录数）。
  - `schedule.system_profile()` 获取每个系统的评估耗时 `<name>` 与独立提交耗时 `<name> · commit`，便于定位瓶颈究竟在计算并行区还是主线程提交区。
