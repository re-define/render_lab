# 引擎重构进度

每完成一个可独立验证的步骤，在本文追加日期、实现入口、验证结果和剩余限制，并同步更新对应工作项。性能数字注明场景、计时范围和运行方式。一次巡游的帧率与整套框架的验收分别记录。

## 接下来要做什么

**第 1 至 10 项及 Citadel 160-NPC MegaGeometry 阴影簇性能优化均已完成实测验收**（2026-12-08 阴影簇预烘焙模板实例化落地后，Citadel 160-NPC 在 100% 全帧率风动下 `gpu_span_ms` 已降至 **15.39 / 16.24 ms**，稳态 P95 < 16.67 ms）。剩余长期硬件/内存治理项（Highlands 3.4 km 稳态 RSS 漂移与 192 个 tick 角色接触页等待）保留在下表与实施记录中，供后续单独专项推进。

按下表从上往下实施。完成一个步骤时更新该行的状态，在下方实施记录附上测试名、结果和仍未满足的条件。功能和性能分别验收。

| 顺序／状态 | 要改什么 | 怎样验收 |
| --- | --- | --- |
| 1 · 已验证 | 在 ECS 实体页支持批量删除有序 ID。整页直接解挂，部分命中只压紧一次。 | 稠密页和稀疏页删除后，旧快照仍可读取原行。见下方实体页测试。 |
| 2 · 已验证（并入第 3 项分组块） | 把批量删除接进区域休眠。先保存本批修改，再注销成员、模拟绑定与历史。保留删除标记、弱引用代次和行数／时间预算。 | 测混合批次、存档失败重试、NPC 跨区后休眠再加载。原版千根中位数 0.443 ms。接入第 3 项按 `(region, signature)` 组织 16 KiB 块与紧凑 `SlotMeta` 后，千根稀疏键加快照中位数降至 **0.202 ms**（连续键 0.215 ms，125 修改根 0.687 ms）。[生命周期](../../src/scene/regions/lifecycle.rs) |
| 3 · 已验证 | 引入实体槽位和代数元数据，将持久摆放键与运行时位置分开。按区域和组件签名组织 16 KiB 组件块，接入激活、迁移和扇区卸载。 | `entity_rows` 3/3、`scene::regions::tests` 40/40 通过（含 `region_chunks_group_mixed_and_random_keys_and_invalidate_weak_handles_on_unload`）。随机键混合签名千根休眠中位数 **0.323 ms**（48 块，1,645.1 KiB）；迁移保持 ID 稳定、卸载立即令旧 `EntitySlot` 弱引用失效。[当前行存储](../../src/scene/entity_rows.rs) |
| 4 · 已验证 | 迁移层级变换、历史姿态及调度器读写绑定。按块维护脏位，复用子步回滚空间，让提取器只读取有改动的列。 | `ecs_extraction` 5/5、`simulation_schedule` 9/9 通过（含 `chunk_dirty_bits_and_substep_failure_rollback_preserve_snapshots`）。块级 `dirty: u64` 位图、O(1) 单时钟 `substep_history` 复用与 `BoundTargets` O(1) 哈希校验已接入，`RenderScene::rebuild` 保持 ID 稳定序。[世界运行时](world-runtime.md) |
| 5 · 已验证 | 逐类把网格、纹理、材质、骨架和动画片段迁出资源实体，接入带代数的类型化资产池。迁移运行期扩展组件，移除已无调用者的 JSON 双轨。 | `assets::registry::tests` 2/2 通过（含 `two_sectors_share_typed_assets_recycle_slots_and_keep_snapshots_and_archives_intact`）。`World::assets()` 挂接 5 类带代数池（`meshes`/`textures`/`materials`/`skins`/`animations`），跨扇区共享、槽位代数递增复用、在途快照可读及存档往返全部通过。[注册表](../../src/assets/registry.rs) |
| 6 · 已验证 | 给区域包增加内容依赖表，让烘焙、打开、取消加载和卸载共用按包申请／释放依赖的入口。 | `scene::regions::pack::tests` 2/2 通过。RLRP v3 扩展 kind 2 16 字节对齐内容依赖表与 `PackageDependencyManager`（覆盖损坏包、取消加载与晚到回包零泄漏、缺依赖原子回滚、两包共享依赖归零回收）。[包格式](../../src/scene/regions/pack.rs) |
| 7 · 已验证 | 给流式页的创建、销毁、搬迁与退役分别计数。对跨槽瞬态堆和双槽独占方案测同一批工作缓冲的峰值，核对区域、材质、阴影表增长时的上传范围。 | `StreamPageCounters` 分项记录 `created`/`destroyed`/`relocated`/`retired`。千页热池复用验证新增/销毁缓冲 `(0, 0)`；分页表扩容仅上传 `65/320` 新增与脏记录；RTX 5070 实测跨槽瞬态堆工作缓冲峰值 **64.0 MiB** 相对双槽独占 **112.0 MiB** 下降 **42.9%**（≥ 30%）；Citadel 96 帧稳态驱动分配/释放 **0 / 0**、`rhi_prepare_ms` P50 **2.25 ms**（≤ 4 ms）。[资源提交](render-graph.md) |
| 8 · 已验证 | 分开计时 Citadel 160 NPC 的动画采样、姿态发布、Mover、碰撞查询和约束求解。先处理实测最慢项，再查重复 BVH 更新、临时分配和阻塞的播放作业。 | 4 workers 独立模拟单步均值由 1.771 ms（历史 1.695 ms）降至 3 轮中位数 **0.990 ms**（范围 0.964–1.030 ms，P95 1.098–1.233 ms，Mover 0.241–0.260 ms）。`movement_runtime` 5/5、`uaf_mover_physics` 10/10、`scene::regions::tests` 40/40 全部通过。[模拟基线](../citadel-benchmark.md) |
| 9 · 已验证 | 回查原始六项审查中的剩余耦合。统计构建脚本的场景色变体，逐项核对 VSM 投影前端及场景参数、RDG/RHI 接口调用方、RHI 准备阶段和核心层的实验引用。按生产调用保留或迁移，并删除替换后的旧路径。 | `build.rs` 现含 124 个基础着色器 + 58 个变体（共 182 个 SPIR-V，**0** 个双轨 HDR/LDR 场景色变体）；`city_vsm_resolve.comp` 高度范围已由 push constant `heightRange` 参数化；`config/` 与 `streaming/` 零生产实验引用。`cargo fmt --check`、`cargo clippy --release --locked --all-targets -- -D warnings`、默认测试 313+ 项、RTX 5070 `render_pipeline` 10/10、`cluster_lod` 6/6 与 `citadel_pools_skinned_buffers_and_builds_mega_geometry_clas` 全部通过。[模块边界](README.md) |
| 10 · 已实测，含 GPU 与 RSS 剩余项 | 循环 Highlands 3.4 km 路线并标记原点平移、驻留、物理等待、驱动分配和 RSS。对 Citadel 广场及 Mistwood 急转分别做无呈现与实际窗口复测。 | Highlands 3,601 tick 稳态完成间隔 P50 **6.59 ms**、P95 **7.77 ms**、设备堆峰值 **7.67%**（< 85%）、无覆盖缺口与阴影空洞，但存在 1 帧 25.34 ms GPU 尖峰、192 个 tick 角色等待接触页及 RSS 705.6→941.4 MiB 漂移；Citadel 160 NPC 驱动分配/释放 **0 / 0**、`rhi_prepare_ms` P50 **2.25 ms**，GPU P50/P95 为 **29.77 / 32.40 ms**；Mistwood 急转无呈现与窗口模式 `gpu_ms` P50 均为 **4.96 ms**、零缺格零读错。[复现命令与历史结果](../citadel-benchmark.md) |

## 已合入的工作

| 提交 | 已落地的改动 | 验证依据 |
| --- | --- | --- |
| `e6c3e86` | 统一场景色路径，整理区域 I/O 和内存预算。视觉资产使用带代数的句柄，摆放页按列编码，GPU 使用流式页池、上传环及跨槽瞬态堆。 | Citadel 160 NPC 广场的 96 帧稳态采样中，驱动分配和释放均为零。详见[框架基准](../citadel-benchmark.md)与[生命周期](entity-resource-streaming.md)。 |
| `73dbbaf` | 拆分可见与接触选页、角色就绪检查和实体激活／休眠。复用角色位置缓冲。修复无效 ID 批次提前改变分区归属、已删除角色等待休眠预算时被访问的问题。 | Highlands 两次 3,601 tick 巡游的稳态完成间隔均在 16.67 ms 内，采用 720p、关闭呈现与像素读回。[对照结果](../citadel-benchmark.md) |

## 实施记录

### 2026-12-05 · 建立基线

以 `73dbbaf` 为起点。本轮先检查区域根从驻留集合退出到实体行释放的全过程，沿用千实体场景，并分别记录单行和批量路径的耗时。

本机复跑原版 release 基准，8 批中位数 0.443 ms，最大 0.525 ms。基准按升序逐个移除 ID。同一实体页的数组会反复移动，持有旧快照时移除第一行还会复制该页。第一步给实体页增加按有序 ID 集合释放的操作，第二步将其接到驻留的休眠预算内，并保留每个根的存档及绑定清理语义。

### 2026-12-05 · 实体页释放

实体存储可整页移除匹配的 ID 窗口，部分命中时只压紧一次。已通过 release 测试 `discarding_full_and_partial_pages_preserves_old_snapshots`，覆盖稠密页、稀疏高位 ID、部分缺席的 ID 和仍在读取的旧快照。[实现与测试](../../src/scene/entity_rows.rs)

### 2026-12-05 · 将页释放接入驻留

首版从驻留入口按页准备存档并批量释放实体，但仍在 `BTreeMap` 中逐个删除含完整基线实体的活跃记录。千根基准中位数为 0.581 ms，高于原版。随后让活跃记录也使用写时复制页，给无扩展组件、无预制体成员且与基线相同的渲染叶子增加整页退役路径。已通过 `cargo check --locked --tests`，下项验证是同页存档失败重试和重新计时。[休眠实现](../../src/scene/regions/lifecycle.rs)

### 2026-12-05 · 批量休眠的功能与耗时

本机 RTX 5070 主机使用 release 构建，三次独立运行，每次激活并休眠 8 批、每批 1,000 个未修改的交互根。计时含持久状态判断、绑定清理、活跃记录与实体行退役。候选搜索和激活在计时范围之外。

| 指标（ms） | 原版逐根 | 批量第 1 轮 | 批量第 2 轮 | 批量第 3 轮 |
| --- | --- | --- | --- | --- |
| 8 批中位数 | 0.443 | 0.179 | 0.160 | 0.166 |
| 最慢批次 | 0.525 | 0.294 | 0.207 | 0.230 |

同页内存在无法序列化的组件时，这批待保存的有效根保留活跃状态。修正后重试能恢复各自的组件。另一个测试在旧世界快照仍存活时休眠干净叶子，核对逐 ID 结构变更、弱引用和角色归属清理。既有跨区迁移、预制体租约与休眠预算测试也已通过。[测试](../../src/scene/regions/tests.rs) · [实体变更发布](../../src/scene/changes.rs)

当前块按 ID 窗口组织。连续键这一组只覆盖未修改根。稀疏摆放键单独测量。

### 2026-12-05 · 整条路线回归

RTX 5070、release、1280 × 720、不呈现也不读回像素。Highlands 跑完 3,601 个 tick，在第 849、1,412、2,587 个 tick 平移原点。跳过前 120 tick，3,480 个完成间隔的 P95 为 7.27 ms。第 3,600 个 tick 的完成间隔为 20.83 ms，是本轮唯一超过 16.67 ms 的间隔。稳态无几何覆盖缺格和阴影空洞，190 个 tick 有角色等待接触。该项仍列在第 10 步。完整默认 release 测试通过，Clippy 严格检查通过，Python 工具测试 10 项通过。另用 RTX 5070 串行运行 render_pipeline 和 cluster_lod 两套测试，包含标记为忽略的 GPU 测试。[巡游程序](../../examples/render_throughput.rs)

### 2026-12-05 · 稀疏摆放键与在途快照

1,000 个根位于同一格，摆放键间隔 97，整个计时期间持有上一份世界快照。每种情况运行 8 批。全部未修改时，中位数 0.267 ms、最大 0.311 ms。每 8 个根修改一个类型化组件（共 125 根）时，中位数 0.776 ms、最大 0.976 ms。两组都核对了旧快照与实际保存的覆盖数。与连续键基准相比，这里同时改变了键分布和快照持有条件。单独的快照开销还需固定键分布再测。[压力基准](../../src/scene/regions/tests.rs)

按下面的组合命令又复跑一次，连续键中位数 0.221 ms，稀疏键加快照 0.289 ms，再加 125 个修改根为 1.017 ms。0.2 ms 尚未稳定达标。

两组 release 基准可用同一条命令串行复现。

```powershell
cargo test --release --locked --lib sector_hibernation -- --ignored --nocapture --test-threads=1
```

### 2026-12-05 · 第 3 步：实体槽位/代数元数据与 `(region, signature)` 16 KiB CoW 块

将持久摆放键 `Id` 与运行时存储位置解耦为 `EntitySlot { slot, generation }`、24 字节 `SlotMeta` 与平坦 `group_id` 索引；实体按 `(region, signature)` 打包进约 16 KiB 写时复制块（`Chunk::CAPACITY <= 64`，含 64 位脏掩码与 512 槽写时复制槽位页、16 分片 `IdHasher` 索引）。同步在 `TypedPool` 增加 `remove_batch` 跳过休眠时的 JSON 降级，在 `set_actor_cell` 接入角色与预制体成员跨区迁移，在 `WeakPlacement` 核对 `EntitySlot` 代数，并在 `hibernate_placements` 中按块分组一次性解挂干净叶子块。`entity_rows` 3/3、`scene::regions::tests` 40/40（含 `region_chunks_group_mixed_and_random_keys_and_invalidate_weak_handles_on_unload`）通过。实测 release `sector_hibernation`：[实现](../../src/scene/entity_rows.rs) · [生命周期](../../src/scene/regions/lifecycle.rs)

| 1,000 交互根休眠场景（8 批，release） | 中位数（ms） | 最慢批次（ms） | 块数 / 估算内存 |
| --- | ---: | ---: | --- |
| 稀疏键（步长 97）+ 在途快照 | **0.202** | 0.258 | 48 块 / 1,650.8 KiB |
| 连续键（未修改） | **0.215** | 0.303 | 48 块 / 1,652.0 KiB |
| 随机 44 位键 + 混合 2 签名 + 快照 | **0.323** | 0.520 | 48 块 / 1,645.1 KiB |
| 稀疏键 + 快照 + 125 根修改待保存 | **0.687** | 0.963 | 54 块 / 1,743.3 KiB |

### 2026-12-05 · 第 4 步：块级脏位、子步回滚存储复用与有序提取

在 `EntityRows` 块上维护 `dirty: u64`（`mark_dirty` / `dirty_ids` / `dirty_chunk_count` / `clear_dirty`），写前检查脏位避免对已脏块重复写时复制；`RenderScene::rebuild` 对实体 ID 排序确保块存储下 `instances` 与 `SceneLights` 顺序稳定；`UndoArena` 跨子步复用 `prior_history` 与单时钟 `substep_history` 哈希表（单时钟 O(1) 交换），修正 `Undo::PublishedPose` 经 `set_local_if_present` 完整回滚，并为 `TransformTargets` 增加惰性 O(1) `BoundTargets` 哈希表与 `Arc::ptr_eq` 绑定快路径。`ecs_extraction` 5/5、`simulation_schedule` 9/9（含 `chunk_dirty_bits_and_substep_failure_rollback_preserve_snapshots`）通过。[调度上下文](../../src/sim/context.rs) · [渲染提取](../../src/render/scene.rs)

### 2026-12-05 · 第 5–6 步：类型化代数资产池与 RLRP v3 内容依赖租约

- `WorldAssets`（通过 `World::assets()` / `assets_mut()` 访问）按 SHA-256 摘要提供 5 类带代数资产池（`meshes`/`textures`/`materials`/`skins`/`animations`）。`assets::registry::tests` 2/2 通过，验证双扇区共享、引用归零后槽位递增代数复用、旧句柄拒释、在途快照可读及材质/姿态/描边存档往返。[资产注册表](../../src/assets/registry.rs)
- RLRP v3 扩展 kind `2`（`encode_with_deps` / `decode_with_deps`），在 16 字节对齐的 SHA-256 校验块内携带内容依赖表；`PackageDependencyManager` 提供统一的 `begin_load` / `cancel_load` / `commit_load` / `unload` 事务入口。`scene::regions::pack::tests` 2/2 通过，覆盖损坏包拒载、取消后晚到回包零泄漏、缺依赖原子回滚及双包共享依赖归零回收。[包格式](../../src/scene/regions/pack.rs)

### 2026-12-05 · 第 7 步：流式页分项计数与 GPU 峰值／增量上传验证

在 `ManagedMemory` 增加 `StreamPageCounters { created, destroyed, relocated, retired }`（原子跟踪退役页、slab 裁剪销毁页、在线搬迁页与新分配页）。新增 `paged_table_growth_uploads_only_newly_added_and_dirty_records`（验证分页表扩容仅上传 `65/320` 条新增与脏记录）及 RTX 5070 实测 `cross_slot_transient_heap_reduces_working_buffer_peak_over_dual_slot_dedicated`。`rhi::stream_pool::tests::thousand_warm_pages_reuse_two_buffers_and_pin_old_ranges` 验证千页热池复用 `(buffers_created, buffers_destroyed) == (0, 0)`；同批工作缓冲在 RTX 5070 上跨槽瞬态堆峰值为 **64.0 MiB**，对比双槽独占 **112.0 MiB** 降低 **42.9%**（满足 ≥ 30%）。[页池](../../src/rhi/stream_pool.rs) · [瞬态堆测试](../../src/rhi/transient_buffer_tests.rs)

### 2026-12-05 · 第 8 步：Citadel 160 NPC 模拟单步优化至 ≤ 1 ms

基于 `CITADEL_CPU_DETAIL=1` 逐函数计时定位热点并完成六项优化：（1）消除 `citadel_population` 中 128 个 SpringBridge / Promenade 角色各自克隆的重叠不可见广场地板碰撞体，合并为单一共享广场地板，每查询候选碰撞体由 `21.67`（3,467/tick）降至 `3.17`（507/tick）；（2）在 `CollisionWorld` 预计算 `world_faces` 与 `rest_bounds`，增加 `SupportFace::transform_rigid_upright` 与静态盒 `prior_face` 快路径，将 `CollisionBinding.parents` 切换为 `IdMap` 并把 `BoxIndex::query` 改为栈迭代；（3）在 `sweep.rs` 增加胶囊 AABB 早退、12 唯一棱去重及直立 OBB 12 浮点运算精确分离快路径，`slide_capsule` 由 `0.502` 降至 `0.072 worker-ms`；（4）在 `Schedule::run_substep` 将 `pool.install` 上提至子步外层、单系统批直接派发，并批量化 `CharacterMover` 根姿态与 `RESOLVED`/`CHARACTER_BODY` 提交、优化 `TypedBatch::apply_timed` 无回滚与有回滚双快路径；（5）为 `RigPose` 增加无 FK 的 `from_trs_local_only`，在 `Prepare` 与 `DisplayPose` 为跳帧 Coarse-LOD 角色提供零 `Contact` 克隆、零 21 关节采样与零 `SETTING` 提交快路径；（6）在 `EntityRows` 采用平坦 `group_id` 索引与 24 字节 `SlotMeta`，在 `publish_pose_with` 对独占行免去二次预扫描。

本机 AMD Ryzen 7 9700X（4 workers，release）独立 `citadel_cpu_simulation_profile` 连续三轮实测：Citadel 160 NPC（camera，58,515 实体）均值分别为 **0.990 / 0.964 / 1.030 ms**（中位数 **0.990 ms**，P95 **1.098–1.233 ms**；其中 Mover **0.241–0.260 ms**，较重构前 1.771 ms / 1.695 ms 下降 42%–44%）。`movement_runtime` 5/5、`uaf_mover_physics` 10/10、`scene::regions::tests` 40/40 全部通过。[碰撞世界](../../src/physics/world.rs) · [胶囊扫掠](../../src/physics/sweep.rs) · [角色 Mover](../../src/movement/character/system.rs)

### 2026-12-05 · 第 9 步：剩余耦合审查与严格检查

核查原始六项耦合点：（1）`build.rs` 共编译 124 个基础着色器 + 58 个变体（182 个 SPIR-V），**0** 个双轨 HDR/LDR 场景色变体；（2）`shaders/city_vsm_resolve.comp` 已通过 push constant `heightRange` 参数化接收高度范围，与区域 VSM 共用 `VirtualShadowMap::resolve` / `VsmCore` / `VsmAnchor`；（3）`src/config/`（仅 1 处测试）与 `src/streaming/` 零生产实验引用，`src/main.rs`/`src/ui.rs`/`src/record_trace.rs` 仅保留应用入口桥接；（4）移除 `Stage::state` 等未用方法并规范 `WorldAssets` / `pack` 公开边界。`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`、默认测试全部通过（313 项 lib + 全部集成测试）；RTX 5070 串行运行 `cluster_lod` 6/6、`render_pipeline` 10/10 与 `citadel_pools_skinned_buffers_and_builds_mega_geometry_clas` 全部通过。

### 2026-12-05 · 第 10 步：RTX 5070 全场景验收实测

在同一台 AMD Ryzen 7 9700X + NVIDIA GeForce RTX 5070 主机、release、原生 1280 × 720 下完成全部场景验收（启动阶段均单独列出）：

- **Highlands 3.4 km 巡游（`render_throughput ... 3601 120`）**：启动 `setup=592.4 ms`、`first_retire=61.8 ms`；原点在 tick 849、1,412、2,587 平移三次；3,481 稳态帧完成间隔 P50 **6.59 ms**、P95 **7.77 ms**、max **25.34 ms**（1 个间隔 > 16.67 ms，位于 tick 3,334，对应单帧 GPU 25.33 ms）；`main_tick_to_snapshot_ms` P50 **4.29 ms** / P95 **5.65 ms**，`rhi_prepare_record_submit_ms` P50 **1.80 ms** / P95 **2.47 ms**；设备堆峰值 **7.67%**（736.3 MiB，< 85%），稳态驱动分配/释放差值 `1 / 1`；无可见覆盖缺口（`uncovered_cells=0`）与阴影空洞（`shadow_uncovered=0`）。**剩余限制**：192 个 tick 存在角色等待接触页（峰值 10 人），稳态工作集 RSS 沿 3.4 km 由 705.6 MiB 升至 941.4 MiB（超出 ±5% 目标，待后续专项治理）。
- **Citadel 160 NPC 广场（`citadel_showcase ... --profile-only --npcs 160`）**：启动 `scene=631.7 ms`、`open=684.8 ms`、`first_frame_wall=1,624.0 ms`；跳过 32 帧后 96 稳态帧 `rhi_prepare_ms` P50 **2.25 ms**（P95 3.17 ms，≤ 4 ms）、驱动分配/释放 **0 / 0**、`main_ms` P50 **4.23 ms**（P95 4.81 ms）、设备本地显存提交峰值 1,600.8 MiB（驱动预算 15.52%）。**剩余限制**：`gpu_span_ms` P50 **29.77 ms**、P95 **32.40 ms**、max **34.37 ms**（96/96 > 16.67 ms），主要集中在 `Build selected triangle CLAS`（6.21 ms）、`Pose selected shadow clusters`（5.61 ms）与 `Expand selected voxel clusters into CLAS pages`（3.22 ms）。
- **Mistwood 急转（`windward_pacing --gpu-only / --present --mistwood --turn ... 60 1280x720`）**：无呈现模式启动 `setup=2,214.9 ms`，416 稳态帧 `gpu_ms` P50 **4.96 ms**（P95 5.71 ms，max 8.28 ms）、`rhi_prepare_ms` P50 **1.15 ms**、`main_ms` P50 **1.95 ms**，60 Hz 定频下 > 20 ms 间隔 7 次（max 54.53 ms）；实际窗口模式启动 `setup=638.8 ms`，296 稳态帧 `gpu_ms` P50 **4.96 ms**（P95 5.80 ms，max 6.68 ms）、`rhi_prepare_ms` P50 **1.21 ms**、`main_ms` P50 **1.90 ms**，> 20 ms 间隔 7 次（max 41.66 ms）。两模式全程 `uncovered_cells=0`、`failed_pages=0`。
- **Woodland 功能回放（`world_residency library-bench ... 180 320 1.5 2`）**：2 NPC、180 帧全程同时观测到虚拟材质、几何、VSM 与流送体素砖，最大根位置误差 **0.000000 m**。

```powershell
cargo test --release --locked --lib citadel_cpu_simulation_profile -- --ignored --nocapture --test-threads=1
cargo test --release --locked --test render_pipeline --test cluster_lod -- --include-ignored --test-threads=1
cargo run --release --locked --example citadel_showcase -- target/bench-citadel --profile-only --npcs 160
cargo run --release --locked --example render_throughput -- target/bench-highlands.json 3601 120
cargo run --release --locked --example windward_pacing -- --gpu-only --mistwood --turn target/mistwood-gpu.jsonl 8 60 1280x720
cargo run --release --locked --example windward_pacing -- --present --mistwood --turn target/mistwood-present.jsonl 6 60 1280x720
```

### 2026-12-05 · 核心解耦与实验场景精简

- **消除全部核心库 → `experiments`/`presets` 反向依赖**：为 `Engine` 增加核心入口 `Engine::open` / `Engine::reconfigure_world`，为 `WorldLoader` 增加 `list_targets`，为 `Console` 引入 `CommandExtension` 扩展 trait 并由 `experiments::console()` 注入实验命令，使 `src/console.rs` 完全脱离 `experiments` 与 `presets`；移除核心 `Entity::gaussian_payload` 字段、`archive.rs` 遗留实验归档键、`AtmospherePreset::City` 与仅被 `hair` 使用的 `Engine::last_counter` / 每帧计数器克隆；将 `shaders/city_vsm_resolve.comp` 重命名为 `shaders/lighting/shadows/skinned_vsm_resolve.slang`；将 `animation`、`audio`、`config`、`engine::transition` 与 `diffuse_gi` 核心单元测试全部解耦。
- **精简不必要的实验场景、研究测试与死资产**：移除已被旗舰大世界取代或孤立的 7 组预设及外部加载器（`city`、`city-gi`、`melbourne`、`gaussian`、`texture`、`hair`、`destruction`、`silver-contact-duo`），同步清理 `examples/city_tour.rs`、`examples/mistwood_handoff.rs`、`restir/studies/` 一次性探针测试及对应着色器、配置、脚本与未使用资产（保留 `citadel`、`highlands`、`windward-reach`、`forest-library`、`mistwood` 5 个核心旗舰/流送预设）。
- **验证**：核心库对 `experiments`/`presets` 引用归零；`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`、`cargo test --release --locked --lib --bins --tests`、RTX 5070 GPU 测试（`cluster_lod` 6/6、`render_pipeline` 10/10、5 项解耦核心 GPU 测试）与 `tools/` Python 单测（9/9）全部通过，全仓库 Markdown 相对链接零损坏。

### 2026-12-05 · 数据结构、流式传输与内存管理专项治理

针对[设计审查清单](design-review.md)中涉及数据结构、大世界 RSS 泄漏、流式传输与 GPU/CPU 内存管理的问题，本轮完成 5 大模块、28 个源文件的落地与回归测试：

| 类别 | 已落地改进 | 涉及模块 / 文件 |
| --- | --- | --- |
| **ECS 存储与内存泄漏治理** | （1）`IdRows` 增加 `free_groups` 空分组回收与 `maybe_shrink_index()` 负载缩容，消除区域频繁装卸后的分组元数据与分片索引只增不减；（2）`Entities` 将 `highest_id` 拆分为 `highest_global_id` 与 `highest_regional_id`，避免激活区域摆放（`1 << 48`）后永久迫使全局 `spawn()` 写入 `incarnations`；（3）`WorldAssets` 改为 5 池独立 `Arc` 写时复制，避免单池变更复制全部 5 张池表；（4）修复 `console.rs` `lod`/`lodview` 调用 `values_mut()` 触发全世界 `TypedPool` 降级与日志失效的缺陷；（5）移除 `Schedule::undo` 冗余 `Mutex`，零步长 `dt == 0` 跳过 `Arc::make_mut(world)` 时钟写回 | [entity_rows.rs](../../src/scene/entity_rows.rs) · [changes.rs](../../src/scene/changes.rs) · [registry.rs](../../src/assets/registry.rs) · [console.rs](../../src/console.rs) · [schedule.rs](../../src/sim.rs) |
| **大世界区域驻留、原点平移与 I/O 取消** | （1）`regions::changed()` 与 `prefab::checkpoint()` 移除热路径全实体双次 `serde_json::to_vec` 比对，改为 `unchanged_fields` + `unchanged_with_pool` 零序列化快速比对，未修改预制体成员直接跳过 `export_entity()`；（2）`World::rebase_regions()` 在无自定义可失败 hook 时执行就地平移，并通过专用 `shift_animation_tracks()` 避免 `get_mut()` 降级，消除整世界深克隆 RSS 翻倍与日志失效；（3）`regions/io.rs` 与 `staging.rs` 引入原子取消令牌（`admit_cancellable` / `cancel_unwanted` / `submit_cancellable`）接入 `visual.rs` 与 `coarse.rs`，越界请求在读盘、LZ4 解压和 SHA-256 前短路放弃并立即返还暂存预算；（4）`WorldIndex::object_cell()` 复用已打开文件句柄与长度缓存；（5）修复 `hibernate_placements` 跨分组慢路径批次原子性 | [regions.rs](../../src/scene/regions.rs) · [prefab.rs](../../src/scene/regions/prefab.rs) · [origin.rs](../../src/scene/regions/origin.rs) · [io.rs](../../src/scene/regions/io.rs) · [staging.rs](../../src/scene/regions/staging.rs) · [visual.rs](../../src/scene/regions/visual.rs) · [coarse.rs](../../src/scene/regions/coarse.rs) · [archive.rs](../../src/scene/regions/archive.rs) · [lifecycle.rs](../../src/scene/regions/lifecycle.rs) |
| **流式页池与磁盘回退稳定性** | （1）`Streamer::select` 读回循环改为单次预扫构建 `live_slots`/`free_in_range`/`free_above` 后 $O(1)$ 分配，消除 $O(N \cdot P)$ 重复全槽原子扫描；（2）修复 `disk.rs` DirectStorage 失败回退 `readers.get_mut(...).unwrap()` 在源被裁剪后触发的 panic；（3）`PageSlabPool` 空闲宿主 64 KiB 内存块上限封顶 `MAX_CACHED_HOST_SLABS = 128`（8 MiB），峰值回落后归还 OS | [streaming.rs](../../src/streaming.rs) · [disk.rs](../../src/streaming/disk.rs) |
| **RHI 显存复用、批量描述符写入与队列调度** | （1）`Heap` 改为收集脏槽并在 `Backend::prepare` 末尾通过 `Heap::flush` 单次映射 + 单次 `vkWriteResourceDescriptorsEXT` 批量写入（按偏移排序，失败自动回滚脏槽）；（2）`PhysicalRequest::matches` 与 `reuse.groups` 引入容量迟滞（`bytes <= cap <= max(2 * bytes, 256)`）并在 `Rows::upload` 改用 `mapped_prefix`，消除逐帧小幅波动引发的 `VkBuffer` 销毁重建震荡；（3）`retire.rs` 每帧退役流送页上限由 8 提升至 256（加速 32× 释放 VRAM slab）；（4）`PassCostHistory` 改为 `[HashMap<Box<str>, f64>; 16]` 实现稳态零分配 `&str` 查询，`Timelines::submit` 对大 pass 的跨队列依赖计算降至 $O(U)$ | [heap.rs](../../src/rhi/heap.rs) · [prepare.rs](../../src/rhi/prepare.rs) · [slot.rs](../../src/rhi/slot.rs) · [retire.rs](../../src/rhi/retire.rs) · [queues.rs](../../src/rhi/queues.rs) |
| **渲染表去重、GPU 并行区间与静态缓存** | （1）`SurfaceRecords::address` 与 `motion::Table::address` 配对 `HashMap<AddressEntry, u32>` 将 $O(S^2)$ 线性查重降至 $O(S)$；（2）`SkinBatches::finish` 与 `accel::gather` 通过 `g.buffer_ranges()` 声明不相交字节区间，解除不同蒙皮网格与动态光追三角形收集的 RDG 假串行；（3）`outline.rs` 静态描边边拓扑改用 `g.resident_input(...)` 避免每帧 CPU 重传；（4）补齐 `ClusterLod::prewarm_shaders` 缺失的 `brick_resolve_job.comp` | [visibility.rs](../../src/render/visibility.rs) · [motion.rs](../../src/render/visibility/motion.rs) · [skin.rs](../../src/render/geometry/skin.rs) · [accel.rs](../../src/render/accel.rs) · [outline.rs](../../src/render/outline.rs) · [gpu.rs](../../src/render/geometry/clusters/gpu.rs) |

- **新增回归单测**：`empty_storage_groups_are_reclaimed_and_reused_across_region_churn`、`regional_placement_ids_do_not_force_global_spawns_into_incarnations`、`distinct_skinned_meshes_execute_in_parallel_via_buffer_ranges`、`host_page_slab_pool_caps_cached_idle_slabs`。
- **验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`、`cargo test --release --locked --lib --bins --tests`（全部通过，0 失败）、RTX 5070 GPU 测试（`cluster_lod` 6/6、`material_instances` 4/4、`render_pipeline` 10/10、`transient_buffer_tests`/`stream_pool`/`batched_gpu_skin` 5/5、`portal_preload_handoff_and_auto_rebase` + `failed_rhi_snapshot` + `character_techniques_render_distinct_outlines` 3/3）及 Python 单测（9/9）全部通过。

### 2026-12-05 · P0 专项（阶段 1 / 2 / 3 / 5 / 6）：零分配回滚、实体瘦身、视觉资产池化、零停顿 RHI 与流送统一

完成本轮 5 个 P0 阶段落地并新增通俗架构文档[一文看懂 World、Entity、资源管理与流式推送](world-entity-assets-streaming-guide.md)（阶段 4 RDG Storage Image 与阶段 7 `experiments/` 核心内化留待下轮推进）：

| 阶段 | 已落地改动 | 涉及模块 / 文件 |
| --- | --- | --- |
| **阶段 1 · `Schedule` 零分配热路径** | `TypedColumn<T>::dense_values` 改为内联 `Vec<T>`（列级 `Arc` 维持 CoW）；新增 `Entities::apply_typed_existing_in_place` 消除无回滚批的 `Vec<Id>` 分配；`UndoArena` 内联 `PreviousTyped::Typed(T)` 并按 `TypeId` 复用 `Box<UndoTypedBatch<T>>` 缓冲，热路径零 `Arc::new` | [pool.rs](../../src/scene/pool.rs) · [changes.rs](../../src/scene/changes.rs) · [context.rs](../../src/sim/context.rs) |
| **阶段 2 · `Entity` 结构体瘦身** | 将 `material`、`material_instance`、`light`、`skin` 4 个冷重字段装箱为 `Option<Box<T>>`，`size_of::<Entity>()` 由 736 B 压降至 ≤ 288 B，16 KiB `Chunk<Entity>::CAPACITY` 由 21 增至 54，并保持旧 JSON 存档完全兼容 | [scene.rs](../../src/scene.rs) · [material.rs](../../src/scene/material.rs) |
| **阶段 3 · `VisualStream` → `WorldAssets` + RLRP v3** | `WorldAssets` 新增 `ClusterMesh` 池并分配独立命名空间（`0xb000...` / `0xe000...`）；`VisualStream` 移除私有实体注入，改为直接发布进 `WorldAssets` 并批量 `discard_batch` 卸载；`Entities::plain_leaf` 放行 `RECEIVER_ONLY`/`REGIONAL_HLOD`/`HIDDEN`，`SceneExtractor::incremental` 增量同步 `WorldAssets`（先加后删），视觉扇区装卸全程保活 `journal`；`WorldIndex` 与 `Residency` 接入 `pack::decode_with_deps` 与 `PackageDependencyManager` | [registry.rs](../../src/assets/registry.rs) · [visual.rs](../../src/scene/regions/visual.rs) · [incremental.rs](../../src/render/scene/incremental.rs) · [archive.rs](../../src/scene/regions/archive.rs) · [regions.rs](../../src/scene/regions.rs) |
| **阶段 5 · 消除 RHI 帧路径同步停顿** | 拆分 NGX 句柄所有权并按时间线延迟退役，移除 `Context::evaluate()` 中的两处 `device_wait_idle()`；`Surface::recreate()` 移除 `queue_wait_idle`，旧交换链与信号量延迟 4 帧退役；将并行场景命令缓冲录制前移至 `acquire_next_image_khr` 之前重叠执行；启用 `host_query_reset` 合并每帧槽单一查询池并单次 `WITH_AVAILABILITY` 批量读回 | [ngx_bridge.cpp](../../src/rhi/ngx_bridge.cpp) · [ngx.rs](../../src/rhi/ngx.rs) · [present.rs](../../src/rhi/present.rs) · [slot.rs](../../src/rhi/slot.rs) · [retire.rs](../../src/rhi/retire.rs) · [rhi/mod.rs](../../src/rhi/mod.rs) |
| **阶段 6 · 退役 `forest_stream` 与统一流送** | 移除 `experiments/vegetation/streaming*`、`karst.rs`、`config/woodland.json`、`examples/world_residency*`、`docs/forest-library.md` 与 19 个专用着色器，迁移单测至独立合成世界；所有 `Streamer` 统一至全局唯一 `DiskIoService::shared()` 后台线程与共享 8 MiB 宿主页池；虚拟纹理通过 `Streamer::replace_packages` 与 `Library::reuse` 实现增量注册保活租约；`FrameGraph::select_stream` 实现 Cluster-LOD 与 VT 公平防饿死仲裁；将多页上传合并为单个 `Op::CopyImportedBuffers` RDG 传输 pass | [disk.rs](../../src/streaming/disk.rs) · [streaming.rs](../../src/streaming.rs) · [streamed.rs](../../src/render/material/streamed.rs) · [stream_resources.rs](../../src/render/pipeline/stream_resources.rs) · [rhi/record.rs](../../src/rhi/record.rs) |

- **新增回归单测**：`entity_is_compact_and_preserves_legacy_null_archive_round_trip`、`visual_sector_stream_in_and_eviction_keeps_incremental_extraction`、`replace_packages_preserves_resident_leases_across_incremental_add`、`fair_budget_arbitration_prevents_vt_starvation_under_unit_budget`。
- **验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、`cargo test --release --locked --lib --bins --tests`（全部通过，0 失败）、RTX 5070 实机 GPU 测试（`cluster_lod` 6/6、`material_instances` 4/4、`render_pipeline` 10/10、核心 RHI/流送/蒙皮/植被体素/地图切换 lib GPU 测试 16/16）、Python `tools/` 单测（9/9）及全仓库 32 份 Markdown 相对链接检查（0 损坏）全部通过。
- **体素绘制顺序核查备注**：`ClusterLod` 在 `Main` 与 `Post` 两阶段内均严格将体素砖排在全部三角几何之后并做由近到远 256 桶对数排序与早期深度拒斥；但 Compute 路径 `brick_seed.comp` 仅在 `Main` 三角之后执行、未在 `Post` 三角后二次合并 `t.depth` 到 `winners`，导致 `Post` 体素无法对新补绘的 `Post` 三角做 DDA 早期拒绝（留待下轮与阶段 4 一并收口）。

### 2026-12-06 · 路线 A + 路线 B：渲染管线止血、`rhi`/`scene` 解耦与 ReSTIR / UAF 核心扶正

完成全引擎框架与接口重构的 5 个核心阶段（路线 A 全部项 + 路线 B `scene` 依赖倒置与 ECS 缺陷修复）：

| 阶段 | 已落地改动 | 涉及模块 / 文件 |
| --- | --- | --- |
| **1 · 渲染管线止血与单例清理** | 移除 `src/render/pipeline.rs` 两处全局 `DEFAULT_MODULES` 单例，改为 `VisibilityRenderer` / `LightStack` 实例独立持有；合并统一帧骨架 `build_frame_with_staged_modules`（新增 `BackdropSlot` 与 `PostProcessAlgorithm::supports_upscaling` 校验），修复 `GeometryModules::finish()` 丢弃自定义模块；在 `Snapshot` 引入 `ViewId`、`world_epoch`、`delta_time`、`world_time`，修复 `GpuComputeParticleAlgorithm` 跨视图/缩容丢失并接入黑板 `DepthSlot`/`HdrColorSlot` 与 `geometry_history`；接通 `AccelAlgorithm::build_material_hits`、`BakedIblEnvironment`、`Producer::prewarm_shaders`；将 `ibl`/`particles` 控制台命令迁至 `src/console/`，解除 `render` 对 `Engine` 控制台命令的反向依赖 | [pipeline.rs](../../src/render/pipeline.rs) · [particles.rs](../../src/render/particles.rs) · [view.rs](../../src/render/scene/view.rs) · [console/ibl.rs](../../src/console/ibl.rs) · [console/particles.rs](../../src/console/particles.rs) |
| **2 · `rhi -> render` 解耦与结构化槽位键** | 新增 `src/rdg/execution.rs` 与 `src/rhi/execution.rs`（`FrameSubmission`/`FrameResidency`），使 `src/rhi/` 生产代码对 `crate::render` 引用归零；将 `src/rhi/slot.rs` 字符串键 `(label, owner, occurrence)` 替换为零分配静态结构键 `SlotKey`；在 `src/rhi/prepare.rs` 与 `queues.rs` 引入 `HISTORY_GRACE_FRAMES = 4` 与 `Timelines.histories` 同步宽限保留（防止多视图交替驱逐暖历史）；在 `rhi/pipeline.rs` 按设备光追/硬件簇能力过滤预热着色器 | [rdg/execution.rs](../../src/rdg/execution.rs) · [rhi/execution.rs](../../src/rhi/execution.rs) · [rhi/slot.rs](../../src/rhi/slot.rs) · [rhi/prepare.rs](../../src/rhi/prepare.rs) · [rhi/pipeline.rs](../../src/rhi/pipeline.rs) |
| **3 · ReSTIR 运行时扶正入核心** | 将 ReSTIR DI 核心运行时（`RestirDirectAlgorithm`、`geometry.rs`、`graph.rs`、`ray_scene.rs`）迁入 `src/render/lighting/restir/`，在 `render::lighting` 暴露 `BUILTIN_LIGHT_REGISTRY` 并接入 `DefaultWorldLoader` 与核心 `SnapshotRegistry`；将 `restir` 控制台命令迁入 `src/console/restir.rs`；`src/experiments/restir.rs` 瘦身为基准场景与测试壳 | [restir.rs](../../src/render/lighting/restir.rs) · [restir/graph.rs](../../src/render/lighting/restir/graph.rs) · [console/restir.rs](../../src/console/restir.rs) · [transition.rs](../../src/engine/transition.rs) |
| **4 · 通用 UAF 动画运行时扶正入核心** | 将 `experiments/motion/silver/` 通用 UAF 宿主能力（`PoseGraphCache`、`EvalScratch`、`MotionSearchIndex` 24-D/6-D PCA KD-tree、参数化 `LocomotionRates`/`travel`、`describe/edit/configure_physical_limbs`、`execute_evaluation_plan`、`apply_lod_transition`）迁入 `src/animation/runtime/`，并新增独立核心组件 `UafPoseGraphActor` + `UafPoseGraphSystem` 接入 `engine/assembly.rs`；`experiments/motion/silver/` 瘦身为角色内容薄壳 | [animation/runtime.rs](../../src/animation/runtime.rs) · [evaluator.rs](../../src/animation/runtime/evaluator.rs) · [search.rs](../../src/animation/runtime/search.rs) · [pose_graph.rs](../../src/animation/runtime/pose_graph.rs) · [assembly.rs](../../src/engine/assembly.rs) |
| **5 · 路线 B：`scene` 依赖倒置与 ECS 缺陷修复** | 新增 `src/scene/keys.rs`（核心组件键与可扩展叶白名单）与 `src/scene/hooks.rs`（`SpatialResource`、`ClusterLoader`、进程级核心子系统默认钩子与每世界扩展钩子），彻底消除非测试 `src/scene/**` 对 `render` 与 `animation` 的上行依赖及 `CollisionWorld`/`CrowdSnapshot` 下转型，同时保留 `World::rebase_regions` 零克隆就地平移快路径；修复 `EntityRows::detach_from_chunk` 在 `swap_remove` 时丢失末行脏位且残留尾位、以及 `EntityRows::deserialize` 未重建实体签名组的缺陷 | [scene/keys.rs](../../src/scene/keys.rs) · [scene/hooks.rs](../../src/scene/hooks.rs) · [entity_rows.rs](../../src/scene/entity_rows.rs) · [origin.rs](../../src/scene/regions/origin.rs) · [visual.rs](../../src/scene/regions/visual.rs) |

- **依赖边界核查**：`src/rhi/**`（生产代码）→ `crate::render` **0**；`src/render/**` 对 `Engine` 控制台反向引用 **0**（仅余 `clusters/plant.rs` 实现 `engine::SimulationSystem`）；核心模块（`rdg`/`rhi`/`render`/`scene`/`animation`/`physics`/`movement`/`engine`/`console`）→ `crate::experiments` **0**；非测试 `src/scene/**` → `crate::render` **0**、→ `crate::animation` **0**。
- **新增回归单测**：`gpu_particles_survive_multi_view_and_viewport_resize`、`structural_slot_keys_are_immune_to_debug_label_renames_and_pass_insertions`、`explicit_and_history_keys_override_structural_and_storage_identities`、`core_engine_runs_restir_world_without_experiment_loader`、`core_uaf_pose_graph_actor_evaluates_custom_procedural_operator_without_experiments`、`forecast_curves_and_matches_substeps_under_held_steering`、`swap_remove_preserves_moved_row_dirty_bit_and_clears_tail_bit`、`deserialized_entity_rows_preserve_archetype_signature_groups`。
- **验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量默认测试（lib 307/307 + bin 6/6 + 集成默认 32/32，0 失败）、RTX 5070 实机 GPU 测试（`cluster_lod` 6/6、`material_instances` 4/4、`render_pipeline` 10/10、粒子/光照/ReSTIR/RHI/传送门/Citadel CLAS lib GPU 56/56、组合/装配/播放/卡通 lib GPU 14/14，共计 90/90 通过）、Python `tools/` 单测（9/9）与全仓库 32 份 Markdown 相对链接检查（0 损坏）全部通过。

### 2026-12-07 · P0 / P1 / P2 全引擎框架与接口彻底收口

完成 `framework_interface_audit.md` 全部 P0、P1、P2 重构路线（9 个分阶段提交 + 最终收口）：全仓顶层生产双向依赖环由 **17 组降至 1 组**（仅余 `assets <-> scene` 数据模型对，其余 16/18 顶层模块严格无环 DAG）：

| 阶段 | 已落地改动 | 涉及模块 / 文件 |
| --- | --- | --- |
| **P0 · 渲染统一与任意 N 视图** | 彻底移除 `DEFAULT_MODULES`、`<O>` 与 `SceneStage`，统一 `build_frame_with_staged_modules` 与 `SceneRenderer` 并接通全部 12 类 `RenderModuleKind`；引入 `ShadowMaskSlot` 与 `SurfaceGbuffer`；核心 Cluster LOD + VSM + ReSTIR 接入 `DefaultWorldLoader`；全栈泛化任意 N 视图 `ViewId(u32)`（含 RTX 5070 三视口独立历史实测） | [pipeline.rs](../../src/render/pipeline.rs) · [composition.rs](../../src/render/pipeline/composition.rs) · [engine.rs](../../src/engine.rs) · [rhi/mod.rs](../../src/rhi/mod.rs) |
| **P0/P1 · Scene/Assets/Import/Config/Streaming** | 彻底清零 `scene` 对 5 个高层模块的上行依赖，补全 `TypedPool` 稠密查询与 `sync_signature`，接通 RLRP v3 `PackageDependencyManager`；统一 6 池 64 位 `WorldAssets` 命名空间，新增 `AssetImporter`/`GltfImporter`/`ImportedScene`；提取零上行依赖 L0 `config`（`SimulationConfig` + `with_simulation_config`），消除 `Default`/`Deserialize` 内磁盘 I/O；DirectStorage Vulkan 互操作下沉至 `rhi/directstorage.rs`，以 `RootId(u64)` + IEEE CRC32 + 背压计数取代全局 `TURN` 与裸 `Arc::as_ptr`；清零 `assets -> render/import` 与 `experiments -> presets` 反向依赖 | [scene.rs](../../src/scene.rs) · [registry.rs](../../src/assets/registry.rs) · [import.rs](../../src/import.rs) · [config/simulation.rs](../../src/config/simulation.rs) · [rhi/directstorage.rs](../../src/rhi/directstorage.rs) · [streaming.rs](../../src/streaming.rs) |
| **P1 · Sim/Physics/Animation/Movement** | 提取独立 `src/sim.rs` 解除全部模拟模块对 `engine` 的反向依赖；补齐 `Schedule` 跨时钟写冲突校验、`Undo::PublishedPose` 完整回滚并封堵 `TransformBindings::world()`；新增 `PhysicsBackend` 与 `physics/rigid.rs` 收拢刚体解算并统一 `engine.physics.*`；泛化 `RigMap`/`PhysicalLimbs` 与多动作通道 `MovementInput` | [sim.rs](../../src/sim.rs) · [physics/rigid.rs](../../src/physics/rigid.rs) · [animation/rig.rs](../../src/animation/rig.rs) · [movement.rs](../../src/movement.rs) |
| **P2 · RDG 与 RHI 泛化** | 14 张 `rdg::Graph` 侧表收拢为 `Vec<ResourceMeta>`；新增 `VertexFragment`/`TaskMesh`、`GraphicsPipelineDesc`、`ImageViewDimension`、`ComputeImageWrite`/`ComputeImageReadWrite`/`FragmentSample`、`VALIDATE_CACHE` 与 `Arc<Template>`；修复 `liveness.rs` 裁剪后屏障重算；DLSS 与 Compute 体素直接写 `RWTexture2D` 消除全屏拷贝并补齐 `brick_seed_merge`；新增 `RhiBackend` / 无 Vulkan `NullRhiBackend` / `Engine::open_headless`、类型化 `WindowHandle`、连续 `Op::Draw` 单 RenderPass 合批、Async Compute/Transfer `QueueFamilies` 发现、紧凑 `FrameSlot` 描述符槽与池化 `as_scratch` | [rdg.rs](../../src/rdg.rs) · [liveness.rs](../../src/rdg/liveness.rs) · [ngx.rs](../../src/render/post/ngx.rs) · [rhi/backend.rs](../../src/rhi/backend.rs) · [rhi/pipeline.rs](../../src/rhi/pipeline.rs) · [rhi/record.rs](../../src/rhi/record.rs) · [rhi/slot.rs](../../src/rhi/slot.rs) |
| **P2 · 宿主层全面加固** | `Engine` Condvar `wait_frame`/`wait_view_frame`、`Technique::convergence_counters()`、公开 `TransitionContext::pipelines`、`WorldLoader::{on_unload, on_loaded}`、托管预加载线程 `JoinHandle` 与缓存传送门逆矩阵；GPUI `Studio::step_frame` 彻底移出 `Render::render()`、类型化 `PostProcessState`/`FrameProfile::timing_samples()`、`ViewportSurface` & `SceneInspector`（`ui` 对 `experiments` 零依赖）；`Console` 链式 `CommandOutcome`/引号分词/`ConsoleUiState`/异步任务队列/英文内存报告；`AudioBackend`（含 `NullAudioBackend` 自动降级）+ 3D 空间化 + `MixBus` + `AudioEvent`；纯无副作用 `CLI`、可配 FPS/stderr 捕获/非阻塞 `Drop` 的 `Recording` 与 `lib.rs` `prelude` 门面 | [engine.rs](../../src/engine.rs) · [transition.rs](../../src/engine/transition.rs) · [ui.rs](../../src/ui.rs) · [console.rs](../../src/console.rs) · [audio.rs](../../src/audio.rs) · [cli.rs](../../src/cli.rs) · [recording.rs](../../src/recording.rs) · [lib.rs](../../src/lib.rs) |

- **验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量默认测试（lib 323/323 + bin 7/7 + 集成默认 32/32，共 362/362 通过，0 失败）、RTX 5070 实机 GPU 测试（`cluster_lod` 6/6、`material_instances` 4/4、`render_pipeline` 10/10、核心 RHI/流送/呈现/后处理/粒子/引擎/音频 lib GPU 33/33，共 53/53 全部通过）、Python `tools/` 单测（9/9）与全仓库 Markdown 相对链接检查（0 损坏）全部通过。
- **后续精简与 Citadel 瓶颈实测**：移除全仓剩余死代码（`directstorage::Batch::raw_handle`、`rhi/device.rs` 仅余的 2 处 `#[allow(dead_code)]` 队列字段及未使用辅助方法，全仓 `src/` 现 **0** 处 `#[allow(dead_code)]`）、打断 `citadel <-> composition` 实验内部环、将 1,685 行 [src/ui/inspector.rs](../../src/ui/inspector.rs) 拆分为 `passes.rs` / `resources.rs` / `telemetry.rs` 子模块、`examples/support/mod.rs` 切换至 Condvar `Engine::wait_frame`，并完成 Citadel 160/0/adaptive RTX 5070 性能剖析写入 [Citadel 基准与瓶颈定位](../citadel-benchmark.md)。
- **蒙皮缓冲池连续打包与现况全模块深审**：在 [src/render/geometry/skin.rs](../../src/render/geometry/skin.rs) 落地 `reserve_skinned_batches` 按批次连续预留、并在 [src/rdg/ranges.rs](../../src/rdg/ranges.rs) 与 [src/rdg/schedule_cache.rs](../../src/rdg/schedule_cache.rs) 归一化子区间拓扑，160 NPC `compile_ms` P50 减半（3.21 → 1.60 ms）；随后完成全仓 375 个 `.rs` + 167 个 `.slang` + `build.rs` 的现况分模块架构审查，清除历史过期条文并将新定位的 P0/P1/P2 实存缺陷与改进路线更新至 [全模块设计审查与架构改进路线](design-review.md)。

### 2026-12-07 · 原生 RTX Mega Geometry 与三批引擎底层全面升级（Milestone 1 + Batch 1/2/3）

严格聚焦核心引擎改进（不重构实验场景），连续落地 8 个分阶段提交（`1a53cae`–`ba947fd`），实现**全仓 18/18 顶层生产模块严格无环 DAG（0 环 / 0 SCC）**、完整原生 Rust + Slang RTX Mega Geometry 以及覆盖 RDG / RHI / 渲染 / 物理 / 移动 / 动画 / 构建系统的三批底层重构：

| 提交 | 阶段 | 核心落地改动 |
| --- | --- | --- |
| `1a53cae` | **Milestone 1 · 原生 RTX Mega Geometry** | 完整支持 5 操作 `VK_NV_cluster_acceleration_structure`（Triangle CLAS、Template、Instantiate、Multi-CBLAS、`MOVE_OBJECTS`）+ `VK_NV_partitioned_acceleration_structure` PTLAS + 8 位 `cullMask` + `GEOMETRY_OPAQUE_BIT_NV` + 距离分级风时量化 |
| `f535685` | **Batch 1 · 核心 P0 正确性与生命周期** | 修复 `import` 动画引用双重重映射、64 位资产/代理 ID 命名空间碰撞、RLRP v3 `decode_dependency` SHA-256 与 `.clod` 路径、`World::rebase_regions` 原子回滚、`CAPSULE` 缓存失效与 `History::rebased`、`RenderScene::rebased` 光源/粒子平移、`Streamer::select` 满池排空与多页逐页 CRC32、后台切图独立 `SharedPagePool` 与取消令牌、异步 `import` 增量合并活体世界、3D 音频居中声像与声部回收、`ui/viewport` 平台隔离与原子截图落盘 |
| `c91a84a` | **Batch 2A · RDG 核心优化** | `AccessMask(u64)` 消除屏障 `Vec<Access>` 堆分配；新增 `Access::ComputeDisjointWrite` 与 `ImageSubresource`（mip/layer）屏障；16 槽 LRU 裁剪后不可变 `FrameTemplate` 缓存 + 零分配结构指纹与命中跳过 SPIR-V 校验 |
| `59384eb` | **Batch 2B · RHI 核心优化** | 专用宿主可见缓冲（含描述符堆）持久映射；`Recorder` 栈数组 push data + 管线/堆绑定去重 + 检查器报告开关；反射规范化 `PipelineKey` + 预热后异步落盘 `PipelineCache`；真正创建并使用专用 Async Compute / DMA Transfer 队列族与 QFOT；VMA 风格渐进分配器 + `VK_EXT_memory_priority` + 锁外驱动分配；池化 `StaticBlas` 与簇 AS Scratch + 静态 BLAS 宽限保留；补齐 `RhiBackend` 接口 |
| `0127539` | **Batch 2C · 渲染管线优化** | 材质分箱 `ComputeDisjointWrite` 并发写、`classify.slang` 工作组 `groupshared` 局部直方图、跳过空 bin 并保留 `Op::Counters`；着色前 VSM `ShadowMaskSlot` 仅调制直接太阳光 + 动态太阳方向 + 按需 `SkinnedJobs` 容量；Ping-Pong 双缓冲 TAA 历史（移除 `taa_store.comp`）；DLSS 直读图像色调映射（移除 `Op::ReadPixels`）；解除 `post_override` 不当门控；粒子发射器独立隔离、间接 `aliveCount` 派发与 16×16 瓦片 `groupshared` 降序 Reverse-Z 双调深度排序 |
| `5be190b` | **Batch 3A · 顶层零环解耦** | `WorldAssets`/`AssetRegistry`/`SharedAssets` 下沉 `src/scene/assets.rs` 彻底消除 `assets <-> scene` 环（0 SCC）；`sim -> scene` 类型化批提交/捕获/回滚收拢至 `scene::changes` 与 `World::is_clock_paused`，接入跨时钟 `SimResource` 写冲突校验并收紧 `world_with_hierarchy`；在 `src/engine/assembly.rs` 新增 `SceneModule`/`SceneModuleRegistry`/`SpringOwner` 并自动注册 `WORLD_QUERY`；修复副视图 `Readback` 不排空在途帧并透传真实 `ViewId`；L0 `SimulationConfig` 显式注入、错误聚合与统一 `config::streaming` |
| `90b5359` | **Batch 3B · 物理/移动/动画/渲染与构建系统** | 物理真实 Sutherland–Hodgman OBB 面裁剪、`accumulated_jt` 库仑锥摩擦夹紧、BVH `capsule_index` 与 `PhysicsBackend::depenetrate_sphere`；彻底解耦 `movement -> animation`（通过 `scene::keys::RAGDOLL_OWNER` 与 `RootMotionAdapter`），贯通 `MovementInput`/`FacingMode`/人群分离墙体回夹与动态盒多点 OBB 角冲量；动画独立布娃娃、拆分 `SkeletonRig`/`HumanoidSemantics`、泛化 `PhysicalChains`、升级 `UafPoseGraphSystem` 支持 glTF `Track`/动态角色/持久 `InertialState`/`SimLod`/并行求值；`PipelineModules` 接通全部 12 类 `RenderModuleKind`、去除 `EffectStage` 重叠、接入黑板消费并拆解 `Restir`；`build.rs` 精简至 809 行、外置 166 目标至 `shaders/manifest.toml`、移除 `config/citadel.json` 编译期耦合与沙盒越界拷贝、新增跨 profile 共享 `.spv` 缓存 |
| `ba947fd` | **RHI 簇分配稳态收口** | `rhi/prepare.rs` 按形态回收簇/PTLAS 分配（免疫 RDG 索引偏移）并放宽 4× 迟滞；`rhi/clusters.rs` 对隐式模板/实例化 CLAS 按 64v/64t 上界定容，消除动态视锥内平均顶点数变化引发的虚假驱动重分配（稳态 96 帧驱动分配由 10/10 降至仅 4/4 真实扩容步） |

- **全量验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量 CPU 单元测试与集成测试（lib 330 + bin 7 + 全部集成测试，0 失败）、RTX 5070 真 3 队列（`RENDER_LAB_GPU_QUEUES=3`）硬件 GPU 套件（`lib` 6/6、`cluster_lod` 5/5、`material_instances` 3/3、`render_pipeline` 9/9 + 2 项 Mega Geometry 专项测试全部通过）、Python `tools/` 单测（9/9）、顶层生产依赖环扫描（**0 环 / 0 SCC**）与全仓 Markdown 相对链接检查（**0 损坏**）全部通过。
- **RTX 5070 Citadel 160-NPC 实测收益（默认配置，96 稳态帧 P50）**：`gpu_span_ms` **27.72 → 22.51 ms（-18.8%）**，`wall_ms` **49.25 → 41.01 ms（-16.7%）**，`compile_ms` **2.30 → 1.28 ms（-44.2%）**，`record_ms` **0.75 → 0.39 ms（-47.7%）**，`resource_barriers` **2,050 → 320（-84.4%）**，`Reused CLAS` **7,428（7.6%）→ 79,511（~82%）**，三项阴影 CLAS GPU 耗时合计 **13.46 → 3.48 ms（-74.1%）**。完整明细见[Citadel 性能与复现](../citadel-benchmark.md)。

### 2026-12-07 · 冗余清理、结构拆分与桌面 UI 可读性/布局优化

- **冗余代码清理与结构优化**：移除未使用别名 `ENGINE_SPRING`/`ENGINE_TURNTABLE`（[platforms.rs](../../src/physics/platforms.rs)），提取 [accel.rs](../../src/render/accel.rs) 中重复 70 行的 `ensure_mesh_blas` 逻辑并统一 `render` 下全部着色器导入至 `spirv!` 宏，补齐 `post::prewarm` 漏预热的 `taa_debug.comp`/`motion_view.comp`；将 1,374 行的 [render/post.rs](../../src/render/post.rs) 拆分出 [render/post/tests.rs](../../src/render/post/tests.rs)（减至 708 行），将 1,059 行的 [sim/context.rs](../../src/sim/context.rs) 拆分出 [sim/undo.rs](../../src/sim/undo.rs)（各 ~535 行）。
- **桌面 UI 降频防闪烁与去拥挤重构**：抽离共享样式系统 [ui/theme.rs](../../src/ui/theme.rs) 与 EMA 平滑节流状态 [ui/state.rs](../../src/ui/state.rs)（顶栏与 HUD 350 ms / ~2.8 Hz 刷新，检查器 500 ms / 2 Hz 刷新且数值改用等宽字体 + 千分位，缓存命中改为 64 帧滚动百分比不再闪烁）；检查器新增 `❚❚ Freeze` / `▶ Live` 与 `↻` 单帧捕获按钮，Pass 详情卡改为按需点击展开/可关闭、资源列表默认显示前 80 项并支持一键展开；精简顶栏重复指标，将底部常驻快捷键条改为 `?` / `F1` 按需展开并支持 `/` 控制台 `↑`/`↓` 历史回溯；缓存 `scene_inspector.details()` 不再在 `Render::render()` 逐帧重算。
- **树叶光影闪烁治理**：移除 [mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) 中的阴影簇距离分级风动降频与 75 m 停风逻辑，并恢复 [mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) 世界空间阴影簇全精度 f32 顶点（`position_truncate_bits = 0`），彻底消除光栅树叶与滞后阴影 CLAS 穿插导致的周期性自阴影闪烁；在 [cluster_hit.slang](../../shaders/geometry/cluster_hit.slang) 减去每帧 TAA 亚像素抖动稳定 LOD 过渡阴影覆盖掩码；针对双面薄树叶（`sky < 0`）放宽 [restir_reproject.slang](../../shaders/lighting/restir/restir_reproject.slang)、[restir_types.slang](../../shaders/lighting/restir/restir_types.slang) 与 [restir_atrous.slang](../../shaders/lighting/restir/restir_atrous.slang) 的时域/空间滤波阈值。

### 2026-12-08 · 阴影簇预烘焙模板实例化与全链路 GPU 原子/ReBAR 优化

在不引入任何阴影风动降频或世界坐标截断的前提下，落地原生 `VK_NV_cluster_acceleration_structure` 阴影簇模板缓存与每帧实例化，并彻底消除集群裁剪/阴影预算链路的全局原子与 PCIe 显存瓶颈：

- **RDG/RHI 显式模板缓存与双池 CBLAS**：[rhi/clusters.rs](../../src/rhi/clusters.rs) 为显式 `TriangleClusterTemplates` 分配 4 B/槽位代次戳；[rhi/slot.rs](../../src/rhi/slot.rs) 在 `ResourceIdentity::ClusterCache` 哈希中纳入输出 `StorageKind` 以隔离三角 CLAS 缓存与模板缓存；[rdg/types.rs](../../src/rdg/types.rs)、[rdg.rs](../../src/rdg.rs) 与 [rdg/validate.rs](../../src/rdg/validate.rs) 扩展 `Op::BuildClusterBottom::extra_clusters` 及双子池 `RayAcceleration` 传播；[rhi/prepare.rs](../../src/rhi/prepare.rs) 将 ≥ 16 MiB 的 `as_scratch` 扩容改为 16 MiB 步进对齐。
- **阴影簇预烘焙模板 + 实例化快路径**：[gpu.rs](../../src/render/geometry/clusters/gpu.rs) 按稳定 `all_cluster_ids` 顺序为可变形原型分配模板基址，[mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) 与 [mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) 对首次命中的原型簇（含三角与体素 CLAS 页、兼容虚拟流送页）按需烘焙一次 3D 顶点全精度不透明模板（稳态帧 0 模板重建）；风动不透明簇跳过 8 路缓存探测与索引打包，直接通过 `INSTANTIATE_TRIANGLE_CLUSTER`（`fast_build: true`）以互不相交 `clusterIdOffset = count + instSlot` 写入 `metadata` 并由 `mega_scatter.comp`（0.008 ms）写回地址表，静态与过渡簇继续命中显式缓存池。
- **着色器姿态、工作组归约与 ReBAR 显存修复**：[mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) 按砖缓存 `worldPose` 并直接展开体素 8 角点、三角植物采用线性 `float3` 蒙皮并对计数/分配做 `groupshared` 归约；[brick_clas.slang](../../shaders/geometry/brick_clas.slang)、[cluster_cull.slang](../../shaders/geometry/cluster_cull.slang)、[shadow_cut_cost.slang](../../shaders/lighting/shadows/shadow_cut_cost.slang) 与 [stream_requests.slang](../../shaders/common/stream_requests.slang) 消除每线程全局原子争用；为 [mega.rs](../../src/render/geometry/clusters/gpu/mega.rs)、[gpu.rs](../../src/render/geometry/clusters/gpu.rs) 与 [templates.rs](../../src/render/accel/templates.rs) 的计数器、偏移与模板输入补全 `prefer_local_buffer`。
- **RTX 5070 实测与全量验证**：Citadel 160-NPC（全帧率风动，96 稳态帧）`gpu_span_ms` 由 **27.83 / 30.34 ms → 15.39 / 16.24 ms（-44.7% / -46.5%）**，`wall_ms` **45.30 → 35.03 ms**，阴影 CLAS 构建+实例化 **5.743 → 0.681 ms**、`Pose` **4.461 → 0.454 ms**、`Expand voxel` **2.765 → 0.008 ms**、`GPU cluster cull` **2.384 → 0.048 ms**、`Measure shadow cuts` **1.290 → 0.023 ms**（详见[Citadel 性能与复现](../citadel-benchmark.md)）。`cargo fmt --check`、`cargo clippy --release --locked --all-targets -- -D warnings`、全量 CPU 测试与 RTX 5070 真 3 队列 GPU 测试（`citadel`、`hardware_templates`、`vegetation`、`restir` 5/5、`cluster_lod` 5/5、`render_pipeline` 9/9）及视觉截帧验证全部通过。
- **代码精简与全仓文档同步**：收口 [mega.rs](../../src/render/geometry/clusters/gpu/mega.rs) 中模板与常规路径 ~100 行重复 `pose`/`finalize`/`build` 提交代码为统一 `TemplateStage`；清理 [brick_clas.slang](../../shaders/geometry/brick_clas.slang) 非 `ROOT_CUT` 死代码、[cluster_pose.slang](../../shaders/geometry/cluster_pose.slang) / [cluster_mesh.slang](../../shaders/geometry/cluster_mesh.slang) 废弃 `bool voxel` 分支（并统一植物线性 `float3` 蒙皮）及 [mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) 未使用入口参数；全仓核验保持 **0** 孤立 `.rs`/`.slang` 文件、**0** 处 `#[allow(dead_code)]`、**0** 顶层生产依赖环与 **0** 损坏文档链接，同步刷新 `design-review.md`、`render-graph.md`、`README.md`、`cluster-voxels.md`、`visibility-lighting.md` 与 `virtual-shadow-maps.md`。

### 2026-12-08 · 打通 `PipelineModules` 全部 12 槽真实生产接线

落地方案文档[模块化渲染架构设计](modular-rendering-architecture.md)的 Phase 1 核心接线，在 `src/experiments/*` 零改动前提下，将此前仅参与预热的 6 个槽位（`geometry`、`accel`、`environment`、`direct_lighting`、`global_illumination`、`denoiser`）全部接入生产 RDG 建图链路：

- **向后兼容的快照感知 Trait 扩展**：在 [accel/interface.rs](../../src/render/accel/interface.rs) 为 `RaySceneRequest` 增加 `combined_masked` 支持（覆盖 Mega Geometry 合并掩码路径）并在 `AccelAlgorithm` 增加默认方法 `resolve_traversal` / `build_ray_scene_for` / `build_material_hits_for`；在 [direct.rs](../../src/render/lighting/direct.rs)、[denoise.rs](../../src/render/lighting/denoise.rs)、[diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs) 与 [ibl.rs](../../src/render/lighting/ibl.rs) 增加 `stage_for` / `uses_shadow_rays_for` / `needs_motion` 默认方法；在 [stages.rs](../../src/render/lighting/stages.rs) 暴露 `AddLight::{inputs, output}`。
- **5 个光照与光追槽位真实驱动建图**：[restir.rs](../../src/render/lighting/restir.rs) 新增快照驱动的 `SceneRayAccel`、`SceneDirectLighting`、`SceneDenoiser`、`SceneDiffuseGi` 实现与 `standalone_surfaces_stage`（允许脱离 `Restir` / `LightStack` 独立插入 GI-1.2 或直接光算法），[restir/graph.rs](../../src/render/lighting/restir/graph.rs) 统一经 `accel` 槽构建 `occluders` 与 `material_hits`；[lighting.rs](../../src/render/lighting.rs) 在 `LightStack::open_modules` 填入全部 5 个默认槽位（含 `SceneLayerEnvironment`），通过 `LightStack::with_modules` 保留外部覆写，并由 `collect_module_stages` 统一收集槽位阶段、按需补齐或裁剪 `Signal::Surfaces`。
- **`geometry` 槽位与管线汇聚**：[composition.rs](../../src/render/pipeline/composition.rs) 将 `SceneRenderer` 几何前端封装为 `ComposedGeometry` 安装至 `modules.geometry`，按解析后的 `Traversal` 仅在软件光追路径准备 `software_surfaces`；[pipeline.rs](../../src/render/pipeline.rs) 与 [modules.rs](../../src/render/pipeline/modules.rs) 统一 `VisibilityRenderer` / `SceneRenderer` / `build_lit_surfaces_with_pipeline` 的模块执行、运动向量需求和默认合并。
- **多余代码清理与专项文档**：移除 [ibl.rs](../../src/render/lighting/ibl.rs) 重复的 `impl Producer for Ibl` 并统一改用 `spirv!` 宏（单测改为直接经 `PipelineModules::with_environment` 驱动 `BakedIblEnvironment`）；删除 [restir.rs](../../src/render/lighting/restir.rs) 5 个无调用方的单行封装、[lighting.rs](../../src/render/lighting.rs) 废弃的 `LightStack::layers`、[pipeline.rs](../../src/render/pipeline.rs) 无调用方的 `build_lit_surfaces`、[composition.rs](../../src/render/pipeline/composition.rs) 冗余的 `GeometryModules::modules_customized` / `RenderHooks::prepare_rays` / `prepare_core_ray_hints` 以及 `LightStack`/`SceneRenderer` 重复预热；合并 `transition.rs` 与 `experiments/composition.rs` 中重复的 `color_revision` 为 `lighting::default_color_revision`。新增专项文档[场景自定义渲染技术实现机制与接口现存问题](scene-custom-techniques.md)，系统记录当前自定义扩展路径与 10 项待解决接口问题。
- **验证**：新增单测 `all_six_newly_wired_slots_execute_in_standalone_and_production_light_stack`（验证独立 6 槽计数替身、无 `LightStack` 独立 GI-1.2 及生产 `LightStack` 默认装配与覆写）。`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量 CPU 测试（lib 331 + bin 11 + 集成 34，共 376/376，0 失败）、RTX 5070 真 3 队列硬件 GPU 回归测试（Citadel Mega Geometry 1/1、Composition 4/4、ReSTIR 5/5、Vegetation 1/1、`render::lighting` 13/13、`cluster_lod` 5/5、`render_pipeline` 9/9，共 38/38 全部通过）、顶层依赖扫描（0 环）与文档链接检查（0 损坏）全部通过。

### 2026-12-08 · 场景自定义架构 5 大核心痛点彻底收口（Phase 1 后续 + Phase 2 + Phase 3）

集中解决[场景自定义渲染技术实现机制与接口现存问题](scene-custom-techniques.md)中的前 5 项核心架构与接口问题，并清理全部遗留双轨/变体/冗余代码：

| 改进项 | 核心落地改动 | 涉及文件 |
| --- | --- | --- |
| **1 · 多贡献者几何模型** | `PipelineModules::geometry` 由单槽 `Option<Arc<dyn GeometryAlgorithm>>` 升级为多贡献者 `Vec<Arc<dyn GeometryContributor>>`（带 `priority`、`claims_instance` 冲突检测、`partition_instances` 与 `submit_contributors`），删除单体 `ComposedGeometry`、`Contributors::skinned_shadow_views`（改由 `pipeline.rs` 从 `modules.shadows` 自动汇总）与未使用 `scene_shaders` 字段 | [geometry/interface.rs](../../src/render/geometry/interface.rs) · [modules.rs](../../src/render/pipeline/modules.rs) · [composition.rs](../../src/render/pipeline/composition.rs) |
| **2 · 统一 `RenderFeatureRegistry` 与 5 项技术核心化** | 新增 [src/render/features.rs](../../src/render/features.rs) 与 `features/{cartoon,effects,vegetation}` 及声明式 `engine.vsm.skinned`（`SkinnedVsmSettings`）；`DefaultWorldLoader` 与 `SceneConfiguration` 统一调用 `RenderFeatureRegistry::builtin()`，自动聚合 `SnapshotRegistry::default()`，删除 `GeometryModules::from_world_core` 与 `experiments/cartoon/renderer.rs`，将 `src/experiments/{cartoon,effects,vegetation}` 瘦身为薄壳 | [features.rs](../../src/render/features.rs) · [features/cartoon.rs](../../src/render/features/cartoon.rs) · [features/effects.rs](../../src/render/features/effects.rs) · [features/vegetation.rs](../../src/render/features/vegetation.rs) · [shadows/skinned.rs](../../src/render/lighting/shadows/skinned.rs) · [transition.rs](../../src/engine/transition.rs) · [experiments/assembly.rs](../../src/experiments/assembly.rs) |
| **3 · 统一材质着色器光照 ABI v2** | 新增 [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) 固定 Binding `0..14`（`8..9` IBL、`10..11` Direct、`12` Indirect、`13` SceneLights、`14` ShadowMask）与 8 B Push `[materialBin, lightingFlags]` 及逐通道独立中性哑缓冲；材质解析 SPIR-V 目标由 **23 收敛至 12**（总目标 159、168 `.slang` 零孤立），删除 `mixed_material.slang`、`indirect_diffuse.slang`、`MaterialKernel::scene_lit` 与 `scene_consumes_shadow_mask` 全票否决降级，4 大场景统一走 Pre-shade `ShadowMaskSlot` | [lighting_abi.slang](../../shaders/materials/lighting_abi.slang) · [resolve.slang](../../shaders/materials/resolve.slang) · [manifest.toml](../../shaders/manifest.toml) · [material.rs](../../src/render/material.rs) · [shading.rs](../../src/render/material/shading.rs) |
| **4 · 多 Pre-shade 阴影掩码共存合并** | 新增 [shadow_mask_combine.slang](../../shaders/lighting/shadows/shadow_mask_combine.slang) 与 `combine_shadow_masks`（`dst = min(dst, src)`），解除 `ShadowMaskSlot` 单写者限制，允许 `RegionalVsm` 与 `SkinnedVsm` 在着色前共存合并 | [shadow_mask_combine.slang](../../shaders/lighting/shadows/shadow_mask_combine.slang) · [shadows/interface.rs](../../src/render/lighting/shadows/interface.rs) · [pipeline.rs](../../src/render/pipeline.rs) · [stages.rs](../../src/render/lighting/stages.rs) |
| **5 · 收口 `LightStack` / `Producer` 双轨并拆分 4 光追/GI 独立槽** | 彻底删除 `Producer` / `Layer` / `Registration` / `BUILTIN_LIGHT_REGISTRY` / `LIGHT_REGISTRY` 与 `SceneRenderer::lights`；新增一等组件 `engine.lighting.{accel,direct,denoiser,gi}`（100% 向后兼容 `lab.restir`），支持无 `lab.restir` 独立驱动 GI-1.2 与 6 层零重建热切（`ibl`/`restir`/`direct`/`denoiser`/`gi`/`accel`）；`RenderAlgorithm::prepare_feature` 统一懒初始化 | [lighting.rs](../../src/render/lighting.rs) · [restir.rs](../../src/render/lighting/restir.rs) · [ibl.rs](../../src/render/lighting/ibl.rs) · [accel/interface.rs](../../src/render/accel/interface.rs) · [direct.rs](../../src/render/lighting/direct.rs) · [denoise.rs](../../src/render/lighting/denoise.rs) · [diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs) |

- **验证**：新增 `core_default_loader_configures_all_five_core_features_and_multi_shadow_without_experiments` 并扩展 `all_six_newly_wired_slots_execute_in_standalone_and_production_light_stack`（覆盖无 `lab.restir` 独立 `engine.lighting.gi`、多阴影 `Combine directional shadow masks`、多贡献者排序与路由冲突拒收）。`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量默认 CPU 测试（lib 332 + bin 11 + 集成 34，共 **377/377**，0 失败）、RTX 5070 真 3 队列硬件 GPU 回归测试（Citadel Mega Geometry 1/1、Composition 4/4、ReSTIR 5/5、Vegetation 1/1、Cartoon 2/2、Effects 3/3、`render::lighting` 13/13、`cluster_lod` 5/5、`render_pipeline` 9/9、`material_instances` 3/3，共 **49/49** 全部通过（含 `engine::transition` 2/2 与 `experiments::assembly` 1/1 加载器切换回归））、顶层依赖环扫描（**18/18 模块 0 环 / 0 SCC**）、着色器孤立审计（**168 `.slang` / 159 SPIR-V / 0 孤立**）、`#[allow(dead_code)]` 扫描（**0 处**）与全仓 Markdown 相对链接检查（**0 损坏**）全部通过。

### 2026-12-08 · 扩展全引擎 7 类物理光源体系（点/球/聚光/矩形/圆形/管状面光源、平行光与半球天光）

将引擎光源系统由原有的 2 种（平行光、点光源）全面扩展为 **7 类物理光源**，贯通 ECS 序列化/校验、64 字节单缓存行 GPU 灯表、不透明/透明 PBR 解析面积分、Toon/植被着色、ReSTIR DI 与 GI-1.2 蒙特卡洛软影以及交互控制台命令：

- **ECS 数据与校验（[src/scene/light.rs](../../src/scene/light.rs)）**：扩展 `LightKind` 为 `Directional`、`Point { range, radius }`（`radius > 0` 为球形光源，`#[serde(default)]` 100% 兼容旧点光源 JSON）、`Spot { range, inner_cone_degrees, outer_cone_degrees, radius }`、`RectArea { width, height, range, two_sided }`、`DiskArea { radius, range, two_sided }`、`TubeArea { length, radius, range }` 与 `Hemisphere { ground_color }`；新增 `Light::{sphere, spot, rect_area, disk_area, tube_area, hemisphere, with_radius, with_two_sided, placed, aiming_axis, aiming_up}` 与完整参数校验。
- **64 字节 GPU 灯表与浮动原点保活（[src/render/lights.rs](../../src/render/lights.rs)）**：`GpuLight` 升级为单缓存行对齐的 `4 × float4`（64 B），`RenderLight::extract` 提取正交切线与地面辐射度，`SceneLights::rebased` 仅平移局部有限距离光源并保持 `Directional` / `Hemisphere` 无限远不变。
- **全管线 Slang 着色器支持（[scene_lights.slang](../../shaders/common/scene_lights.slang) · [pbr_impl.slang](../../shaders/materials/pbr_impl.slang) · [pbr_scene_impl.slang](../../shaders/materials/pbr_scene_impl.slang) · [toon_lights.slang](../../shaders/materials/toon_lights.slang) · [vegetation_material.slang](../../shaders/materials/vegetation_material.slang) · [restir_lights.slang](../../shaders/lighting/restir/restir_lights.slang) · [restir_visibility.slang](../../shaders/lighting/restir/restir_visibility.slang)）**：
  - 不透明与透明 PBR 解析路径实现 Arvo/Baum 地平线裁剪矩形精确漫反射、Frostbite 盘面积分、Picott 闭式线段积分、球形地平线包络与 Karis 代表点 GGX 能量守恒高光；
  - ReSTIR DI 与 GI-1.2 实现全 7 类光源的精确解析目标权重与分层蒙特卡洛软影光线追踪（矩形面、同心圆盘、管长+截面、球体立体角、聚光孔径与余弦加权半球遮蔽）。
- **交互控制台命令（[src/console/lights.rs](../../src/console/lights.rs)）**：新增 `light sphere/spot/rect/disk/tube/hemi` 生成命令与 `radius`/`two-sided` 编辑命令，`light aim` 支持全部有向光源，`light list` 完整展示各光源形态参数。
- **验证**：新增 3 项 CPU 单元测试（`all_light_kinds_validate_round_trip_and_preserve_legacy_point_json`、`gpu_light_layout_and_rebasing_cover_all_light_kinds`、`light_commands_spawn_edit_and_list_all_light_kinds`）与 1 项 RTX 5070 硬件 GPU 集成测试（`all_light_kinds_render_analytically_and_with_restir_ray_traced_shadows`）。`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量默认 CPU 测试（lib 335 + bin 11 + 集成 34，共 **380/380**）、RTX 5070 真 3 队列硬件 GPU 回归测试（`render_pipeline` 10/10、`experiments::restir` 5/5、`render::lighting` 13/13、`experiments::composition` 4/4、`experiments::vegetation` 1/1、Citadel Mega Geometry 1/1，共 **34/34**）、依赖环（0 环）、着色器孤立（0 孤立）与文档链接检查（0 损坏）全部通过。

### 2026-12-08 · 光照、运动向量、硬件 Cubemap IBL、NVIDIA RTXDI ReSTIR DI + SVGF 2.0、统一 `RayScene`、全引擎 48 B `BonePose` 骨骼统一与 `solstice` 演示场景（Stage 0–7）

系统完成光照、时域重建、环境照明、直接光重采样与降噪、光追属性/绑定表、UE5 风格 Nanite 植被骨骼与普通预蒙皮骨骼 ABI 统一的全链路重构（GI-1.2 核心算法 100% 保持不变），并从零构建全新综合演示场景 `solstice` 与清理死代码：

| 提交 | 阶段 | 核心落地改动 |
| --- | --- | --- |
| `50ec8cb` | **Stage 0 · P0 正确性修复** | 修复哑缓冲字节大小、Mistwood 太阳丢失、Citadel 双重阴影、`resolve.slang` GI 误抑制、GI 时钟步进、`OnceLock` 初始化、着色器预热、`PassthroughDenoiser`、`max_scale`、SVGF 萤火虫夹紧、NGX 逐视图句柄与 `-jitter` 及 `ibl_hot_switch` 单调性 |
| `5ae0d13` | **Stage 1 · 运动向量与时域重建** | RDG/RHI 新增 `Rgba16Float` 与 `R8Unorm`；FP16 HDR DLSS + `pInBiasCurrentColorMask`；8-bit 响应掩码（半透明/粒子/SSR）；水面微元有效性；Catmull-Rom + Karis-YCoCg TAA；纯位置轻量解码 `surfaceTrianglePositionsWithPalette`；浮动原点平移与 GI-1.2 探针偏移修复；抖动对齐 `outline_image` |
| `8f53d88` | **Stage 2 · 硬件 Cubemap IBL 与零硬编码光源** | 硬件 128×128×6×7 mip `TextureCube<float4>` + L2 球谐 + `VK_EXT_descriptor_heap` 嵌入式采样器 + 多 mip/layer `Op::WritePixels`；Fdez-Agüera 2019 多散射补偿 + Heitz 2014 Smith-GGX；`Source::{Studio, Sky}` 程序 Rayleigh+Mie 天空与外部 `.hdr`；彻底消除 GI+IBL 漫反射重复叠加与全管线硬编码回退灯 |
| `c6dd6e0` | **Stage 3 · NVIDIA RTXDI ReSTIR DI + SVGF 2.0** | 抽离独立数学模块 [restir/math.rs](../../src/render/lighting/restir/math.rs) 与 [restir_math.slang](../../shaders/lighting/restir/restir_math.slang)；落地 Vose $O(N)$ Alias Table、32 B `DiReservoir`、16 B Thin-GBuffer `SurfaceMaterial`、可见性校验时域持久化与 Pairwise MIS（[restir_rtxdi.slang](../../shaders/lighting/restir/restir_rtxdi.slang)）；升级 SVGF 2.0 双波瓣（漫反射 + 高光）FP16 5 步 `[1, 2, 4, 8, 16]` À-trous 降噪 |
| `926a458` | **Stage 4 · 统一 `RayScene` 属性与绑定表** | 新增 16 B `RayInstanceAttr` 统一属性编码（[attributes.rs](../../src/render/accel/attributes.rs) · [ray_attributes.slang](../../shaders/lighting/accel/ray_attributes.slang)）与共享绑定表/宏（[ray_bindings.slang](../../shaders/lighting/accel/ray_bindings.slang)、`RAY_TLAS_PUSH_OFFSET(N)`、`NativeScene::ray_bindings`）；严格保持 GI-1.2 核心算法零改动 |
| `6bf67fa` | **Stage 5 · UE5 风格 48 B `BonePose` Nanite 植被骨骼** | 落地按物种去重的 32 相位循环风动骨骼银行（[plants.slang](../../shaders/geometry/plants.slang) · [clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs)，树干与树冠同骨架自动去重，显存降至 $O(\text{species})$）与每视图零拷贝双缓冲历史；彻底删除 `WIND_DEFORM`、`WIND=3u`、`plants_previous.comp` 与 `cluster_plant.mesh`；落地每簇引用骨骼紧致位移边界（[bvh.rs](../../src/render/geometry/clusters/bvh.rs)）修复 `SKELETAL_POSE` 包围球坍缩并启用木质枝干 `skin_attributes` 接缝锁定 |
| `f975c59` | **Stage 5B · 普通预蒙皮骨骼 ABI 统一** | 将普通预蒙皮（[skin.rs](../../src/render/geometry/skin.rs) · [skin.slang](../../shaders/geometry/skin.slang) · [geometry.rs](../../src/render/geometry.rs)）统一至同一 48 B `BonePose`（`float3x4`）ABI（全引擎普通蒙皮 / 簇角色骨骼 / 植被风动银行三路零分叉），删除废弃 `gpu_poses`/`plan_gpu`/`add_gpu` 与未使用 `SurfaceGeometry::instance_id` |
| `74d79eb` | **Stage 6 · 从零构建 `solstice`（至日柱廊中庭）** | 新增 [solstice.rs](../../src/experiments/solstice.rs) 预设（`--experiment solstice`），纯以解耦 `engine.lighting.{direct,gi,denoiser,accel}` + `lab.ibl` + `lab.vegetation` + `engine.post_mode: "taa"` 装配，同屏实测全部 7 类物理光源（17 盏）、程序天空硬件 Cubemap IBL、NVIDIA RTXDI ReSTIR DI + SVGF 2.0、GI-1.2 陶土/钴蓝多反弹色溢、48 B `BonePose` 骨骼风动林木/灌草与 GPU 萤火粒子（经 RTX 5070 实机截帧目检与曝光调校） |
| Stage 7 | **清理、文档同步与全量回归** | 清除 [cluster_scene.slang](../../shaders/geometry/cluster_scene.slang) 残留死函数 `clusterActorSkinnedPosition` / `actorSphere`；在 [experiment-catalog.md](../experiment-catalog.md) 登记 `solstice` 并同步 [scenes/README.md](../scenes/README.md)、[visibility-lighting.md](../algorithms/visibility-lighting.md)、[cluster-voxels.md](../algorithms/cluster-voxels.md) 与 [unified-geometry.md](unified-geometry.md) |

- **全量验证**：`cargo fmt --all -- --check`、`cargo clippy --release --locked --all-targets -- -D warnings`（0 警告）、全量默认 CPU 测试（`lib` 344 + `bin` 11 + 集成 34，共 **389/389**，含 `published_experiments_are_unique_and_documented` 预设目录一致性检验，0 失败）、RTX 5070 真 3 队列（`RENDER_LAB_GPU_QUEUES=3`）硬件 GPU 回归测试（`solstice` 1/1、`experiments::restir` 5/5、`render::lighting` 13/13、`vegetation` 1/1、`cartoon` 2/2、`composition` 4/4、`skin` 1/1、`clusters` 4/4、Citadel Mega Geometry 1/1、`post` 2/2、`particles` 2/2、`effects` 3/3、`render_pipeline` 10/10、`cluster_lod` 5/5、`material_instances` 3/3，共 **57/57** 全部通过）、顶层依赖环扫描（**18/18 顶层模块 0 环 / 0 SCC**）、着色器孤立审计（**172 `.slang` / 158 SPIR-V / 0 孤立**）、`#[allow(dead_code)]` 扫描（**0 处**）与全仓 Markdown 相对链接检查（**0 损坏**）全部通过。

### 2026-12-08 · 标准 NVIDIA RTXDI 2-ray 初始可见性丢弃、Boiling Filter 与 SVGF 2.0 抗频闪修复

彻底修复多光源与遮挡边界下的 ReSTIR DI / SVGF 频闪与沸腾问题，落地完整标准 NVIDIA RTXDI 2-ray 架构并清除残留死代码：

- **标准 RTXDI 2-ray 管线（全 4 种光追后端通用）**：将直接光拆分为 Pass 1 初始 RIS（[restir_initial.slang](../../shaders/lighting/restir/restir_initial.slang)，`M = 1`）→ Pass 2 **第 1 条初始可见性射线**（`-DINITIAL_VISIBILITY` 复用统一 `RAY_SHADOW_*` 绑定，覆盖 `mega_initial_vis.rgen` / `proxy_initial_vis.rgen` / `inline_initial_vis.comp` / `restir_initial_vis.comp`，在时空复用前立即丢弃墙后被遮挡候选并保留 `M = 1`）→ Pass 3 时域复用 + 8×8 工作组 **Boiling Filter**（[restir_temporal.slang](../../shaders/lighting/restir/restir_temporal.slang)）→ Pass 4 自适应 Pairwise MIS 空间复用（[restir_spatial.slang](../../shaders/lighting/restir/restir_spatial.slang)，新像素 5 邻域/16 px、稳态 3 邻域/10 px，标记 `RTXDI_RESERVOIR_FROM_CANONICAL`）→ Pass 5 **第 2 条最终着色射线**（[restir_shadow_eval.slang](../../shaders/lighting/restir/restir_shadow_eval.slang)，区分邻居越界遮挡 `-1.0` 与自身动态遮挡 `-2.0`）。
- **切断空间回灌与空壳 `M` 压暗缺陷**：[graph.rs](../../src/render/lighting/restir/graph.rs) 改为将**空间前时域水库 `temporal`** 传入 [restir_commit.slang](../../shaders/lighting/restir/restir_commit.slang) 写入历史，仅当自身 `R_temp` 被动态遮挡（`moments.w < -1.5`）时完整重置 `rtxdiEmptyReservoir()`（同步归零 `M = 0`，消除 21× 黑闪）。
- **SVGF 2.0 抗频闪修复**：[restir_temporal_filter.slang](../../shaders/lighting/restir/restir_temporal_filter.slang) 移除用 1-spp 裸噪声 3×3 框硬砍慢历史的缺陷，改为 3×3 几何感知保色 **Firefly 抑制** + 快/慢矩 **Anti-Lag**；[restir_atrous.slang](../../shaders/lighting/restir/restir_atrous.slang) 放宽光滑表面高光方差核，补齐 [restir.rs](../../src/render/lighting/restir.rs) 5 个新着色器预热；清除 [restir_types.slang](../../shaders/lighting/restir/restir_types.slang) 废弃 `struct Previous` 与 `measure()` 并抽离 [ray_scene.rs](../../src/render/lighting/restir/ray_scene.rs) 共享 `dispatch_ray_pass`。
- **验证**：新增 `declares_the_history_and_shader_dependencies` 完整 2-ray DAG 校验（验证 `commit` 依赖空间前 `temporal`）以及 `temporal_reuse_and_filter_approach_the_all_lights_reference` / `solstice` 稳态帧间防闪烁实机断言；全量静态审计（18/18 顶层 0 环、173 `.slang` / 163 SPIR-V / 0 孤立、0 处 `#[allow(dead_code)]`、0 损坏文档链接）、`cargo fmt`、`clippy -D warnings`、全量 CPU 测试（**389/389**）与 RTX 5070 真 3 队列硬件 GPU 测试（**57/57**）全部通过。
