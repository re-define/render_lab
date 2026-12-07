# 全引擎分模块设计审查与架构改进路线（2026-12-08 现况更新）

本文最初基于 `dcb740f` 的全仓静态度量和逐模块深审编写；2026-12-07 至 2026-12-08 随后完成了**原生 RTX Mega Geometry（Milestone 1）、Batch 1 / Batch 2 / Batch 3 全部引擎核心改进，以及树叶闪烁治理与阴影簇预烘焙模板实例化**（提交 `1a53cae`–`4f71725` 及后续精简），下方第 0 节已刷新为最新实测基线，并新增“已闭环改进摘要”标注已解决的项。历史闭环记录见[引擎重构进度](refactor-progress.md)，多几何统一机制见[多几何统一管线](unified-geometry.md)，Citadel 实测前后对比见[Citadel 性能与复现](../citadel-benchmark.md)。

---

## 0. 代码库定量全景与依赖结构

| 维度 | 2026-12-08 最新基线（含预烘焙模板与代码精简） | 较 `dcb740f` 变化与关键观察 |
| --- | --- | --- |
| 代码规模 | **384** 个 `.rs` 文件 / **134,536** 总行 + **168** 个 `.slang` 文件（**169** 个 `shaders/manifest.toml` 目标）+ **809** 行 `build.rs` | `build.rs` 由 1,416 行压降至 **809 行（-43%）**，着色器清单全部外置至 `shaders/manifest.toml` 并生成类型化 `OUT_DIR/shaders.rs` 与跨 profile 内容寻址缓存；全仓 `src/` 保持 **0** 孤立 `.rs`/`.slang` 文件、**0** 处 `#[allow(dead_code)]` |
| 顶层模块强连通分量（SCC） | **0 组环、0 个非平凡 SCC**（全部 18/18 顶层模块严格无环 DAG！） | 消除全仓唯一顶层环 `assets <-> scene`（`WorldAssets` 归 `scene::assets`）；彻底解除 `movement -> animation` 横向耦合（`movement -> [config, physics, scene, sim]`）；`config` 与 `rdg` 保持零上行依赖 |
| `experiments/` 内部环 | 4 组实验场景环（`assembly <-> {citadel, highlands, mistwood, windward}`） | 核心引擎已在 `src/engine/assembly.rs` 提供 `SceneModule` / `SceneModuleRegistry` 与显式 `SpringOwner`（本轮严格不重构实验场景目录，实验侧可后续平滑迁移） |
| GPU 管线与加速结构能力 | 原生 5 操作 `VK_NV_cluster_acceleration_structure`（含显式 `TriangleClusterTemplates` 阴影模板缓存、每帧 `INSTANTIATE_TRIANGLE_CLUSTER` 与双池 `BuildClusterBottom::extra_clusters`）+ `VK_NV_partitioned_acceleration_structure` PTLAS + 真 3 队列族（Graphics/Async Compute/DMA Transfer） | Citadel 160 NPC 在 **100% 全帧率风动与零坐标截断**下 `gpu_span_ms` 27.83 / 30.34 → **15.39 / 16.24 ms（-44.7% / -46.5%，稳态 P95 < 16.67 ms）**，`resource_barriers` 2,050 → **320（-84.4%）**，`compile_ms` 2.30 → **1.28 ms（-44.2%）**，`record_ms` 0.75 → **0.39 ms（-47.7%）** |

## 已闭环改进摘要（2026-12-07 ~ 2026-12-08）

| 批次 | 提交 | 本轮已解决的核心架构与性能问题 |
| --- | --- | --- |
| **Milestone 1 · 原生 RTX Mega Geometry** | `1a53cae` · `ba947fd` | 补齐 5 操作 `VK_NV_cluster_acceleration_structure`（模板、实例化、Multi-CBLAS、`MOVE_OBJECTS`）+ `VK_NV_partitioned_acceleration_structure` PTLAS + 8 位 `cullMask` + `GEOMETRY_OPAQUE_BIT_NV`；RHI 按形态回收簇/PTLAS 分配并对隐式 CLAS 按 64v/64t 定容消除虚假驱动重分配（早期距离分级风时量化已于 2026-12-08 被零降频预烘焙模板实例化替代） |
| **Batch 1 · 核心正确性与生命周期（P0）** | `f535685` | 修复 `import` 动画引用双重重映射、`publication` 与 `ASSET_TEXTURE_BASE` 64 位 ID 命名空间碰撞、RLRP v3 `decode_dependency` SHA-256 校验与 `.clod` 路径、`World::rebase_regions` 原子回滚、`CAPSULE` 碰撞缓存失效与 `History::rebased`、`RenderScene::rebased` 点光源/粒子原点平移、`Streamer::select` 满池回包排空与多页逐页 CRC32、`PooledPage::drop` 防锁中毒、后台切图独立 `SharedPagePool` 与取消令牌、异步 `import` 增量合并进活体世界、3D 音频居中平移与后端声部回收、`ui/viewport.rs` 条件编译与 `dyn ViewportSurface`、录制 `create_dir_all` 与原子截图落盘 |
| **Batch 2A · RDG 核心优化** | `c91a84a` | `Barrier::from` 改为 `Copy` 的 `AccessMask(u64)`；新增 `Access::ComputeDisjointWrite` 与 `ImageSubresource`（mip/layer）屏障；16 槽 LRU 裁剪后不可变 `FrameTemplate` 缓存 + 零分配结构指纹（剔除易变 AS 计数）与命中跳过 SPIR-V 校验 |
| **Batch 2B · RHI 核心优化** | `59384eb` | 专用宿主可见缓冲（含描述符堆）启用持久映射消除逐帧 `vkMapMemory`/`vkUnmapMemory`；`Recorder` 栈数组 push data + 管线/堆去重 + 检查器报告开关门控；`PipelineKey` 按反射签名规范化与预热后异步落盘 `PipelineCache`；真正创建并使用专用 Async Compute / DMA Transfer 硬件队列族与 QFOT；VMA 风格渐进块增长 + `prefers_dedicated_allocation` + `VK_EXT_memory_priority` + 锁外驱动分配；池化 `StaticBlas` 与簇 AS Scratch + 静态 BLAS 宽限保留；补齐 `RhiBackend` 接口 |
| **Batch 2C · 渲染管线性能优化** | `0127539` | 材质分箱切至 `Access::ComputeDisjointWrite` 并发写、`classify.slang` 工作组 `groupshared` 局部直方图归约、跳过零使用 bin 并保留 `Op::Counters`；VSM 迁至着色前输出 `ShadowMaskSlot` 仅调制直接太阳光、支持动态太阳方向与按需 `SkinnedJobs` 容量；TAA 改为 Ping-Pong 双历史消除 `taa_store.comp`；DLSS 接入直读 `Texture2D<float4>` 的 `tone_map_image.comp` 消除 `Op::ReadPixels`；解除 `post_override` 不当门控；GPU 粒子按发射器独立隔离、间接 `aliveCount` 派发与 16×16 瓦片 `groupshared` 降序 Reverse-Z 双调深度排序 |
| **Batch 3A · 模块解耦与 L0/L1/L3 边界** | `5be190b` | 将 `WorldAssets`/`AssetRegistry`/`SharedAssets` 迁至 `src/scene/assets.rs` 彻底消除全仓唯一顶层环 `assets <-> scene`（0 SCC）；`sim -> scene` 类型化批提交/捕获/回滚收拢至 `scene::changes` 与 `World::is_clock_paused`，接入跨时钟 `SimResource` 写冲突校验并收紧 `world_with_hierarchy`；在 `src/engine/assembly.rs` 引入 `SceneModule`/`SceneModuleRegistry`/`SpringOwner` 并始终为含碰撞体世界注册 `WORLD_QUERY`；修复副视图 `Readback` 不排空交换链在途帧并透传真实 `ViewId`；补齐 L0 `SimulationConfig` 显式注入、错误聚合、统一 `config::streaming` 并将 L0→L2 测试迁至 `tests/simulation_config.rs` |
| **Batch 3B · 物理/移动/动画/渲染模块化与构建系统** | `90b5359` | 物理补齐真实 Sutherland–Hodgman OBB 面裁剪、累计切向摩擦 `accumulated_jt` 库仑锥夹紧、BVH `capsule_index` 与全几何 `PhysicsBackend::depenetrate_sphere`；通过 `scene::keys::RAGDOLL_OWNER` 与 `RootMotionAdapter` 彻底解耦 `movement -> animation`，贯通 `MovementInput`、`FacingMode`、人群分离墙体回夹与动态 `BoxCollider` 多点 OBB 角冲量碰撞；动画支持脱离 `PLAYER` 的独立布娃娃、拆分 `SkeletonRig`/`HumanoidSemantics`、泛化 `PhysicalChains`、升级 `UafPoseGraphSystem` 支持真实 glTF `Track`、动态角色缓存、持久 `InertialState`、`SimLod` 与并行求值；`PipelineModules` 接通全部 12 类 `RenderModuleKind`、消除 `EffectStage` 重叠、接入黑板消费、拆解 `Restir` 为可组合阶段；`build.rs` 抽出全部目标至 `shaders/manifest.toml`、移除 `config/citadel.json` 编译期耦合与 Cargo 沙盒越界 DLL 拷贝、增加跨 profile 共享 `.spv` 缓存 |
| **2026-12-08 · 树叶闪烁治理、阴影簇预烘焙模板与精简** | `d414a02` · `4f71725` | 彻底移除阴影簇风动降频与世界坐标 8 位截断（恢复全精度 f32 同步风动）、修正 LOD 过渡 TAA 抖动并放宽双面薄树叶 ReSTIR/SVGF 滤波阈值；为 RDG/RHI 新增显式持久化 `TriangleClusterTemplates` 代次戳缓存与双池 `Op::BuildClusterBottom::extra_clusters` 及大尺寸 `as_scratch` 16 MiB 步进扩容；将风动不透明阴影簇（含三角与体素页）切至每帧 `INSTANTIATE_TRIANGLE_CLUSTER` + `mega_scatter.comp`；在裁剪/体素展开/阴影预算/姿态着色器落地 `groupshared` 归约、单调早退与 `prefer_local_buffer` ReBAR 修复（Citadel 160 NPC `gpu_span_ms` 27.83 → **15.39 ms**）；收口 `mega.rs` 双分支重复与 4 份着色器死代码并同步全仓文档 |

> 下文保留原始分模块逐项审查记录作为架构上下文与剩余长期治理（如大文件继续拆分、Slang `module`/`import` 迁移、实验侧向 `SceneModuleRegistry` 迁徙、多光源分簇网格与流式音频解码）的参考基线。

---

## 全局改进优先级总览（原始 `dcb740f` 审查基线）

| 优先级 | 核心主题 | 涉及模块 |
| --- | --- | --- |
| **P0 · 正确性与数据安全** | 修复 `import` 动画引用双重重映射损坏、`publication` 无键代理与 `ASSET_TEXTURE_BASE` 64 位 ID 命名空间碰撞、RLRP v3 `decode_dependency` 漏校验与 `.clod` 路径缺陷、`World::rebase_regions`/`RenderScene::rebased`/`History::rebased` 原子性与漏平移、`CAPSULE` 碰撞缓存失效遗漏、流送池满时 `results` 通道卡死与多页无 CRC32、后台切图共享活体 `cluster_pager` 竞态及 `cancel()` 主线程阻塞、异步 `import` 覆盖活体世界、居中 3D 音频永不平移与后端声部表泄漏 | `import` · `scene` · `assets` · `physics` · `streaming` · `engine` · `console` · `audio` · `render::scene` |
| **P0 · 核心帧性能瓶颈** | 治理 Citadel GPU/CPU 两大主热点：（1）风动/蒙皮 CLAS 缓存连续时间击穿（89.3% 失效，13.46 ms）与 131K 原子溢出扫描；（2）160 NPC × 6 = ~960 个动态 `Mesh BLAS` 造成的 ~1,920 条 RDG 屏障与构图开销；RDG 改用 `AccessMask(u64)` + BLAS 组屏障 + 缓存裁剪后不可变模板（跳过命中深拷贝与重跑 SPIR-V 校验）；修复 VSM 着色后乘暗失真、材质分箱 `ComputeReadWrite` 假串行与 `classify.slang` 逐像素全局原子热点；消除 RHI `Heap::flush` 逐帧 `vkMapMemory`/`vkUnmapMemory`、`Recorder::bind_program` 重复绑定/堆分配与 `retire.rs` 逐帧调试字符串格式化 | `render::geometry::clusters` · `render::accel` · `render::lighting` · `render::material` · `rdg` · `rhi` |
| **P0 · 架构边界与可组合性** | 打破 `assets <-> scene` 唯一顶层环；收拢 `sim/context.rs` 对 `Entities` 内部的穿透修改；将 `PipelineModules` 补全至真正统一的可插拔架构并拆解巨型 `Restir` 生产者；补齐核心 `UafPoseGraphSystem` 真实片段/骨架/并行求值；将 `SceneModuleRegistry` 提升至 `engine` 以打破 `experiments/assembly` 双向环；为 `ui/viewport.rs` 补齐跨平台条件编译与 `dyn ViewportSurface`；去除 `build.rs` 764 行手工矩阵与 `config/citadel.json` 编译期耦合 | `assets` · `scene` · `sim` · `render::pipeline` · `animation` · `engine` · `experiments` · `ui` · `build.rs` |
| **P1 · 扩展性、硬件利用与保真度** | RHI 启用真实 `dedicated_compute` / `dedicated_transfer` 硬件队列族与 QFOT、补齐 VMA 级渐进块增长/`prefers_dedicated_allocation`/优先级提示与静态/簇 AS Scratch 池化、规范 `PipelineKey` 与增量落盘 `PipelineCache`；RDG 支持不相交并发写标注与图像子资源（mip/layer）屏障；物理动态盒-世界 OBB 碰撞、累计切向摩擦/Sutherland–Hodgman 裁剪、合并重复 `CollisionWorld` 发布器；`render::scene` 增量簇/蒙皮自由槽与增量提取；粒子独立发射器隔离与深度排序；`DiskIoService` 与 `regions/io` 可取消/可关闭改造；统一 `config/streaming.json` 与显式依赖注入 `SimulationConfig` | `rhi` · `rdg` · `physics` · `movement` · `render::*` · `streaming` · `scene::regions` · `config` |
| **P2 · 模块拆分、工具链与工程质量** | 拆分超 900 行单体文件（`regions.rs`、`prepare.rs`、`device.rs`、`clusters/gpu.rs`、`sim/context.rs`、`console.rs`、`ui.rs` 等）；`build.rs` 外部化清单 + 类型化着色器代码生成 + 共享跨 profile 缓存 + 迁移 Slang `module`/`import` 替代 309 处 `#include`；将植被材质、河流水面、卡通描边与 RVO 人群转向从 `experiments/` 扶正至核心层；完善 `RhiBackend`/`PhysicsBackend`/`AssetImporter` 接口覆盖度；改进控制台命令表/历史滚动与录制无阻塞退出 | 全仓各层 |

---

## 1. L0 基础层：`config`

- **现状优势**：`#[serde(deny_unknown_fields)]` 与显式范围/有限性校验严格（[src/config.rs](../../src/config.rs)、[src/config/regions.rs](../../src/config/regions.rs)、[src/config/simulation.rs](../../src/config/simulation.rs)），内置 `include_str!` 兜底保证离线/无外部目录可启动，`RENDER_LAB_CONFIG_DIR` 支持外部覆盖。
- **当前设计问题**：
  1. **P0 · 全局服务定位器与多线程覆写断层**：[src/config/simulation.rs](../../src/config/simulation.rs) 将 `PHYSICS`/`MOVEMENT`/`ANIMATION` 设为全局 `LazyLock` 并以 `thread_local! OVERRIDE` 实现 `with_simulation_config`，仅影响调用线程；Rayon 工作线程或后台线程在模拟循环内读取时静默回退全局值。
  2. **P1 · `config/streaming.json` 双重归属与静默错延**：`config/streaming.json` 同时在 [src/config/regions.rs](../../src/config/regions.rs) 与 [src/streaming/settings.rs](../../src/streaming/settings.rs) 被嵌入解析（且前者关闭了 `deny_unknown_fields`）；`Rhi::standby_submissions` 与 `SharedLimits` 未校验；`config::simulation::validate()` 链式 `.or()` 吞掉后续模块错误；`config::module()` 采用目录级截断而非文件级回退，且 `config::rhi()`/`Regions::load()` 每次同步读盘无缓存。
  3. **P2 · L0 测试反向依赖 L2**：[src/config/simulation.rs](../../src/config/simulation.rs) 的单元测试直接引入 `crate::animation`/`movement`/`physics` 并派生子进程。
- **改进方向**：为 `SimulationConfig` 提供 `load_from_dir`/`embedded`/`Default` 并显式注入 `World` 与系统构造；在 L0 建立单一 `config::streaming` 归属并聚合返回全部校验错误；将 L2 集成断言移出 L0 模块测试。

---

## 2. L1 模拟调度层：`sim`

- **现状优势**：[src/sim/plan.rs](../../src/sim/plan.rs) 基于声明读写与实体集合重叠自动生成确定性并行计划；[src/sim/context.rs](../../src/sim/context.rs) 具备可复用零分配子步 `UndoArena` 与批量类型化写合并。
- **当前设计问题**：
  1. **P0 · `sim/context.rs` 严重穿透 `scene::Entities` 内部与分区耦合**：`UndoTypedBatch::restore`、`TypedBatch::apply_timed` 与 `Undo::RawComponent::restore` 直接操作 `world.entities.rows`、`pool`、`clear_raw_owners()`、`sync_signature()` 与 `mark_dirty()`，多处重复维护 `World::set_typed_if_present` 的不变量；[src/sim.rs](../../src/sim.rs) 的 `Schedule::tick` 直接读取 `world.partition.waiting` 与 `contact_clocks`，将流送分区耦合进了通用时钟循环（且 `src/lib.rs` 仍误标为 L0）。
  2. **P1 · 跨时钟写冲突校验未接入且 `TransformBindings` 存在越权口**：`Schedule::validate_cross_clock_writes` 全仓零调用，且忽略 `World`/`LocalTransform`/`LocalTransformsById`/`Mesh` 冲突；`Schedule::shared_service<T>` 完全脱离 `SystemAccess` 冲突分析；[src/sim/transforms.rs](../../src/sim/transforms.rs) 的 `world_with_hierarchy` 对仅声明 `LocalTransformsById` 的系统直接暴露完整 `&World`；`Schedule::finish_tick` 在 `dispatch_due` 返回 `Err` 时仍推进 `world.time_seconds`；`run_substep` 计时相减未用 `saturating_sub`。
  3. **P2 · 热路径线性扫描与超大文件**：`SystemAccess::require` 每次组件访问线性扫描切片；`Segment::group` 每次绑定变更都预构造 `format!` 冲突说明字符串；`Change::Whole` 回滚整份克隆 `World`；[src/sim.rs](../../src/sim.rs)（1,015 行）与 [src/sim/context.rs](../../src/sim/context.rs)（1,168 行）职责过重。
- **改进方向**：把类型化提交/捕获/回滚封装回 `scene::Entities`/`World`，以 `World::is_clock_paused(name)` 替代直接读 `partition.waiting`；将扩展后的跨时钟写冲突校验接入 `Schedule::validate()`；收紧 `world_with_hierarchy` 权限，冲突说明改为按需延迟格式化，并将 `sim/context.rs` 拆分为 `context.rs`、`commit.rs`、`undo.rs`。

---

## 3. L1 资产与导入层：`assets` 与 `import`

### 3.1 `assets`
- **现状优势**：`SharedAssets<K, T>`（[src/assets.rs](../../src/assets.rs)）弱引用去重并按单键串行构建；`AssetRegistry<K, T>`（[src/assets/registry.rs](../../src/assets/registry.rs)）提供带代数句柄与内容寻址的 `WorldAssets` 6 池。
- **当前设计问题**：
  1. **P0 · 全仓唯一顶层依赖环 `assets <-> scene` & L4 内容混入**：[src/assets/registry.rs](../../src/assets/registry.rs) 引入 `scene` 的 8 个载荷类型，[src/assets.rs](../../src/assets.rs) / [src/assets/primitives.rs](../../src/assets/primitives.rs) 直接操作 `World`/`Entity`；[src/assets/library.rs](../../src/assets/library.rs) 硬编码 `SILVER_WOLF`/`DRAGON` 路径，[src/assets/foliage/](../../src/assets/foliage/)（966 行）将 L4 植物品种和着色器 UV 约定放在 L1（且 `exposure::bake` 在退化网格上存在除零 OOB panic、`foliage::rig` 存在未检查下标）。
  2. **P1 · ID 位命名空间与 `scene` 耦合、手动引用计数与查找开销**：`AssetRegistry` 硬编码 `ASSET_TEXTURE_BASE..ASSET_CLUSTER_BASE` 掩码（且与 `scene/regions/publication.rs` 发生碰撞）；代数截断为 24 位耗尽后槽位永久泄漏；`leases: usize` 无 RAII 守卫；`by_key: BTreeMap<[u8; 32], ...>` 重复存 32 字节摘要并用红黑树查找；`spawn_image_texture` 依赖传递性 `gltf` 特性启用 PNG/JPEG（`Cargo.toml` 仅显式开启 `"hdr"`）。
  3. **P2 · 无界磁盘缓存与锁中毒 panic**：`cooked_bytes` 向 `temp_dir()/render-lab-derived-v1` 写盘无容量上限/淘汰，命中时在调用线程同步全量 SHA-256 并二次拷贝 `Vec -> Arc<[u8]>`；`SharedAsset::acquire` 跨 `build()` 持锁且 `.lock().unwrap()`。
- **改进方向**：令 `assets` 拥有纯载荷类型（`Mesh`/`Texture`/`MaterialDefinition`/`Skin`/`Track`/`PlantGeometry`/`ClusterMesh`）与 `AssetRegistry`，彻底剥离 `World`/`Entity` 依赖以打破 `assets <-> scene` 环；将 `library.rs`/`foliage/`/`stone_pattern` 迁往内容层；改用摘要前缀哈希表 + RAII 租约守卫 + 有界 LRU 磁盘缓存。

### 3.2 `import`
- **现状优势**：`ImportedScene` 先在隔离 `World` 中构建并 `validate()`，再事务性 `merge_into` 目标世界，保持 `Entities::journal` 完整并去重文件内相同贴图、裁剪未引用节点。
- **当前设计问题**：
  1. **P0 · 活跃数据损坏 Bug — 动画引用双重重映射**：[src/import.rs](../../src/import.rs) 的 `remap_imported_entity` 先直接调用 `animation::playback::remap_entity_references`，紧接着调用 `run_default_prefab_references`——而 [src/animation/playback.rs](../../src/animation/playback.rs) 已将同一函数注册进了默认钩子。一旦注册生效并向非空小世界导入带动画 glTF，旧新 ID 区间重叠会导致动画/蒙皮/变形/布娃娃 ID 被**二次偏移损坏**。
  2. **P1 · 重复的 `Entity` 重映射逻辑、`AssetImporter` 未接线与 JSON 降级**：`remap_imported_entity` 原样复制了 [src/scene/regions/prefab.rs](../../src/scene/regions/prefab.rs) 的 40 行字段重映射；`import.rs` 有 5 处直连 `animation::playback`；`AssetImporter` trait 缺少注册表分发，`import()` 硬编码 `GltfImporter`；`merge_into` 走 `export_entity` 把类型化组件降级为原始 JSON、绕过 `WorldAssets` 仍建旧实体行，且用 `assert!`/`expect` 处理 ID 溢出、用 `unwrap_or(id)` 静默别名未映射 ID。
  3. **P2 · 孤立资源未裁剪与纹理信息丢失**：只裁剪了未引用节点，所有 `images`/`materials`/`meshes` 仍全部解码；glTF 下标访问无越界保护；`texture_from_image` 将 HDR/16 位截断为 RGBA8 并把 2 通道贴图扩成 `[R, R, R, G]`（破坏双通道法线/ORM）；368 行 `load_gltf_document` 单线程同步执行。
- **改进方向**：立即移除重复调用修复双重重映射并补回归测试；在 `scene` 提炼唯一 `Entity::remap_ids` 供 `import` 与 `prefab` 共享；建立 `ImporterRegistry`，`merge_into` 改用 `Result` 并直入 `WorldAssets`；按可达性裁剪资源并支持并行解码与 2 通道/16 位/HDR 贴图。

---

## 4. L1 世界与分区流送层：`scene` 与 `scene::regions`

- **现状优势**：`EntityRows` 按 `(region, signature)` 打包 16 KiB CoW 块并支持空组回收与代数 `EntitySlot`；`TypedPool` 带每实体 64 位活跃槽位图与懒 JSON 投影；`scene/regions` 具备 RLRP v3 LZ4 列页、增量覆盖层与浮动原点框架。
- **当前设计问题**：
  1. **P0 · 64 位 `Id` 位段碰撞**：10 个位命名空间散落在 5 个文件，[src/scene/regions/publication.rs](../../src/scene/regions/publication.rs) 合成的无键粗代理 ID（`1 << 63` 起）与 [src/assets/registry.rs](../../src/assets/registry.rs) 的 `ASSET_TEXTURE_BASE`（`0x8000_...` 起）发生重叠。
  2. **P0 · `World::rebase_regions` 非原子回滚 & 全局 `RwLock` 钩子热路径开销**：[src/scene/regions/origin.rs](../../src/scene/regions/origin.rs) 仅依据 `self.partition.rebase_hooks.is_empty()` 决定是否就地平移，忽略了 `DEFAULT_REGION_REBASE_HOOKS`/`DEFAULT_WORLD_REBASE_HOOKS`，默认钩子出错会把世界留在半平移状态；[src/scene/hooks.rs](../../src/scene/hooks.rs) 维护 6 个全局 `RwLock<Vec<fn>>`，在激活/休眠/平移热循环中逐实体加锁克隆 `Vec`，并存在隐式初始化顺序依赖（未注册物理模块时 `World::validate()` 静默跳过校验）。
  3. **P0 · RLRP v3 依赖加载缺陷**：[src/scene/regions/terrain.rs](../../src/scene/regions/terrain.rs) 的 `decode_dependency` 不校验 SHA-256；`AssetKind::ClusterMesh` 先读无后缀路径导致仅有 `.clod` 时必败；非簇资产用 `serde_json` 编解码；`DecodedPage::bytes` 漏算 `payloads` 内存；`WorldIndex::cook_with_sector_size` 尚未产出 v3 依赖表（仅单测覆盖）。
  4. **P1 · 三轨组件存储陷阱与 `World::clone()` 开销**：组件散落于 `TypedPool`、`ComponentSet::Typed`、`ComponentSet::Raw` 三层；公开的 `World::query_typed` 会静默跳过未水化/已降级组件，而 `hydrate_components` 却是 `pub(crate)`；`TypedPool::ensure_slot` 遇 `TypeId` 冲突静默降级；`Entities::insert_in_region` 每次插入分配临时 `TypedPool::default()`；`World::clone()` 重置 `journal` 并深拷贝 `entity_masks`/`RegionRuntime`；`Chunk<T>::dirty: u64` 生产代码零读取却在清零后诱发多余的 16 KiB CoW 块克隆。
  5. **P1 · `scene/regions` I/O 阻塞、高度场 JSON 膨胀与租约泄漏**：`Residency::service_pages` 与 `Catalog::advance` 仍向永生双线程 [src/scene/regions/io.rs](../../src/scene/regions/io.rs) 提交不可取消任务；[src/scene/regions/archive.rs](../../src/scene/regions/archive.rs) 的 `WorldIndex::object_cell` 在世界线程同步 `seek`/`read_exact` 磁盘二分；[src/scene/regions/lifecycle.rs](../../src/scene/regions/lifecycle.rs) 激活时把二进制 `RegionHeightField`（最高 $2^{20}$ 浮点）转成巨型 `serde_json::Value` DOM；[src/scene/regions/visual.rs](../../src/scene/regions/visual.rs) 将视觉行插入 `region: None` 且 `Residency` 析构时泄漏 `WorldAssets` 租约与 `visual_rows`；`regions.rs` 重复定义 `RawBoxCollider`/`RawCapsule` 并硬编码与 `config/physics.json` 不同的默认值。
  6. **P2 · 单体过胖**：[src/scene.rs](../../src/scene.rs)（955 行）、[src/scene/changes.rs](../../src/scene/changes.rs)（1,209 行）、[src/scene/entity_rows.rs](../../src/scene/entity_rows.rs)（1,063 行）与 [src/scene/regions.rs](../../src/scene/regions.rs)（1,340 行 + 16 子模块）体量过大。
- **改进方向**：建立统一 `scene::id` 命名空间定义并将粗代理移至独立无碰撞前缀（如 `0x9000_...`）；修复 `decode_dependency` 校验/路径/二进制编码与字节计数；用绑定在 `World` 上的不可变 `Arc<HookTable>` 替代全局 `RwLock` 钩子并修复 `rebase_regions` 事务性；高度场激活直入 `TypedPool`、共享 `physics` 碰撞体 POD 描述、`service_pages`/`Catalog` 接入可取消任务并增加 `Residency::close` 显式释放租约；逐步将 `scene/regions` 拆为独立平级模块。

---

## 5. L1 流式传输层：`streaming`

- **现状优势**：`Lease`/`CopyTicket`/`Permit`/`Selection` 将磁盘 I/O 与 GPU 搬运完成证明解耦；[src/streaming/policy.rs](../../src/streaming/policy.rs) 支持祖先优先继承、整组预留与公平轮转；`replace_packages` 在包变更时保活驻留页租约。
- **当前设计问题**：
  1. **P0 · 物理池满时 I/O 回包队列饿死/泄漏**：[src/streaming.rs](../../src/streaming.rs) 的 `Streamer::select` 仅在 `while live_slots < self.budget.pool_pages` 内部调用 `self.results.try_recv()`；当全部槽位被在途帧租约占满时，已取消、不再需要或出错的回包永远不被排空，卡死 `self.pending` 并永久锁住 `Permit` 与 64 KiB `PooledPage` slab。
  2. **P0 · 多页级别与 DirectStorage 零完整性校验**：[src/streaming/package.rs](../../src/streaming/package.rs) 的 `Package::cook` 仅对 `bytes.len() <= PAGE_BYTES` 记录 `crc32`，全部多页细节级（> 64 KiB）`crc32: None`；`package::crc32` 采用逐位循环且跑在单线程 I/O 线程上；DirectStorage 路径跳过校验。
  3. **P1 · 单线程永生 `DiskIoService`、`Drop` 中 `unwrap` 中止与格式缺口**：[src/streaming/disk.rs](../../src/streaming/disk.rs) 单线程 `"lab-page-io"` 串行化全部集群与虚拟纹理读盘及 CRC，仅在下一批请求到达时才清理失效文件句柄，DirectStorage 模式以 1 ms 轮询并 `eprintln!` 输出错误；`PooledPage::drop` 内 `.lock().unwrap()` 在锁中毒时会触发 double-panic abort；`directstorage::Reader::open` 假定 `dstorage.dll` 位于 `current_exe()` 同级（测试二进制下失败）；`.index` 将二进制根载荷存为 JSON 整数数组膨胀 ~4×；[src/streaming/texture.rs](../../src/streaming/texture.rs) 写死 `TileFormat::Rgba8` 且 `.tail` 无格式头、与 `.pages` 非原子发布。
  4. **P2 · 单体 `Streamer::select`（376 行）与无界 `Metrics::seen`**：`policy.rs` 的 `Metrics::seen: BTreeSet<Key>` 只增不减；每帧 `select()` 克隆 `minimum` 并分配多个临时 `Vec`/红黑树；`lib.rs` 声明 `pub(crate) mod streaming` 但子模块仍大量 `pub`，单测上行依赖 `rdg`/`render`。
- **改进方向**：在 `Streamer::select` 中无条件排空 `self.results`（立即释放取消/出错/淘汰项的 `Permit` 与 slab）；为每个 64 KiB 页存储 CRC32 并升级查表/硬件 CRC32；改造 `DiskIoService` 支持有界并发、显式句柄清理与无 `unwrap` 的 `PooledPage::drop`；将 `.index` 迁至二进制格式、给 `.tail` 加版本与 `TileFormat` 头支持 BC7/BC5，并拆分 `Streamer::select`。

---

## 6. L1 渲染依赖图：`rdg`

- **现状优势**：`ResourceMeta` 收拢元数据，纯 Rust SPIR-V 反射完整校验 Storage Image、多维视图、推送常量偏移与窄化读写，支持子区间并发（`NormalizedRanges`）与死 pass 裁剪后屏障重建。
- **当前设计问题**：
  1. **P0 · `Arc<Template>` 命中仍深拷贝、裁剪前缓存迫使每帧重算屏障与重复校验**：[src/rdg/compile.rs](../../src/rdg/compile.rs) 命中 `Arc<Template>` 后立刻深拷贝 `steps`/`written`/`images`/`uses` 4 张向量（含每条 `Barrier::from: Vec<Access>`）；[src/rdg/schedule_cache.rs](../../src/rdg/schedule_cache.rs) 缓存的是**死 pass 裁剪前**的计划，导致 [src/rdg/liveness.rs](../../src/rdg/liveness.rs) 在命中时仍每帧重跑活跃分析与 `rebuild_barriers_and_usage`；`Compiler::lookup` 未判空就先构造 `NormalizedRanges`、在 4 槽队列线性比对并对每 pass 调用 `p.op.uses()` 分配 `Vec`/`BTreeSet`，且因把精确 `AccelerationShape` 计数纳入形状键导致动态场景极易失配；即使命中也每帧重跑 `spirv::validate_bindings`（全局 `RwLock` + `Vec` 键分配）。
  2. **P0 · 逐 BLAS 屏障爆炸与 `Vec<Access>` 堆分配**：`Op::uses()` 把 `BuildTlas`/`TraceRays`/`RayQuery` 中的全部 BLAS 展开为独立 `(Resource, Access)`，Citadel 160 NPC 产生 ~1,920 条独立 `Barrier` 对象（每条内含堆分配 `from: Vec<Access>`），尽管 Vulkan 录制期会折叠为单个全局 `vk::MemoryBarrier2`；同时 `compile_with` 与 `rebuild_barriers_and_usage` 重复实现同一套屏障推导逻辑。
  3. **P1 · 缺少不相交并发写标注与图像子资源屏障**：`Access` 无无序/不相交并发写变体，导致可见性材质分箱写同一 HDR 目标被迫全串行；`ranges.rs` 与 `Barrier` 仅支持 `Storage::Buffer`，不支持按 mip/layer 跟踪与转换图像布局（无法在单张 `Image` 上原地生成 mipmap 或分面渲染 cubemap）。
  4. **P2 · 图 IR 泄漏厂商/渲染器细节**：`Op::Dlss`、`Op::BuildClusters`/`BuildClusterBottom`、`ClusterCache`、`is_asset_table` 侵入核心 IR；[src/rdg/execution.rs](../../src/rdg/execution.rs) 混入 `ExtractionStats`/`PostProcessState` 等高层渲染字段；`Graph::pass_in` 按 `Op` 写死队列。
- **改进方向**：将 `Barrier::from` 改为 `Copy` 的 `AccessMask(u64)`，统一单套屏障推导，引入逻辑 BLAS-Set/按 `(src_mask, dst_mask)` 折叠非图像屏障消除 ~1,920 条冗余屏障；缓存**裁剪后**不可变 `Arc<CompiledTopology>` + 轻量每帧覆层，增加结构指纹哈希（剔除易变 AS 计数、零分配遍历 `uses`）、扩容 LRU 至 16–32 槽并把 SPIR-V 绑定校验结果纳入模板缓存；新增 `Access::ComputeDisjointWrite` 与图像子资源范围视图；将业务遥测迁出 `rdg/execution.rs`。

---

## 7. L1 Vulkan 硬件抽象层：`rhi`

- **现状优势**：基于 Vulkan 1.4 与 `VK_EXT_descriptor_heap` 批量写入、动态渲染连续 `Op::Draw` 自动合批、时间线信号量、Rayon 并行录命令、校验和持久化 `VkPipelineCache`、跨队列向量时钟 `transient::Reuse` 与 `ImageArena` 别名，以及 `StreamPagePool` 在线压缩。
- **当前设计问题**：
  1. **P0 · 描述符堆逐帧 `vkMapMemory`/`vkUnmapMemory` 与录制/退役热路径堆分配**：[src/rhi/allocator.rs](../../src/rhi/allocator.rs) 将 `Class::Infrastructure` 排除出池化，导致 [src/rhi/heap.rs](../../src/rhi/heap.rs) 的 `Heap::flush` 每帧触发 `vkMapMemory` + `vkUnmapMemory` 系统调用；[src/rhi/record.rs](../../src/rhi/record.rs) 的 `Recorder::bind_program` 每 pass 重复绑定资源堆与管线、堆分配 push data `Vec<u8>` 并重复查表，且 `BuildClusters` 线性扫描管线表、任何队内 `pass.after` 边与 `Op::Dlss` 均发射全局 `ALL_COMMANDS` 停顿；[src/rhi/retire.rs](../../src/rhi/retire.rs) 每帧无条件重新调用 `pass.op.uses()` 并格式化全部屏障/资源调试字符串，即使无检查器消费。
  2. **P0 · `PipelineKey` 重复编译与 `PipelineCache` 仅析构落盘**：[src/rhi/pipeline.rs](../../src/rhi/pipeline.rs) 按调用方 `bindings.len()` 而非反射绑定数查表导致同着色器编译多份 `VkPipeline`，`warm_shaders` 只预热默认图形状态，单次编译未合批且不复用 `VkShaderModule`；未预热变体仍在 RHI 线程同步阻塞编译；[src/rhi/pipeline_cache.rs](../../src/rhi/pipeline_cache.rs) 仅在 `Gpu::drop` 写盘，崩溃即丢失预热成果。
  3. **P1 · 专用 Async Compute / DMA Transfer 队列发现但从未创建使用**：[src/rhi/device.rs](../../src/rhi/device.rs) 发现了专用计算与传输族，但 `vk::DeviceCreateInfo` 仅在单一通用族创建队列，`Recorder` 仅在通用族建命令池且写死 `QUEUE_FAMILY_IGNORED`（无 QFOT）；`PassCostHistory` 写死 16 长度数组。
  4. **P1 · 显存分配器与光追/簇 AS Scratch 差距**：[src/rhi/allocator.rs](../../src/rhi/allocator.rs) 仅有 `<= 128 KiB → 2 MiB` / `> 128 KiB → 128 MiB` 两档（256 KiB 缓冲即开 128 MiB 块），忽略 `prefers_dedicated_allocation`，缺 `VK_EXT_memory_priority` 与全局块碎片整理，持有全局 `Mutex` 跨越 `vkAllocateMemory`/`vkFreeMemory` 并线性扫描块表；`StaticCache`（[src/rhi/ray.rs](../../src/rhi/ray.rs)）和 `clusters::Allocation`（[src/rhi/clusters.rs](../../src/rhi/clusters.rs)）仍各自持有独占 `scratch`（未共用 `FrameSlot::as_scratch`），`StaticCache` 无宽限帧保留导致短时剔除即销毁重建，TLAS 实例缓冲放非本地内存且永不做周期性全量重编（refit 退化），CLAS `versions` 常驻宿主可见内存；RDG 模板命中时 `FrameSlot::prepare_layout` 与 `transient::Reuse` 仍每帧全量重跑。
  5. **P2 · `RhiBackend` 接口不完整且泄漏 Vulkan 类型 & 超大文件**：[src/rhi/backend.rs](../../src/rhi/backend.rs) 缺失 `prewarm_plan`/`execute_to`/`set_device_local_budget`/`set_stream_budget`/`queue_families` 且直接返回具体 Vulkan `Arc<PipelineLibrary>`；[src/rhi/present.rs](../../src/rhi/present.rs) 写死 4 帧延迟退役与 Win32 表面；`prepare.rs`(1,188)、`device.rs`(1,076)、`queues.rs`(1,038)、`record.rs`(842) 过于庞大。
- **改进方向**：对专用宿主可见缓冲（含 `Heap::_buffer`）启用持久映射；在 `Recorder` 跟踪已绑资源堆/管线、用栈数组 `[u8; 256]` 替代 push data `Vec`；将 `retire.rs` 报告格式化置于显式检查器开关后；按反射签名规范 `PipelineKey`、批量创建并预热后异步落盘 `PipelineCache`；在 `Gpu::open` 真正创建专用计算/传输队列与 QFOT；升级分配器为 VMA 风格渐进块增长、移出锁外驱动调用并池化静态/簇 AS Scratch；补全并去 Vulkan 化 `RhiBackend` 并拆分大文件。

---

## 8. L2 模拟子系统：`physics`、`movement`、`animation`、`audio`

### 8.1 `physics`
- **现状优势**：确定性 SI 物理原语、连续直立胶囊扫掠（支持动平台/转台/弹簧/高度场）、动态刚体扫描-剪枝宽相与 4 迭代序贯冲量基础已就位。
- **当前设计问题**：
  1. **P0 · `CAPSULE` 缓存失效遗漏 & `History::rebased` 漏移局部字段**：[src/physics/world/publishers.rs](../../src/physics/world/publishers.rs) 与三处碰撞发布注册均只跟踪 `COLLIDER`/`HEIGHTFIELD` 版本与读权限，遗漏 `CAPSULE`；[src/physics/world/history.rs](../../src/physics/world/history.rs) 在原点平移后仅移 `p.world.w_axis`，未平移根节点 `local`/`local_face`/`angular_drive`。
  2. **P1 · 三套重复 `CollisionWorld` 发布 & 刚体求解器保真度缺口**：`CHARACTER_COLLISION`/`LINEAR_COLLISION`/`WORLD_QUERY` 三套发布器重复计算变换与支撑面，`capsules` 查询为 $O(N)$ 线性扫描；[src/physics/rigid.rs](../../src/physics/rigid.rs) 缺少接触热启动与累计切向摩擦夹紧（`accumulated_jt`）、OBB 流形仅在对齐 `< 5.7°` 时生成且用 AABB 投影代替 Sutherland–Hodgman 裁剪（倾斜或盒-胶囊退化为单点）、无持久休眠岛与旋转位置修正、静态世界接触无力矩。
  3. **P2 · `PhysicsBackend` 采用度低 & 硬编码 2 节链**：`PhysicsBackend` 仅被 `ragdoll.rs` 一处生产代码使用；[src/physics/articulation.rs](../../src/physics/articulation.rs) 硬编码 2 节 `[Vec3; 3]` 链、魔法半径且每步堆分配求逆 `ContactBox`；[src/physics/platforms.rs](../../src/physics/platforms.rs) 遗留无引用的 `ENGINE_SPRING`/`ENGINE_TURNTABLE` 别名。
- **改进方向**：立即修复 `CAPSULE` 追踪与 `History::rebased`；合并同固定时钟下的共享碰撞世界快照并将胶囊纳入 `BoxIndex`；在 `rigid.rs` 补齐 `accumulated_jt` 摩擦、Sutherland–Hodgman 裁剪与静态 OBB 接触；泛化 `LimbIsland` 为 N 节链并扩充 `PhysicsBackend` 接口。

### 8.2 `movement`
- **现状优势**：`ProposedMotion -> CharacterMover -> ResolvedMotion` 编号握手支持确定性并行解算与存档恢复；`MovementControls` 解耦相机参考系输入。
- **当前设计问题**：
  1. **P0 · 线性刚体对静态世界仍用直立胶囊代理**：[src/movement/linear/collide.rs](../../src/movement/linear/collide.rs) 的 `body_proxy` 将动态 `BoxCollider` 近似为内切直立胶囊碰撞世界几何，丢失角点/朝向且对静态地面/斜坡产生零角冲量。
  2. **P1 · `MovementInput` 通道未贯通与人群分离穿墙风险**：[src/movement.rs](../../src/movement.rs) 的 `MovementDriver::apply` 仍只接收 `AnalogMove`，`MovementControls::apply_input` 忽略 `vertical`/`sprint`/`actions` 且硬编码直接改 `world.character_body(id)` 跳跃；`PlanarControl` 忽略 `FacingMode`；[src/movement/character/system.rs](../../src/movement/character/system.rs) 的 `separate_crowd` 在碰撞滑动后直接改位置，可能把角色推入墙体或离地。
  3. **P2 · `movement -> animation` 横向耦合**：`CharacterMover` 直接读取 `crate::animation::playback::ragdoll::OWNER` 跳过布娃娃角色。
- **改进方向**：动态盒-世界碰撞接入 `physics::rigid` 多点 OBB 接触与角冲量；`MovementDriver::apply` 直收 `MovementInput`，`PlanarControl` 响应 `FacingMode`，人群分离后增加墙体回夹；用通用 `scene`/`movement` 根控制挂起标记替代对 `ragdoll::OWNER` 的依赖。

### 8.3 `animation`
- **现状优势**：UAF（`AnimNext`）数据导向核心（`PoseGraph -> PoseProgram -> EvaluationPlan`、`InertialState`、`SyncGroupTable`、`SimLod`）结构清晰，零分配 `EvalScratch` 与稀疏子树刷新设计良好。
- **当前设计问题**：
  1. **P0 · `runtime` 与 `playback` 双轨分裂，核心 `UafPoseGraphSystem` 仍是空壳**：两套系统跑在不同时钟（`playback::Players` 跑帧时钟 vs `UafPoseGraphSystem` 跑固定时钟）且重复实现相位同步与混合；[src/animation/runtime/evaluator.rs](../../src/animation/runtime/evaluator.rs) 传空 `channels`/`clips`、旋转采样恒返 `IDENTITY`、用 `empty_rig` 与 `NoopHooks`（静默丢弃足底/手部 IK 与物理肢体）、每步清空 `lod_transition`、串行执行且不支持动态生成角色——真正完整的 UAF 片段评估仍滞留在 `experiments/motion/silver/contact/display_pose.rs`。
  2. **P1 · 人形拓扑与实验硬编码残留**：[src/animation/rig.rs](../../src/animation/rig.rs) 与 [src/animation/physical.rs](../../src/animation/physical.rs) 仍硬编码双足 `[LimbIsland; 3]`（忽略 `secondary_arm`、仅第 0 条链做躯干防穿）；[src/animation/ik.rs](../../src/animation/ik.rs) 写死双足与伸手参数；[src/animation/runtime/physical_limbs.rs](../../src/animation/runtime/physical_limbs.rs) 混入实验 CLI 语法；[src/animation/runtime/search.rs](../../src/animation/runtime/search.rs) 写死 24-D 特征与 `python tools/motion_index.py` 报错。
  3. **P1/P2 · CPU 变形网格全量克隆与布娃娃局限**：[src/animation/playback/morph.rs](../../src/animation/playback/morph.rs) 在权重变化时于 CPU 串行克隆整份 `Mesh` 触发全量 GPU 重传且不重算法线/切线；[src/animation/playback/ragdoll.rs](../../src/animation/playback/ragdoll.rs) 依赖 `playback::PLAYER` 导致 UAF 角色不可布娃娃，且自动碰撞回退（6 m 半径盒体查询）忽略高度场与胶囊、纯 PBD 缺关节角限。
- **改进方向**：将 glTF `Track`/`ClipBank`、动态 `BoundSystems`、持久 `InertialState`、并行求值与 `SimLod` 接入核心 `UafPoseGraphSystem` 收编 `playback::Players`；拆分通用 `SkeletonRig` 与可选 `HumanoidSemantics`，泛化 `PhysicalLimbs` 为 `Vec<ChainSpec>`；`ragdoll` 脱离 `PLAYER` 并接入高度场/胶囊查询；morph 迁至 GPU 计算预 pass。

### 8.4 `audio`
- **现状优势**：`AudioBackend` 支持 `RodioBackend`/`MemoryAudioBackend`/`NullAudioBackend` 自动降级、混音总线与设备中断恢复。
- **当前设计问题**：
  1. **P0 · 初始居中空间声源永不声像平移 & 后端声部映射泄漏**：[src/audio.rs](../../src/audio.rs) 以 `pan.abs() > 1e-4` 决定是否包裹 `StereoPanSource`，正前/正后方起播的 3D 声源后续调用 `set_voice_pan` 全部失效；`Audio::retire_finished` 只清理自身 `self.voices` 却从不移除各后端内部 `voices` `BTreeMap`，已播完 `Sink` 持续泄漏直至 `stop_all()`。
  2. **P1 · 无线程安全模拟投递通道、吞错与 DSP/空间能力缺口**：`enqueue_event(&mut self)` 仅限主线程独占调用（零生产调用方）；`Audio::update` 静默丢弃所有播放错误；`refresh_voice_mix` 每帧无条件分配 `Vec`；缺动态发声体位置更新（`set_voice_position`）、循环/音高/参数平滑（拉链噪声）与优先级声部抢占。
  3. **P2 · 仅支持同步全量 WAV 内存解码**：[src/audio/clip.rs](../../src/audio/clip.rs) 硬上限 8M 样本，不支持 OGG/Opus/FLAC、磁盘流播或 ECS `AudioSource` 组件。
- **改进方向**：`AudioBackend::play_voice` 显式接收 `spatial: bool` 并新增 `retire_finished()` 清理后端映射；暴露 `Send + Sync` 的 `AudioCommandQueue` 模拟资源；补齐位置跟踪、参数斜坡、优先级抢占与流式解码（如 `symphonia`）。

---

## 9. L2 核心渲染管线：`render` 全子模块

### 跨子模块架构性问题
1. **P0 · 渲染模块半插拔分裂**：[src/render/pipeline/modules.rs](../../src/render/pipeline/modules.rs) 定义了 12 类 `RenderModuleKind`，但 `PipelineModules` 仅承载 6 类（`material`/`post_override`/`tone_map`/`particles`/`shadows`/`effects`）；其余 6 类（`GeometryAlgorithm`、`AccelAlgorithm`、`DirectLightAlgorithm`、`GlobalIlluminationAlgorithm`、`DenoiserAlgorithm`、`EnvironmentAlgorithm`）或无生产调用，或硬编码于枚举与巨型 `Restir` 生产者中。
2. **P0 · 4 套重叠的每帧资源传递通道 & 黑板 7/9 槽位空转**：资源句柄分散在 `FrameGraph` 具体字段、`FrameProducts`、`SceneLayers`/`DisplayLayers` 与 `FrameBlackboard`；标准黑板 9 个槽位中仅 `DepthSlot` 与 `HdrColorSlot` 有生产读取（仅 `particles.rs`），其余 7 槽零生产读取。
3. **P1 · 着色器引入与预热漂移**：约 10 处绕过 `spirv!` 宏直接 `include_bytes!`；`outline_edges.comp`、`ray_preview.*`、`ray_inspect.comp`、`Gi12ScreenProbeGi` 内联/光追着色器及 `taa_debug.comp`/`motion_view.comp` 缺失预热。

### 分模块审查清单
- **`render::scene`**（[src/render/scene.rs](../../src/render/scene.rs)、[leaf_edits.rs](../../src/render/scene/leaf_edits.rs)、[view.rs](../../src/render/scene/view.rs)）：
  - **P0**：`RenderScene::rebased` 漏移 `self.lights` 点光源位置及空间衍生数据（如 `ExtractedParticles::emitters[].world_origin`），且全量深拷贝所有实例页（$O(N)$）。
  - **P1**：`leaf_edits.rs` 拒绝一切簇网格、蒙皮与带父级子树的增量编辑，非尾部增删全量重建 `BTreeMap` + `GeometryRoutes` + `InstancePages`（$O(N \log N)$）；`incremental.rs` 遇未注册原始组件或描边/透明切换即回退全量重建；`Snapshot` 为 20 字段上帝结构，`Camera` 写死 50° 垂直视场并将近远裁剪面绑死轨道距。
  - **P2**：`SnapshotRegistry::with_extensions` 硬编码 11 个子系统键；`RenderInstance::from_entity` 反向读取 `lighting::shadows::receiver_only`；`RenderScene::instances()` 将分页存储拍平克隆为 `Vec`。
- **`render::geometry`（含 `skin`/`skinned_lod`/`draw_list`）**（[src/render/geometry.rs](../../src/render/geometry.rs)）：
  - **P0**：`outline_masks` 每帧在 CPU 为每个 `edge_ink()` 实例重建 `BTreeMap` 邻接表并上传 `"Outline neighbor triangles"`（未缓存），且 `outline_edges.comp` 未预热。
  - **P1**：`OrdinaryDrawList` 每包硬限 256 表面 / 32,768 组并运行 3 个 pass（含单工作组 `[1; 3]` 前缀和），`< 16` 表面退化逐件绘制；`SkinnedLods::simplify` 在渲染线程 `OnceLock` 内同步执行简化；每个蒙皮实例在 3 处重复二分查找 `surface_history`。
  - **P2**：`geometry.rs` 达 1,181 行；`GeometryAlgorithm` 在生产路径未接线。
- **`render::geometry::clusters`**（[src/render/geometry/clusters/gpu.rs](../../src/render/geometry/clusters/gpu.rs)、[mega.rs](../../src/render/geometry/clusters/gpu/mega.rs)）：
  - **P0**：风动与蒙皮 CLAS 缓存每帧写入连续风时与 `frameToken`，导致 Citadel **89.3% 缓存失效（13.46 ms）**；缓存超 32,768 槽溢出后在 [shaders/lighting/shadows/mega_clusters.slang](../../shaders/lighting/shadows/mega_clusters.slang) 退化为 131,072 次原子线性扫描；独立入口 `ClusterLod::build` 绕过 `geometry::draw_surfaces` 从而跳过 `reserve_skinned_batches`。
  - **P1**：按常驻原型最坏上界跨实例求和预分配工作缓冲；BVH 逐层发射独立 `ComputeIndirect` 产生多层屏障；每 mip 独立 Hi-Z pass 每帧运行两遍（~22–24 次派发）。
  - **P2**：`shadow_cut_admit.comp` 单工作组 `[1,1,1]` 串行；`caster_directions` 限最多 2 个方向光且存在点光源即禁用剔除；`clusters/gpu.rs`（1,292 行）同时持 3 把互斥锁并隐式依赖 `g.accel.ray_shadow_hints`。
- **`render::visibility`**（[src/render/visibility.rs](../../src/render/visibility.rs)）：
  - **P1**：混排簇几何与普通表面时，`ordinary_slots.comp`/`surface_tail.comp` 与 `cluster_tables.comp` 因全缓冲 `RW` 串行（可用 `buffer_ranges` 并行）。
  - **P2**：Rust/Slang 位打包 ABI 缺编译期校验；`tables.rs` 逐表面按字节比对覆写。
- **`render::material`**（[src/render/material/shading.rs](../../src/render/material/shading.rs)、[streamed.rs](../../src/render/material/streamed.rs)）：
  - **P0**：`shading.rs` 每个材质 bin 都对输出声明 `ComputeReadWrite` 迫使全部分箱串行，且对当前场景零使用的注册 bin 照样间接派发并回读 `Op::Counters`；[shaders/materials/classify.slang](../../shaders/materials/classify.slang) 逐像素全局 `InterlockedAdd` 在 bin 0 计数器产生百万线程原子争用（应做工作组/子组局部归约）。
  - **P1**：`LightingInput::ShadowMask` 未接入 `LightingInput::MIXED`；`streamed.rs` 每帧在 CPU 重建上传整张虚拟纹理页表，且按 `PathBuf` 索引 `unit_bases`（共享 `.pages` 文件时冲突）。
  - **P2**：`Atlas` 耦合 `MaterialTable` 与 `gi::HitTable` 两把互斥锁，首次适配空洞无压缩。
- **`render::lighting`**（[src/render/lighting/restir.rs](../../src/render/lighting/restir.rs)、[shadows/regional.rs](../../src/render/lighting/shadows/regional.rs)、[diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs)）：
  - **P0**：VSM（`ShadowAlgorithm::apply`）仍在 `material::shade` **之后**运行并直接乘暗已着色 HDR `layers.color`，错误压暗 GI/IBL/自发光与点光源，`ShadowMaskSlot` 与 `Signal::ShadowMask` 空转；巨型 `Restir` 生产者捆绑了 `Surfaces` + `RestirDirect` + `Denoise` + `GI-1.2`，`denoise::resolve` 在 `PassthroughDenoiser` 中仍硬嵌 `restir_commit`，且 `restir.rs` 直接解析 `"lab.vegetation"` JSON。
  - **P1**：`ShadowCasters::from_world` 加载期固化静态太阳方向，`project_map` 每帧在 CPU 重分桶全部实例，`vsm_allocate.comp` 单工作组 `[1,1,1]` 串行，`SkinnedJobs::raster` 无条件分配 4 MiB（`524_288` 槽）；`Gi12ScreenProbeGi::prewarm_shaders` 漏掉内联/光追着色器；`BakedIblEnvironment` 仅编译期嵌入单张 HDR 且与 `Ibl` 重复实现 `Producer`。
  - **P2**：封闭 `Signal` 枚举（每变体仅限单生产者）；`LightStack` 内嵌独立 `PipelineModules::default()` 并原地篡改 `MaterialPrograms`；任意刚体移动触发单线程 CPU 软件 BVH 全重建；`Registration.camera` 混入演示相机。
- **`render::accel`**（[src/render/accel.rs](../../src/render/accel.rs)）：
  - **P0**：逐子网格动态 `Mesh BLAS` 爆炸——Citadel 160 NPC × 6 子网格 = ~960 个独立 BLAS 资源/构建/TLAS 实例，贡献 ~1,920 条 RDG 屏障与构图/RHI 准备热点（应按角色或共享蒙皮池合批为合并 BLAS）。
  - **P1**：同时启用 `shadow_proxy` 与 GI 时执行两次完整 `Op::BuildTlas`（应改用单 TLAS + 8 位 `cullMask`）；16B→12B 索引重排维护全局指针表 `RESIDENT_RAY_INDICES` 并逐动态网格派发 `ray_indices.comp`。
  - **P2**：`AccelAlgorithm` 未接入 `PipelineModules` 且在 `RaySceneRequest` 中泄漏 `rigid_bvh`；`accel::inspect` 绕过接口且着色器未预热。
- **`render::post`**（[src/render/post.rs](../../src/render/post.rs)、[ngx.rs](../../src/render/post/ngx.rs)、[taa.rs](../../src/render/post/taa.rs)）：
  - **P1**：`post_override` 被 `inputs.motion.zip(s.temporal)` 门控（`Mode::Off` 时静默跳过）；`Sequence::assign_post` 硬编码 DLSS `2/3` 缩放与 Halton 周期 `18`/`8` 而非询问 `PostProcessAlgorithm`；`TaaPostAlgorithm` 额外运行全屏 `taa_store.comp` 拷贝而非 ping-pong 历史纹理；`DlssPostAlgorithm` 仍因 `tone_map.comp` 读缓冲而非图像保留 1 次全屏 `Op::ReadPixels`（16 Bpp）；`AcesToneMapAlgorithm` 忽略 `Snapshot`（无曝光/泛光/调色）。
  - **P2**：`post.rs` 达 1,355 行（含 658 行内联测试）；`post::prewarm` 与 `TaaPostAlgorithm::prewarm_shaders` 漂移。
- **`render::particles`**（[src/render/particles.rs](../../src/render/particles.rs)）：
  - **P0**：`history_hasher` 哈希全局容量与全部 `em.id`，任意增删单个发射器即**全局清零全部粒子**；按 `(world_epoch, ViewId)` 独立模拟导致多视图粒子分叉；`render_particles` 在 `Technique::build()` 内修改时钟/爆发状态（非幂等）。
  - **P1**：[shaders/particles/particle_shade.slang](../../shaders/particles/particle_shade.slang) 透明粒子无深度排序（穿帮跳变）且超 `MAX_PER_TILE = 128` 静默截断；不接场景光/IBL/阴影/TAA 反应掩码/场景风场（硬编码 `[1.2, 0.0, 0.4, 1.0]`）；按最坏 `capacity` 派发而非间接 `aliveCount` 派发；1 像素深度差分碰撞在边缘产生尖刺。
  - **P2**：首个 `fixed_dt > 0` 全局覆盖所有发射器 `dt`；4 个 pass 全标为 `PassPhase::Shade`。
- **`render::pipeline`、`outline`、`lights`**：
  - **P0**：`build_frame_with_staged_modules` 混杂 5 个临时闭包与半套 `PipelineModules`；`modules.shadows` 与 `EffectStage::Shadows` 语义重叠，`EffectStage::Particles` 静默压制 `modules.particles`；`SceneRenderer::convergence_counters` 硬编码计数名忽略当前 `ShadowAlgorithm`。
  - **P1**：`from_world_core` 以 `"forest"` 字符串门控 `ClusterLod`；`SceneRenderer` 未透传 `residency_views`；`stream_resources::select_stream` 写死 2 个流送器假设；透明路径 `transparency::mask` 逐表面未合批绘制，`blend_resolve.slang` 忽略 `FrameLighting`、清零速度破坏 TAA 且每瓦片超 64 三角退化 $O(N)$ 全场景扫描；`lights.rs` 仅支持点光/方向光且为平坦线性表（无分簇网格或光源 BVH）。
  - **P2**：`outline::draw` 逐实例未合批绘制且使用全局 `OnceLock` 配置；`SceneLights::update` 在循环内调用 `Arc::make_mut`。

---

## 10. L3 应用宿主层：`engine`、`console`、`ui`、`recording`、`record_trace`、`cli`、`main`

### 10.1 `engine`
- **现状优势**：三段线程管线（主线程 → `lab-render` → `lab-rhi`）支持任意 N 视图 `ViewId`、`NullRhiBackend` 无头模式与 `PreparedScene` 原子交接。
- **当前设计问题**：
  1. **P0 · `cluster_pager` 后台竞态与 `cancel()` 主线程阻塞**：[src/engine.rs](../../src/engine.rs) 将**活体** `self.cluster_pager` 传入后台预加载线程，且 `commit_prepared`（[src/engine/transition.rs](../../src/engine/transition.rs)）与 `Engine::reconfigure_world` 在 `loader.configure()` 之后才 `cluster_pager.reset()`，既可能破坏在途渲染又清空新配置页池；`MapTransition::cancel()` 在主线程同步 `worker.join()`，但 `prepare_background` 在 `load_target`/`restore`/`configure`/`prewarm` 期间不检查取消标志，退离传送门即卡死 UI 数秒；`reconfigure_world` 遗漏取消在途切换、生命周期钩子与 `self.post` 重置。
  2. **P1 · 管线排队延迟、副视图回读排空整条 GPU 队列与隐式装配顺序**：[src/engine/pipeline.rs](../../src/engine/pipeline.rs) 准入槽在构图取走快照瞬间即释放（可堆积 3 帧延迟），`run_rhi` 依赖 `recv_timeout` 轮询退休，任意副视图 `OffscreenView` 走 `FrameTarget::Readback` 会排空全部在途 GPU 帧，且非主视图退休错误一律归咎 `ViewId::PRIMARY`；[src/engine/assembly.rs](../../src/engine/assembly.rs) 因 `eager_linear` 改变系统注册顺序进而悄然改变 `SPRING` 积分器归属，且无传送门/平面控制时不注册 `WORLD_QUERY`；`prepare_background` 含 1 ms `sleep` 轮询，`step_portals` 每步分配 `BTreeMap`。
  3. **P2 · 30 字段上帝结构 `Engine`**：[src/engine.rs](../../src/engine.rs) 耦合视口、模拟、渲染与切换；`Engine::open` 先建 `Forward::default()` 又立刻被 `config.apply` 丢弃。
- **改进方向**：后台切换分配独立暂存 `SharedPagePool` 并在提交时原子交换，`cancel()` 改为异步退场或贯穿取消令牌；消除 `Readback` 副视图全队列排空、携带真实 `ViewId` 并改事件/条件变量驱动退休；显式声明 `SPRING` 归属并始终为含碰撞体世界注册 `WORLD_QUERY`。

### 10.2 `console`
- **现状优势**：`CommandExtension` + `CommandOutcome::{Handled, Unhandled}` 与 `tokenize_args` 边界清晰，支持 UI 异步卸载重命令。
- **当前设计问题**：
  1. **P0 · 异步 `import` 覆盖活体世界**：[src/console.rs](../../src/console.rs) 的 `execute_async("import")` 克隆旧世界到后台导入，期间活体世界继续模拟，完成时 `reconfigure_world(candidate)` 直接覆盖丢弃期间所有变更。
  2. **P1 · 485 行巨型 `match verb` 与同步/异步重复**：`CORE_HELP` 与分支手写分离；`console/audio.rs` 仍用 `trim_matches('"')` 并在 UI 线程同步解码 WAV；`PendingConsoleJob::drop` 同步 `join()` 阻塞退出且仅支持单任务。
  3. **P2 · `CommandExtension` 缺少元数据结构/自动补全/异步能力**，`console/object.rs` 在命令内直接改写 `engine.schedule`/`movement`。
- **改进方向**：异步 `import` 改为后台构建 `ImportedScene` 增量合并进当前活体世界；以统一 `CommandRegistry`（含用法、补全、同步/异步）取代巨型 `match`；WAV 解码迁出 UI 线程。

### 10.3 `ui`
- **现状优势**：`Studio::step_frame` 经 `window.on_next_frame` 完全移出 `Render::render()`，通过 `SceneInspector` 解耦实验依赖，内置丰富的 Pass/资源/遥测检查器。
- **当前设计问题**：
  1. **P0 · 无条件 Win32 绑定与焦点暂停不一致**：[src/ui/viewport.rs](../../src/ui/viewport.rs) 无 `#[cfg(target_os = "windows")]` 隔离且 [src/ui.rs](../../src/ui.rs) 持具体 `Rc<Viewport>` 而非 `Rc<dyn ViewportSurface>`（并硬编码 `"Segoe UI"`）；窗口失焦时暂停了 `tour.advance` 却继续 `engine.tick()`；检查器按钮走同步 `console.execute` 且丢弃 anyhow 链上下文。
  2. **P1 · 28 字段 `Studio`、`passes.rs` 754 行与控制台交互简陋**：色值与徽章样式跨 6 文件复制；控制台无历史记录、光标移动、补全与滚动日志；检查器在 `Render::render` 内反复调 `scene_inspector.details()` 并每行新建 `canvas` 闭包且克隆读写列表。
  3. **P2 · 启动 `unwrap`/`expect` panic 与基准依赖 WSI**：`Benchmark::observe` 跳过 `wsi_binary_pairs == 0` 导致无头模式挂起。
- **改进方向**：按平台条件编译隔离 `ui/viewport/` 并切至 `Rc<dyn ViewportSurface>`；对齐失焦暂停策略、按钮切至 `execute_async`；抽离 `ui/theme.rs` 与 `ViewportPane`/`ConsoleBar`/`InspectorDrawer`，在 `step_frame` 缓存详情并合批检查器时间轴 `canvas`。

### 10.4 `recording`、`record_trace`、`cli`、`main`
- **现状优势**：`recording.rs` 采用临时文件原子持久化、有界双槽帧通道与单帧调色板 GIF；`cli.rs` 纯解析无建目录副作用且检测输出路径冲突。
- **当前设计问题**：
  1. **P0 · 健壮性与原子性缺陷**：[src/record_trace.rs](../../src/record_trace.rs) 的 `Trace::new` 未先 `create_dir_all(parent)`；[src/recording.rs](../../src/recording.rs) 的 `save_capture` 非原子直写且含 8 处 `.lock().unwrap()`。
  2. **P1 · `record_trace` 与 `main` 紧耦合 `experiments::inspect`**：[src/record_trace.rs](../../src/record_trace.rs) 直接调用 `experiments::inspect::population`；[src/main.rs](../../src/main.rs) 写死 `experiments::{open, console, inspect}`、12 次预热步与 120s 超时；[src/cli.rs](../../src/cli.rs) 手写 230 行解析器并在解析函数内直接 `println!` 与引用 `presets::PRESETS`。
  3. **P2 · 录制能力局限**：`recording.rs` 绑定外部 `ffmpeg` 且写死 `libx264`/`-an`（无音频合流与码率选项），CPU 缩放信箱填充 `alpha=0`，`LiveRecording::drop` 脱离工作线程。
- **改进方向**：补齐 `create_dir_all`、原子截图落盘与防中毒锁处理；为 `record_trace` 与 `main` 注入通用遥测/宿主钩子；`cli::parse` 返回 `CliAction` 枚举（或引入 `clap`）；为录制暴露编码/音频配置与受控回收。

---

## 11. L4 场景装配与实验层：`presets` 与 `experiments`

- **现状优势**：`experiments::assembly` 的组件驱动 `Registration` 模型清晰；ReSTIR、UAF 运行时与植物风动参数已成功沉淀入核心。
- **当前设计问题**：
  1. **P0 · `assembly` 双向环与 `composition` 热切漏重置**：[src/experiments/assembly.rs](../../src/experiments/assembly.rs) 与 `citadel`/`highlands`/`mistwood`/`windward`/`cartoon`/`effects`/`vegetation`/`motion::silver`/`restir` 双向互引，且硬编码 `"assets/citadel/"` URI 解析；[src/experiments/composition.rs](../../src/experiments/composition.rs) 切换非光照特性层时绕过 `engine.reconfigure_world`，导致提取器/驻留/`world_epoch`/`cluster_pager` 不同步。
  2. **P1 · 仍有 6 项通用引擎能力滞留 `experiments/` 且跨场景互引**：
     - 通用插件装配与特性层切换（`assembly.rs`、`composition.rs`）；
     - 卡通/面部 SDF/轮廓渲染器（`cartoon/`，耦合银狼头/面材质 ID）；
     - GPU 水面/河道平流与反射特效（`effects/`）；
     - 植被材质着色器与 `WIND_SYSTEM` 调度注册（`vegetation.rs`）；
     - RVO 人群避障转向与完整 UAF `DisplayPose` 求值器（`motion/silver/contact/`）；
     - 跨场景蜘蛛网引用（`highlands -> windward/citadel`、`windward -> citadel`、`mistwood -> silver/cartoon/effects`、`inspect.rs` 硬编码场景名）。
  3. **P2 · `presets.rs` 硬编码与超大场景文件**：[src/presets.rs](../../src/presets.rs) 仅对 `"citadel"`/`"mistwood"` 开放 `--npcs`，并与 `experiments::load_target` 重复 `.json`/glTF 分发；12 个实验文件超过 580 行（`windward.rs` 802、`highlands/kinetics.rs` 794 等）。
- **改进方向**：在 `src/engine/assembly.rs` 提升核心 `SceneModule` / `SceneModuleRegistry` 彻底消除 `assembly <-> *` 全部双向环，修复 `composition::command` 走 `reconfigure_world`；分批扶正植被材质→`render::clusters::plant`、河流水面→`render::effects`、卡通描边→`render::stylized`、RVO 避障→`movement::crowd`、公共程序化资产→无环 `experiments::kit`；以声明式 `PresetDescriptor` 表统一 `presets.rs` 与 `load_target`。

---

## 12. 构建系统与着色器工程：`build.rs` 与 `shaders/`

- **现状优势**：`compile_shaders_parallel`（[build.rs](../../build.rs)）基于 `slangc -depfile` + 传递 `#include` SHA-256 摘要并行增量编译并清理过期产物；167 个 `.slang` 文件按功能域整洁分目录，0 个孤立目标。
- **当前设计问题**：
  1. **P0 · 764 行手写着色器矩阵 & 编译期绑定 `config/citadel.json`**：[build.rs](../../build.rs) 硬编码 162 条 `ShaderTarget`（102 基础 + 56 变体 + 4 逐图元片元），增改着色器必须重编 `build.rs` 并手工同步 21 个 Rust 文件中的原始 `include_bytes!` 与推送常量偏移（ABI 错配延至运行时暴露）；`export_builtin_presets()` 编译期解析 `config/citadel.json` 生成 `builtin_presets.rs`，改一行运行时场景 JSON 即迫使全仓重编（含 `slangc -v` 与重读全部 167 份着色器）。
  2. **P1 · 纯 C 预处理架构、162 次进程启动与越界拷贝 DLL**：167 个 `.slang` 中 **0 处 `module`/`import`**，全靠 309 处 `#include` 与 160 处 `#if/#ifdef` 驱动变体爆炸（单 `vegetation_material.slang` 编译 12 份）；缓存绑定在 `OUT_DIR` 无法跨 `dev`/`release` 共享，且每次调用 `build.rs` 都无条件全量读盘 167 文件并运行 `slangc -v`；`build_storage()` 通过 `out.ancestors().nth(3)` 越界向 `target/<profile>` 拷贝 `dstorage*.dll`（破坏 Cargo 沙盒契约，而 `storage_bridge.cpp` 已支持显式路径动态加载）。
  3. **P2 · 手写 SPIR-V 二进制补丁与缺乏热重载**：`inject_per_primitive_ext` 在 `build.rs` 中手写 130 行 SPIR-V 二进制改写并硬编码 `Location` 下标注入 `PerPrimitiveEXT`；硬编码 `-profile spirv_1_5 -O3`（未用 SPIR-V 1.6、无调试/验证开关）；`&'static [u8]` 阻碍开发期着色器热重载。
- **改进方向**：将着色器清单外置为 `shaders/manifest.toml` 并由 `build.rs` 自动生成类型化 `OUT_DIR/shaders.rs`（含编译期反射校验），移除 `export_builtin_presets()` 改由运行时 `crate::config` 加载；引入跨 profile 内容寻址缓存与惰性读盘，逐步将 `common/`、`materials/surface.slang`、`resolve.slang` 迁至 Slang `module`/`import` 与接口泛型；废除越界 DLL 拷贝改为运行时 SDK 路径定位；核查新版 Slang 原生 `perprimitive` 支持以移除二进制补丁，并在开发构建支持文件系统着色器热重载。
