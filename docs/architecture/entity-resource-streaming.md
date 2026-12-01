# CPU 世界区域与 GPU 资源流式加载架构

Render Lab 将大规模场景的资源流式驻留拆分为**三层解耦的异步数据流**：**CPU 区域实体与碰撞流式**（`Residency`）、**GPU 64 KiB 虚拟几何/纹理页流式**（`Streamer` + RHI 页池与背压），以及**虚拟纹理物理图集与常规场景分页表增量同步**（`UploadAtlas` + `Rows`）。三者共享一条核心原则：**主线程模拟与渲染帧永远不阻塞等待磁盘或 GPU 上传，缺失精细数据时无缝回退到常驻粗级或受控冻结相关物理时钟**。

- 源码入口：[src/scene/regions.rs](../../src/scene/regions.rs) · [src/streaming.rs](../../src/streaming.rs) · [src/streaming/package.rs](../../src/streaming/package.rs) · [src/streaming/disk.rs](../../src/streaming/disk.rs) · [src/streaming/directstorage.rs](../../src/streaming/directstorage.rs) · [src/streaming/feedback.rs](../../src/streaming/feedback.rs) · [src/streaming/policy.rs](../../src/streaming/policy.rs) · [src/rhi/streaming.rs](../../src/rhi/streaming.rs) · [src/rhi/prepare.rs](../../src/rhi/prepare.rs) · [src/rhi/queues.rs](../../src/rhi/queues.rs) · [src/rhi/retire.rs](../../src/rhi/retire.rs) · [src/rdg/rows.rs](../../src/rdg/rows.rs)
- 相关文档：[世界数据结构、修改模型与多频时钟调度](world-runtime.md) · [森林的虚拟几何和虚拟纹理](../algorithms/virtual-resources.md) · [流式森林驻留与人群巡逻](../forest-library.md) · [RDG 渲染图与 Vulkan RHI](render-graph.md)

---

## 1. 端到端全链路总览

```mermaid
flowchart TB
    subgraph Disk["离线烘焙与内容寻址磁盘层"]
        D1["regions/directory.json + SHA-256 区域页 (128 行/页, 32 m 网格)"]
        D2["*.index + *.pages (64 KiB 对齐精细页 + 常驻 Root)"]
    end

    subgraph CPU["CPU 异步驻留层 (不阻塞主线程)"]
        W1["lab-world-pages 线程 (JOBS=8)"]
        RES["Residency::advance (视觉代理圈 + 7m/10m 交互迟滞带)"]
        WLD["World: Entities + region_live + region_changes + region_waiting"]
        PROXY["ProxySet (零实体渲染代理块)"]
        IO["lab-page-io 线程 (Host 合并读 / DirectStorage 64 页批读)"]
        STR["Streamer::bind_view (反馈合并 + Admission + Lease/Permit)"]
    end

    subgraph RDG_RHI["RDG 帧图与 Vulkan 1.4 RHI 层"]
        FG["FrameGraph: CopyStreamPage / UploadAtlas / Counters / Rows"]
        PREP["RHI prepare: stream_pages (64 KiB) + External/Staging + 显存背压"]
        Q["Vulkan 多队列 + Timelines::publish_stream_copies 早发布"]
        RET["RHI retire: FeedbackSink 回传需求 + GPU 耗时 + prune_stream_pages"]
    end

    D1 --> W1 --> RES
    RES -->|"7m 提升 / 10m 降级 (≤32 行/帧, ≤1ms)"| WLD
    RES -->|"48m 视觉代理 (不进 ECS)"| PROXY
    WLD -.->|"region_waiting=true 暂停 contact_clocks"| WLD

    D2 --> IO --> STR
    STR -->|"绑定已就绪页/常驻 Root + 入队 CopyStreamPage"| FG
    FG --> PREP --> Q --> RET
    RET -->|"FeedbackSink: (level shl 24) or priority + gpu_ms"| STR
    PREP -.->|"VRAM ≥ 90%: 标记冷页 lease.evict=true"| STR
```

---

## 2. 第一层：CPU 世界区域与碰撞流式驻留（`src/scene/regions.rs`）

当世界包含成千上万个静态/可交互安置物时，将它们全部常驻在 `World::entities` 会导致内存、存档、变换遍历与渲染提取成本随世界总面积线性膨胀。`regions.rs` 通过**“视觉代理零实体渲染 + 仅近身交互物提升为 ECS 实体”**彻底解耦世界规模与活跃实体数。

### 2.1 离线烘焙与磁盘布局

| 常量 / 结构 | 数值 / 布局 | 说明 |
| --- | --- | --- |
| `CELL` | `32.0 m` | 2D XZ 平面空间网格步长，`tile(p) = [floor(x / 32), floor(z / 32)]`。 |
| `PAGE_ROWS` | `128` | 每个区域页最多包含 128 条 `Placement`，超出同一格的条目拆分为多页。 |
| `Placement` | `#[repr(C)] { prototype: u32, matrix: [f32; 16] }`（68 B） | 紧凑 POD 二进制记录，读取时经 `bytemuck::pod_read_unaligned` 零反序列化开销加载并逐行校验有限性与格坐标归属。 |
| `FIRST` | `1 << 48` | 流式安置实体的全局稳定 ID 起点；第 `i` 页第 `n` 行的 ID 恒为 `regions[i].first + n`，与持久实体（`< FIRST`）永不冲突。 |
| `WorldIndex` | `directory.json`（上限 64 MiB） | 记录 `format`、`prototypes: Vec<Prototype>`、`contact_clocks: Vec<String>`、`visual_radius`（默认 `48.0 m`）、`prefetch_margin` 与全部 `Region { tile, first, count, digest }`。 |
| 内容寻址落盘 | SHA-256 十六进制文件名 | `WorldIndex::cook` 计算每页二进制载荷的 SHA-256 作为文件名，通过 `tempfile::NamedTempFile::persist_noclobber` 幂等发布；`open_or_cook` 再次启动时仅读 `directory.json` 而**不触碰任何安置页文件**。 |

### 2.2 双源三圈兴趣模型与异步 I/O 优先级

每帧在 `Engine::advance_world` 中，主线程先于 `Schedule::tick` 调用 `Residency::advance(&mut world, &views, &actors)`（[src/engine.rs](../../src/engine.rs)）。相机兴趣源 `views`（支持主视图与离屏辅视图，由渲染技术 `residency_views` 贡献）与仿真角色源 `actors`（所有受控/驱动角色世界坐标）完全独立计算：

1. **视觉圈（`visual`）**：以 `views` 为中心、半径 `visual_radius`（默认 `48 m`）覆盖的格页，用于直接生成渲染代理。
2. **视觉预取圈（`preload`）**：若 `prefetch_margin > 0`，扩大至 `visual_radius + prefetch_margin`，提前读盘入内存缓存但不立刻生成绘制代理，相机移动时可零读盘无缝切入绘制。
3. **接触预载圈（`contact`）**：以 `actors` 为中心、半径 **`10.0 m`** 覆盖的格页，保障角色周围物理碰撞与交互实体及时就位。

**后台读盘线程与请求排序**：
- `Residency::open` 启动独立工作线程 `lab-world-pages`，通过容量为 `JOBS = 8` 的有界 `mpsc::sync_channel` 接收页索引。
- 每帧开头先用 `replies.try_iter()` 非阻塞收取已完成读页：若期间相机瞬移导致该页已不在 `wanted = contact ∪ preload` 中，则直接丢弃过期结果不污染缓存；同时 `self.pages.retain(|k, _| wanted.contains(k))` 释放视野外缓存页。
- 缺失页按三元组优先级排序后批量投递（最多保持 `JOBS = 8` 个在途请求）：
  ```
  key = (!interactive, !visual.contains(&i), distance2_min.to_bits())
  ```
  即：**角色接触页最高优 → 相机可见页次之 → 预取环页最低**，同级按距最近兴趣源的 XZ 平方距离由近及远填满，确保冷启动或瞬移后最近单元格最先可见。

### 2.3 交互实体 7 m / 10 m 迟滞提升、预算限幅与时钟冻结

并非视觉圈内的物体都需要进入 ECS。只有满足 `Prototype.interactive == true`（或已在 `region_changes` 中留有修改记录）的安置项，才会在角色靠近时被提升为 `World::entities` 中的真实实体：

- **迟滞边界防抖**：
  - **提升阈值**：角色距离 `<= 7.0 m`（`close` 集合）→ 克隆 `Prototype.entity` 写入 `row.local()`，插入 `world.entities` 与 `world.region_live`（记录 `LiveRow { prototype, original }`），并刷新碰撞组件绑定版本 `invalidate_region_bindings(id)`。
  - **降级卸载阈值**：角色距离 `> 10.0 m` → 移出 `world.region_live` 与 `world.entities`。3 米迟滞带彻底避免角色在边界徘徊时反复增删实体。
- **双维度每帧硬上限**：单帧内的降级与提升共享 **`ROW_BUDGET = 32` 行配额**与 **`1 ms` 墙钟上限**（`Duration::from_millis(1)`），即使瞬间进入高密度区域也不会拖垮帧率；未完成的提升顺延至下一帧。
- **零穿模安全屏障（`world.region_waiting`）**：
  ```rust
  world.region_waiting = !overrides_ready
      || contact.iter().any(|i| !self.pages.contains_key(i))
      || required.iter().any(|id| !world.region_live.contains_key(id));
  ```
  只要任一角色 10 m 内的接触页还在读盘，或 7 m 内有必需交互实体/已改写实体尚未完成提升，`world.region_waiting` 即为 `true`。`Schedule::tick` 检测到该标志后，自动跳过 `WorldIndex::contact_clocks` 列表中的所有物理/接触时钟步进，绝不让角色在碰撞体未挂载前坠落或穿透地形。

### 2.4 零实体视觉代理（`ProxySet`）与修改增量持久化（`region_changes`）

- **零实体视觉渲染**：对于仅需渲染而未进入 `region_live` 且未被修改的视觉页，`Residency` 将每页构建为不可变 `ProxyPage { omitted: Vec<Id>, rows: Arc<[Proxy]> }`（仅含 `id / mesh / model`）。只要该页内被提升或改写的 `omitted` ID 列表未变化，直接复用整页 `Arc<[Proxy]>`，零分配；处于视野内的 `region_live` 和未加载但已改写的 `region_changes` 统一汇总到 `overrides: Arc<[Proxy]>`，随 `Snapshot::region_proxies` 交给渲染端直接实例化绘制。
- **状态修改的无损留存与恢复**：
  - 当活跃实体降级卸载时，`changed(id, live, world)` 将当前 `EntityWithPool` 的 JSON 投影与 `live.original` 比对：
    - 若被删除：写入 `region_changes[id] = None`（墓碑）。
    - 若与初始值不同：写入 `region_changes[id] = Some(Override { prototype, authored, entity })`。
    - 若恢复为初始状态：删除 `region_changes[id]` 释放增量记录。
  - 玩家也可以直接调用 `World::destroy_placement(id)` 销毁尚未加载的远方安置物（直接写入 `None` 墓碑）。
  - 再次走近或存档重启（`World::save` 调用 `saved_region_changes()` 合并当前 `region_live` 与 `region_changes`）后，已推倒的箱子、被拾取的道具或修改过的状态都会精准恢复，且绝不重复挂载原始副本。

---

## 3. 第二层：GPU 64 KiB 虚拟页流式加载（`src/streaming.rs` + `src/rhi/streaming.rs`）

对于大规模虚拟几何（簇 DAG + 体素砖）与虚拟纹理瓦片，Render Lab 实现了与具体资产格式解耦的通用 GPU 页流式引擎 `Streamer`，以 **`PAGE_BYTES = 64 KiB`**（`65536` 字节）为统一的磁盘 I/O 与显存池分配粒度。

### 3.1 磁盘包结构与常驻根打包（`src/streaming/package.rs`）

每个 `Package` 由成对的 `<name>.pages`（二进制页数据）与 `<name>.index`（JSON 清单，上限 `64 MiB`）组成，包含 `1..=16384` 个独立流式单元 `Part`（如一个簇细化组或一张纹理瓦片）：

| 组成 | 约束与行为 |
| --- | --- |
| **Level 0（常驻 Root）** | 必存在，`4` 字节对齐且 `<= 64 KiB`。永远常驻显存（通过 `g.resident_input` + `g.stream_roots` 标记），保证任何单元在缺页、读盘失败或显存不足时都可立即绘制粗级兜底。 |
| **小精细级自动内联打包** | `Package::cook` 遇到 `bytes <= 256` 且能放进当前 `root` 剩余空间的精细级（Level ≥ 1）时，直接追加到 `root` 尾部并在 `Part::inline` 记录字偏移 `word_offset`，**完全省去磁盘 I/O 与页池槽位占用**。 |
| **外部对齐精细级（Level 1..=255）** | 每个外部级别按 `64 KiB` 边界对齐写入 `.pages` 并补零至页尾（`offset % 65536 == 0`），每个 `Key = (part_idx, level, page_in_level)` 唯一标识一页。 |
| **幂等不可变发布** | `.pages` 与 `.index` 均先写同目录临时文件再 `persist_noclobber`；若目标已存在则比较整文件 SHA-256，内容一致直接复用，不一致报错防覆盖。 |
| **多包共享预算与根去重** | `Streamer::from_packages(packages, budget)` 将多个独立包纳入同一显存池与每帧预算管理，并对内容完全相同的 `part.root` 自动共享同一份 `Arc<[u8]>`，RHI 端按指针地址去重仅上传一次。 |

### 3.2 GPU 着色器反馈闭环与双视图合并（`src/streaming/feedback.rs`）

流式需求完全由 GPU 渲染管线在片元/计算着色器中实时产生，经 RHI 帧退役回读形成闭环：

1. **反馈缓冲布局**：`Streamer::request_buffer(g)` 分配长度为 `4 * (2 + min(units, 512) + units)` 字节的缓冲：
   - `word[0]`：总单元数 `units`（回读校验魔数）。
   - `word[1]`：本帧追加到稀疏列表的唯一单元计数 `total`。
   - `word[2 .. 2 + cap]`：最多 `LIST = 512` 个活跃单元 ID 的紧凑列表，常态只需 O(活跃单元数) 读取。
   - `word[2 + cap ..]`：每单元一个 32 位请求字，高 8 位为期望细节级 `desired_level = word >> 24`，低 24 位为优先级 `priority = word & 0x00ff_ffff`（`PRIORITY_MASK`）。
   - **溢出自愈**：当单帧活跃请求超过 512 个时（`total > cap`），`FeedbackSink::publish` 递增 `overflows` 计数并自动降级扫描完整优先级数组，绝不丢弃任何高优请求。
2. **主/辅双视图融合与陈旧过期**：
   - `Streamer::observe_requests(g, buffer, secondary)` 挂接 `Op::Counters` 读回 Pass，在 RHI `finish_frame` 退役该帧时将映射数据发布到 `Reports::views[usize::from(secondary)]`。
   - `Reports::merge` 对同一单元取所有视图的最大请求字（高 `level` 与高 `priority` 胜出），并忽略落后主视图超过 2 帧的过期辅视图报告（`frame + 2 < main`）。
   - 同时 `World`/物理消费者还可通过 `minimum` 固定某单元的最低细节级（如近处交互或测试强制钉住）。
3. **GPU 耗时自适应限流**：
   - 帧退役时 `FeedbackSink::report_gpu_ms` 用指数滑动平均 `ema = old * 0.8 + ms * 0.2` 平滑记录主视图 GPU 跨度耗时。
   - 当 `gpu_ms > frame_budget_ms`（默认 `16.67 ms`）时，`Streamer::bind_view` 自动将本帧上传上限 `upload_limit` 从 `budget.upload_pages` 压低至 **`1` 页/帧**，优先保住交互帧率。

### 3.3 准入裁决（`Admission`）、整组原子性与冷页缓存（`src/streaming/policy.rs`）

每当合并后的需求表 `demand` 发生变化，`Admission::new` 在 `budget.pool_pages` 槽位约束内计算最优驻留方案：

1. **优先级排序**：按 `(Reverse(priority), Reverse(age_frames), unit_id)` 排序，其中 `age_frames` 是单元在 `waiting` 表中自首次等待以来的帧龄，打破同优先级饥饿并用确定性 ID 兜底。
2. **整级原子预留（杜绝半成品）**：对每个需求单元，从最高期望级 `level` 向下试探到 `1`，只有当该级别所需全部页数 `n = ceil(bytes / 64 KiB)`（内联级为 `0`）都能完整放入剩余 `free` 槽位时，才批准该级并将全部 `n` 页加入 `requests`。若连低一级都放不下，则保持 Level 0，**绝不为无法绘制的半组浪费任何槽位**。
3. **余量回退级填充与渐进加载顺序**：一轮分配完后，若池子仍有空闲槽位，再按同样优先级顺序为高优单元预留 `1 .. levels[i]` 的中间过渡级；随后将所有 `requests` 按 `(unit_rank, level, page)` 重排，保证同一单元内先拉低代价粗过渡级、再拉精细级，同时跨单元始终高优先级先行。
4. **冷页滞留与 LRU 回收**：
   - 离开 `wanted` 集合的未完成上传立刻丢弃；已完成上传的冷页标记 `lease.cold = true`，在池子有空余时最多保留 `cache_frames`（默认 `8` 帧），使短暂转头或视锥抖动无需重读磁盘。
   - 若 `wanted.len() + cold.len() > pool_pages`，按 `last_used` 最久未用顺序淘汰超出部分的冷页；若收到 RHI 显存背压信号 `lease.evict == true`，则立即移除该冷页。

### 3.4 后台 I/O 线程：Host 合并读 vs Windows DirectStorage（`disk.rs` / `directstorage.rs`）

`Streamer::from_packages` 启动后台线程 `lab-page-io`，受四项 `Budget` 硬限约束（默认 `requests = 8`、`upload_pages = 4`、`in_flight = 16`、`pool_pages = 32`），且每次投递都绑定 `Arc<Permit>`（强引用总数受 `in_flight` 约束，涵盖磁盘在途与 GPU 拷贝在途两阶段）：

| 传输路径 | 触发条件 | 批处理与内存搬运机制 | 失败恢复与空闲回收 |
| --- | --- | --- | --- |
| **Windows DirectStorage**（`cfg(lab_directstorage)`） | 检测到 `dstorage.dll` 与匹配 LUID 的 GPU 适配器，且 `host_only == false` | 按文件分组并按偏移排序，每批最多 **64 页** 调用 `lab_storage_submit`（[src/rhi/storage_bridge.cpp](../../src/rhi/storage_bridge.cpp)）提交异步批读，非阻塞轮询 `lab_storage_poll`；完成后把批次切分为 `Upload::Direct(Arc<Page>)` 交给主线程，RHI 侧经 `lab_storage_import` 导入共享 Vulkan 缓冲与时间线信号量直接设备内拷贝，**绕过 CPU 内存二次拷贝**。 | `open` / `submit` / `poll` 失败时单批立刻降级调用 `read_file` 走 Host 路径；若 RHI Vulkan 外部内存导入报 `UploadFailure::Import`，`Streamer` 将 `host_only = true` 永久无缝退回 Host 路径。无在途批次且空闲超过 **100 ms** 时自动调用 `lab_storage_trim()` 归还驱动暂存内存。 |
| **便携 Host 分级读** | 非 Windows、无 DirectStorage 或降级后 | 按文件分组并按偏移升序排列；自动将偏移连续相邻的多个页合并为**单次 `seek` + `read_exact`** 系统调用，再按页切片封装为 `Upload::Host(Arc<[u8]>)`。RHI 在准备阶段写入 Host-Visible `Stream staging` 缓冲，由 GPU 拷贝到 Device-Local 物理页。 | 读盘失败（如短读/文件缺失）记录 `last_error` 并置入 `retry_after`（**60 帧后自动重试**），期间继续渲染常驻 Root 绝不崩溃。 |

### 3.5 `Lease` / `Permit` / `CopyTicket` 生命周期与 RHI 早发布/背压

为了在异步多帧在途、动态卸载资产（`unload_part`）与强制显存驱逐下保证 **零 UAF（Use-After-Free）与零槽位竞争**，`Streamer` 与 RHI 通过一套精确的原子状态与弱引用协议协作：

```mermaid
stateDiagram-v2
    [*] --> DiskInFlight: 投递 ReadJob + Arc(Permit)
    DiskInFlight --> Staged: lab-page-io 返回 Staged，分配空闲 Weak(Lease) 槽位
    Staged --> CopyEnqueued: bind_view 发出 Op::CopyStreamPage + CopyTicket
    CopyEnqueued --> ResidentHot: publish_stream_copies 检测到队列信号量到达 → complete=true（释放 stage）
    ResidentHot --> ResidentCold: 离开 wanted → cold=true（保留 ≤ cache_frames）
    ResidentCold --> ResidentHot: 短时重回 wanted → 零读盘复用
    ResidentCold --> Detached: 超期 / 容量不足 / RHI evict=true → Drop Page 置 detached=true
    Detached --> Retired: 最后一张引用该页的在途 FramePlan 退役 → Drop Lease 发送 (pool, slot)
    Retired --> [*]: RHI prune_stream_pages 校验 strong_count==0 后释放 64 KiB VRAM
```

RHI 端四项关键机制（[src/rhi/prepare.rs](../../src/rhi/prepare.rs)、[queues.rs](../../src/rhi/queues.rs)、[retire.rs](../../src/rhi/retire.rs)、[streaming.rs](../../src/rhi/streaming.rs)）：

1. **槽位所有权隔离**：`Streamer::slots` 仅保存 `Vec<Weak<Lease>>`，只有当 `weak.strong_count() == 0`（既不在 `Streamer::pages` 中，也不被任何在途 `FramePlan` 持有）时才会把该 `slot` 编号分配给新页，彻底杜绝新页上传覆写正在渲染的旧帧数据。
2. **多队列独立拷贝与时间线早发布**：
   - 凡是包含 `page_copies` 的帧图，`PassCostHistory::choose_queue_count` 强制开启可用物理队列（优先分流至 `Queue::Transfer`）。
   - 提交后，`Timelines` 将每张 `CopyTicket` 所在队列与信号量点写入 `lease.ready`。
   - 后续每当主循环轮询 `retire_ready()` 或准备下一帧 `prepare()` 时，`publish_stream_copies` 仅查询对应传输队列的 Vulkan 时间线信号量计数器：一旦拷贝点到达即刻置 `lease.complete = true`，**无需等待整帧漫长的图形渲染与后处理退役**，下一帧立刻就能绑定使用新上传的精细页，同时在 `bind_view` 中马上释放 CPU `stage` 暂存内存。
3. **显存硬预算与块级驱逐背压（`Backend::update_stream_pressure`）**：
   - 可通过 `Backend::set_stream_budget(bytes)` 设定全局流式显存软/硬预算（默认受设备显存预算约束）。
   - 每次 `prepare()` 统计总流式占用：
     `usage = stream_page + texture_pool_bytes + stream_root_bytes + host_staging + max(native_reserve, native_staging) + pending_uploads`
   - 当 `usage >= 90% * stream_budget` 或整卡 `device_local + native_staging >= 90% * device_budget` 时，RHI 将全部在途 `stream_pages` 按底层 Vulkan 内存块（`memory_block`）分组统计 `(hot_count, cold_leases)`，**优先排序回收活跃热页最少的内存块**（便于整块释放回分配器减少碎片），对其中冷页写入 `lease.evict = true`（直到达到释放目标：整卡压力下至少 8 页，流式预算压力下压回 `75%` 水位线）。
   - 若新页分配本身触发 `BudgetExceeded` 或 `VK_ERROR_OUT_OF_DEVICE_MEMORY`，RHI 不崩溃，而是写入 `UploadFailure::Capacity` 并跳过该页拷贝；`Streamer` 收到后释放该页并对其执行 60 帧退避重试。
4. **RHI 线程受控释放（`prune_stream_pages`）**：所有 Vulkan 缓冲销毁严格只在 RHI 线程执行。`Lease::drop` 将 `(pool, slot)` 发往 `page_retirement` 通道，RHI 在 `prepare` 与 `retire_ready` 中每次最多消费 8 条通知，并二次确认 `stream_pages[(pool, slot)].0.strong_count() == 0` 才移除显存缓冲，避免槽位刚被重用就被迟到通知误删；常驻根缓冲 `stream_roots` 同样通过 `Weak<[u8]>` 在最后一个持有者销毁后自动释放。

### 3.6 视图绑定与回退选择（`Streamer::bind_view`）

构建每帧渲染图时调用 `bind_view(graph, adapter, dispatch)`（辅视图传 `dispatch = false`，共享同一套池状态而不额外递增帧号或发起新上传）：
- 对每个在线 `Part`，从 `admission.levels[i]` 向下检查，直到某级要么内联在 `root` 中、要么其全部 `n` 页都满足 `lease.complete == true`。
- 将选定级别打包为 `Binding { level, payload_words, first_page, word_offset }`，并把对应的常驻 Root 或物理页资源句柄写入 RDG 地址表 `graph.address_table(bindings)` 供着色器按页表间接寻址。
- 一旦单元达到其等待目标级，记录首用到位延迟并更新滑动 512 样本窗口的 **P95 延迟（`first_use_p95_ms`）**。

---

## 4. 第三层：虚拟纹理物理图集与常规场景分页增量同步

除上述两套流式子系统外，渲染管线还有两处高频增量同步机制，共同消除场景动态变化时的整表重传：

### 4.1 虚拟纹理物理池按槽增量复制（`Op::UploadAtlas` + `prepare_atlases`）

- 在森林虚拟纹理（见 [森林的虚拟几何和虚拟纹理](../algorithms/virtual-resources.md)）中，全尺寸瓦片竞争 12 个 RGBA8 物理图集槽位，小 mip 位于固定区域。
- 每个在途帧槽的物理图像都记录上次写入的 `AtlasMapping { owner: Weak<()>, generation: u64, tiles: Vec<Option<u32>> }`。
- `Backend::prepare_atlases`（[src/rhi/streaming.rs](../../src/rhi/streaming.rs)）验证该物理图集在本帧满足“单次 `UploadAtlas` 写入 + 仅 `ComputeSample` 读取”后：
  - 若 `owner` 与 `generation` 均与该退役帧槽上次记录一致，调用 `spans.retain(|s| last.tiles.get(s.slot) != mapping.tiles.get(s.slot))`，**跳过全部内容未变的瓦片复制**，并置 `preserve = true` 保留图像中原有像素。
  - 若整个资产卸载（`owner.strong_count() == 0`），`Backend::release_expired_atlases` 在帧槽空闲后立即销毁该图集显存（`Class::StreamTexture` 归零）。

### 4.2 常规资产驻留缓存与 `Rows` CoW 分页增量表

当区域流式提升新交互实体、或常规场景增删/移动实体与材质时：
- **静态大资产零拷贝共享**：`Entity` 中的 `Arc<Mesh>`、`Arc<Texture>`、`Arc<Vec<Meshlet>>` 在 RHI 中按 `(data.as_ptr(), usage_bits)` 缓存在 `Backend::resident`，仅凭 `Weak<[u8]>` 追踪存活，多个区域实例共享同一原型网格时显存仅存一份。
- **4 KiB / 64 行分页增量表（[src/rdg/rows.rs](../../src/rdg/rows.rs)）**：场景变换表 `s.scene.models`、共享材质槽位表 `material_rows` 与可编辑原始图集均采用 `Rows { pages: Arc<Vec<Arc<[u8]>>> }` 存储（结构化记录每页 64 条，字数组每页 `1024` 字 = `4 KiB`）。
  - 修改单条记录时仅对命中的单个页触发 `Arc::make_mut`，其余页保持指针恒等。
  - RHI 在 `prepare()` 阶段通过 `paged_assets` 查找 `(table.version(), usage)`，复用退役帧槽的设备缓冲并仅将指针发生变化的脏页 `table.upload(prior, dst)` 写入显存；若可增长原始图集达到 `>= 64 KiB`，容量按 `64 KiB` 向上对齐减少重分配，且当另一在途帧槽仍持有旧缓冲引用时自动触发写时复制（`Arc::try_unwrap` 失败回退新建缓冲）。

---

## 5. 可观测指标与验证命令

### 5.1 运行期核心统计项

| 模块 | 结构与关键字段 | 排查用途 |
| --- | --- | --- |
| CPU 区域驻留 | `regions::Counts { pages, pending, missing_visual, active, proxies, payload_bytes }` + `world.region_waiting` | 观察在途读页数、缺失视觉页、活跃 ECS 实体数与总代理数，诊断物理时钟是否因读盘等待暂停。 |
| GPU 页流式 | `StreamStats { reads, rereads, reread_bytes, requested_bytes, first_use_p95_ms, latency_samples, feedback_overflows, deferred_units }` | 监控磁盘吞吐、重复读取率（缓存抖动指标）、首用到位 P95 延迟与 512 稀疏列表溢出次数。 |
| RHI 帧计数器与显存 | `counters["stream host uploads" / "stream DirectStorage uploads" / "stream DirectStorage source batches" / "stream deferred uploads"]`；`ManagedMemory { device_local.stream_page, device_local.stream_texture, stream_root_bytes, stream_staging_bytes, stream_native_staging_bytes, stream_retiring_bytes, stream_eviction_requests }` | 验证 DirectStorage 是否生效及合批率、观察背压驱逐触发次数与退役缓冲是否正常归零。 |

### 5.2 回归测试与基准命令

```powershell
# CPU 区域流式（内容寻址烘焙、双源半径、迟滞提升、时钟冻结、修改持久化与瞬移）
cargo test --release --locked --lib scene::regions::tests

# GPU 页流式策略（多包共享预算、整组原子准入、内联根打包、冷页缓存与 I/O 失败重试）
cargo test --release --locked --lib streaming::tests
cargo test --release --locked --lib streaming::feedback::tests

# GPU 显存核算与 RHI 增量图集 / 早发布 / 显存背压驱逐（需支持 Vulkan 1.4 的 GPU 解除 --ignored）
cargo test --release --locked --lib rhi::streaming::tests
cargo test --release --locked --lib rhi::streaming::tests -- --ignored

# 完整流式森林（虚拟几何 + 虚拟纹理 + 区域驻留 + 人群巡逻）端到端测试
cargo run --release --locked -- --experiment forest-library
```
