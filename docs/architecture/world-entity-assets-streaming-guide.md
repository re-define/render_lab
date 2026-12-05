# 一文看懂 `World`、`Entity`、资源管理与流式推送

> 本文面向刚接触或想快速掌握 Render Lab 场景层与流送层的读者，先用通俗类比讲清“为什么这么设计”，再对照当前代码里的真实数据结构和执行流程展开说明。底层规格与实测数据另见[区域实体与 GPU 页生命周期](entity-resource-streaming.md)和[引擎重构进度](refactor-progress.md)。

---

## 0. 先用一个类比看懂全局

想象你要搭一座 **12 公里长、几万栋房子和几千名 NPC 的开放世界城市**，电脑内存和显卡显存都有限，而且主线程还在算物理、渲染线程已经在画上一帧的画面：

| 引擎里的概念 | 对应代码 | 通俗类比 | 它解决什么核心问题？ |
| --- | --- | --- | --- |
| **`World`** | [src/scene.rs](../../src/scene.rs) | **整座城市的活页总账本** | 统一保存场景里所有实体、共享资产池、大世界地图目录、模拟时钟和玩家改动记录。 |
| **`Entity`** | [src/scene.rs](../../src/scene.rs) | **账本里的一行登记卡片** | 记录一个对象“叫什么、挂在谁下面、在哪里（变换矩阵）、用哪份网格/材质”，以及挂载的物理/动画/逻辑组件。 |
| **`Entities`（16 KiB 分块 + CoW）** | [src/scene/entity_rows.rs](../../src/scene/entity_rows.rs) · [src/scene/changes.rs](../../src/scene/changes.rs) | **按街区和类型分夹装订的活页本** | 主线程改这一页时只复印那一小页（写时复制），渲染线程可以零等待继续读旧快照；一个街区离开视野时直接把整夹抽掉。 |
| **`WorldAssets`** | [src/assets/registry.rs](../../src/assets/registry.rs) | **全城共享的“市立图书馆”** | 100 棵一模一样的树不用存 100 份几 MB 的网格，只存 1 份放在图书馆里，每个 `Entity` 只拿一张 64 位“借书证号（句柄）”。 |
| **CPU 区域流送（`Residency`）** | [src/scene/regions.rs](../../src/scene/regions.rs) | **“决定哪些房子和 NPC 请进场”的街区调度员** | 按相机和角色走到的 32 米网格，把周边对象从硬盘异步加载进 `World`，太远的让它们“休眠”回硬盘，省 CPU 和内存。 |
| **GPU 页流送（`Streamer` + `StreamPool`）** | [src/streaming.rs](../../src/streaming.rs) · [src/rhi/stream_pool.rs](../../src/rhi/stream_pool.rs) | **“决定房子要多高清”的 64 KiB 砖块搬运工** | 物体已经在场后，GPU 根据它离镜头多近、占屏幕几个像素，按 64 KiB 一页从硬盘把高清三角簇和高清贴图瓦片搬进显存。 |

一句话记住两层流送的分工：
- **CPU 区域流送管“物体在不在场景里、要不要算物理和 AI”**（粗粒度：按 32 m 格 / 扇区）。
- **GPU 虚拟页流送管“已经在画面里的物体，要给它喂多高清的网格和贴图”**（细粒度：按 64 KiB 磁盘页）。

---

## 1. `World` 和 `Entity` 现在是怎么组织的？

### 1.1 `World` 里装了什么？

打开 [src/scene.rs](../../src/scene.rs)，`World` 本质上是一份**支持低成本克隆（快照）**的根结构，主要包含六块数据：

1. **`entities: Entities`**：当前真正在内存里活跃的所有实体行、类型化组件列和变更日志（`journal`）。
2. **`assets: WorldAssets`**：按内容哈希去重的共享资产池（网格、簇网格、纹理、材质、骨架、动画片段），每类池各自包在独立的 `Arc` 里。
3. **`regions: Option<Arc<WorldIndex>>`**：大世界只读地图目录（如果当前是小场景，这项就是 `None`）。它像“城市地图册”，告诉引擎每个 32 米格子里有哪些摆放、哪些粗代理、哪些视觉扇区包在硬盘上。
4. **`region_origin: [i64; 2]` + `region_changes: Arc<regions::Changes>`**：
   - `region_origin` 是**浮动原点**（当前局部坐标系原点对应大世界的第几格），防止玩家走几公里后浮点坐标精度丢失导致画面抖动。
   - `region_changes` 是**玩家改动记事本**（Delta Overlay）：某个箱子被推走了、某盏灯被删了、NPC 走到隔壁街区了，哪怕它后来休眠卸载了，改动依然记在这里，下次走回来按原样恢复。
5. **`partition: RegionRuntime`**：当前已激活的区域摆放基线（`live`）、跨区角色归属（`actor_owners`）、当前加载的远景视觉扇区行（`visual_rows`）和接触等待标记。
6. **时间与控制状态**：`time_seconds`、各固定/帧时钟检查点 `clocks`、玩家控制目标 `control_target` 等。

### 1.2 `Entity` 长什么样？为什么刚做过“瘦身”？

每个 `Entity` 是一行数据，既可以表示场景里的一个可见物体、一盏灯、一个骨骼关节、一个 NPC，也可以兼容旧存档里的内联资源实体。

以前 `Entity` 把 `MaterialDefinition`、`MaterialInstance`、`Light`、`Skin` 这四个“很少用到但体格巨大”的字段直接内联在结构体里，导致**就算一个普通石头或草丛完全没有灯光、蒙皮和材质定义，也要白白占 736 字节**！装进 16 KiB 的内存块时，一块只能挤下 21 个实体。

**现在的做法**（[src/scene.rs](../../src/scene.rs)）：
- 高频字段保留内联：`name`、`parent: Option<Id>`、`local: Mat4`、`instance: Option<Instance>` 等。
- 四个冷重字段改为堆上装箱：`material: Option<Box<MaterialDefinition>>`、`material_instance: Option<Box<MaterialInstance>>`、`light: Option<Box<Light>>`、`skin: Option<Box<Skin>>`。
- 其余大载荷字段本来就是 `Option<Arc<...>>`（只占 8 字节指针）。

结果：**`size_of::<Entity>()` 从 736 字节压降到 ≤ 288 字节**，同样 16 KiB 的 `Chunk<Entity>` 从每块 21 个实体提升到 **54 个实体**，内存密度和 CPU 缓存命中率直接翻倍以上；而且序列化格式与旧 JSON 存档 100% 兼容。

### 1.3 为什么把 `Id` 和存储位置拆开？（身份证 vs 座位号）

新手最容易疑惑的一个设计是：`Entities` 里同时有 `Id(u64)`、`EntitySlot { slot, generation }` 和 `Chunk<Entity>`，为什么要绕这么一层？

用学校的例子一秒就能懂：
- **`Id`（64 位持久编号）= 学生的“身份证号”**：
  - 哪怕这个 NPC 休眠卸载了、跨街区搬家了、或者存档关机明天再读回来，它的 `Id` 永远不变。
  - 大世界还用高位比特给 `Id` 划了互不打架的**命名空间**：
    - 普通场景实体：低位递增小整数（`1, 2, 3...`）
    - 区域摆放实体：`1 << 48` 起（`regions::FIRST`）
    - 共享资产句柄：`0xb000...`（普通网格）、`0xe000...`（簇网格）
    - 预制体成员：`0xc000...`（`MEMBER_BASE`）
- **`EntitySlot { slot, generation }` = “教室座位号 + 第几届学生”**：
  - 物理/视觉运行时拿着 `EntitySlot` 查 `SlotMeta`（24 字节元数据），就能 $O(1)$ 直接跳到该实体所在的分块和块内偏移。
  - 如果这个街区卸载了，座位空出来分给新来的实体时，`generation`（代数）自动 `+1`。旧代码手里如果还攥着过期的 `WeakPlacement`，一核对代数不对就立刻知道“人已经走了”，绝不会错改到新实体头上！

### 1.4 16 KiB 写时复制块（`Chunk<Entity>`）怎么让主线程和渲染线程不打架？

```mermaid
flowchart LR
    subgraph WorldA["第 N 帧快照（渲染线程只读）"]
        G1A["分组 A · 块 0 (Arc)"]
        G1B["分组 A · 块 1 (Arc)"]
        G2A["分组 B · 块 0 (Arc)"]
    end

    subgraph WorldB["第 N+1 帧世界（主线程刚改了块 1 里的 1 个 NPC）"]
        G1A2["分组 A · 块 0 (共享同一 Arc！零拷贝)"]
        G1B2["分组 A · 块 1' (仅复制这一块 16 KiB)"]
        G2A2["分组 B · 块 0 (共享同一 Arc！零拷贝)"]
    end

    G1A -.->|"引用计数 +1"| G1A2
    G2A -.->|"引用计数 +1"| G2A2
```

- 实体按 **`(region 区域坐标, signature 组件签名)`** 打包进每块约 **16 KiB**、上限 64 行的 `Arc<Chunk<Entity>>`（[src/scene/entity_rows.rs](../../src/scene/entity_rows.rs)）。
- **克隆整个 `World` 给渲染线程用几乎是零开销**：只增加几十个 `Arc` 的引用计数，不会真的拷贝几万个实体。
- **写时复制（Copy-on-Write）**：下一帧主线程修改某个 NPC 的位置时，只会把那一个 16 KiB 的块复制一份出来改，其他上千个没动的块纹丝不动；块自带一个 64 位脏掩码 `dirty: u64`，标记块内哪几行变了。
- **整块毫秒级卸载 + 空组回收**：当一个区域离开视野要休眠 1,000 个没被改过的叶子物体时，直接把对应的整个 `Arc<Chunk<Entity>>` 摘掉（旧快照因为自己握着 `Arc`，还能安全画完上一帧）；空掉的存储分组会进入 `free_groups` 池供新进入的区域复用，防止走几公里后内存只增不减。

### 1.5 组件存储（`TypedPool` vs `ComponentSet`）与变更日志（`journal`）

除了 `Entity` 自带的固定字段，运动、物理、动画、材质设置等扩展数据通过组件挂载在实体上，有两条路：

1. **快路径：`TypedPool`（[src/scene/pool.rs](../../src/scene/pool.rs)）**：
   - 把同一种 Rust 类型的组件（比如所有角色的 `CharacterBody`）紧凑排成一列 `TypedColumn<T>`，**直接内联存放 `Vec<T>`**（外层整列包一个 `Arc` 做写时复制）。
   - 物理/运动子步高频更新已有组件时，直接在 `Vec<T>` 里就地覆写，**零 `Arc::new` 堆分配**；失败子步回滚用的 `UndoArena`（[src/engine/schedule/context.rs](../../src/engine/schedule/context.rs)）也复用 `Box<UndoTypedBatch<T>>` 缓冲，热路径几乎不分配内存。
2. **慢路径 / 通用兜底：`ComponentSet`（JSON `Value`）**：
   - 用来存配置项或未知插件组件。注意：切忌随便调用 `world.entities.get_mut()` / `values_mut()`，否则会把受影响的组件降级回 JSON 并作废变更日志！日常写组件应使用 `set_typed_component`、`set_setting` 等带日志的 API。
3. **变更日志 `Entities::journal`（[src/scene/changes.rs](../../src/scene/changes.rs)）**：
   - 就像一张**“本帧变更快递单”**：记录本帧谁动了 `Local` 变换、谁换了组件、谁新增/删除了。
   - 渲染提取器 `SceneExtractor`（[src/render/scene/incremental.rs](../../src/render/scene/incremental.rs)）每帧拿着上次的 `ChangeCursor` 来问 `world.entities.changes(&cursor)`：只要日志有效，就**只更新变了的那几个实体**（增量路径），不用把 5 万个实体从头扫一遍！

---

## 2. 资源管理：`WorldAssets` 共享资产池

### 2.1 为什么要把资产从 `Entity` 里搬出来？

早期的原型把网格、纹理直接挂在“资源实体”上（`Entity { mesh: Some(...), .. }`），这在大世界流送里有两个大麻烦：
1. **同一个模型难以跨扇区自动去重和回收**：两个相邻扇区都用到了同一棵松树，卸载扇区 A 时如果不知道扇区 B 还在用，就会误删或泄露。
2. **往 `world.entities` 里塞“假网格实体”会击穿增量提取**：`Entities::plain_leaf()` 看到一个带 `mesh: Some(...)` 的非叶行被插入或删除，就认为场景拓扑大变，被迫调用 `journal.invalidate()`，结果**每走过一个远景扇区，渲染提取器就要全量重建一遍**！

### 2.2 现在的 `WorldAssets` 怎么工作？

[src/assets/registry.rs](../../src/assets/registry.rs) 为 `World` 提供了 **6 类各自独立 `Arc` 包装的带代数资产池**（改网格池不会触发纹理池写时复制）：

| 资产池 | 存储内容 | 说明 |
| --- | --- | --- |
| `meshes` | `Arc<Mesh>` | 普通三角形网格（命名空间 `0xb000_0000_0000_0000`） |
| `clusters` | `Arc<ClusterMesh>` | 含 `mesh` + `meshlets` + `hierarchy` + 可选 `plant` 的完整 Cluster LOD 网格（命名空间 `0xe000_0000_0000_0000`） |
| `textures` | `Arc<Texture>` | RGBA 纹理 |
| `materials` | `Arc<MaterialDefinition>` | 材质定义 |
| `skins` | `Arc<Skin>` | 骨骼绑定数据 |
| `animations` | `Arc<Vec<Track>>` | 动画轨道片段 |

它的运作方式就像**带条形码和借阅次数的市立图书馆**：
1. **按内容指纹去重（Content Key = SHA-256）**：扇区 A 和扇区 B 请求同一份网格时，算出的是同一个 SHA-256 键，`acquire(key, || decode())` 直接把引用计数 `+1` 并返回同一个 `AssetHandle`，内存里只存一份。
2. **句柄自带代数（`slot` + `generation`）**：当最后一个扇区调用 `release(handle)` 令引用归零时，数据立刻释放、槽位进空闲表且 `generation += 1`；但**正在渲染上一帧的旧 `World` 快照仍持有旧的 `Arc<AssetRegistry>`**，所以画到一半绝不会读到悬空数据。
3. **远景视觉扇区零日志失效**：`VisualStream`（[src/scene/regions/visual.rs](../../src/scene/regions/visual.rs)）现在把扇区网格直接注册进 `world.assets_mut().meshes_mut()` / `clusters_mut()`，往 `world.entities` 里只放纯叶子实例行（`Instance { mesh: handle.to_id(), .. }`）。`SceneExtractor` 增量提取时用 `Arc::ptr_eq` 感知到 `world.assets` 里的增删，同步更新渲染侧 `MeshAsset` 表，**全程不作废 `journal`、不触发 `full_rebuild`**！
4. **旧场景完全兼容**：手工建场或旧 JSON 存档里用实体 ID 存放网格的方式依然保留，统一通过 `world.resolve_mesh(id)` 自动先查 `WorldAssets` 再兜底查 `world.entities`。

---

## 3. 流式推送：CPU 区域流送 + GPU 虚拟页流送

理解 Render Lab 流送最关键的一点是：**它不是一套笼统的“加载器”，而是上下衔接的两层流水线**。

```mermaid
flowchart TB
    subgraph Disk["硬盘上的烘焙资产"]
        RLRP["区域包 RLRP v3 (.pack / directory-v4.json)\n按 32m 格存摆放列表、粗代理、视觉扇区与依赖表"]
        CLOD["GPU 虚拟页包 (.clod + .pages + .index)\n常驻粗根 + 64 KiB 对齐的高清簇/贴图页"]
    end

    subgraph Layer1["第一层：CPU 区域流送（管“物体在不在场”）"]
        INT["兴趣源计算\n相机视距 / 角色位置 / 0.25s 速度预测"]
        RIO["区域后台 I/O (2 线程)\n区间合并读取 + LZ4 解压 + SHA-256 校验\n96 MiB 暂存预算 + 越界自动取消"]
        DEP["PackageDependencyManager\n按 RLRP v3 依赖表原子申请/释放 WorldAssets"]
        LIFE["生命周期管理 (每 tick 行/时间预算)\n粗代理 <-> 细实体交接 · 激活/休眠 · 浮动原点"]
    end

    subgraph Layer2["第二层：GPU 虚拟页流送（管“物体要多高清”）"]
        FB["GPU 上帧可见性反馈\n按屏幕投影误差与等待帧数打分"]
        ARB["公平预算仲裁 + Streamer 选页\nCluster-LOD 与 虚拟纹理 VT 共享额度防饿死\n祖先优先预留 · 缺页优雅回退粗根"]
        GIO["全局共享磁盘服务 DiskIoService::shared()\n单后台线程 + DirectStorage/标准文件\n64 KiB 宿主内存块池 (上限 8 MiB)"]
        RDG["FrameGraph 批量拷页\n单 Pass Op::CopyImportedBuffers"]
        VRAM["RHI GPU 物理页池 StreamPool\n32 MiB Slab -> 512 x 64 KiB 槽\nLease + Timeline 信号量防踩踏 + 每帧 256 页退役"]
    end

    RLRP --> RIO
    INT --> RIO
    RIO --> DEP --> LIFE
    LIFE -->|"更新 World / WorldAssets / 区域代理表"| FB

    CLOD --> GIO
    FB --> ARB --> GIO --> RDG --> VRAM
    VRAM -->|"完成时间线 + 显存压力信号"| ARB
```

### 3.1 第一层：CPU 区域流送（`scene::regions`）

这一层回答：**“玩家和 NPC 走到这里了，哪些 32 米格子的建筑、树木、地形碰撞体和 NPC 应该出现在 `World` 里？”**

1. **空间切分与 RLRP v3 包格式**（[src/scene/regions/pack.rs](../../src/scene/regions/pack.rs) · [src/scene/regions/archive.rs](../../src/scene/regions/archive.rs)）：
   - 世界按 **32 m × 32 m 的格（Cell）** 切分，多个格打包成一个**扇区（Sector）**（例如 8×8 = 256 m 或 32×32 = 1,024 m）。
   - 摆放页采用 **RLRP v3 列式二进制格式**：摆放 ID、原型索引、变换矩阵按列存放并 16 字节对齐，单页独立 LZ4 压缩 + SHA-256 校验；v3 还支持携带**内容依赖表**，配合 `PackageDependencyManager` 实现“先预留全部依赖 → 加载取消或损坏时原子回滚 → 卸载归零时释放”，避免半残资产或内存泄漏。
2. **四圈半径策略**（[src/scene/regions/interest.rs](../../src/scene/regions/interest.rs) · [config/streaming.json](../../config/streaming.json)）：
   - **可视半径**（如 Citadel 280 m、Highlands 864 m）：决定哪些格子需要显示（远处先显示轻量的整格粗代理 / HLOD）。
   - **细节交接半径**（默认可视半径 60%）：近处所需细页全部就绪后，在同一帧快照里整格无缝切换为细层实例，**不会出现“一栋楼一半粗一半细”或闪烁消失**。
   - **激活 / 保留半径**（默认 7 m 激活、10 m 保留，留出 3 m 滞回带防止在边界反复横跳）：只有进入交互范围的物理盒体、NPC 才会真正“唤醒”成 `World::entities` 里的模拟实体；离开 10 m 后“休眠”，先把修改差异记入 `region_changes`，再整块卸载。
   - **角色接触预取**：按每个角色当前速度向前预测 0.25 秒（最远 24 m）提前加载地形和碰撞页；如果万一没来得及加载完，`region_contact_ready(id)` 只单独暂停这一个角色，避免它掉穿地板，其他角色照常跑。
3. **防爆内存与防卡顿护栏**：
   - **96 MiB CPU 暂存预算 + 取消令牌**（[src/scene/regions/staging.rs](../../src/scene/regions/staging.rs) · [src/scene/regions/io.rs](../../src/scene/regions/io.rs)）：镜头猛转甩开刚发出去的读盘请求时，主线程立刻触发 `cancel_unwanted`，后台线程在读盘/解压/校验前直接跳过并立刻归还暂存额度。
   - **每帧时间与行数上限**（[src/scene/regions/lifecycle.rs](../../src/scene/regions/lifecycle.rs)）：默认每 tick 最多激活 64 行、休眠 64 行，总耗时目标 2 ms，超过就顺延到下一帧，避免一次性生成几千个实体造成主线程掉帧。
   - **自动浮动原点**（[src/scene/regions/origin.rs](../../src/scene/regions/origin.rs)）：当玩家离局部原点超过 32 格（1,024 m）时，主线程就地平移整个 `World` 的坐标（不深克隆整世界），并同步平移渲染时域历史（TAA/DLSS/ReSTIR/Hi-Z/VSM），让 12 公里的世界在坐标数值上永远贴近 `(0, 0, 0)`。

### 3.2 第二层：GPU 虚拟页流送（`streaming` + `rhi::stream_pool`）

这一层回答：**“屏幕上已经能看到这栋楼和这块石头了，但它的高清三角簇和高清贴图都在硬盘上，怎么边画边把细节无卡顿地搬进显存？”**

1. **“根层常驻 + 64 KiB 细页按需搬运”**（[src/streaming/package.rs](../../src/streaming/package.rs)）：
   - 离线烘焙把每个资产最粗的那一层（Root）打包成很小的常驻数据，一进场就常驻 GPU，保证画面**随时都有东西可画、永远不会变空气**。
   - 所有高精度细节（Cluster LOD 的精细簇组、虚拟纹理的高分辨率 Mip 瓦片）切分成 **64 KiB 对齐的磁盘页**存在 `.pages` 文件里。
2. **闭环反馈：GPU 自己报需求**（[src/streaming/feedback.rs](../../src/streaming/feedback.rs) · [src/streaming/policy.rs](../../src/streaming/policy.rs)）：
   - 这一帧渲染时，GPU 着色器发现某个簇或某块贴图在屏幕上投影误差太大（太糊了），就把它的单元编号和优先级写进反馈缓冲。
   - 帧退役后，CPU 的 `Streamer` 读回这份清单，按“屏幕误差收益 + 等待帧数”排序，并且**严格遵守祖先优先**：要给孩子分显存前，先确保所有必需的父层级都已预留完整；只要缺哪怕一页，着色器就稳稳退回画已就绪的父层，绝不撕裂。
3. **统一共享 I/O 与公平防饿死调度**（Phase 6 新架构）：
   - **全局唯一磁盘 I/O 服务**（[src/streaming/disk.rs](../../src/streaming/disk.rs)）：Cluster-LOD 几何流送与虚拟纹理（VT）流送不再各自起线程、各自囤缓存，全部共用一个 `DiskIoService::shared()`（支持 Windows DirectStorage 与标准文件回退）和一个**封顶 8 MiB（128 个 64 KiB 块）的宿主内存池 `PageSlabPool`**，用完归还操作系统。
   - **公平不饿死预算仲裁**（[src/render/pipeline/stream_resources.rs](../../src/render/pipeline/stream_resources.rs)）：同一帧内，几何流送和虚拟纹理共享 `streaming.json` 的 `shared` 帧额度（默认 192 读请求、160 页拷贝）。以前谁先构图谁把额度吃光，容易把贴图饿死；现在当 VT 有待办需求时，第一消费者会主动为其保留公平保底份额（额度为 1 时轮流交替），没用完的额度自动滚给下一家（严格 work-conserving）。
   - **虚拟纹理增量注册**（[src/render/material/streamed.rs](../../src/render/material/streamed.rs)）：场景中途加新贴图时，通过 `Streamer::replace_packages` 原地映射保留旧贴图在显存里的租约，不再销毁重建整套流送器和物理页池。
   - **单 Pass 批量拷页**：一帧里要上传几十个 64 KiB 页时，合并成一个 `Op::CopyImportedBuffers` RDG 传输 pass 批量提交，减少 Vulkan 屏障与 pass 调度开销。
4. **GPU 显存侧的安全租约与 Slab 管理**（[src/rhi/stream_pool.rs](../../src/rhi/stream_pool.rs) · [src/rhi/streaming.rs](../../src/rhi/streaming.rs)）：
   - RHI 不会为每个 64 KiB 页单独调用 Vulkan 分配显存，而是向驱动申请最多 **32 MiB 的大块 Slab**，内部切成 **512 个 64 KiB 槽位**，通过偏移量直接给着色器做 BDA（Buffer Device Address）寻址。
   - **租约（`Lease`）+ 时间线信号量（Timeline Semaphore）**：每个正在被某帧引用的页都持有一份 `Arc<Lease>`，只有当 GPU 的时间线明确推进到该帧退役之后，对应的物理槽才允许释放并复用（每帧最多退役 256 页，支持在线碎片整理搬迁，显存紧张时驱动压力水位 85% 触发冷页驱逐，降到 70% 退出）。

---

## 4. 一帧里的完整配合流程（把所有模块串起来）

1. **主线程（`Engine::tick`）**：
   - `Residency::update` 根据相机和角色位置，收割后台读好的 RLRP v3 区域包，通过 `PackageDependencyManager` 把网格注册进 `WorldAssets`，在 2 ms 预算内把近处对象激活进 `World::entities`（16 KiB 分块），远处对象休眠回 `region_changes`。
   - `Schedule` 推进物理与角色模拟，在 `TypedPool` 稠密列上零分配就地写入结果，并顺手往 `Entities::journal` 记账。
   - `SceneExtractor::snapshot` 拿着游标只读本帧变动（增量提取），与当前不可变 `World` 的 `Arc` 块和 `WorldAssets` 一起打包成只读 `Snapshot` 交给构建线程。
2. **构建线程（`FrameGraph` + `RDG`）**：
   - 调用 `select_stream` 在公平预算下分别向几何 `Streamer` 和纹理 `Streamer` 领取本帧已就绪的物理页租约与待上传列表，合并进 `Op::CopyImportedBuffers` pass。
   - 声明可见性、阴影、着色、后处理等所有 pass，由 RDG 编译依赖与屏障，输出 `FramePlan`。
3. **RHI 线程（`Backend`）**：
   - 在并行录制完场景命令缓冲后再向交换链请求下一张显示图像（避免阻塞 CPU 录制），把批量拷页、计算与渲染提交给 Vulkan 队列。
   - 上一帧在 GPU 完成退役后，通过单次非阻塞查询池读回 GPU 耗时，把 GPU 写出的缺页反馈送回 `Streamer`，并释放退役帧持有的 `Lease` 租约，形成闭环。

---

## 5. 新手常见疑问速查（FAQ）

- **问：为什么我修改了某个实体，渲染画面看起来慢或者触发了全量重建？**
  - 检查是否调用了 `world.entities.get_mut()` / `values_mut()`，或者插入了带非叶子资产字段的新实体。这些操作会作废 `journal`；日常更新应使用 `set_local`、`set_typed_component`、`set_setting`，动态网格资产应通过 `WorldAssets` 发布。
- **问：为什么玩家把箱子推走、走远再走回来，箱子还在新位置？**
  - 离开保留半径（10 m）休眠时，`lifecycle.rs` 会用零 JSON 序列化的 `unchanged_fields` 快速比对当前实体和原始原型，有改动的就写入 `world.region_changes`（按稳定 `Id` 记录）；走回来重新激活时自动叠加这份覆盖记录。
- **问：如果磁盘很慢，或者某个区域文件损坏了，游戏会卡死或崩溃吗？**
  - 不会。CPU 区域包每页独立做 SHA-256 校验，坏页只局部退避重试（默认 250 ms）且视觉上继续显示粗代理；GPU 细页未到达时自动渲染常驻根层或已就绪父级，待读完并拷贝完成后的下一帧再平滑替换。
- **问：以后看代码应该从哪几个文件入手？**
  - 场景与实体：[src/scene.rs](../../src/scene.rs) → [src/scene/entity_rows.rs](../../src/scene/entity_rows.rs) → [src/scene/changes.rs](../../src/scene/changes.rs)
  - 资产池：[src/assets/registry.rs](../../src/assets/registry.rs)
  - CPU 区域流送：[src/scene/regions.rs](../../src/scene/regions.rs) → [src/scene/regions/lifecycle.rs](../../src/scene/regions/lifecycle.rs) → [src/scene/regions/visual.rs](../../src/scene/regions/visual.rs)
  - GPU 虚拟页流送：[src/streaming.rs](../../src/streaming.rs) → [src/streaming/disk.rs](../../src/streaming/disk.rs) → [src/render/pipeline/stream_resources.rs](../../src/render/pipeline/stream_resources.rs) → [src/rhi/stream_pool.rs](../../src/rhi/stream_pool.rs)
