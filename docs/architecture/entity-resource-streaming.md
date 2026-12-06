# 区域实体与 GPU 页的生命周期

> 首次阅读可先看通俗图解版指南：[一文看懂 World、Entity、资源管理与流式推送](world-entity-assets-streaming-guide.md)。

Citadel 和 Windward 使用 CPU 区域目录选择摆放实例，再用 GPU 几何目录选择网格细节。同一原型的实例共享 GPU 页。[区域目录](../../src/scene/regions/archive.rs) · [场景页池](../../src/render/geometry/clusters/paging.rs)

## CPU 从兴趣源加载区域

| 阶段 | 输入 | 结果 |
| --- | --- | --- |
| 烘焙 | 作者对象键、原型、整数格及格内变换 | 每格边长 32 米。扇区边长由世界指定，默认 8 格，Windward 为 32 格，即 1,024 米。每个扇区共享一个内容寻址的 pack。格内按交互层、装饰层分别分页，每页上限 128 行。对象 ID 独立于格号、层号和行号。 |
| 打开与选页 | `directory-v4.json`、视点与角色位置 | 启动载入扇区头、共享原型和视觉包索引。后台按兴趣读取细页清单、纯碰撞原型和地形接触原型，再按页读取摆放行及高度样本。粗代理变换、视觉部件清单、地形和远景网格也按需读取。交互页记录盒体、胶囊及高度场变换后的水平范围，覆盖邻格的形体也能被查询。 |
| 读取与恢复 | 排序后的页号、范围与摘要 | 先派发角色接触，再派发可视细节与预取。同批同一 pack 只打开一次，连续的页合并为一次区间读取。每页分别校验 SHA-256。坏页独立退避重试，过期的位置请求不发布到当前视野。 |
| 交接 | 作者登记合并网格，或用 `set_cell_proxies_identified` 指定粗细两档共用的摆放键 | 远处以及近处细页缺失时使用整格代理。近处所需页全部就绪后，在同一个快照中整格切换为细层。一一对应的树、建筑和人物保留同一 ID。已迁出的演员在其新位置绘制。 |
| 模拟与保存 | 每个角色的当前位置、短期预测位置和已就绪页 | 进入激活范围的交互对象提升为实体，离开保留范围后释放。按对象 ID 记录修改及删除。移动后的覆盖按其新位置建立空间索引。 |

新烘焙的摆放页使用 RLRP v3。每页单独进行 LZ4 压缩，文件中的页首和解压后的键、原型、变换三列按 16 字节对齐。读取时验证扇区坐标、行数、压缩长度和列数据摘要。两个共享 I/O 工作线程服务所有世界。视觉扇区通过内容键共享网格，最后一个扇区释放引用后，槽位增加代次再复用。旧快照继续持有其不可变资源。[页格式](../../src/scene/regions/pack.rs) · [区域 I/O](../../src/scene/regions/io.rs) · [资产句柄](../../src/assets/registry.rs)

GPU 细页以 64 KiB 为单位从最多 32 MiB 的缓冲中分配。图中引用的是具体子区间，设备复制、间接命令和着色器地址都加上页偏移。便携上传路径使用持久映射的环，未退役的切片继续占用空间，环满时使用独立缓冲。显存统计区分已提交 slab 和有效页，并报告设备预算与使用量。[设备页池](../../src/rhi/stream_pool.rs) · [上传环](../../src/rhi/ring_staging.rs) · [预算读取与淘汰](../../src/rhi/streaming.rs)

每个世界的区域层在派发目录、摆放、粗代理和视觉任务前，从同一份 CPU 暂存预算预留字节。默认上限为 96 MiB，可在配置中修改。主线程接受、丢弃或处理失败回包时归还额度。计价涵盖文件输入和解码预留，已发布的世界组件、共享资源和驱动显存另行统计。超过上限的单包进入可诊断的失败状态，普通竞争留待后续帧。[预算与配置](../../src/scene/regions/staging.rs) · [流送配置](../../config/streaming.json)

`pending` 统计异步 I/O，`deferred_rows` 统计本帧因行数或时间预算延后的激活、休眠行数。测试等待分区稳定时同时检查两项。`activated` 和 `hibernated` 分别统计本次完成激活和休眠的根放置数。视觉兴趣窗口按格缓存页段，细页就绪数量同时服务于粗细切换和覆盖统计。驻留器通过两个版本游标跟踪活跃行及休眠覆盖层，按变更 ID 检查粗细代理缓存。整批原始行编辑或读者落后于日志保留窗口时，重新核对驻留页。[行预算与计数器](../../src/scene/regions.rs) · [代理变化](../../src/scene/regions/proxy_membership.rs)

主线程通过 `advance_drivers` 收集运动驱动、区域角色和线性刚体。驻留器先检查这一批角色的位置与 ID，再更新格归属。当前帧和上一帧各复用一份连续位置数组，按 ID 查到该角色的采样范围。原点平移时同步移动预测历史；使用匿名位置调用 `advance` 后，下一次具名更新重新建立速度历史。[角色采样与分区归属](../../src/scene/regions/actors.rs)

相机、角色当前位置和预测位置分别决定可见页、当前接触页和预取页。仍有缺页或待激活的碰撞对象时，`region_contact_ready(id)` 单独阻塞受影响的角色。匿名来源通过接触时钟整组等待。激活和休眠各有行数上限，共用本次生命周期处理的时间预算，队列非空且行数上限允许时各可先处理一行。已删除实体等待休眠预算期间跳过接触检查。相机覆盖和读盘失败可通过 `missing_visual`、`failed_pages` 和 `page_errors()` 查看。[兴趣选页](../../src/scene/regions/interest.rs) · [生命周期预算](../../src/scene/regions/lifecycle.rs) · [回归测试](../../src/scene/regions/tests.rs)

`Placement::in_cell` 接受 `[i64; 2]` 和格内矩阵。跨越相邻格会自动换入页。需要主动维护浮点精度时，在帧边界调用 `Engine::rebase_regions`，并从独立副相机的 target 减去返回的位移。引擎同步更新主相机、轨线、根变换、插值、播放状态及接触缓存。应用可以用 `register_region_rebase` 接入含有绝对坐标的组件，载入存档后应随模块重新注册。已卸载修改保留原始坐标帧，在下次提升时才换算。[原点变换](../../src/scene/regions/origin.rs) · [差量索引](../../src/scene/regions/overlays.rs)

## 区域角色与往返验收

带 `CHARACTER_BODY` 或 `LINEAR_BODY` 的交互原型进入独立的角色页。相机和外部模拟来源在 `actor_radius` 内唤起角色，默认 80 米。提前准备好接触页和碰撞实体的角色可在唤起当帧移动。其余角色等待就绪后恢复运动。区域角色自身不会无限维持所在格的驻留。带 `Instance` 的活动角色走普通场景提取，休眠时保留稳定 ID、所在整数格和组件状态。运动完成后 `complete_actor_step` 更新格归属，`region_actor_cell` 与 `live_actors_in_cell` 可分别查询对象和格。相机接近迁移目的地时，角色从目的地差量恢复。删除或搬移静态物件会使来源格旧的合并网格失效，直到可见细节能反映编辑。[区域驻留](../../src/scene/regions.rs) · [移动物件测试](../../src/scene/regions/tests.rs)

Windward 每个沿线格配置 8 人，在 384 个格中分布 3,072 名普通居民。4 种职业服装共用两种体型，每种体型从同一套关节步态烘焙 24 个相位网格。近处角色根据 Mover 解算的实际前进距离选择相位，并参与胶囊分离与地面支撑。活动角色通过 `engine.regions.proxy_mesh` 提交相位绑定，休眠时保存根变换与相位。[人群参数](../../config/windward-residents.json) · [人群步态与巡游](../../src/experiments/windward/crowd.rs)

远处居民使用 `register_proxy_motion` 注册的轻量表现。它在当前粗级或细级的同一人物代理上按世界时钟、稳定 ID 和已存位置采样短程巡游，只更新渲染变换与网格绑定。超过交互保留范围后用 16 至 28 米过渡带逐渐增加偏移、转身和步幅，返回时收敛到角色接管的根和姿态。统计中的 `active` 只计近区模拟实体，`in_frustum` 计人物中心在视锥内的近远代理，`walking_in_frustum` 还要求有非零实测 Mover 速度。遮挡后的像素数量应结合录像判断。[区域运动接口](../../src/scene/regions.rs) · [实际视点普查](../../src/experiments/windward/crowd.rs)

Windward 的 CPU 验收按 30 Hz 驱动实际视点、区域工作线程和现场固定步模拟，连续运行两轮各 90 秒，包含首末采样，共 5,402 条逐帧记录。采用内侧车道回程轨线。两轮第 63.0 秒的相机局部坐标均为 `(939.00, 9.04, 11.50)` 米。第一轮启动时摆放页驻留为空，第二轮沿用工作线程和文件缓存。这项测量涵盖 CPU 流送、实际网格和材质绑定、以及可视距离内每一格是否有海面、路面或山体几何。最终遮挡、着色和屏幕像素需结合渲染录像检查。[逐帧脚本](../../src/experiments/windward/streaming_acceptance.rs) · [验收汇总](../../captures/windward-reach/cpu-regions.json)

| 本次 CPU 验收 | 起始驻留为空的往返 | 复用工作线程的第二次往返 |
| --- | ---: | ---: |
| 请求并发布的区域页 | 456 | 386 |
| 已发布摆放负载（字节） | 271,296 | 230,880 |
| 在途页峰值 | 8 | 4 |
| 缺少所需细页的峰值 | 44 | 0 |
| 同时采用粗代理的格数峰值 | 55 | 25 |
| 缺基础地形、缺绘制绑定、读失败 | 各 0 | 各 0 |

巡检员在 `[31255, -31248]` 与 `[31256, -31248]` 之间跨过同一条 1,024 米扇区边界四次。巡检员和货箱均休眠、复醒两次，复醒帧的位置偏差均为 0 米，巡检员的动画相位与累计行程也逐值相等。货箱从 0.84 米落至 0.50 米，在全部有状态样本中的最低高度为 0.50 米。读盘时序会影响具体细页完成帧，重测应对照状态与连续性判据。[验收汇总](../../captures/windward-reach/cpu-regions.json)

PowerShell 可用以下命令复测。逐帧文件写到 `target/windward-region-trace/frames.jsonl`，同目录的 `summary.json` 汇总两轮结果。

```powershell
$env:RENDER_LAB_ASSET_CACHE = 'target/windward-region-assets'
$env:WINDWARD_REGION_TRACE_DIR = 'target/windward-region-trace'
cargo test --release --locked --lib windward_streaming_acceptance -- --ignored --nocapture --test-threads=1
```

## GPU 从反馈选择可绘制细节

1. 烘焙器把常驻粗级放在根缓冲，将细化数据写入 64 KiB 对齐的 `.pages` 文件；配套 `.index` 保存每个细节级别的文件偏移、大小或根内偏移。打开时验证偏移、长度和文件边界。[页包](../../src/streaming/package.rs)
2. 场景页池按文件路径合并多个资产，给每个可流送单元分配全局编号。上次退役帧的反馈按投影误差收益和等待帧数排序。细单元把请求优先级传给所有必需祖先，先给粗单元预留可容纳完整单元的空间，再排细单元的各页。上次反馈的 GPU 耗时超过目标时，本帧复制最多一页。`upload_pages` 为 0 时暂停复制。[预算分配](../../src/streaming/policy.rs) · [反馈与派发](../../src/streaming.rs)
3. 文件工作线程在后台准备数据。只有页完整并可绑定时，视图才发布新级别，否则继续使用已就绪祖先或常驻根。RDG 表示页复制和地址表引用。租约使 GPU 在途帧引用的槽位保持有效，直到完成信号允许复用。[文件读取](../../src/streaming/disk.rs) · [页复制与退役](../../src/rhi/streaming.rs)
4. 通过区域原型绑定，CPU 区域代理引用已有的簇网格与材质，与直接放入场景的实例共享几何页。共享虚拟纹理库（`material::streamed`）采用相同 64 KiB 文件页协议与全局 `DiskIoService::shared()`，并在增量新增纹理时原地重映射保留驻留租约。[虚拟几何与虚拟纹理](../algorithms/virtual-resources.md)

## 配置、存档与无缝大地图切换

几何资产集合变化时，后台读盘使用每次打开包时分配的身份。GPU 反馈使用当前目录的紧凑编号。切换目录或地图后，共同资产保留同一 64 KiB 物理页租约与已校验的 `.clod` 归档，已发出的读取仍可提交到正确的新编号，退役帧的反馈只进入旧目录。短时间离开的包可保留到 `cache_frames`，压力下优先回收冷页。物理池容量或在途上限变化时原地扩缩容，不重建流送器或丢弃驻留页。[簇页池](../../src/render/geometry/clusters/paging.rs) · [归档缓存](../../src/render/geometry/clusters/archive.rs) · [异步文件源](../../src/streaming/disk.rs)

运行时地图切换通过后台工作线程 `lab-map-load` 完成新世界的加载、模拟装配、着色器预热以及出生点周围区域可视/接触页的预取，当前地图在此期间继续全速更新与渲染；就绪后在帧边界原子交换世界、提取器与调度器（递增 `world_epoch`）。场景内也可放置 `MapPortal` 空间传感器，在外圈 `preload_distance` 自动启动后台预热，进入内圈触发体时无缝完成切换并继承行进速度与视角朝向。同一地图内远离局部原点超过 `auto_rebase_cells`（默认 32 格，即 1,024 米）时，引擎自动触发浮动原点平移，同步平移时域历史（TAA/DLSS、ReSTIR、GI-1.2 世界体素原点、GPU 发丝）、双阶段 Hi-Z 投影、锚定 VSM Clipmap、风动相位以及碰撞 BVH 与区域驻留代理，避免画面或物理跳变。[地图切换与传送门](../../src/engine/transition.rs) · [控制台命令 `open` / `regions` / `rebase`](../../src/console.rs) · [大世界边界与演进路线](seamless-large-world.md)

区域簇实例按不可变代理页驻留。每个视图保存按原型分组的模型表。相机移动时提交连续的候选范围，只有与距离边界相交的混合组需要逐行检查。GPU 从模型、材质与范围生成剔除、着色和运动记录。页重排沿用原行的历史标识，换页、原点平移和刚体代理与活动实例交接时按摆放身份查前身。两个视图可独立选择不同范围，区域专用材质沿用场景材质表。[驻留与选取](../../src/render/geometry/clusters/gpu/regions.rs) · [GPU 表生成](../../shaders/geometry/cluster_tables.slang) · [跨帧身份](../../src/render/post.rs)

`streaming.json` 的 `shared` 给同一渲染图内的几何、虚拟纹理和立面文件流送设定合计上限，默认每帧 192 个读请求、160 个 64 KiB 页复制。各模块同时执行各自的更小上限，扣除实际发出的工作。阴影页由 GPU 根据脏页重绘，多个 VSM 在同一视图合计最多预留 128 次更新。RHI 的流送内存准入默认 256 MiB，`RENDER_LAB_STREAM_BUDGET_MIB` 可覆盖；常驻根及阴影深度图有各自的分配语义。[预算配置](../../config/streaming.json) · [VSM 分配](../../src/render/lighting/shadows.rs)

通用 CPU 策略在 `streaming.json` 的 `regions` 下。内置参数为 48 米可视半径、零预取外圈、7 米激活和 10 米保留。每次更新分别最多处理 64 次提升和 64 次降级，行操作的时间目标为 2 毫秒，摆放页最多挂起 24 页；读错后等待 250 毫秒重试。已注册格代理的默认细节距离为可视半径的 60%，角色按最近移动方向预取 0.25 秒，最远 24 米。下一步位置参与接触检查。相机附近即将激活的 NPC 也能在进入模拟范围前预取支撑页。时间检查位于行操作之间，单次操作可以超过目标。普通文件页预算、共享簇页预算与虚拟纹理预算分别由 `streaming.json` 的 `pages`、`cluster_pages` 和 `texture_pages` 提供，并在 `shared` 限额下通过公平防饿死仲裁共享配额。[流送配置](../../config/streaming.json)

Citadel 新场景用自身预设的 280 米可视半径、48 米预取外圈，以及 1024 页的几何池。世界保存自己的可视范围和显式几何页预算。旧目录缺少兴趣距离时采用当前通用默认值。运行部署可用 `RENDER_LAB_CONFIG_DIR` 指定模块文件目录，修改配置后重新装配场景。磁盘页大小、区域格和行记录属于现有文件格式，改变这些参数需要对应版本与迁移。[Citadel 预设](../../config/citadel.json) · [配置读取](../../src/config.rs)

验证区域缺页隔离、恢复、存档与传送可以运行 `cargo test --release --locked --lib scene::regions::tests`。GPU 页反馈的 CPU 测试在 `cargo test --release --locked --lib streaming::`。

## 发布、快照与物理内存的所有权

- 区域 I/O 工作线程校验目录、解压 RLRP 摆放列并构建不可变资产。同一世界的视觉扇区按内容键共享解码结果，主线程通过带代数的句柄发布资产并维护扇区引用计数。最后一个扇区卸载后，旧快照仍持有它读取的资产。[区域读取与发布](../../src/scene/regions/visual.rs) · [资产注册表](../../src/assets/registry.rs)
- 实体行将持久 `Id` 与运行时 `EntitySlot { slot, generation }`、24 字节 `SlotMeta` 解耦，按 `(region, signature)` 打包进约 16 KiB 的写时复制块（每块上限 64 行，自带 `dirty: u64` 脏位与平坦 `group_id` 索引）。类型化组件使用稠密列与稀疏 ID 索引，并支持批量移除避免 JSON 降级；调度器复用 `UndoArena` 记录、姿态与单时钟 `substep_history` 哈希表，逆序恢复失败子步写入。[实体块存储](../../src/scene/entity_rows.rs) · [组件列](../../src/scene/pool.rs) · [子步提交](../../src/engine/schedule/context.rs)
- 流式物理页大小为 64 KiB。每个标准 slab 提供 512 个页槽，`StreamPageCounters` 分别统计创建、销毁、搬迁与退役页数。在线压缩向已有的早期 slab 搬迁不可变页，每批最多 8 页。复制等待原上传完成，读者等待新地址的复制信号。旧提交与搬迁作业分别持有源区间，最后一次使用结束后才能复用。[页池与搬迁](../../src/rhi/stream_pool.rs) · [队列时间线](../../src/rhi/queues.rs)


区域资源包使用 RLRP v3（kind 1 纯摆放页、kind 2 含 16 字节对齐 SHA-256 内容依赖表），在页头记录格坐标，按列存放放置 ID、原型编号、矩阵及依赖记录。读取端校验版本、解压长度和 SHA-256；`PackageDependencyManager` 与 `WorldAssets` 统一处理打开、取消、晚到回包丢弃、缺依赖原子回滚和卸载引用归零回收。[区域文件](../../src/scene/regions/archive.rs) · [二进制包与依赖租约](../../src/scene/regions/pack.rs) · [类型化资产池](../../src/assets/registry.rs)

变更跨区时，主线程按每 tick 的行数和时间预算激活或休眠实体，并在 `set_actor_cell` 中将角色与预制体成员迁移至目标区域块（保持 `Id` 与 `EntitySlot` 稳定）。休眠前比对原型并记录已修改的状态，再注销碰撞、模拟和渲染绑定。单体卸载可在序列化失败时保留活跃实例，跟随区域的快照和在途 GPU 页面独立退役。[实体生命周期](../../src/scene/regions/lifecycle.rs) · [跨区域状态](../../src/scene/regions.rs) · [实测](../citadel-benchmark.md)


区域根和活跃记录按运行时 `(region, signature)` 存放在 16 KiB 写时复制块中。驻留器按块分组选出要休眠的根；完整命中的干净叶子块直接整块解挂 `Arc<Chunk<Entity>>`，旧快照继续持有原块，并递增值位代数使旧 `WeakPlacement` 立即失效。带扩展组件或预制体成员的根先准备存档，成功后批量注销绑定并退役。已从实体集合删除的摆放仍走删除标记和粗代理失效流程。[实现](../../src/scene/regions/lifecycle.rs) · [待办与实测](refactor-progress.md)

## 当前内存边界

| 生命周期 | 所有者和释放条件 |
| --- | --- |
| 读盘待上传 | 可移植文件后端从 CPU 的 64 KiB 页池借块。页载荷持有准入凭据，最后一个读者释放后归还。后台区域工作池与 GPU 文件页队列各自记账。[CPU 页池](../../src/streaming/disk.rs) · [区域 I/O](../../src/scene/regions/io.rs) |
| 跨队列 GPU 上传 | 可映射环保存 CPU 写入，帧槽引用覆盖提交和回收。环无法容纳一次请求时可用独立缓冲。流式设备页、跨槽瞬态区间和持久缓冲分别跟踪。[上传环](../../src/rhi/ring_staging.rs) · [瞬态堆](../../src/rhi/transient_heap.rs) |
| 长寿命 GPU 资源 | TLSF 按 Vulkan 内存类型分配，缓冲与最优布局图像分池。大分配和驱动强制要求的独占分配走独立路径。驱动压力从 85% 水位进入，在 70% 水位附近退出。[分配器](../../src/rhi/allocator.rs) · [驱动预算](../../src/rhi/streaming.rs) |
| 常驻 CPU 资产 | `World::assets()` 提供按内容键（SHA-256）索引的 6 类独立 `Arc` 带代数资产池（普通网格、簇网格、纹理、材质、骨架、动画片段），视觉扇区与 RLRP v3 区域包直接发布至 `WorldAssets` 而不写入非叶资源实体，保持 `Entities::journal` 有效并在最后一份租约释放后递增槽位代数复用。历史兼容资源实体与存档仍保留序列化往返。[资源注册表](../../src/assets/registry.rs) · [视觉扇区](../../src/scene/regions/visual.rs) · [组件表示](../../src/scene/component_set.rs) |
