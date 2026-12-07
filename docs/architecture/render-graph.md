# 从渲染依赖图到 Vulkan 提交

每个视图根据场景快照建立 `FrameGraph`。产生资源的 pass 和消费资源的 pass 用同一资源句柄描述其依赖。阶段名用于组织报告和估计队列开销，实际执行顺序由读写、显式父节点及跨帧可见副作用决定。[帧构建](../../src/render/pipeline.rs) · [图类型](../../src/rdg/types.rs)

几何、光追和光源的建图缓存随视图构建结束。公开的 `FrameProducts` 记录最终颜色、可见性、深度与运动句柄。需要检查当前姿态的光追几何时，读取 `FrameGraph::ray_surfaces()`。提交仍需保活的页租约与上传源由 `FrameSubmission`（在渲染层别名为 `FramePlan`）持有，其纯执行元数据位于 `rdg::execution`，RHI 仅依赖 `rdg` 与 `streaming`、对 `render` 零反向依赖。[帧产品与编译](../../src/render/pipeline/frame_graph.rs) · [执行契约](../../src/rhi/execution.rs) · [光追表面](../../src/render/accel.rs) · [帧绑定](../../src/render/pipeline/stream_resources.rs)

## 编译时检查

- 一个 dispatch 列出着色器、按 binding 编号顺序排列的资源与访问模式，以及 push 常量。编译器通过 `VALIDATE_CACHE` 缓存静态 SPIR-V 的反射与绑定校验结果，检查入口、阶段、描述符集合、缓冲或图像类别（支持 `STORAGE_IMAGE`、`FragmentSample` 与 2D/2DArray/3D/Cube 图像）、格式、读写方向与 push 范围；材质特定绑定布局校验保留在 `render::material`。原子读改写要求读写权限。同一次派发先初始化再读取的工作区可声明为 `ComputeWriteThenRead`，着色器自身须保证先写后读的顺序。[反射](../../src/rdg/spirv.rs) · [校验](../../src/rdg/validate.rs)
- 缓冲可以声明字节区间。编译器跟踪相交区间的冲突和初始化，部分写入后读取整段需要覆盖全部字节。图像元数据统一收拢于 `Graph` 的稠密 `ResourceMeta` 表，支持 `ComputeImageWrite` / `ComputeImageReadWrite`（`GENERAL` 布局转换）消除 DLSS 与 Compute 体素的全屏 `WritePixels` 拷贝，并在 `Post` 阶段体素 DDA 追踪前通过 `brick_seed_merge` 合并 `Post` 三角深度。[图存储](../../src/rdg.rs) · [区间与屏障](../../src/rdg/ranges.rs)
- 帧编译保留呈现、设备端缓冲输出、读回、计数器、历史写入和 SDK 的可见副作用，从这些节点反向保留依赖。`liveness::cull` 在裁剪死 pass 后通过 `rebuild_barriers_and_usage` 精确重算存活 pass 的布局转换屏障与图像用途；相同结构复用共享 `Arc<Template>` 调度模板，支持 `begin_scope`/`end_scope` 分层标注与自定义校验器。[存活分析](../../src/rdg/liveness.rs) · [模板匹配](../../src/rdg/schedule_cache.rs) · [吞吐测试](../../examples/render_throughput.rs)

## 准备和执行

RHI 通过 `RhiBackend` Trait（含无 Vulkan 依赖的 `NullRhiBackend`，支撑 `Engine::open_headless`）与类型化 `WindowHandle` 执行帧计划，为图资源准备内存、描述符堆和管线。`PipelineLibrary` 按 `(Shader, binding_count, Option<GraphicsPipelineDesc>)` 键控，支持 `VertexFragment`、`TaskMesh`、自定义混合/剔除/多格式附件；录制阶段将连续兼容 `Op::Draw` 合批进单个 `vkCmdBeginRendering`/`EndRendering`；`QueueFamilies` 显式发现独立 Async Compute 与 Transfer 队列族；动态 BLAS/TLAS/簇 AS 复用每帧槽池化 `as_scratch` 缓冲（≥ 16 MiB 时按 16 MiB 步进对齐扩容，避免大尺寸 2× 翻倍超配）。跨帧持久资源按 `ViewId` 隔离并在 `HISTORY_GRACE_FRAMES` 宽限期内与 `Timelines.histories` 同步保留。[后端接口](../../src/rhi/backend.rs) · [准备](../../src/rhi/prepare.rs) · [瞬态分配](../../src/rhi/transient.rs) · [管线](../../src/rhi/pipeline.rs)

帧槽布局变化时，相同前缀保留资源和描述符缓存，后缀按零分配类型化结构键 `SlotKey`（`Explicit`、`History`、`Scratch`、`ClusterCache`（按输出 `StorageKind` 哈希隔离显式三角 CLAS 与显式 `TriangleClusterTemplates` 模板缓存）或由存储类型与静态着色器/操作角色哈希生成的 `Structural`）重新匹配；`FrameSlot` 仅为着色器实际绑定的资源分配紧凑的 `descriptor_slots` / `storage_slots`（传输专用缓冲零描述符开销）。设备堆扩容时建立新的缓存。[帧槽](../../src/rhi/slot.rs) · [描述符堆](../../src/rhi/heap.rs)

设备只写且满足容量门槛的临时缓冲从跨帧槽堆分配子区间。RDG 的向量时钟决定帧内哪些资源可共享区间，帧间的最后一个引用随提交退役后归还。最优平铺图像按内存类型进入独立堆，图像绑定同时满足内存要求和别名区间对齐。同一帧槽再次使用同一描述与绑定时复用图像及视图。[区间分配](../../src/rhi/transient_heap.rs) · [生命周期规划](../../src/rhi/transient.rs)

簇追加列表在跨槽共享的可映射缓冲堆中获得互不重叠的区间，每次使用只初始化 16 字节的计数头。消费者的描述符始终绑定本帧的逻辑范围，旧帧在队列完成前持有原区间。工作缓冲的大小由当帧任务决定。静态轮廓、区域模型和材质行按页上传，GPU 通过页地址和页内索引读取，修改一页时可以复用其余页。[图接口](../../src/rdg.rs) · [帧槽](../../src/rhi/slot.rs) · [分页表寻址](../../shaders/common/paged_table.slang) · [RHI 配置](../configuration.md)

队列成本估计使用 GPU 各 pass 的时间戳和 RHI 线程提交 Vulkan 批次的实测耗时。额外批次的 CPU 开销按视图平滑，单队列运行期间逐步回到初始估计，以便后续负载重新尝试并行。调度器比较独立计算带来的收益和交接开销，按显式依赖生成信号量等待与屏障。设备支持决定能否使用独立队列、内联查询、光追管线与硬件簇加速结构。Vulkan 后端检查网格着色器、描述符堆等必需特性，核心 ReSTIR 在设备已启用的遍历方式中选择。[设备能力](../../src/rhi/device.rs) · [队列](../../src/rhi/queues.rs) · [光线策略](../../src/render/lighting/restir.rs)

## 驻留资源怎样跨帧交接

1. Streamer 在请求、上传和在途预算内选页，交出不可变的根数据或细页租约，以及本次允许的上传。丢弃尚未提交的帧会释放该帧的票据，下一次选择可以重试。已完成整组之前，消费者继续使用就绪祖先。[选页与上传许可](../../src/streaming.rs)
2. `FrameGraph` 建立逻辑资源，同时把租约、上传许可、读回接收器与图集版本放入随 `FramePlan` 移动的驻留绑定。RDG 只持有导入缓冲引用和指定的复制关系，校验字节范围、不可变性及传输限制。复制使用稳定的资源引用配回票据，裁剪前面的 pass 不影响对应关系。[帧绑定](../../src/render/pipeline/stream_resources.rs) · [资源检查](../../src/rdg/validate.rs)
3. RHI 在提交成功后登记时间线代次、队列和值，观察到复制完成或整帧退役后发布成功。分配或导入失败会通知 Streamer 回退或重试。租约同时校验所属设备，旧帧持有引用期间槽不会分给新页。[提交与等待](../../src/rhi/queues.rs) · [物理绑定](../../src/rhi/prepare.rs) · [退役](../../src/rhi/retire.rs)
4. 森林纹理图集按物理帧槽保存上次映射。只有写入和最终采样顺序允许、所有者与代次匹配、复制区域仍对应本次登记的映射时，才能跳过未改变的瓦片。回收图集图像前，设备端先排除仍在途的帧槽。[图集退役与复用](../../src/rhi/streaming.rs)

## 几何、透明和显示输出

网格着色器写入整数可见性附件和 Reverse-Z 深度。材质解析生成线性 RGBA32F 场景色，透明片元在线性空间合成，时域处理后由显示通道执行一次 ACES 曲线与 sRGB 编码。选择高亮等显示叠加使用最终显示色。自定义材质的场景色输出需要匹配浮点四分量 ABI。[几何管线](../../src/render/pipeline.rs) · [透明合成](../../shaders/materials/blend_resolve.slang) · [显示转换](../../shaders/post/tone_map.slang)

从提交 `68912c8` 至今，构建目标持续收敛，并已全面迁移为纯 Slang（`slangc`，统一存放在 `shaders/` 分类目录，共 168 个 `.slang` 源文件，经 [shaders/manifest.toml](../../shaders/manifest.toml) 声明产出 169 个 SPIR-V 目标，全部通过 `spirv-val --target-env vulkan1.2` 与纯 Rust 反射校验）。各子系统算法通过 `FrameBlackboard` 与 `PipelineModules` 统一接入 RDG。单帧内同一流送器的 64 KiB 页拷贝合并为单个 `Op::CopyImportedBuffers` 传输 pass，命令录制并行执行于交换链 `acquire` 之前，NGX 句柄与旧交换链按时间线延迟退役，单帧槽合并单一查询池读回。[着色器清单](../../build.rs) · [Slang 与模块化接口架构](slang-modules-particles.md) · [时域输出](../../src/render/post.rs) · [批量拷页](../../src/render/pipeline/stream_resources.rs)

## 观察一帧

控制台 `rdg` 显示 pass 及依赖，`timeline target/trace.json` 导出带 GPU 时间戳的 trace，`memory alloc` 和 `memory driver` 分别检查本引擎分配与驱动视角。查找瓶颈时同时比对 CPU 构图、RHI 准备、GPU 时间和呈现等待。Citadel 的着色方式和通用页预算分别来自两个模块文件。[控制台](../../src/console.rs) · [时间线](../../src/rhi/timeline.rs) · [Citadel 配置](../../config/citadel.json) · [流送配置](../../config/streaming.json)

设置环境变量 `RENDER_LAB_PROFILE_GRAPH=1` 后，巡游基准的逐帧 JSON 附带 `build_stages_us`。几何分页总耗时包含目录核对、Streamer 的选择、复制登记和各资产页表绑定，父项与子项不可相加。需要所有页的消费者可以绑定完整地址表，虚拟几何只为本帧细层引用的页登记资源。待上传页在选择时登记复制依赖，旧帧的 lease 由渲染驻留对象和 RHI 持有。模板失效帧还记录首次结构差异和资源、pass 数量变化。正式吞吐测试在关闭该变量的独立进程中进行。[构图计时](../../src/render/pipeline/frame_graph.rs) · [驻留绑定](../../src/render/pipeline/stream_resources.rs) · [几何页目录](../../src/render/geometry/clusters/paging/catalog.rs) · [基准入口](../../examples/render_throughput.rs)
