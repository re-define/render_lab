# 从渲染依赖图到 Vulkan 提交

每个视图根据场景快照建立 `FrameGraph`。产生资源的 pass 和消费资源的 pass 用同一资源句柄描述其依赖。阶段名用于组织报告和估计队列开销，实际执行顺序由读写、显式父节点及跨帧可见副作用决定。[帧构建](../../src/render/pipeline.rs) · [图类型](../../src/rdg/types.rs)

几何、光追和光源的建图缓存随视图构建结束。公开的 `FrameProducts` 记录最终颜色、可见性、深度与运动句柄。需要检查当前姿态的光追几何时，读取 `FrameGraph::ray_surfaces()`。提交仍需保活的页租约与上传源由帧计划持有。[帧产品与编译](../../src/render/pipeline/frame_graph.rs) · [光追表面](../../src/render/accel.rs) · [帧绑定](../../src/render/pipeline/stream_resources.rs)

## 编译时检查

- 一个 dispatch 列出着色器、按 binding 编号顺序排列的资源与访问模式，以及 push 常量。编译器缓存静态 SPIR-V 的反射信息，检查入口、阶段、描述符集合、缓冲或图像类别、格式、读写方向与 push 范围。原子读改写要求读写权限。同一次派发先初始化再读取的工作区可声明为 `ComputeWriteThenRead`，着色器自身须保证先写后读的顺序。[反射](../../src/rdg/spirv.rs) · [校验](../../src/rdg/validate.rs)
- 缓冲可声明字节区间，图像视图可限定 mip 和数组层。编译器跟踪相交区间的冲突、初始化和布局，互不相交的写入可以独立进行。写入部分缓冲后的整段读取仍需覆盖所有字节的有效来源。[区间与屏障](../../src/rdg/ranges.rs)
- 帧编译保留呈现、设备端缓冲输出、读回、计数器、历史写入和显式外部副作用，从这些节点反向保留依赖。离屏吞吐测试用设备端缓冲输出保留最终着色链。没有消费者的临时工作可被裁剪。相同结构可以复用调度模板，当前资源规格、子区间和命令仍参与匹配。可设置 `RENDER_LAB_REFERENCE_RDG=1` 比较参考路径。[存活分析](../../src/rdg/liveness.rs) · [模板匹配](../../src/rdg/schedule_cache.rs) · [吞吐测试](../../examples/render_throughput.rs)

## 准备和执行

RHI 为图资源准备内存、描述符堆和管线。瞬态缓冲和图像按生命期及规格兼容性复用；跨帧持久资源由语义键标识。启动时，技术模块和材质可声明已知着色器供管线预热；构图线程还会为即将提交的计划补齐组合。用户直接驱动后端时可调用 `Backend::prewarm_plan`。首次遇到未预热的状态组合仍可能增加当帧延迟。[准备](../../src/rhi/prepare.rs) · [瞬态分配](../../src/rhi/transient.rs) · [管线](../../src/rhi/pipeline.rs)

帧槽布局变化时，相同前缀保留资源和描述符缓存，后缀按名称、所有者及同名出现次序重新匹配。设备堆扩容时建立新的缓存。缓冲以地址和逻辑范围作为绑定键，图像还检查格式、aspect、mip、层范围、视图类型与存储访问。资源物理分配及图的访问校验仍逐帧执行。[帧槽](../../src/rhi/slot.rs) · [描述符堆](../../src/rhi/heap.rs)

有些工作缓冲每帧的逻辑字节数会随可见实例数量变化。生产者可对普通瞬态缓冲调用 `Graph::retain_buffer_capacity(resource)`。每个帧槽在上一次使用结束后才能复用自己的分配。设备用途和放置要求必须匹配，着色器描述符绑定本帧的逻辑范围。保留物理容量不赋予内容跨帧有效性，追加列表每帧仍重置头部。标记的缓冲独占其绑定范围，分配出现内存压力时可按精确尺寸重试。当前使用者是当帧和前帧的蒙皮池，以及五个簇工作列表。[图接口](../../src/rdg.rs) · [分档及缩容](../../src/rhi/slot.rs) · [RHI 配置](../configuration.md)

队列成本估计使用 GPU 各 pass 的时间戳和 RHI 线程提交 Vulkan 批次的实测耗时。额外批次的 CPU 开销按视图平滑，单队列运行期间逐步回到初始估计，以便后续负载重新尝试并行。调度器比较独立计算带来的收益和交接开销，按显式依赖生成信号量等待与屏障。设备支持决定能否使用独立队列、内联查询、光追管线与硬件簇加速结构。Vulkan 后端检查网格着色器、描述符堆等必需特性，ReSTIR 在设备已启用的遍历方式中选择。[设备能力](../../src/rhi/device.rs) · [队列](../../src/rhi/queues.rs) · [光线策略](../../src/experiments/restir.rs)

## 驻留资源怎样跨帧交接

1. Streamer 在请求、上传和在途预算内选页，交出不可变的根数据或细页租约，以及本次允许的上传。丢弃尚未提交的帧会释放该帧的票据，下一次选择可以重试。已完成整组之前，消费者继续使用就绪祖先。[选页与上传许可](../../src/streaming.rs)
2. `FrameGraph` 建立逻辑资源，同时把租约、上传许可、读回接收器与图集版本放入随 `FramePlan` 移动的驻留绑定。RDG 只持有导入缓冲引用和指定的复制关系，校验字节范围、不可变性及传输限制。复制使用稳定的资源引用配回票据，裁剪前面的 pass 不影响对应关系。[帧绑定](../../src/render/pipeline/stream_resources.rs) · [资源检查](../../src/rdg/validate.rs)
3. RHI 在提交成功后登记时间线代次、队列和值，观察到复制完成或整帧退役后发布成功。分配或导入失败会通知 Streamer 回退或重试。租约同时校验所属设备，旧帧持有引用期间槽不会分给新页。[提交与等待](../../src/rhi/queues.rs) · [物理绑定](../../src/rhi/prepare.rs) · [退役](../../src/rhi/retire.rs)
4. 森林纹理图集按物理帧槽保存上次映射。只有写入和最终采样顺序允许、所有者与代次匹配、复制区域仍对应本次登记的映射时，才能跳过未改变的瓦片。回收图集图像前，设备端先排除仍在途的帧槽。[图集退役与复用](../../src/rhi/streaming.rs)

## 自定义网格绘制

`Shader::Mesh` 写整数可见性附件。需要浮点颜色输出时，使用 `Shader::MeshRaster(mesh, fragment, state)`，在位置零输出颜色，并创建与 `state.color` 匹配的附件。片元按 Reverse-Z 大于等于规则测试深度。加载已有附件进行透明绘制可采用以下组合。[状态与格式](../../src/rdg/types.rs) · [管线创建](../../src/rhi/pipeline.rs)

```rust
let state = RasterState {
    color: RasterColor::Rgba8,
    blend: RasterBlend::SourceOver,
    depth_write: false,
};
```

`SourceOver` 接收未预乘源颜色，另有 `Additive`、`Replace`；高动态范围可选 `Rgba32Float`。使用 `clear: false` 保留已有附件，`depth_write: false` 将深度声明为只读。着色器阶段、附件格式、混合与深度写入共同区分管线。资源格式、绑定顺序、push 常量布局与着色器字节码构成接口约定，场景 JSON 调节画质、预算与功能选择。[渲染接口](../../src/rdg/types.rs) · [实际状态测试](../../src/rhi/raster_tests.rs)

## 观察一帧

控制台 `rdg` 显示 pass 及依赖，`timeline target/trace.json` 导出带 GPU 时间戳的 trace，`memory alloc` 和 `memory driver` 分别检查本引擎分配与驱动视角。查找瓶颈时同时比对 CPU 构图、RHI 准备、GPU 时间和呈现等待。Citadel 的着色方式和通用页预算分别来自两个模块文件。[控制台](../../src/console.rs) · [时间线](../../src/rhi/timeline.rs) · [Citadel 配置](../../config/citadel.json) · [流送配置](../../config/streaming.json)

设置环境变量 `RENDER_LAB_PROFILE_GRAPH=1` 后，巡游基准的逐帧 JSON 附带 `build_stages_us`。几何分页总耗时包含目录核对、Streamer 的选择、复制登记和各资产页表绑定，父项与子项不可相加。需要所有页的消费者可以绑定完整地址表，虚拟几何只为本帧细层引用的页登记资源。待上传页在选择时登记复制依赖，旧帧的 lease 由渲染驻留对象和 RHI 持有。模板失效帧还记录首次结构差异和资源、pass 数量变化。正式吞吐测试在关闭该变量的独立进程中进行。[构图计时](../../src/render/pipeline/frame_graph.rs) · [驻留绑定](../../src/render/pipeline/stream_resources.rs) · [几何页目录](../../src/render/geometry/clusters/paging/catalog.rs) · [基准入口](../../examples/render_throughput.rs)
