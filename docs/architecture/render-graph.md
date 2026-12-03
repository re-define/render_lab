# 从渲染依赖图到 Vulkan 提交

每个视图根据场景快照建立 `FrameGraph`。产生资源的 pass 和消费资源的 pass 用同一资源句柄描述其依赖。阶段名用于组织报告和估计队列开销，实际执行顺序由读写、显式父节点及跨帧可见副作用决定。[帧构建](../../src/render.rs) · [图类型](../../src/rdg/types.rs)

## 编译时检查

- 一个 dispatch 列出着色器、按 binding 编号顺序排列的资源与访问模式，以及 push 常量。编译器缓存静态 SPIR-V 的反射信息，检查入口、阶段、描述符集合、缓冲或图像类别、格式、读写方向与 push 范围。原子读改写要求读写权限。同一次派发先初始化再读取的工作区可声明为 `ComputeWriteThenRead`，着色器自身须保证先写后读的顺序。[反射](../../src/rdg/spirv.rs) · [校验](../../src/rdg/validate.rs)
- 缓冲可声明字节区间，图像视图可限定 mip 和数组层。编译器跟踪相交区间的冲突、初始化和布局，互不相交的写入可以独立进行。写入部分缓冲后的整段读取仍需覆盖所有字节的有效来源。[区间与屏障](../../src/rdg/ranges.rs)
- 帧编译保留呈现、读回、计数器、历史写入和显式外部副作用，从这些节点反向保留依赖。没有消费者的临时工作可被裁剪。相同结构可以复用调度模板；当前资源规格、子区间和命令仍参与匹配。可设置 `RENDER_LAB_REFERENCE_RDG=1` 比较参考路径。[存活分析](../../src/rdg/liveness.rs) · [模板匹配](../../src/rdg/schedule_cache.rs)

## 准备和执行

RHI 为图资源准备内存、描述符堆和管线。瞬态缓冲和图像按生命期及规格兼容性复用；跨帧持久资源由语义键标识。启动时，技术模块和材质可声明已知着色器供管线预热；构图线程还会为即将提交的计划补齐组合。用户直接驱动后端时可调用 `Backend::prewarm_plan`。首次遇到未预热的状态组合仍可能增加当帧延迟。[准备](../../src/rhi/prepare.rs) · [瞬态分配](../../src/rhi/transient.rs) · [管线](../../src/rhi/pipeline.rs)

帧槽布局变化时，相同前缀保留资源和描述符缓存，后缀按名称、所有者及同名出现次序重新匹配。设备堆扩容时建立新的缓存。缓冲以地址和逻辑范围作为绑定键，图像还检查格式、aspect、mip、层范围、视图类型与存储访问。资源物理分配及图的访问校验仍逐帧执行。[帧槽](../../src/rhi/slot.rs) · [描述符堆](../../src/rhi/heap.rs)

有些工作缓冲每帧的逻辑字节数会随可见实例数量变化。生产者可对普通瞬态缓冲调用 `Graph::retain_buffer_capacity(resource)`。每个帧槽在上一次使用结束后才能复用自己的分配。设备用途和放置要求必须匹配，着色器描述符绑定本帧的逻辑范围。保留物理容量不赋予内容跨帧有效性，追加列表每帧仍重置头部。标记的缓冲独占其绑定范围，分配出现内存压力时可按精确尺寸重试。当前使用者是当帧和前帧的蒙皮池，以及五个簇工作列表。[图接口](../../src/rdg.rs) · [分档及缩容](../../src/rhi/slot.rs) · [RHI 配置](../configuration.md)

GPU 时间戳为队列成本估计提供历史样本。调度器比较独立计算带来的收益和交接开销，按显式依赖生成信号量等待与屏障。设备支持决定能否使用独立队列、内联查询、光追管线与硬件簇加速结构。Vulkan 后端检查网格着色器、描述符堆等必需特性，ReSTIR 在设备已启用的遍历方式中选择。[设备能力](../../src/rhi/device.rs) · [队列](../../src/rhi/queues.rs) · [光线策略](../../src/experiments/restir.rs)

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
