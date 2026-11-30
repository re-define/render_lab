# RDG 渲染依赖图与 Vulkan 1.4 RHI

渲染层由与后端无关的声明式依赖图 `rdg`（[src/rdg.rs](../../src/rdg.rs)）和基于 Vulkan 1.4 描述符堆（`VK_EXT_descriptor_heap`）与时间线信号量的执行后端 `rhi`（[src/rhi/mod.rs](../../src/rhi/mod.rs)）组成。

## RDG 编译、子资源追踪与 SPIR-V 反射

1. **声明式 Pass 与死节点裁剪**：各渲染阶段向 `Graph` 注册缓冲、图像（支持多级 Mip 与数组层）及 `Compute` / `ComputeIndirect` / `Raster` / `Mesh` / `RayTrace` 等操作。编译期从最终输出与历史保留资源反向可达性遍历，自动剔除未被消费的死 Pass（[rdg/compile.rs](../../src/rdg/compile.rs)）。
2. **细粒度字节区间与 `(mip, layer)` 子资源追踪**（[rdg/ranges.rs](../../src/rdg/ranges.rs)）：
   - 计算缓冲可通过 `Graph::buffer_ranges` 声明互不重叠的字节读写切片，消除同一缓冲不同区间间的伪写后读屏障。
   - 多级金字塔（如 Reverse-Z Hi-Z）可通过 `Graph::image_view` 绑定单级 Mip 视图，编译器按 `(mip, layer)` 二维矩形精确推导图像布局转换与内存屏障。
3. **纯 Rust SPIR-V 反射校验**（[rdg/spirv.rs](../../src/rdg/spirv.rs)）：编译期直接解析嵌入的 SPIR-V 字节码，校验着色器声明的描述符集绑定与 Push Constants 字节跨度是否与 RDG Pass 签名完全匹配，在提交 GPU 前拦截绑定错位。
4. **拓扑计划缓存**（[rdg/schedule_cache.rs](../../src/rdg/schedule_cache.rs)）：稳态帧在图拓扑与资源规格未变时直接命中缓存的 `Plan`，省去重复存活分析与屏障求解。

## Vulkan 1.4 RHI：内存别名、异步计算与管线缓存

- **瞬态缓冲与 `ImageArena` 图像别名**（[rhi/prepare.rs](../../src/rhi/prepare.rs)、[rhi/transient.rs](../../src/rhi/transient.rs)）：生命周期互不重叠的瞬态缓冲按容量兼容复用，瞬态图像在 `ImageArena` 中共享底层 `VkDeviceMemory` 块；跨帧持久资源（TAA 历史、GI 水塘、VSM 物理页池）按语义键绑定在独立帧槽历史中。
- **描述符堆与磁盘管线缓存**（[rhi/heap.rs](../../src/rhi/heap.rs)、[rhi/pipeline_cache.rs](../../src/rhi/pipeline_cache.rs)）：全管线使用 `VK_EXT_descriptor_heap` 直接写入缓冲设备地址与图像描述符，并持久化 Vulkan `VkPipelineCache` 加速冷启动管线创建。
- **基于 GPU 时间戳反馈的异步计算分流**（[rhi/queues.rs](../../src/rhi/queues.rs)）：RHI 维护滑动窗口 `PassCostHistory`，利用上一轮实测 GPU Pass 耗时评估将计算密集阶段（如 Hi-Z 构建、体素光栅、VSM 分配、GI 降噪）分流至独立异步计算队列能否缩短关键路径跨度（扣除跨队列信号量同步开销后仍有净收益才分流），亦可通过环境变量 `RENDER_LAB_QUEUE_MODE=graphics|async` 强制指定。
- **硬件能力自适应回退**：主渲染路径依赖射线查询（`VK_KHR_ray_query`）与网格着色器；硬件光追管线检视（`rays hardware`）仅在设备支持 `VK_KHR_ray_tracing_pipeline` 时启用，否则可无缝使用计算着色器光线检视（`rays software`）。

## 诊断、显存与 GPU 时间线导出

- 控制台输入 `rdg` 查看当前帧活跃 Pass、队列分配与瞬态别名复用率；输入 `memory [idle|alloc|driver]` 检视设备本地显存分项账本。
- 输入 `timeline target/trace.json`（[rhi/timeline.rs](../../src/rhi/timeline.rs)）可将最近一帧的多队列 GPU 硬件时间戳与时间线信号量等待关系导出为 Chrome Trace JSON，直接拖入 Perfetto 或 `chrome://tracing` 分析重叠度。硬件管线与多相机历史隔离验证见 [tests/render_pipeline.rs](../../tests/render_pipeline.rs)。
