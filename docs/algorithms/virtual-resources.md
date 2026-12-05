# 虚拟几何页与虚拟纹理流送

`Streamer` 的驻留单元由消费者定义，可以是一组簇的全部细节数据，也可以是一块纹理瓦片。一个单元可跨多个 64 KiB 文件页。渲染绑定选择完整可用的级别；只有部分细页到达时保留可绘制的祖先。主视图和辅助视图可以贡献需求，退役后合并反馈。所有 `Streamer` 共享全局唯一的 `DiskIoService::shared()` 后台线程与封顶 8 MiB（128 × 64 KiB）的宿主块池，单帧内同批次拷页合并为单个 `Op::CopyImportedBuffers` 传输 pass。[文件格式](../../src/streaming/package.rs) · [反馈](../../src/streaming/feedback.rs) · [共享磁盘服务](../../src/streaming/disk.rs)

## Citadel 共享几何页池

`.clod` 档案描述三角簇、体素砖和细化组。达到分页条件的 v2 档案还关联同目录的 `.pages` 与 `.index`。粗级常驻，细化组打包成可流送单元；小资产也可完全常驻。场景按资产路径去重后，统一分配物理页和全局单元 ID。GPU 的组驻留位向祖先闭合，进而决定本帧可以使用的 DAG 切面。多个建筑实例只需为共享细节读一次文件。[档案读写](../../src/render/geometry/clusters/archive.rs) · [分页烘焙](../../src/render/geometry/clusters/paging/cook.rs) · [场景页池](../../src/render/geometry/clusters/paging.rs)

细化请求给所需的粗级祖先同等优先级。池先为祖先、再为子单元预留整组物理页，多个请求共享的祖先只计费一次。装不下子单元或上传尚未完成时，渲染继续使用已就绪的父组。页读取失败后，相关单元及其后代在重试间隔内退出竞争，其余分支仍可使用池容量。受限的池中，同优先级单元按等待时间和稳定编号排序。当前选择全部完成并保留至少一个缓存间隔后，仍在等待的同级请求可以重新竞争。GPU 已提交的帧持有页租约，退役后才能复用对应存储。[调度策略](../../src/streaming/policy.rs) · [上传与租约](../../src/streaming.rs)

簇预算 `cluster_pages` 中，`requests=0` 暂停新磁盘读取，`upload_pages=0` 暂停新的 GPU 拷贝。这两个单帧限额可以在运行中调整，已驻留页可继续使用。`pool_pages=0` 只保留常驻粗层，完全驻留的小资产可照常绘制。`in_flight` 必须为正数。观察 `Virtual cluster page uploads` 可知本帧提交了几页，`Virtual cluster units resident` 统计物理数据已就绪的单元，`Virtual cluster drawable streamed groups` 则统计本帧组表中自己和所有祖先都已就绪的非根流送组。该组数按场景中的共享资产去重，尚未经过实例与视锥筛选。[场景绑定和计数](../../src/render/geometry/clusters/paging.rs)

## 共享虚拟纹理流送（`material::streamed`）

照片纹理与大尺寸贴图按 `TexturePages` 烘焙为 `.pages` / `.index` 瓦片包，由 `render::material::streamed::Library` 统一管理。着色器在主材质解析中按 UV 足迹选择 mip，缺失时沿祖先回退并写入虚拟纹理反馈。当场景增删纹理集合时，`Library::reuse` 与 `Streamer::replace_packages` 仅增量打开新增包并原地重映射已有单元，保留仍在用的物理页租约而不重建整套流送器。同一帧内，`FrameGraph::select_stream` 在 Cluster-LOD 与虚拟纹理之间执行公平、work-conserving 的预算仲裁，避免几何流送饿死虚拟纹理。[虚拟纹理库](../../src/render/material/streamed.rs) · [公平配额仲裁](../../src/render/pipeline/stream_resources.rs) · [纹理瓦片包](../../src/streaming/texture.rs)

## 调整预算

`streaming.json` 提供通用 `pages`、共享簇 `cluster_pages`、虚拟纹理 `texture_pages`、跨类型共享上限 `shared`、缓存帧数、GPU 目标帧率和 GPU 页错误重试间隔。Citadel 生成的世界记录自己的簇页预算；显式记录优先于通用预设。更改池容量无需重烘焙。64 KiB 页对齐、根内偏移与反馈位编码对应文件或着色器布局。[流送配置](../../config/streaming.json) · [Citadel 配置](../../config/citadel.json) · [实体侧驻留](../architecture/entity-resource-streaming.md)
