# 森林的虚拟几何和虚拟纹理

## 树冠的空间索引和细化依赖

离线构建将同一棵橡树加工为三角簇与体素砖共用的 DAG。树干和最粗树冠常驻，一个细化组拥有独立的页载荷，目录列出该组的全部直接父组。激活时从拓扑顺序整理出各组需要保留的祖先页，再按空间位置对可流送组建立 BVH。BVH 内部节点包围所有后代组的球体，记录其最大简化误差；叶子对应一个替换组。预序布局保存跳过子树的索引，最多包含 16 个叶组的子树可独立调度。[构建及数据校验](../../src/experiments/vegetation/streaming/cook.rs) · [空间索引](../../src/experiments/vegetation/streaming/spatial.rs)

1. 每个可见实例和子树组成一项 GPU 工作。先用视锥平面和像素误差上界剪枝。像素误差由模型缩放、组误差、焦距与到包围球表面的距离计算，默认绘制预算为 1.25 像素。投影误差超过预算的 75% 时留下请求优先级，留出反馈往返与读盘时间。[BVH 遍历](../../shaders/forest_stream_bvh.comp)
2. GPU 按 DAG 层次解析替换。所有直接父组均已生效、误差超过完整预算且新组所有页已驻留时，选择新组。缺页时继续画父级。连续且具有相同替换条件的绘制包归入最多 64 包的范围，GPU 将选中的范围压紧为全局列表，再间接分发到实际几何页的绘制批次。跨 64 KiB 边界的包显式绑定续页。[DAG 选择](../../shaders/forest_stream_cut.comp) · [范围与间接绘制](../../src/experiments/vegetation/streaming/raster.rs)
3. 三角簇先写可见性与 Reverse-Z 深度（`near = 1.0, far = 0.0`），再画草，最后画体素砖。一次计算派发对深度取最小值生成 4×4 和 16×16 两级最远深度（Reverse-Z 下数值越小越远）。当前视图用组包围盒的最近深度与覆盖区域的最远深度比较。跨近裁面、投影过大以及含天空（`0.0`）的覆盖区域均保留请求。这一步发生在本帧绘制之后，用于决定未来帧的加载。[深度归约](../../shaders/forest_stream_depth.comp) · [保守遮挡判断](../../shaders/forest_stream_feedback.comp)
4. 多个实例对共享组的需求取最高优先级，再展开全部祖先页。远处同一棵原型的许多副本可以共用一次文件读取。CSV 的候选数和遮挡数按实例与组计，唯一组数按资产计，文件读取次数还受驻留与预算影响。[反馈构图](../../src/experiments/vegetation/streaming/visibility.rs) · [依赖展开](../../shaders/forest_stream_requests.comp)

## 从材质 UV 到物理纹素

树皮尺寸为 512×512，地表为 256×256。两者使用独立的虚拟地址空间和相同的 RGBA8 物理池。构建器从线性色值逐级生成 mip，再将每级切成最多 128×128 纹素的瓦片。每边额外保存一个边界纹素，树皮边界钳制，平铺地表沿纹理两端循环取样。尺寸小于或等于 16 的各级始终可用。[纹理目录](../../src/experiments/vegetation/streaming/texture.rs) · [材质烘焙](../../src/experiments/vegetation/streaming/cook.rs)

树皮用光栅片元的 UV 导数估计 mip，地表用相邻像素视线与地面的交点估计纹理足迹。两个材质通过描述符定位虚拟页。缺少目标瓦片时逐级寻找可用祖先，分别取两个 mip 的双线性样本并插值。8×8 像素工作组在共享内存中合并同页反馈，哈希冲突保留精确请求。银狼挡住森林的像素直接采用角色颜色和投影，省去该位置的森林材质采样。[像素着色](../../shaders/forest_stream_resolve.comp) · [虚拟采样](../../shaders/forest_virtual_texture.glsl)

完整尺寸的瓦片竞争 12 个物理槽位。优先选择当前跨视图需求较高的瓦片，同分时优先保留原槽位，小 mip 有固定区域。即使文件页已经抵达，物理槽位不足时材质仍可使用祖先。每个退役帧槽独立记录来源代次以及各槽的虚拟页 ID。RDG 声明需要的源缓冲和目标图像，RHI 跳过内容相同的槽，换页时保留图像其余像素。复制阶段只绑定有效页范围，采样发生在图像转换完成之后。[物理槽映射](../../src/experiments/vegetation/streaming/atlas.rs) · [RHI 增量复制及像素回归](../../src/rhi/streaming.rs)

## 与 Unreal 的对应范围

这条路径实现了可单独驻留的细化组、屏幕误差选择、可绘制的粗级、渲染需求驱动的页调度，以及共享纹理物理池。Epic 对 Nanite 的公开演讲详细讨论层级遍历、流送依赖和压缩页。在此基础上，引擎核心 `ClusterLod` 已通过 `CLOD\x02` 与 `ScenePagePool`（[虚拟簇分页](../../src/render/clusters/paging.rs)）将常驻双阶段 Hi-Z 簇管线与 `Streamer` 64 KiB 核外页池统一为单一虚拟几何后端（`citadel` 全场景建筑、体素林与 `WorldIndex` 区域代理均由此驱动）；而 `forest-library` 继续保留上述含 12 槽 RGBA8 虚拟树皮/地表纹理页池的专题流式管线用于对照验证。[Nanite 技术演讲](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf) · [统一簇渲染](../../src/render/clusters/gpu.rs)

Epic 的流式虚拟纹理使用按格式配置的固定物理池，并通过最近使用情况回收瓦片。森林目前支持两份方形 RGBA8 颜色纹理和一级边框，物理图像按在途帧槽复制。块压缩、多图层材质、各向异性采样与随池压力调整 mip 偏置仍是扩展点。[Epic 虚拟纹理物理池](https://dev.epicgames.com/documentation/unreal-engine/virtual-texture-memory-pools-in-unreal-engine) · [Epic 流式虚拟纹理](https://dev.epicgames.com/documentation/unreal-engine/streaming-virtual-texturing-in-unreal-engine)

森林还使用接收面深度生成方向光阴影页，物理深度池和更新预算由阴影系统单独管理。[虚拟阴影贴图](virtual-shadow-maps.md)

## 如何区分常驻体素和流送体素

树冠簇组的目录指定载荷来源。无父组的粗体素砖与树干固定在根缓冲；有父组的体素包按拥有者簇组写进 `oak.pages`，与该组的三角数据使用同一选择和驻留协议。细页未就绪时绘制祖先切面。就绪后批次绑定首个物理页，跨 64 KiB 边界的包同时绑定后继页。更新视图精度或驱逐页时重新生成有效绑定。[烘焙](../../src/experiments/vegetation/streaming/cook.rs) · [驻留切面](../../shaders/forest_stream_cut.comp) · [分配绘制批次](../../src/experiments/vegetation/streaming/raster.rs)

录像里的 `selected_voxel_bricks` 统计送入绘制的砖实例。`visible_voxel_pixels` 仅统计着色阶段赢得深度测试的体素像素。`streamed_voxel_pixels` 是其中实际从非根页读取砖占据掩码和表面属性的子集。网格阶段把来源随图元传递，片元沿射线求交后写入可见性缓冲，再由最终着色归约；同一个像素只算一次。`resident_voxel_groups` 统计已经获得精细绑定的含砖簇组。[砖片元](../../shaders/forest_brick.frag) · [最终着色计数](../../shaders/forest_stream_resolve.comp) · [实测与录像](../forest-library.md)
