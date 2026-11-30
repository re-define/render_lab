# World、实体和渲染资源的流式加载

森林有三个独立的驻留范围。世界目录保存放置对象的身份与位置，模拟工作集持有角色附近可交互的 ECS 实体，渲染工作集持有可绘制代理和当前精度的资源页。相机可以穿过整片森林而不激活物理实体。交互入口是 `forest-library`，固定规模、离场与角色跨区测试由 `world_residency` 回放。[实验装配](../../src/experiments/vegetation/streaming.rs) · [区域状态](../../src/scene/regions.rs)

```mermaid
flowchart LR
    Views[相机与阴影兴趣点] --> World[区域目录与后台读取]
    Actor[角色位置] --> World
    World --> Proxies[不可变渲染代理]
    World --> ECS[交互实体与变更记录]
    Proxies --> Cut[BVH 与驻留 DAG 截面]
    Cut --> Depth[三角簇、草、体素砖与实际深度]
    Depth --> Demand[几何和可见材质页反馈]
    Demand --> Budget[跨视图优先级与预算]
    Budget --> IO[批量读盘]
    IO --> Copy[Vulkan 复制与时间线]
    Copy --> Snapshot[下一次可发布的资源绑定]
    Snapshot --> Cut
    Snapshot --> Atlas[按槽位更新物理纹理池]
    Atlas --> Demand
```

## 从放置记录到活动实体

区域索引以 32 米网格组织放置对象，每个放置页最多 128 行。持久 ID、原型和变换足以重建未修改对象。视觉与预读半径随世界索引保存。常规回归的视觉半径为 48 米。巡逻林地在 224 米范围内预读，在 192 米内创建可跨快照共享的可见区域代理，最后 24 米绘制范围内树与草以有序覆盖渐显。区域按与兴趣点相交的网格单元纳入，单株可见范围再按三维距离裁剪至 160 米。角色在 7 米内激活有交互能力的对象，离开 10 米范围才退役，两段距离减少边缘来回创建。区域读取最多有 8 个待处理任务。单次更新最多处理 32 行实体激活与退役，并在工作中检查约 1 ms 的时间预算。存档记录实例覆盖和删除标记，重载后按 ID 恢复。[目录、工作集与存档](../../src/scene/regions.rs) · [区域回归](../../src/scene/regions/tests.rs)

## 从 GPU 需求到可用显存

主视图与短期有效的第二视图各自产生唯一单元列表及优先级。GPU 列表满时，CPU 可以从优先级表恢复完整需求。CPU 按优先级、等待年龄和单元 ID 排序，先为完整可绘制的表示预留空间。森林默认共用 128 个 64 KiB 细页槽，每帧正常上传上限 4 页。可通过 `RENDER_LAB_UPLOAD_PAGES` 在实验中改变上限。页数预算控制几何和纹理的页上传，图像瓦片复制另计。GPU 帧时间反馈参与后续帧的调度。[反馈合并](../../src/streaming/feedback.rs) · [准入排序](../../src/streaming/policy.rs) · [预算与发布](../../src/streaming.rs)

`.pages` 保存对齐的载荷，`.index` 保存根、文件区间和可内联的细节表示。默认 I/O 线程批量读取文件，经暂存缓冲进入 Vulkan 传输。Windows x64 MSVC 构建时可将 `RENDER_LAB_DSTORAGE_SDK` 指向含 `include` 和 `bin/x64` 的 SDK，再用 `RENDER_LAB_STREAM_IO=directstorage` 启用原生读盘。该后端用 DirectStorage 和 D3D12 共享资源衔接 Vulkan。RDG 声明复制和读取关系，物理队列由 RHI 在设备上分配。[文件格式](../../src/streaming/package.rs) · [读盘线程](../../src/streaming/disk.rs) · [平台桥接](../../src/rhi/storage_bridge.cpp)

一个细化单元的所有页到齐且复制完成后，后续快照才会公开新绑定。旧快照保留不可变的页引用。过期需求可先取消，冷页在容量允许时短暂保留，RHI 也可以在设备压力下要求回收。最后一个在途引用退役后，物理页才能归还。森林退出时释放活动缓存，CPU 目录仍由场景持有。显存统计区分有效页、已提交块、根、暂存和所有帧槽实际持有的纹理图像。物理纹理池有独立的帧槽副本。分配器把各副本计入设备流式预算。场景所有者离开后，空闲槽从下一次准备帧时释放图像，在途槽等时间线退役。[页生命周期](../../src/streaming.rs) · [RHI 回收与内存压力](../../src/rhi/streaming.rs)

## 运行与测量

```powershell
cargo run --release --locked --example world_residency -- forest target/replays/forest 180 640
cargo run --release --locked --example world_residency -- scale target/replays/scale 180 640
cargo run --release --locked --example world_residency -- silver target/replays/silver 180 640
```

回放固定模拟步长与相机路径。第 76 帧加入第二视图，第 140 帧把主相机移出森林，帧号从零计。CSV 逐帧记录页池、材质像素、BVH 访问、候选与实际发出的细化需求、绘制包、图像复制字节及 GPU 时间。第 74 帧另存 PNG。完整回放检查树皮和地表精细采样、树冠细化、实际体素像素、第二视图及离场释放。银狼回放还检查角色跨区域移动和交互实体激活。[回放及断言](../../examples/world_residency.rs) · [虚拟几何与虚拟纹理算法](../algorithms/virtual-resources.md)

### RTX 5070 回放结果

两版均为 Release、640×360、GPU 检查点开启。每个场景和后端各运行 180 帧，GPU P95 取离场前已有区域代理的 139 帧，图像复制量对 180 帧求和。基线提交为 `17c31bd`，仅树皮使用瓦片。新版同时渲染树皮和地表。绝对时间会随管线预热、磁盘和页抵达顺序变化。[基线逐帧 CSV](../../captures/forest-stream/baseline.csv) · [新版逐帧 CSV](../../captures/forest-stream/virtual.csv)

| 场景 | 读盘 | GPU P95，基线 → 新版 | 图像瓦片复制，基线 → 新版 | 帧完成间隔 P99，基线 → 新版 |
| --- | --- | ---: | ---: | ---: |
| 普通森林 | 后台文件读取 | 5.19 → 2.34 ms | 3.83 → 1.27 MiB | 22.82 → 20.05 ms |
| 普通森林 | DirectStorage | 5.09 → 2.39 ms | 4.30 → 1.21 MiB | 22.69 → 20.35 ms |
| 密林 | 后台文件读取 | 9.72 → 4.21 ms | 7.85 → 2.11 MiB | 23.68 → 27.51 ms |
| 密林 | DirectStorage | 9.76 → 3.57 ms | 6.76 → 1.85 MiB | 29.61 → 19.03 ms |
| 银狼森林 | 后台文件读取 | 3.88 → 2.04 ms | 2.07 → 0.88 MiB | 30.15 → 27.54 ms |
| 银狼森林 | DirectStorage | 3.89 → 1.88 ms | 2.07 → 0.88 MiB | 22.54 → 19.81 ms |

密林的后台文件读取回放中，Hi-Z 筛掉 583,076 个实例与组候选中的 173,928 个，约 29.8%。旧版逐实例扫描目录会检查 55,065,306 个包，新版间接派发处理 9,617,504 个选中包。这项对比仅计算绘制包，BVH、DAG 与范围筛选另有开销。普通森林同样的遮挡测试仅筛掉 13 个候选，收益取决于视图的遮挡密度。

密林同时传输两种材质后，后台文件路径的物理页上传从 218 页变为 258 页，细页池提交峰值为 8 MiB。单帧绑定的物理图集峰值从 792 KiB 增至 1,056 KiB。图像瓦片复制量下降约 73.1%。GPU 绘制、页上传、图像复制和端到端帧间隔是四个独立指标。此回放逐帧等待读回，帧完成间隔包含 CPU、GPU、读回和线程调度。表中结果取单次固定路径回放。

六次回放都产生第二视图。最终一帧的全设备流式根、细页池、专用细页、暂存和所有帧槽的纹理池合计为零。两次银狼回放均跨过区域边界，交互放置对象峰值为 10。密林便携路径有 13 个精细树皮瓦片产生首次需求，回放中观察到其中 11 个实际采样，已观察瓦片的首次采样时间 P95 为 488 ms。第 74 帧的截图可直接比较地表细节和树冠覆盖。[基线画面](../../captures/forest-stream/baseline.png) · [新版画面](../../captures/forest-stream/virtual.png)
