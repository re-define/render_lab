# 流式森林的虚拟阴影贴图

三个流式森林预设的太阳光使用同一条虚拟阴影路径。树冠代理投影到树木、草、解析地面和可见角色上。投影体来自主视图和阴影兴趣区已提取的橡树，包含位于相机视锥外的树。投影几何沿用每棵树的八面体，便于和原 256×256 整图阴影作同机位对照。叶片镂空、草叶投影、蒙皮角色投影和点光源阴影不在这条路径的实现范围。[森林装配](../../src/experiments/vegetation/streaming.rs) · [投影体与页目录](../../src/experiments/vegetation/streaming/shadows.rs)

## 一帧怎样得到阴影

1. **确定虚拟地址。** 太阳方向确定光空间基底，世界原点固定。以相机眼点为中心，沿页边界移动五层 clipmap 窗口。每层 8×8 页，每页 64×64 个深度纹素。由近至远，单页覆盖 2、4、8、16、32 米，每层覆盖宽度为 16 至 256 米。光空间中的整数页坐标与层级共同标识世界中的同一块区域。[地址与过滤范围](../../shaders/vsm_frame.glsl)
2. **从接收面标记需求。** 森林完成三角簇、草和体素可见性之后，compute pass 读取本视图深度。有角色时取角色与森林中更近的深度。可见地面使用与材质解析相同的视线和平面交点，天空和完全进入雾的地面跳过。GPU 为目标层以及所有可用祖先层标记 2×2 过滤覆盖的虚拟页，8×8 像素工作组先合并请求，再写全局位图。[接收面标记](../../shaders/vsm_mark.comp)
3. **决定命中、更新和回退。** 每个视图有 128 个物理深度页与跨帧身份表。GPU 优先保障粗级覆盖，再分配细级。没有任何投影体的虚拟页直接映射为全亮，免占物理槽。旧槽的层级、绝对坐标和投影体版本全部匹配时可复用。每帧最多更新 80 页，容量或预算耗尽时该细页保持未映射，接收面可采样祖先。[页表与分配器](../../shaders/vsm_allocate.comp)
4. **只写脏页。** 分配阶段输出脏页列表以及两组间接派发参数。第一组清除对应的物理页，第二组按页读取相交投影体，只在页内光栅化代理三角形。32 位有序深度编码支持用整数原子操作保留最靠近太阳的表面。命中帧的两个间接派发都可以是零工作量。RDG 追踪清除、绘制、读取以及跨帧历史的顺序。[脏页清除](../../shaders/vsm_clear.comp) · [页内光栅化](../../shaders/vsm_raster.comp)
5. **在材质着色时比较深度。** 采样按世界位置重新计算绝对页地址，读取页表并做四点 PCF。跨页过滤要求四个纹素的映射全部有效，否则整体回退一层。深度偏移随世界纹素尺寸增大。所有覆盖层都用尽时返回无阴影，并记录未覆盖像素。[深度比较与 PCF](../../shaders/vsm_sample.glsl) · [森林材质](../../shaders/forest_stream_resolve.comp)

## 缓存的所有权和失效

CPU 在投影体集合变化时更新光空间三角形与各页的投影体列表。使用稳定实体 ID 和完整模型变换比较同一页的投影体成员。添加、移走或变换一棵树会影响其新旧覆盖内的页，相机移动只改变页表窗口。GPU 标签使用单元版本，重新进入场景时使用新的历史键。RHI 分开管理主视图与第二视图的历史和时间线等待。[失效实现与测试](../../src/experiments/vegetation/streaming/shadows.rs) · [RHI 视图历史](../../src/rhi/mod.rs)

每个活动视图的深度池载荷为 2 MiB，物理页身份表为 2 KiB。逐帧 320 项页表、请求位图、脏页列表、间接参数、投影几何和驱动分配开销另计。阴影页由 GPU 生成，不占用从磁盘读入几何和材质的 64 KiB 上传页预算。

Epic 的方向光 VSM 也以接收面深度驱动虚拟页需求、使用 clipmap 并缓存有效页。这里采用适合森林实验的 64 纹素页、固定太阳和独立投影代理。UE 还提供更多光源路径、与 Nanite 的投影集成以及更完整的缓存失效和阴影过滤机制。[Epic Virtual Shadow Maps](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-shadow-maps-in-unreal-engine)

## 复现

```powershell
cargo run --release --locked -- --experiment forest-library
cargo run --release --locked --example world_residency -- scale target/vsm/scale 180 640
cargo test --release --locked --lib vegetation::streaming::shadows::tests
cargo test --release --locked --lib vegetation::streaming::shadows::tests -- --ignored --test-threads=1
```

CSV 的 `vsm_requested` 含目标和祖先的唯一需求，等于命中、更新、空页及延后页之和。`vsm_parent_pixels` 与 `vsm_uncovered_pixels` 按实际接收面像素统计。`vsm_pass_ms` 为标记、分配、清除和光栅化四个具名 GPU pass 的时长之和，材质内的阴影采样计入材质 pass。`vsm_cache_bytes` 来自 RHI 实际分配跟踪，统计深度池和身份表。回放单独记录整帧 GPU 跨度。[回放与计数定义](../../examples/world_residency.rs)

## RTX 5070 固定路径实测

两个 Release 版本使用同一台 RTX 5070、640×360 分辨率、便携读盘后端和 180 帧预设相机路径。基线为 `a2aec9f`，使用 256×256 单张阴影图。新版使用上述虚拟深度池。GPU P95 取第 140 帧离开森林前已经有代理的帧。回放中第 76 帧另绘制第二视图，GPU 表取主视图数据。异步加载会影响不同运行中到达的簇与材质页，因此整帧变化同时包含其他 pass 的波动。

| 场景 | 整帧 GPU 中位数 | 整帧 GPU P95 | 四个 VSM pass 合计 P95 |
| --- | ---: | ---: | ---: |
| 密林，原阴影图 | 3.29 ms | 3.60 ms | — |
| 密林，VSM | 3.98 ms | 4.33 ms | 1.243 ms |
| 普通森林，VSM | 2.54 ms | 2.78 ms | 1.227 ms |
| 银狼森林，VSM | 2.32 ms | 2.64 ms | 0.686 ms |

密林主视图累计请求 9,255 页次，其中命中 7,255，更新 284，空页 1,716，延后 0。第 95 至 139 帧使用固定机位，45 帧中有 44 帧无须重绘阴影页。这次密林的深度池和身份表合计峰值为 2,099,200 字节。该路径提高了近处的阴影采样密度，固定场景仍需要分析接收面、更新页表和读取深度。三个新版场景结束时，分配跟踪器报告的物理阴影深度和身份表容量均归零。专项 GPU 测试另用全部 320 页同时请求的情况验证更新预算、物理容量和粗级保留，再用同一接收点验证树木移动后的旧阴影消失。

[基线第 74 帧](../../captures/forest-vsm/shadow-map.png) · [虚拟阴影第 74 帧](../../captures/forest-vsm/virtual-shadow-map.png) · [基线逐帧数据](../../captures/forest-vsm/shadow-map.csv) · [虚拟阴影逐帧数据](../../captures/forest-vsm/virtual-shadow-map.csv)
