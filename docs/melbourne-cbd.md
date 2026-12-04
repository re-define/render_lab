# 墨尔本 CBD 实景大世界基准

场景使用墨尔本市政府 2020 年摄影测量模型中的 CBD 图层，包含建筑、地面和植被。保留整个 CBD 图层在指定源层级的空间覆盖，原始数据归 City of Melbourne 所有，采用 CC BY 4.0。下载器截取源层级，将城市转换为以 CBD 中心为原点的局部米制坐标，之后由本引擎重建几何层次和页目录。原始服务和下载物均不进入版本库。[城市数据目录](https://data.melbourne.vic.gov.au/explore/dataset/city-of-melbourne-3d-textured-mesh-photomesh-2020/) · [市政府 CBD 图层](https://tiles.arcgis.com/tiles/KGdHCCUjGBpOPPac/arcgis/rest/services/CBD_WGS84/SceneServer/layers/0?f=pjson) · [许可](https://creativecommons.org/licenses/by/4.0/)

## 复现

从仓库根目录运行。下载工具使用 Python 的 NumPy 和 requests，获取几何和 JPEG 后可断网完成烘焙与复测。可选源深度为 7、8、9、10，默认 10。不同层级使用不同输出目录。每轮输出保留逐帧统计，前 120 帧归入启动段。截图命令单独启动引擎，在路线中点用回读路径预热；视野内已绘出城市，兴趣范围内的几何区块就绪、当帧没有几何上传且纹理反馈回退率不超过 1% 时，保存一张画面。[下载与坐标转换](../tools/fetch_melbourne.py) · [城市装配与离线烘焙](../src/experiments/melbourne.rs) · [基准与截图入口](../examples/render_throughput.rs)

```powershell
python tools/fetch_melbourne.py target/melbourne-cbd-depth10 --depth 10
cargo run --release --locked --example render_throughput -- --cook-melbourne target/melbourne-cbd-depth10
cargo run --release --locked --example render_throughput -- --melbourne target/melbourne-cbd-depth10 target/melbourne-run.json
cargo run --release --locked --example render_throughput -- --melbourne-turn target/melbourne-cbd-depth10 target/melbourne-turn.json
cargo run --release --locked --example render_throughput -- target/highlands-run.json
cargo run --release --locked --example render_throughput -- --preview-melbourne target/melbourne-cbd-depth10 target/melbourne-preview.png
```

同一份城市装配也可进入工作室。`--tour` 使用与无交换链基准相同的相机路线，控制台命令将后处理设为 TAA。逐帧 JSONL 和巡游日志配对后，报告会核对采样完整性。[场景加载](../src/presets.rs) · [窗口报告工具](../tools/live_view_report.py)

```powershell
cargo build --release --locked --bin render-lab
$env:RENDER_LAB_LIVE_TRACE = "target/city-live.jsonl"
cmd.exe /d /c '.\target\release\render-lab.exe --experiment melbourne --scene target/melbourne-cbd-depth10 --command "post taa" --tour --size 1280x720 > target/city-live.log 2>&1'
Remove-Item Env:RENDER_LAB_LIVE_TRACE
python tools/live_view_report.py target/city-live.jsonl --tour-log target/city-live.log
```

录制相同机位的 60 秒巡游可以使用 `render-lab --experiment melbourne --scene target/melbourne-cbd-depth10 --command "post taa" --record target/city-tour.mp4 --tour --size 1280x720 --fps 60 --duration 60`。编码器按固定模拟步进逐帧录制，视频用于检查影像连续性，窗口帧率应从上述 JSONL 读取。[录制实现](../src/recording.rs)

## 资产和运行边界

- **几何**。下载器选择一组互不重叠的 I3S 节点，保留所选层级的三角形、法线、UV 和照片。共用属性完全相同的顶点可合并，UV 接缝两侧仍分别存储。源层级决定导入上限，运行时的细节选择和预算来自原生 Cluster LOD。[I3S 几何格式](https://github.com/Esri/i3s-spec/blob/master/docs/1.10/geometryBuffer.cmn.md) · [原生几何烘焙](../src/render/geometry/clusters/archive.rs)
- **分区**。每个源节点烘焙为原生视觉区块，网格保持瓦片局部坐标，放置变换相对整数格记录，兴趣判断使用完整网格的水平包围盒。烘焙器生成内容寻址的区块清单、`.clod` 和符合分页阈值的细节包。运行时由异步区块加载器和几何页预算驱动，默认视觉半径为 650 米。[视觉区块](../src/scene/regions/visual.rs) · [几何分页](../src/render/geometry/clusters/paging/cook.rs) · [场景配置](../config/melbourne-cbd.json)
- **材质**。585 张测绘照片使用同一 PBR 定义，每个区块用共享材质实例绑定其照片。烘焙生成 256×256 的细节瓦片和最长边 64 至 1 像素的常驻 mip 尾链。打开世界读入尾链，细节从对应的磁盘包异步装入，以 64 KiB 为物理页。每 4×4 像素取一个可见性反馈样本，按三角形的透视 UV 足迹请求所需级别、父级及接近边界的邻瓦片。采样找不到目标瓦片时逐级回退。区域几何与照片共享全局传输限额，各自保有局部页池。摄影测量自带的光照和引擎方向光都会影响最终画面。[烘焙](../src/streaming/texture.rs) · [页驻留](../src/render/material/streamed.rs) · [像素采样](../shaders/virtual_material.glsl)
- **负载**。相机沿城市东西方向飞行约 2.44 公里，使用 60 秒模拟时间、720p、TAA、无交换链和零输出像素回读。逐帧保留已着色像素、绘制簇、几何页上传和区域驻留数。城市扫描是静态几何，人群、动画与物理负载继续用 Highlands 对照。[统计口径](architecture/seamless-large-world.md)

## 共享材质与照片虚拟纹理复测

2026-12-04，Ryzen 7 9700X、RTX 5070，Release，1280 × 720、TAA。墨尔本使用深度 10 数据，Highlands 使用同一条有人群、动画和物理的默认巡游。每轮跑 3,601 帧，将前 120 帧单列。以 GPU 完成相邻帧的实时间隔判断 16.67 ms 预算。CPU 三线程各自的 P95 取自独立区段。测试无交换链、无输出像素回读，最多两帧在途。[逐帧字段与退休时间戳](../examples/render_throughput.rs)

| 场景 | 完成吞吐（帧/秒） | 主线程 / 渲染线程 / RHI P95（ms） | GPU P95（ms） | 完成间隔 P95 / P99 / 最大（ms） | 超过 16.67 ms | 设备本地内存峰值（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 墨尔本 CBD | 268.53 | 0.89 / 4.23 / 3.19 | 4.08 | 5.33 / 6.08 / 9.93 | 0 / 3,480 | 325.6 |
| Highlands | 212.78 | 5.27 / 5.12 / 2.28 | 5.45 | 5.61 / 6.40 / 8.36 | 0 / 3,480 | 1,263.6 |

**稳态与启动。** 墨尔本以前将整张照片放在图集，引擎跟踪的设备本地内存峰值为 1,070.1 MiB，完成吞吐为 533.72–537.50 帧/秒。改用共享材质、物理表面求值与照片分页后，峰值下降约 70%，吞吐约为原来的一半。两次版本包含多项改动，表中数据不能单独归因于一段着色器。墨尔本本轮世界和引擎装配耗时 1,696 ms，随后到首帧完成用了 284 ms。Highlands 两段分别为 1,038 和 77 ms。单帧从 tick 到完成的稳态延迟 P95 分别为 28.88 和 35.62 ms；并行管线可以在此期间完成其他帧。墨尔本构图和 RDG 编译各自 P95 为 3.27、1.04 ms，Highlands 分别为 4.10、1.14 ms。窗口显示节奏另测，历史窗口结果见本文末节。

**预算与清晰度。** 585 张照片的原始 RGBA8 基级合计 852.75 MiB，常驻尾链的像素合计 12.19 MiB。细节池上限 1,536 个物理页，即 96 MiB；本轮最多单帧上传 32 页，即 2 MiB。早期同路线调参时，32 MiB 细节池有 43.90% 的可见反馈样本回退，把池扩大到 96 MiB 后降至 2.07%。最终版本这一轮全程稳态按样本加权的回退率为 1.32%。统计每个 4×4 像素采样点的目标瓦片是否驻留，适合比较预算与清晰度。法线、金属粗糙度和自发光图目前仍走常驻图集。[纹理预算](../config/streaming.json) · [反馈与邻页预取](../shaders/material_feedback.comp)

**原地急转。** 另跑 600 帧，在路线中点保持眼点不动，第 301 帧将视线旋转 90°。转向前 30 帧回退率为 0.04%，转向首帧升至 63.19%。从第 386 帧开始连续十帧低于 5%，距转向首帧相隔 85 帧，在本轮不限速运行中实过 328 ms。最后 30 帧回退率为 0.02%。粗级在细页到达前持续可采样；突然看向此前不可见的街区，画面仍会经历由粗到细的过渡。[实验入口](../examples/render_throughput.rs) · [采样与尾链回退](../shaders/virtual_material.glsl)

离屏回归共通过 432 项，覆盖蒙皮、簇与代理交接、双视图选择、透明合成、GI 次级命中以及真实磁盘纹理跨瓦片采样。扩展回归排除三个 Win32 呈现测试、声卡播放和三个独立性能或巡游任务。跨瓦片用例将两个红色纹素放在绿色贴图的瓦片接缝两侧，先验证常驻粗级呈绿，再核对细页到达后变红。[逐像素材质回归](../tests/material_instances.rs) · [渲染管线回归](../tests/render_pipeline.rs)

## 修复流式建筑阴影前的基线

Ryzen 7 9700X、RTX 5070，Release。完整路线含 3,601 帧，下表只统计后 3,481 帧和它们之间的 3,480 个完成间隔。两档精度使用相同相机、材质流程和视觉半径。源深度 10 的网格水平包围盒约 3.24 × 1.19 公里，烘焙后含 101,624 个 meshlet 和 4,664 个 64 KiB 几何页。585 张源照片解码为 RGBA8 约占 852.75 MiB。

| 稳态指标 | 深度 9 | 深度 10 第一轮 | 深度 10 第二轮 |
| --- | ---: | ---: | ---: |
| 区块 / 源三角形 | 170 / 564,434 | 585 / 1,690,785 | 585 / 1,690,785 |
| 完成吞吐（帧/秒） | 945.92 | 351.35 | 346.51 |
| 完成间隔 P99 / 最大（ms） | 1.42 / 2.67 | 4.67 / 9.26 | 4.55 / 6.40 |
| 超过 16.67 ms 的间隔数 | 0 | 0 | 0 |
| 渲染线程 P99（ms） | 1.37 | 4.41 | 4.52 |
| 构图 / RDG 编译各自 P99（ms） | 1.08 / 0.31 | 3.80 / 0.71 | 3.85 / 0.78 |
| GPU 整帧跨度 P99（ms） | 1.38 | 1.40 | 1.30 |
| 命中 RDG 模板的帧 | 2,494 | 496 | 483 |

较高精度两轮的活跃视觉区块数都在 169–235 之间，每帧已着色像素中位数为 850,024（全帧为 921,600）。稳态分别上传 2,910 和 2,906 个几何页。CPU 端构图增长最明显，这组基线只记录了构图总耗时。两轮各有 365 个 tick 的兴趣范围内仍有视觉区块待就绪，峰值为 2 个。计数按空间兴趣统计，不能据此判断某个屏幕像素是否缺失。[视觉区块调度](../src/scene/regions/visual.rs) · [计时与覆盖统计](../examples/render_throughput.rs)

两档精度的太阳 VSM 请求页数中位数均为 50，但实时太阳阴影的着色像素计数始终为零。当时的区域阴影在世界装配时建立投射体形状表，后加载的视觉区块缺少对应项。街景照片仍携带采集时已有的阴影。这组历史数据只计入了接收端的阴影请求。[投射体登记与绘制](../src/render/lighting/shadows/regional.rs)

## 流式投影与几何分页优化后

2026-12-04，Ryzen 7 9700X、RTX 5070，沿相同的 60 秒路线以 1280 × 720、TAA 和默认预算复测。每轮 3,601 帧，前 120 帧单列，统计 3,480 个稳态退休间隔。表中 CPU 各列分别取百分位，三线程并行处理不同帧，不能将这些耗时相加换算帧率。

| 场景与版本 | 完成吞吐（帧/秒） | 退休间隔 P99 / 最大（ms） | >16.67 ms | 主线程 / 渲染线程 / RHI P99（ms） | GPU 跨度 P99（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 墨尔本，只修复流式投影 | 362.36 | 4.29 / 6.10 | 0 | 0.85 / 4.24 / 2.02 | 1.42 |
| 墨尔本，分页优化第一轮 | 521.27 | 2.74 / 6.24 | 0 | 0.78 / 3.20 / 2.15 | 1.47 |
| 墨尔本，分页优化第二轮 | 532.99 | 2.75 / 7.37 | 0 | 0.79 / 3.12 / 2.17 | 1.38 |
| Highlands，只修复流式投影 | 211.65 | 6.08 / 74.02 | 3 | 6.01 / 5.79 / 2.49 | 5.60 |
| Highlands，分页优化第一轮 | 213.62 | 5.90 / 79.40 | 3 | 5.91 / 5.53 / 2.45 | 5.66 |
| Highlands，分页优化第二轮 | 216.34 | 5.74 / 12.49 | 0 | 6.00 / 5.47 / 2.45 | 5.59 |

墨尔本两轮每帧受实时太阳阴影影响的像素中位数均为 415,061，修复前为零。首轮稳态范围为 243,994–529,193 像素。两轮每帧请求阴影页中位数均为 50，着色像素中位数分别为 850,011 和 850,014。仍分别有 372、375 个 tick 的兴趣范围内有区块待就绪，最多为 3、2 个。这项空间计数不能量化屏幕上是否有空洞。[投射体生命周期](algorithms/virtual-shadow-maps.md) · [逐帧计数与采样](../examples/render_throughput.rs)

单独启用 `RENDER_LAB_PROFILE_GRAPH=1`，运行同一城市路线的前 900 帧，排除前 120 帧。优化前后几何分页构图 P50 从 1.418 降到 0.446 ms，P99 从 2.646 降到 1.568 ms。逐资产页表构造 P99 从 0.726 降到 0.222 ms，区域阴影构图 P99 分别为 0.080 和 0.079 ms。相邻帧输入未变时，页池复用目录和单位偏移。输入变化或冷资产到期后，重新核对目录。每帧仍执行预算选择并登记实际复制，同时仅给可绘制的细层建立地址引用。[可见资产目录](../src/render/geometry/clusters/paging/catalog.rs) · [几何页池](../src/render/geometry/clusters/paging.rs) · [复制与地址绑定](../src/render/pipeline/stream_resources.rs)

城市完整路线构图 P99 从修复投影后的 3.63 ms 降到 2.45 / 2.42 ms。RDG 编译 P99 从 0.72 ms 变为 0.83 / 0.85 ms。稳态命中模板从 466 帧增至 1,032 / 1,030 帧。900 帧诊断样本的 780 个稳态帧里，有 369 帧的首个差异是 pass 数量变化，首个差异位置为上传页或其后的簇槽解析。另有 186 帧先出现页或几何地址表资源数量变化。保留这些复制依赖和地址变化使在途帧可以安全使用自己的页映射。[模板匹配](../src/rdg/schedule_cache.rs) · [构图计时说明](architecture/render-graph.md)

启动另计。墨尔本两轮从管线启动后开始计时到首帧退休分别约 653 和 591 ms。Highlands 的首轮长间隔出现在 tick 362、632 和 644，下一帧记录的 RHI 准备、录制与提交合计分别约 78.7、55.3 和 39.1 ms，同期 GPU 整帧跨度约 4–6 ms。修复投影后、优化分页前也在相同位置出现过长间隔。

同路线的 720p 离线视频完整解码出 3,600 帧。将画面缩至 160 × 90，并以至少 98% 像素接近黑色（亮度阈值 3%）检测整屏黑帧，只在启动的 0.000–0.033 秒检测到一段。小块缺失、纹理突然变清晰和阴影边缘跳动仍需要屏幕区域级的对照。

### Highlands 长帧的资源归因

对相同路线另开 `RENDER_LAB_PROFILE_RESOURCES=1`。能复现长帧的一轮中，tick 363 的 `Deferred clusters` 和 `LOD selected clusters` 都申请 50,335,600 字节，仅比原先 48 MiB 容量多 3,952 字节，两次 `vkAllocateMemory` 分别用了 28.7 和 26.8 ms。tick 633 的 `Recovered clusters` 从 48 MiB 扩到 64 MiB，分配用了 26.4 ms。tick 645 的前后帧风骨骼调色板分别从 32 MiB 扩到 44 MiB，两次分配用了 19.6 和 3.8 ms。对应的三次命令提交还分别耗时 26.2、27.5、17.3 ms。三帧均未创建新的管线。这个定位使用 RHI 自身的计时，帧间退休间隔和所阻塞的下一帧按提交序号对齐。[RHI 准备计时](../src/rhi/prepare.rs) · [逐帧基准](../examples/render_throughput.rs)


默认 RHI 配置把允许保留容量、且超过 8 MiB 池化上限的临时缓冲增长预留从 25% 提到 50%。页上限、逻辑绑定长度、计数器初始化和在途退休规则保持原语义，受设备范围或预算限制时仍可按请求大小分配。[容量分档与预算回退](../src/rhi/slot.rs) · [配置](../config/rhi.json) · [双帧槽 GPU 回归](../src/rhi/retained_buffer_tests.rs)

| 最终配置（720p，无交换链） | 完整巡游轮数 | 完成吞吐（帧/秒） | 退休间隔 P99（ms） | 全部轮次最坏间隔（ms） | 大于 16.67 ms | 渲染线程 / GPU 各自 P99（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 墨尔本 | 2 | 533.72–537.50 | 2.65–2.67 | 6.61 | 0 / 6,960 | 3.06–3.12 / 1.42–1.49 |
| Highlands | 4 | 211.31–213.57 | 5.78–6.14 | 11.01 | 0 / 13,920 | 5.59–5.75 / 5.64–5.69 |

Highlands 四轮原问题帧的 RHI 准备、录制和提交合计最大约 1.8 ms。引擎跟踪的设备本地内存峰值由旧配置两轮的 1,119.6–1,211.6 MiB 变为 1,247.6–1,263.6 MiB。墨尔本两轮均为 1,070.1 MiB，每帧实时阴影像素中位数仍为 415,061。两轮启动装配分别耗时 1,180 和 1,183 ms，从开始推进管线到首帧退休分别约 603 和 586 ms。稳态仍有 375 / 373 个 tick 在兴趣半径内等待区块加载。上表关闭了构图和资源分项诊断。另开资源分项跑 Highlands 的一轮也没有超预算的稳态间隔。

### 普通窗口与显示节奏

在同一台机器上分别用工作室、MAILBOX、TAA 和 1280 × 720 跑完两条路线，巡游日志校验零丢失事件。墨尔本取分页优化后的采样，Highlands 取调整大缓冲预留后的复测。下表排除每轮开头两秒。相机按模拟时间完成 60 秒巡游，这次窗口回调很慢，两轮实际经过时间均约 157 秒。

| 稳态窗口指标 | 墨尔本 | Highlands |
| --- | ---: | ---: |
| 呈现调用返回速率（Hz） | 3.82 | 3.82 |
| 返回间隔超过 16.67 ms | 591 / 593 | 592 / 594 |
| 已提交 tick 起点间隔中位数（ms） | 262.97 | 263.03 |
| 前帧退休到下帧 tick 的空闲中位数（ms） | 254.96 | 239.69 |
| GPU 整帧跨度 P99（ms） | 1.45 | 5.19 |
| 稳态拒绝提交 tick 数 | 0 | 0 |
| 有效首像素输出时间戳 | 0 | 0 |

Windows 报告的显示模式为 1920 × 1080、200 Hz。独立进程连续调用桌面合成器的 `DwmFlush`，多数调用等待约 250–265 ms，与 GPUI 窗口开始下一次 tick 的节奏一致。耗时落在前帧已经退休之后。当前桌面运行未提供有效首像素时间，无法据此计算实际显示输出帧率。早先同机 720p 窗口记录过有效首像素反馈，两组实验的桌面节奏不同。[窗口报告与历史对照](architecture/seamless-large-world.md) · [GPUI 窗口帧驱动](../src/ui.rs)
