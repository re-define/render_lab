# 从可见表面到 Citadel 最终颜色

Citadel 一帧同时运行不透明几何、材质分箱、时空直接光采样、探针间接光、环境照明、角色阴影和时域重建。它们通过具名光照输入汇合。相同画面中的不同材质可以消费不同的输入。[光照信号与依赖](../../src/render/lighting/stages.rs) · [帧顺序](../../src/render/pipeline.rs)

## 可见性、透明度与运动

普通网格和簇网格把可见标识写入两个 32 位无符号整数组成的附件，同时写 D32 Reverse-Z 深度，近处深度大、远处深度小。Compute 体素使用自己的 64 位深度与命中竞争缓冲，胜者再进入可见性解析。屏幕像素按材质程序分箱，着色器根据胜出网格、图元及实例记录重建属性，需要时还会生成运动向量。[可见性解析](../../src/render/visibility.rs) · [材质分箱](../../src/render/material/shading.rs) · [体素竞争](../../src/render/geometry/clusters/gpu/bricks.rs) · [运动向量](../../src/render/visibility/motion.rs)

glTF `OPAQUE` 走常规路径。`MASK` 在片元阶段将纹理与基色 alpha 相乘并比较阈值，保留的片元写深度和标识。`BLEND` 在场景照明与场景效果后分 16×16 像素块投影三角形，再逐像素按深度排序合成。块列表溢出会扫描全部混合三角形。透明表面保留底层深度，并为时域重建设置响应性标记；屏幕空间 DI/GI 的接收面仍取自不透明层。光追和三角形 VSM 的实心投影体判定可处理均匀通过阈值的常量遮罩，逐纹素镂空投影与透明透射投影尚未实现。[透明合成](../../src/render/pipeline/transparency.rs) · [投影体判定](../../src/scene/material.rs)

## 光源与光照算法的交接

场景侧的 `Light` 保存可编辑参数。提取后，`RenderLight` 提供世界空间的数据，`lights` 负责灯表的 GPU 布局。ReSTIR 也可以生成自己的程序化点光源，提交位置、辐射和范围，沿用同一套编码和绑定。材质请求直接光或环境光时，由光照模块将对应生产者的输出接到声明的槽位。[光源](../../src/render/lights.rs) · [程序化点光源](../../src/experiments/restir/scene.rs) · [光照绑定](../../src/render/lighting.rs)

## 角色描边在哪一步

生成有 NPC 的 Citadel 时，如果角色预设选了 `image`，建场逻辑会将它关闭，避免整幅城堡画面参与屏幕空间描边。加载已保存的世界或使用 `toon outline hull` 等命令后，按角色组件的实际模式执行。[Citadel 建场](../../src/experiments/citadel.rs) · [描边控制](../../src/experiments/cartoon.rs)

| 模式 | 写入时机与输入 |
| --- | --- |
| `hull` | 蒙皮后为标记的子网格沿投影法线外扩轮廓，绘制外壳背面。与原表面共用可见性及深度附件，产生后续解析使用的墨线标识。 |
| `quad` | 复用网格边与邻接面的拓扑，在当前蒙皮姿态下识别边界或朝向翻转的轮廓边，扩成屏幕宽度的四边形，写入同一组可见性与深度附件。 |
| `image` | 在显示阶段读取可见性 ID 和 Reverse-Z 深度。沿八个方向检查背景与几何的轮廓，以及相对深度台阶，把线色混到最终颜色上。 |

几何描边 pass 使用图中的 `Overlay` 阶段标签，但其颜色目标是可见性缓冲。判断算法发生在哪一步，应跟踪它读写的资源。线宽、深度阈值和偏移可在模块配置调整。[建图](../../src/experiments/cartoon/renderer.rs) · [Hull](../../shaders/outline_hull.mesh) · [Quad](../../shaders/outline_quad.mesh) · [图像描边](../../shaders/outline_image.comp) · [参数](../../config/toon.json)

## 直接光与间接光

独立光照栈和组合渲染都会在几何阶段前查询启用的光照模块是否需要阴影射线。启用 ReSTIR 时，光追距离内的蒙皮角色向光线场景发布当帧变形几何。软件后端逐帧更新动态投射物，静态投射物继续复用刚体 BVH。[光照入口](../../src/render/lighting.rs) · [组合渲染](../../src/render/pipeline/composition.rs) · [蒙皮阴影回归](../../src/experiments/restir.rs)

| 分支 | Citadel 内置设置 | 当帧工作 |
| --- | --- | --- |
| ReSTIR DI | 场景光源，每个采样位置 6 个候选，时域及空域复用 | 由可见深度和材质重建接收面，结合可重投影历史生成初始水库，再对邻域重采样，对选出的光样本查询可见性，输出原始直接漫反射。 |
| SVGF | 时域矩估计，随后使用步长 1、2、4 的 à-trous 滤波 | 结合表面、运动、历史和当前直接光抑制噪声，输出供材质请求的直接光信号。 |
| GI-1.2 | `gi: multi` | 每 8×8 像素产生屏幕探针，每个探针 8 条路径。复用接收面、灯光、光线场景和历史；屏幕空间预追踪与场景遍历补全命中。世界空间哈希缓存积累首命中辐射并延迟传递二次反弹，最后将探针结果解析回像素。 |
| Studio HDR IBL | 曝光 −0.35 EV，旋转 26 度，`sky: false` | 向请求环境项的材质提供照明；天空背景开关独立于材质的环境光。 |

GI 和 DI 共享接收面数据，GI 不依赖 SVGF 输出。`restir gi direct` 禁用间接漫反射，`single`、`multi` 和 `uncached` 提供其他探针模式。Auto 尽量为间接光选择光追管线，随后按能力使用内联查询或软件遍历。在兼容的设备和后端模式上，Citadel 的 `prefer_mega_shadows` 自动选用硬件簇加速结构。[直接光图](../../src/experiments/restir/graph.rs) · [SVGF](../../src/render/lighting/denoise.rs) · [GI-1.2](../../src/render/lighting/diffuse_gi.rs) · [遍历策略](../../src/experiments/restir.rs)

## 场景效果和最终合成

- 两处瀑布按程序积分水粒子，重建水面顶点，把当前几何交给可见性与光线表面收集，历史可用时计算前一帧位置。其自定义像素着色使用固定光向、天空渐变、Fresnel 与泡沫。只有河流材质生成河面反射 pass。[流水求解](../../src/experiments/effects/water.rs) · [几何接入](../../src/experiments/effects.rs) · [实际水材质](../../shaders/effect_material.comp)
- 角色 VSM 从蒙皮投影体生成虚拟页，解析时在指定高度和覆盖范围内将可见性乘入已着色颜色。没有蒙皮实例时跳过。接下来才执行透明合成和时域后处理。[角色阴影装配](../../src/render/pipeline/composition.rs) · [虚拟阴影页](virtual-shadow-maps.md)
- CLI 的 `citadel` 和 showcase 默认选择 TAA。库直接打开世界时沿用引擎后处理设置。TAA 读取当前 HDR 颜色、深度、运动向量、历史颜色和表面标签，重投影后存回历史，再进行色调映射。DLSS/DLAA 需显式选择并具备可用的 NVIDIA NGX 后端。[CLI](../../src/main.rs) · [TAA](../../src/render/post/taa.rs) · [后处理接口](../../src/render/post.rs)

场景装配、光源、IBL、ReSTIR、植被与 VSM 的预设在 [citadel.json](../../config/citadel.json)。资产写入场景的实际参数随世界保存。可见性格式、GI 探针数据结构、图像绑定和 shader push 布局与两侧代码共同演进；修改这些约定需要同时更新 Rust 和 GLSL。[GPU 探针布局](../../shaders/gi12_types.glsl) · [渲染图校验](../architecture/render-graph.md)

## 可见区域对象计数

场景可用 `engine.clusters.counted_region_tags` 指定一段左闭右开的区域网格标签。每次区域摆放注册表面时记下相应 ID，GPU 在不透明三角、体素和常规几何完成深度竞争后读取最终 ID 图。只要对象保有一个像素，`Visible counted region objects` 就为它计一次；`Visible counted region pixels` 累计这些表面占据的像素。被完全遮挡、位于屏外或未覆盖任何采样点的对象计为零。这是场景分辨率的不透明覆盖测量，透明合成、上采样和 UI 在其后运行。[GPU 计数](../../shaders/count_region_visibility.comp) · [表面 ID 与测试](../../src/render/geometry/clusters/count_visible.rs)
