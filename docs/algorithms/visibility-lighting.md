# 从可见表面到 Citadel 最终颜色

Citadel 一帧同时运行不透明几何、材质分箱、时空直接光采样、探针间接光、环境照明、角色阴影和时域重建。它们通过具名光照输入汇合。相同画面中的不同材质可以消费不同的输入。[光照信号与依赖](../../src/render/lighting/stages.rs) · [帧顺序](../../src/render/pipeline.rs)

## 可见性、透明度与运动

普通网格、GPU 池化蒙皮、Cluster LOD 三角簇、区域代理簇与 `4×4×4` 稀疏体素砖都收敛到同一份 64 位可见性附件（`RG32UI`）和 `D32_SFLOAT` Reverse-Z 深度：普通表面写入 `(surface_id + 1, tri)`，三角簇与体素砖均写入 `(surface_id + 1, (cluster_or_hit_page << 6) | tri_in_page)`，几何描边（`Hull`/`Quad`）写入哨兵 `(0, 1)`。Compute 体素先在 64 位原子胜者缓冲中竞争深度与句柄，再解析发布回主可见性/深度图。屏幕像素按材质程序分箱后，所有着色器统一经 [surface.slang](../../shaders/materials/surface.slang) 的 `surfaceTriangle(...)` 从共享 `ShadeItem[]` 与设备地址表重建世界表面属性并生成运动向量；完整的编码位布局与 10 处未统一接缝见[多几何统一管线](../architecture/unified-geometry.md)。[可见性解析](../../src/render/visibility.rs) · [材质分箱](../../src/render/material/shading.rs) · [体素竞争](../../src/render/geometry/clusters/gpu/bricks.rs) · [运动向量](../../src/render/visibility/motion.rs)

glTF `OPAQUE` 走常规路径。`MASK` 在片元阶段将纹理与基色 alpha 相乘并比较阈值，保留的片元写深度和标识。`BLEND` 在场景照明与场景效果后分 16×16 像素块投影三角形，再逐像素按深度排序合成。块列表溢出会扫描全部混合三角形。透明表面保留底层深度，并为时域重建设置响应性标记；屏幕空间 DI/GI 的接收面仍取自不透明层。光追和三角形 VSM 的实心投影体判定可处理均匀通过阈值的常量遮罩，逐纹素镂空投影与透明透射投影尚未实现。[透明合成](../../src/render/pipeline/transparency.rs) · [投影体判定](../../src/scene/material.rs)

## 材质、实例与表面属性

网格实体的 `Instance.material` 可以引用一份材质定义，也可以引用一份共享材质实例。`MaterialDefinition` 规定着色程序、覆盖模式、默认参数及贴图。共享实例只接受一层定义，覆盖基色、金属度、粗糙度、基色图、物理贴图和自发光强度。提取器维护定义到实例的反向引用，修改父参数后重新解析受影响的材质槽。改动覆盖模式会重新选择几何路径。[材质数据](../../src/scene/material.rs) · [增量提取](../../src/render/scene/incremental.rs)

每个物体的 `Instance.appearance` 保存线性 RGB 染色、描边开关和可选画法。普通与簇提交都把染色乘进当前表面的基色。一千个 NPC 可以共用一份制服材质。每个实体的 `skin_binding` 继续决定关节调色板。每个视图单独持有选择，屏幕描边从可见物体记录读取 64 位实体 ID。区域代理和活动实体可以在交接时使用同一个放置 ID。[GPU 物体表](../../shaders/geometry/ordinary_slots.slang) · [簇物体表](../../shaders/geometry/cluster_tables.slang) · [双角色测试](../../tests/material_instances.rs)

glTF 导入器按材质选取主 UV，允许法线、金属粗糙度和自发光再使用一套 UV。具有额外顶点属性的网格保留普通几何和源顶点次序。静态网格可用作者切线，蒙皮表面按变形后三角形和法线贴图的 UV 重建切线空间。当前原生簇页格式保存一套 UV。逐像素法线、自发光和物理参数由不透明、遮罩和透明解析共用。软件和硬件 GI 次级命中传递 UV、第二套 UV 与物体染色。离屏射线采用几何插值法线和常驻基色尾级。材质决定 BRDF 的反射响应。当前 PBR 在正入射时以 0.04 为非金属反射率，金属端使用基色作为反射颜色，粗糙度影响高光分布和环境贴图过滤级别。灯光、环境入射辐射和采样预算归各光照模块。[导入](../../src/import.rs) · [表面求值](../../shaders/materials/physical_surface.slang) · [GI 命中](../../shaders/lighting/gi/gi_hit.slang)

## 光源与光照算法的交接

场景侧的 `Light`（[src/scene/light.rs](../../src/scene/light.rs)）现支持 **7 类物理光源**（由 `LightKind` 声明并经 `Light::validate` 校验）：
- **平行光（`Directional`）**：无限远方向光，支持 `angular_radius_degrees` 太阳盘角半径软影与 `sky_fraction` 漫反射天光占比；
- **点光源 / 球形光源（`Point { range, radius }`）**：`radius == 0` 为经典点光源，`radius > 0`（`Light::sphere`）为带地平线裁剪漫反射、Karis 代表点高光与 ReSTIR 立体角软影的球形光源；
- **聚光灯（`Spot { range, inner_cone_degrees, outer_cone_degrees, radius }`）**：沿 `-Z` 轴平滑内外锥角衰减，支持可选发射孔径半径软影；
- **矩形面光源（`RectArea { width, height, range, two_sided }`）**：解析光栅路径采用 Arvo/Baum 地平线裁剪多边形精确漫反射积分 + Karis 代表点 GGX 高光，ReSTIR DI / GI-1.2 路径采用分层蒙特卡洛面采样光追软影，支持单/双面发射；
- **圆形面光源（`DiskArea { radius, range, two_sided }`）**：解析地平线感知盘面积分 + Karis 代表点高光，ReSTIR/GI 采用同心圆盘分层采样软影；
- **线 / 管状面光源（`TubeArea { length, radius, range }`）**：Picott 闭式线段漫反射积分 + Karis 线段最近点高光，ReSTIR/GI 沿管长与截面半径分层采样软影；
- **半球天光（`Hemisphere { ground_color }`）**：沿 `+Y` 轴的天空-地面双色渐变填充，在 ReSTIR DI / GI-1.2 中以余弦加权半球光线采样产出真实天空/地面遮蔽。

提取后，`RenderLight` 提供世界空间位置、方向与正交切线，`lights` 将每盏灯打包为单缓存行对齐的 **64 字节 `GpuLight`**（`4 × float4`），并在浮动原点平移时自动仅平移局部有限距离光源（保持平行光与半球天光不变）。ReSTIR 也可生成程序化点光源沿用同一套编码与绑定，控制台支持通过 `light point/sphere/sun/spot/rect/disk/tube/hemi` 与 `aim/radius/two-sided` 实时增改。[光源数据](../../src/scene/light.rs) · [GPU 灯表](../../src/render/lights.rs) · [通用光源着色器](../../shaders/common/scene_lights.slang) · [控制台命令](../../src/console/lights.rs)

## 角色描边在哪一步

Citadel 建场时会调用 `cartoon::disable_image_outline` 关闭角色默认的屏幕空间 `image` 描边（将 `Outline::Image` 切换为 `Outline::Off`），同时保留其他角色风格策略。角色材质的 `ink` 指定默认参与资格，每个物体可以继承、启用或关闭，也可以指定 `edges`、`hull`、`quad` 或 `image`。画面选择轮廓独立于这些作者设置，每个渲染视图快照（`Snapshot::selected`）可独立指定选中实体。选中加权 Cluster LOD 角色时，可见性结果已经包含其身份，选中本身不会触发几何换路。显式选择 `edges`、`hull` 或 `quad` 的物体走普通几何路径以取得相应的三角形或边拓扑。[核心角色特性](../../src/render/features/cartoon.rs) · [Citadel 装配](../../src/experiments/citadel.rs) · [共享几何描边](../../src/render/outline.rs) · [屏幕描边](../../shaders/geometry/outline_image.slang)

| 模式 | 写入时机与输入 |
| --- | --- |
| `edges` | 根据网格边和当前朝向生成三角形边掩码，着色时按掩码绘制轮廓。显式选用这个模式时可以从网格重建邻接。 |
| `hull` | 蒙皮后为标记的子网格沿投影法线外扩轮廓，绘制外壳背面。与原表面共用可见性及深度附件，产生后续解析使用的墨线标识。 |
| `quad` | 复用网格边与邻接面的拓扑，在当前蒙皮姿态下识别边界或朝向翻转的轮廓边，扩成屏幕宽度的四边形，写入同一组可见性与深度附件。 |
| `image` | 在显示阶段读取可见性 ID 和 Reverse-Z 深度。沿八个方向检查背景与几何的轮廓，以及相对深度台阶，把线色混到最终颜色上。 |

几何描边 pass 使用图中的 `Overlay` 阶段标签，但其颜色目标是可见性缓冲。判断算法发生在哪一步，应跟踪它读写的资源。线宽、深度阈值和偏移可在模块配置调整。[建图](../../src/render/features/cartoon.rs) · [Hull](../../shaders/geometry/outline_hull_mesh.slang) · [Quad](../../shaders/geometry/outline_quad_mesh.slang) · [图像描边](../../shaders/geometry/outline_image.slang) · [参数](../../config/toon.json)

## 直接光与间接光

独立光照栈和组合渲染都会在几何阶段前查询启用的光照模块是否需要阴影射线。启用 ReSTIR 时，光追距离内的蒙皮角色向光线场景发布当帧变形几何。软件后端逐帧更新动态投射物，静态投射物继续复用刚体 BVH。[光照入口](../../src/render/lighting.rs) · [组合渲染](../../src/render/pipeline/composition.rs) · [蒙皮阴影回归](../../src/experiments/restir.rs)

| 分支 | Citadel / Solstice 典型配置 | 当帧工作 |
| --- | --- | --- |
| ReSTIR DI（NVIDIA RTXDI 2-ray + 3D Local Light Grid + 平行光拆分） | 场景全 7 类光源，GPU 3D 局域光网格（`32×16×32`）+ 互斥无界 Vose Alias Table，主/次平行光拆分 + `float hitDist` 最近遮挡距离 + VSM 融合 + 2-ray 初始可见性丢弃 + 留一均值 Boiling Filter + Pairwise MIS | 独立数学模块（`restir/math.rs`、`restir_math.slang`、`restir_rtxdi.slang`、`restir_light_grid*.slang`）与 32 B `DiReservoir` / 16 B Thin-GBuffer（共用重心预滤波 `samplePbrPaletteBary` 与解析重心 `geometricSpecularAaRoughness`）：（1）`directional_split` 将主太阳/月光与次级天顶平行补光移出局域光表独立用 Cranley-Patterson R2 盘面序列确定性评估（纯平行光场景置空表标志跳过无效局部采样）；（2）`partition_gpu_light_bytes` 将剩余局域光严格互斥地划分为有限范围灯光（散射至相机居中世界对齐 `32×16×32` GPU 3D 网格，格距由活跃中位半径自适应 `clamp(median * 0.35, 2, 16)`，单细胞内按距离衰减精确加权、单 δ 灯零方差单次求值，溢出 `>16` 或出界无缝回退全局 Alias Table 保持 100% 无偏）与无界/超距灯光池（`unboundedAliasTable`）；（3）4 套光追后端（Mega `ClusterRays` / Proxy / Inline / Software）统一采用 4 B `float hitDist` 载荷，常规局域光沿用 `SKIP_CLOSEST_HIT` 零开销判遮挡，ReLAX 下的不透明主太阳射线以最近命中距离输出至独立 NRD SIGMA 通道（VSM 全遮挡写 `0.05 m` 接触距离并跳过光线）。 |
| 独立时空降噪（NRD SIGMA + 感知空间 NRD ReLAX / SVGF 2.0） | 默认 `denoise: relax`（支持 `relax`/`svgf`/`spatial`/`off` 控制台热切），独立于 `render::lighting` | 原生 Slang 移植 **NRD SIGMA** 2-Pass 物理接触硬化太阳阴影降噪（16 B/px Ping-Pong 历史、4 B/px 打包 `half2(vis, shadowReactive)`，接触半影 `<0.75 px` 零模糊防漏光，移动阴影单帧清除）与 **感知空间 NRD ReLAX** 5 阶段管线（Direct 纯局域光在可逆 Reinhard 感知空间与像素尺度容差下过滤，末步提交纯局域光历史后再解析合成 `sunEv * sigmaVis` 保持高光锐利；**GI-1.2 间接漫反射 48 B/px 保持核心算法零侵入**）；全部 13 份 Compute 管线接入预热，另保留 SVGF 2.0、空域 À-trous 与直通模式。详见[独立时空降噪模块](denoising.md)。 |
| GI-1.2 | `gi: multi`（核心算法保持不变） | 每 8×8 像素产生屏幕探针，每个探针 8 条路径。复用统一 `RayScene` 16 B `RayInstanceAttr` 属性编码与 `ray_bindings.slang` 着色器绑定表（`RAY_TLAS_PUSH_OFFSET(N)`）；世界空间哈希缓存积累首命中辐射并支持浮动原点平移探针偏移，最后将探针解析为 `Signal::RawIndirectDiffuse` 交给独立降噪模块（ReLAX 下全分辨率时空降噪，其他模式零开销直通）。 |
| 硬件 Cubemap IBL | `Source::Studio`（Citadel / Mistwood）或 `Source::Sky` 程序 Rayleigh+Mie 天空（Solstice），支持外部 `.hdr` | 预过滤 128×128×6×7 mip `TextureCube<float4>`（嵌入式硬件三线性采样器）+ L2 球谐漫反射；结合 Fdez-Agüera 2019 多散射能量补偿与 Heitz 2014 Smith-GGX 提供精确镜面反射与环境漫反射；当 GI-1.2 开启时自动消除 GI 与 IBL 的漫反射重复叠加，全管线零硬编码回退灯。 |

GI 和 DI 共享接收面数据与统一 `RayScene` 属性/绑定表，GI 核心算法本身不依赖直接光降噪结果；启用 `Denoise::Relax` 时由独立 `render::denoise` 模块统一对 `Signal::RawDirect` 与 `Signal::RawIndirectDiffuse` 执行后置降噪。`restir gi direct` 禁用间接漫反射，`single`、`multi` 和 `uncached` 提供其他探针模式；`restir denoise off/spatial/svgf/relax` 可实时切换降噪后端。Auto 尽量为间接光选择光追管线，随后按能力使用内联查询或软件遍历。在兼容的设备和后端模式上，Citadel 的 `prefer_mega_shadows` 自动选用原生硬件簇加速结构（可变形植物走持久化显式 `TriangleClusterTemplates` + 每帧全帧率风动 `INSTANTIATE_TRIANGLE_CLUSTER`，静态簇复用显式 CLAS 缓存池，动态蒙皮角色走模板实例化 + Multi-CBLAS + PTLAS）。[直接光图](../../src/render/lighting/restir/graph.rs) · [ReSTIR 数学模块](../../src/render/lighting/restir/math.rs) · [独立降噪模块](../../src/render/denoise.rs) · [NRD ReLAX 详解](denoising.md) · [GI-1.2](../../src/render/lighting/diffuse_gi.rs) · [硬件 Cubemap IBL](../../src/render/lighting/ibl.rs) · [统一光线属性](../../src/render/accel/attributes.rs) · [阴影簇与模板](cluster-voxels.md)

## 场景效果和最终合成

- 两处瀑布按程序积分水粒子，重建水面顶点，把当前几何交给可见性与光线表面收集，历史可用时计算前一帧位置。其自定义像素着色使用场景物理光源与天空渐变、Fresnel 与泡沫（不再硬编码光照方向）。只有河流材质生成河面反射 pass。[流水求解](../../src/render/features/effects/water.rs) · [几何接入](../../src/render/features/effects.rs) · [实际水材质](../../shaders/materials/effect_material.slang)
- 角色 VSM（`engine.vsm.skinned` / `SkinnedVsmShadowAlgorithm`）与区域 VSM（`engine.vsm.regional` / `RegionalVsmShadowAlgorithm`）在统一材质着色器光照 ABI v2（[lighting_abi.slang](../../shaders/materials/lighting_abi.slang)）下全部稳定走**着色前 `ShadowMaskSlot` 路径**：`skinned_vsm_mask.comp`（高度范围 `[-3, 18] m`，无蒙皮实例时跳过）与 `regional_vsm_mask.comp` 产出逐像素 `[0, 1]` 太阳可见性缓冲，多阴影共存时经 `shadow_mask_combine.comp` 按 `min(dst, src)` 合并，再由所有材质着色器仅调制直接太阳光，不再压暗 GI、IBL 与自发光；随后再执行大气、透明合成和时域后处理。[多阴影合成](../../src/render/lighting/shadows/interface.rs) · [帧编排](../../src/render/pipeline.rs) · [虚拟阴影页](virtual-shadow-maps.md)
- `citadel` 配备 24 小时连续昼夜循环（[day_night.rs](../../src/experiments/citadel/day_night.rs)）：单一稳定槽位方向主光平滑实现太阳↔对跖月光交接，同步联动天顶补光、20 盏信标/上射灯强弱曲线、`lab.ibl` 曝光与 [vegetation_sky.slang](../../shaders/lighting/ibl/vegetation_sky.slang) 动态日/暮/月/星空天空，支持 `citadel time [0..24]` 与 `citadel day-cycle [on|off|speed SECONDS]` 实时控制。
- `citadel`、`highlands`、`mistwood` 和 `solstice` 在场景组件中声明 `"engine.post_mode": "taa"`，无论通过 CLI、showcase 还是库接口 `experiments::open` / `DefaultWorldLoader` 打开都会自动启用 TAA；未声明该组件的场景沿用引擎默认后处理设置。TAA 采用 Catmull-Rom 历史采样 + **标准可逆 Reinhard Tonemap 空间**（`hdrToTonemap` / `tonemapToHdr`）3×3 YCoCg 方差裁剪与对称混合（天然抑制高光萤火虫且彻底消除暗区锁定拖影）、8-bit 几何响应掩码（来自半透明、粒子、SSR）以及经 `directLight.moments.w → hdrColor.a` 零拷贝传递的 **NRD SIGMA + ReLAX 统一光照突变响应掩码**（同步喂给 `taa.slang` 与 `dlss.slang` 的 `pInBiasCurrentColorMask`，消除静态地面移动阴影拖尾并完整保留远景柱廊与树冠亚像素超采样）；DLSS/DLAA 支持 FP16 HDR 原生输入、`pInBiasCurrentColorMask` 及每视图独立 NGX 句柄；屏幕描边对齐当前帧抖动像素坐标。[CLI](../../src/main.rs) · [场景装配](../../src/experiments/assembly.rs) · [TAA](../../src/render/post/taa.rs) · [后处理接口](../../src/render/post.rs)

场景装配、光源、IBL、ReSTIR、植被与 VSM 的预设在 [citadel.json](../../config/citadel.json)。资产写入场景的实际参数随世界保存。可见性格式、GI 探针数据结构、图像绑定和 shader push 布局与两侧代码共同演进；修改这些约定需要同时更新 Rust 和 Slang。[GPU 探针布局](../../shaders/lighting/gi/gi12_types.slang) · [渲染图校验](../architecture/render-graph.md)

## 可见区域对象计数

场景可用 `engine.clusters.counted_region_tags` 指定一段左闭右开的区域网格标签。每次区域摆放注册表面时记下相应 ID，GPU 在不透明三角、体素和常规几何完成深度竞争后读取最终 ID 图。只要对象保有一个像素，`Visible counted region objects` 就为它计一次；`Visible counted region pixels` 累计这些表面占据的像素。被完全遮挡、位于屏外或未覆盖任何采样点的对象计为零。这是场景分辨率的不透明覆盖测量，透明合成、上采样和 UI 在其后运行。[GPU 计数](../../shaders/geometry/count_region_visibility.slang) · [表面 ID 与测试](../../src/render/geometry/clusters/count_visible.rs)
