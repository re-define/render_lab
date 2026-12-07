# 方向光虚拟阴影图

虚拟阴影图将光源空间划成跟随相机移动的多级平面网格。每级页宽是前一级的两倍。相机以整页为单位移动网格原点，仍在覆盖范围内的静态阴影页可跨帧复用。Citadel 使用该路径补充蒙皮角色的太阳投影，森林专题用同一页分配器画树木代理。[光空间与历史资源](../../src/render/lighting/shadows.rs) · [场景装配](../../src/experiments/composition.rs)

## 一页怎样变成阴影

1. **请求。** 接收面标记 pass 由主视图深度反投影得到世界位置，标记其滤波足迹需要的页。每页同时有潜在投影体的分箱信息与版本。[接收面标记](../../shaders/lighting/shadows/vsm_mark.slang)
2. **分配。** 分配器优先覆盖粗层。没有投影体的页直接标为全亮；已有相同光空间坐标、层与投影体版本的物理页复用。其余请求受物理槽和更新预算限制，得到槽位的脏页进入间接工作列表。[页分配](../../shaders/lighting/shadows/vsm_allocate.slang)
3. **绘制。** 清理脏页，再写入投影体深度。区域静态轮廓和逐帧 GPU 蒙皮作业共同更新同一张页目录。静态轮廓按网格版本缓存，动态顶点由蒙皮通道提供。蒙皮路径计算光空间边界和页版本，生成以 64 面为一项的工作，再将三角形并行光栅到脏页。相机视锥外的物体仍可能向屏内投影。[蒙皮投影体](../../src/render/lighting/shadows/skinned.rs) · [作业生成](../../shaders/lighting/shadows/vsm_skin_jobs.slang) · [光栅化](../../shaders/lighting/shadows/vsm_raster_skinned.slang)
4. **采样。** 每级检查覆盖像素的四个深度样本，通过四次比较与双线性权重得出可见性。足迹缺页时尝试更粗一级，全都无覆盖时返回全亮。当场景内全部活跃材质支持 `ShadowMask`（如 `highlands`、`windward-reach` 或纯 PBR/Toon 场景）时，VSM 在材质着色前通过 `regional_vsm_mask.comp` / `skinned_vsm_mask.comp` 输出 `ShadowMaskSlot` 仅调制直接太阳光；当场景包含未声明 `ShadowMask` 的自定义着色器（如 `citadel` 的 GI/角色/瀑布或 `mistwood` 的河流/角色）时，自动回退至着色后由 `skinned_vsm_resolve.comp`（Citadel 限制世界高度 −3 至 18 米）/ `regional_vsm_resolve.comp` 调制场景色。ReSTIR 的灯光遮挡另有射线查询。[跨页采样](../../shaders/lighting/shadows/vsm_sample.slang) · [角色阴影解析](../../shaders/lighting/shadows/skinned_vsm_resolve.slang) · [分流接口](../../src/render/lighting/shadows/interface.rs)

## 覆盖、预算和布局

| 参数 | 内置值 | 作用域 |
| --- | --- | --- |
| `actor_vsm_base_metres` | 1.4 米 | Citadel 最细层一页在世界中的宽度，太阳方向与场景主光共用。生成世界会保存这组参数。旧存档缺少视图参数时，由其中保留的太阳实体及其父变换恢复光向。 |
| `vsm_updates` | 80 页/帧 | 通用运行策略，范围 1 至物理槽数。较小预算限制冷启动和运动后的每帧光栅工作，可能使细层较晚有效。 |
| 层、逻辑网格、物理槽 | 5 层，每层 8×8 页，128 槽 | 着色器共享数组与 CPU 分配尺寸共同约束，合计 320 个逻辑页。 |
| 页分辨率 | 64×64，32 位深度 | 与深度池尺寸和寻址对应；128 表示槽位数。 |

预设和运行预算分别见 [Citadel 配置](../../config/citadel.json) 与 [流送配置](../../config/streaming.json)。改变层和网格容量须同步修改帧布局及分配器，重新编译着色器。[Rust 常量](../../src/render/lighting/shadows.rs) · [GPU 帧布局](../../shaders/lighting/shadows/vsm_frame.slang)

可用 `cargo test --release --locked --lib render::lighting::shadows::tests` 检查分箱与版本。加入 `-- --include-ignored --test-threads=1` 会运行需要兼容 Vulkan 设备的实际深度与缓存验证。

## 大世界中的连续太阳投影

声明 `engine.vsm.regional` 的区域场景从方向光取得光源坐标系，为区域建筑、船、树、居民和活动角色自动装配一张太阳 VSM。初始世界和区域原型的投射网格在装配时生成简化投影轮廓（断连植物叶卡回退至 `6×5×6` 体素八面体树冠包络）并共享其顶点。区域外观细页的到达不会替换这份轮廓。页版本由锚定世界系下的投影几何与变换决定，区域代理 ID、摆放行次序改变或浮动原点平移时仍可零脏页复用相同的深度。普通人群使用相应姿势的网格，带骨骼的活动角色按当前已解算的调色板计算轮廓。树冠的投影使用固定轮廓，叶片的逐叶风摆没有进入阴影图。[区域投影与分箱](../../src/render/lighting/shadows/regional.rs) · [自动装配](../../src/experiments/assembly.rs)

视觉区块可以在启动后增加、替换和卸载建筑。每个视图在当前快照中查找可投影实例，画面外的高楼也可以给画面内的接收面投影。首次遇到流入的 Cluster LOD 网格时，阴影模块从烘焙的根层三角形生成轮廓，细节页的请求和淘汰不改变它。同一 ID 的网格换成另一份资产时会重新取形，阴影页版本包含实际轮廓顶点的指纹。仅接收阴影的标记随实例快照更新。[根层三角形提取](../../src/render/scene.rs) · [区域投射](../../src/render/lighting/shadows/regional.rs)

流入轮廓使用按页写时复制的顶点表。卸载实例后，新帧的阴影分箱去掉该投射体。网格目录移除资产后，可复用相应的顶点范围。旧帧继续持有自己提交的页版本。带骨骼权重的网格在轮廓简化失效时保留源顶点索引，以便逐帧按原权重蒙皮。Vulkan 回归在固定接收点检查真实区块加载、离开和再次进入时的亮度，并另测同 ID 替换与仅接收标记切换。[轮廓表与回收](../../src/render/lighting/shadows/regional/silhouettes.rs) · [深度与缓存回归](../../src/render/lighting/shadows/tests.rs)

每个视图缓存每个不可变代理页的光空间轮廓、包围范围和各级页成员。代理页更换、同身份活动实例接管或相关级别的网格原点移动时，CPU 更新受影响的分箱。坐标系重定基时，CPU 重新投影。每帧将缓存的成员与活动实例的投影合并，再由 GPU 决定重画哪些物理阴影页。巡游日志的 `shadow_proxy_pages` 统计 CPU 重新分箱的源代理页数，物理阴影页的重画量由 GPU 计数器单独记录。[代理页缓存](../../src/render/lighting/shadows/regional/cache.rs) · [身份交接与浮动原点回归](../../src/render/lighting/shadows/tests.rs)

物理页网格按整页移动，接收面使用未取整的视点计算跨级混合和最外圈淡出。Windward 默认配置最细页宽 6 米、最粗页宽 96 米（在光平面上按两个坐标偏移的最大值计，最外圈从 192 米到 288 米逐渐过渡到全亮）；Highlands 采用 11 米 / 176 米，`VsmConfig::default()` 默认为 2.0 米。预算不足的细页可以采样父级。录像的 `Sun shadow deferred pages` 统计缺失的逻辑页请求，`Sun shadow uncovered interior pixels` 则统计进入阴影范围、所有级别都无法提供深度的实际接收像素。[分辨率配置](../../config/windward-shadows.json) · [连续滤波](../../shaders/lighting/shadows/vsm_sample.slang) · [接收面计数](../../shaders/lighting/shadows/regional_vsm_resolve.slang)
