# 原生无缝大世界能力边界与全引擎模块重构梳理

本文档回答两个架构问题：第一，引擎层目前已原生内化了哪些大世界无缝流送与切换机制，距离通用超大规模任意二维开放世界还差哪些关键闭环；第二，从 `scene` 到 `rhi` 与仿真子系统，全引擎各模块当前的设计边界、残留耦合以及后续简化与重构方案。

## 一、已内化的原生大世界运行闭环

以下机制已下沉至 `engine`、`scene`、`streaming`、`render` 与 `assets` 核心层，不再依赖特定实验目录的胶水代码：

- **后台异步地图预加载、空间传送门与原子切换**。`Engine` 原生持有转换状态机与 `WorldLoader` 接口。后台线程 `lab-map-load` 独立完成目标世界解析、组件恢复、着色器管线预热以及出生点周边区域可视页与接触页的预流送，主线程在此期间保持当前地图全速模拟与渲染；就绪后在帧边界原子替换世界、驻留器、提取器与调度器并递增 `world_epoch`。场景放置 `engine.map_portal` 传感器时，外圈 `preload_distance` 自动触发后台预热，内圈进入事件无缝交接角色平面速度与相机朝向。[转换状态机](../../src/engine/transition.rs) · [引擎主循环](../../src/engine.rs)
- **跨地图共享虚拟几何页池与归档自动复水**。`Engine` 持有跨世界生命周期的 64 KiB `ScenePagePool`，切换地图或重载存档时保留共有 `.clod` 资产的物理页租约与 SHA-256 归档缓存。实体携带 `engine.clusters.archive` 组件即可在保存 JSON 场景时剥离网格与 DAG 载荷，并在恢复阶段自动按路径或共享资产键复水。[跨图页池](../../src/render/clusters/paging.rs) · [归档复水](../../src/render/clusters/archive.rs) · [共享原语缓存](../../src/assets/primitives.rs)
- **全栈浮动原点自动重定基**。当主控角色或相机目标偏离局部原点超过 `auto_rebase_cells`（每格 32 米）时，`Engine::rebase_regions` 原子平移实体局部矩阵、相机与巡游锚点、骨骼子步插值历史、碰撞宽相、区域驻留粗细代理，并通过 `world_epoch` 与 `region_origin` 同步驱动 TAA/DLSS 历史重投影、ReSTIR 与 GI-1.2 辐射度哈希网格、GPU 发丝状态、双阶段 Hi-Z 遮挡历史、植物风场相位及锚定虚拟阴影图零脏页复用。[原点平移](../../src/scene/regions/origin.rs) · [时域历史偏移](../../src/render/post.rs) · [区域阴影复用回归](../../src/render/vsm/tests.rs)
- **CPU 区域流送、粗细原子交接与局部模拟隔离**。`WorldIndex` 按扇区内容寻址打包交互行与装饰行；`Residency` 优先保障角色支撑页就绪，细页未齐备前保持整格粗代理绘制，并在静态格上缓存不可变 `Arc<[Proxy]>` 切片以消除每帧重排分配。封闭场地内的常驻动态刚体可通过 `engine.regions.local_simulation` 退出跨区流送焦点锚定，避免远距离唤醒周边格。[区域目录](../../src/scene/regions/archive.rs) · [驻留调度](../../src/scene/regions.rs)
- **原生区域太阳虚拟阴影与二维逐格远景剪影**。场景声明 `engine.vsm.regional` 后，渲染器自动从区域原型绑定（由 `RegionClusterBinding::cast_shadows` 区分投射体与纯接收地面）和常驻实例提取简化投射轮廓，对断连植物叶卡构建 `6×5×6` 体素八面体树冠包络，保证粗细代理切换与浮动原点平移期间阴影连续。远景合并网格附带 `engine.regions.hlod` 与 `pack_hlod_cell` 编码的二维格偏移（覆盖局部原点 `±2,048` 格，即 `±65.5 km`），由渲染几何路径做二维包围盒视距剔除，并在 `district.mesh` 内逐图元剔除已进入近景流送半径的格，实现零跳变交接。[区域虚拟阴影](../../src/render/vsm/regional.rs) · [远景剪影网格着色器](../../shaders/plain.mesh) · [几何绘制路由](../../src/render/geometry.rs)
- **声明式场景后处理策略**。世界可通过 `engine.post_mode` 声明默认时域重建模式（`off` / `taa` / `dlss` / `dlaa`），使命令行启动、存档加载与 `MapPortal` 跨图切换保持一致的抗锯齿行为。[后处理配置](../../src/render/post.rs)

---

## 二、距离完整通用无缝大世界引擎仍缺的关键能力

要从当前 `8 km × 4 km` 走廊/盆地大场景演进至任意二维 `16 km × 16 km+` 超大规模纯流式开放世界，还需按以下优先级补齐六项核心能力：

| 优先级与领域 | 当前瓶颈与架构缺口 | 目标方案与最小可验收场景 |
| --- | --- | --- |
| P0 · 地形、高度场与远景扇区流送 | 当前大场景的地面 `.clod` 分块、`HeightField` 碰撞体、水面与远景剪影网格在建场时作为常驻实体一次性全部生成，实体数与扇区数呈 `O(世界总面积)` 增长；且 `CookedAsset` 在内存保留完整原始 `Mesh`，`ScenePagePool` 受 `MAX_UNITS = 16,384` 全局单元上限约束。[地形分块](../../src/experiments/highlands/terrain.rs) · [页池上限](../../src/render/clusters/paging.rs) | 在 `WorldIndex` 增加扇区级地形/高度场/远景包描述，随相机二维扇区窗口按需挂载与卸载 `.clod` 地形块和 `HeightField`；纯 Cluster-LOD 静态资产复水后释放 CPU 原始顶点/索引数组（仅保留包围盒与物理/阴影烘焙摘要）；放开 `MAX_UNITS` 或按活跃扇区窗口重映射单元表。验收：`16 km × 16 km` 世界常驻实体数恒定，主机内存与世界总面积解耦。 |
| P0 · 碰撞世界动静分离与高度场空间索引 | `CollisionWorld` 对所有静态盒构建单一扁平 BVH，区域交互页每提升或降级一批碰撞盒都会令 `CollisionBinding` 失效并触发全量静态 BVH 重建；多个 `HeightField` 查询仍走线性遍历。[碰撞世界](../../src/physics/world.rs) | 将 `CollisionWorld` 拆分为“常驻/扇区级静态层 + 按格增量插拔的区域层 + 动态刚体层”两级 BVH，并为 `HeightField` 建立二维扇区网格索引。验收：高速跨越格边界流送 100+ 静态碰撞盒时，单步宽相更新耗时与世界静态碰撞体总数无关。 |
| P1 · 动态刚体接触岛与休眠唤醒 | 所有 `LinearBody` 与 `AngularBody` 每固定步无条件执行重力积分、扫掠碰撞与成对约束求解；大世界存在上千个静止货箱或碎石堆时 CPU 开销随刚体总数线性上升。[刚体系统](../../src/movement/linear.rs) · [刚体成对求解](../../src/movement/linear/pairs.rs) | 引入接触连通分量（Island）划分与线速度/角速度能量阈值休眠，静止岛跳过窄相扫掠，仅在角色碰撞、冲量注入或支撑平台运动时按岛级联唤醒。验收：1,000 个静止箱堆场景在仅撞击其中一堆时，固定步物理耗时低于全活跃态的 15%。 |
| P1 · 多实体层级预制体流送与二维道路编排 | `WorldIndex` 的 `Prototype` 仅描述单个扁平 `Entity`，带多关节子树与蒙皮子网格的完整角色无法直接作为区域流送原型按需生成；现有大规模行人与巡逻逻辑仍隐含沿 `+X` 主轴往返的一维走廊假设；`region_changes` 差量表在全量存档中以 JSON 序列化，长期游玩后体积膨胀。[区域原型](../../src/scene/regions/archive.rs) · [差量存档](../../src/scene/regions/overlays.rs) | 支持多实体子树模板（Prefab）及其根相对 ID 重映射，使多骨骼蒙皮 NPC、复合机关和带光源建筑可整组流式驻留；以二维样条路网或导航网格替代 `+X` 走廊巡逻；将 `region_changes` 升级为按扇区分页的紧凑二进制差量文件。验收：任意二维路网交叉口流式进出多骨骼蒙皮 NPC 且存取档位姿零误差。 |
| P2 · GPU 驱动统一阴影分箱与远山宏阴影 | `RegionalCasters` 每帧在 CPU 遍历视野及邻域内的代理与实例向 `5×8×8` Clipmap 分箱，最外层 Clipmap 覆盖范围有限，远山脊线无法向盆地投射公里级日落长影；太阳虚拟阴影在可见性着色之后以屏幕空间乘算叠加，尚未在直接光与 GI 注入阶段前统一采样。[区域阴影分箱](../../src/render/vsm/regional.rs) | 将区域实例与 Cluster-LOD 粗级簇的阴影分箱迁至 GPU Compute，复用簇级包围球剔除；为超远距离地形补充低频高度场地平线阴影角图（Horizon Shadow Map）或级联远景页；将太阳 VSM 可见性提前至直接光评估阶段，使间接光反弹自然继承日照遮蔽。验收：2 km 外山峰在日落低角度下向谷底投射连续宏观阴影，CPU 阴影分箱耗时趋近于 0。 |
| P2 · 后台流式管线编译与三维空间音频 | 地图切换虽已在后台线程调用 `warm_shaders`，但首次遇到未进入磁盘缓存的新材质变体或光线追踪管线时仍可能占用切换窗口；`Audio` 目前仅有全局环境轨与非空间化触发音效，缺少三维声源衰减、多普勒与跨区域/跨传送门混音过渡。[管线库](../../src/rhi/pipeline.rs) · [音频运行时](../../src/audio.rs) | 为 `PipelineLibrary` 增加后台低优先级编译队列与增量落盘的 `VkPipelineCache`；在 `audio` 模块引入挂接实体的 3D 空间声源组件、距离衰减曲线、浮动原点坐标同步与跨地图交叉淡入淡出（Crossfade）。验收：冷缓存首次跨区域切换零编译卡顿，瀑布、风车与人群声随距离和朝向平滑过渡。 |

---

## 三、全引擎各模块设计梳理、简化与重构路线图

在完成本次大世界能力内化与死代码清理后，全库依赖方向已恢复自顶向下（`main/console/ui` → `experiments/presets` → `engine` → `render/movement/animation/physics/audio` → `scene/streaming/rdg/rhi/assets/config`）。针对各模块内部仍存在的历史演进痕迹与结构复杂度，建议按以下清单分步简化与重构：

### 1. 场景与实验装配层（`src/scene` · `src/experiments`）

- **现状与痛点**。`Entity` 同时挂载渲染资产（`mesh`、`meshlets`、`hierarchy`、`plant`、`material`、`texture`、`skin`）与实例引用（`instance`、`geometry_assets`），且在 `Entity`、`RawEntity`、`EditableEntity` 三处重复维护 18 个结构字段的手动映射；`experiments/assembly.rs` 与 `experiments/composition.rs` 实际上承担了全引擎通用的“组件驱动系统注册 + 可见性/光照层拼装”职责，却仍留在 `experiments` 命名空间下。[实体结构](../../src/scene.rs) · [实体池与编辑投影](../../src/scene/pool.rs) · [场景组合器](../../src/experiments/composition.rs)
- **简化与重构方案**。
  1. 将资产定义从高频实例表中拆分为独立的 `AssetStore`（Mesh / Material / Texture / AnimationClip 强类型句柄），使 `Entity` 退化为纯空间节点与组件容器，同时用单一序列化视图消除 `Entity` / `RawEntity` / `EditableEntity` 的三处字段镜像。
  2. 将 `experiments/composition.rs` 与 `experiments/assembly.rs` 的通用几何路由、光照栈与固定步系统自动装配提炼为 `engine::assembler` 与 `render::SceneRenderer`，让 `src/experiments/` 仅保留纯粹的场景构建脚本与专题算法实验。

### 2. 引擎主控与调度器（`src/engine`）

- **现状与痛点**。`Engine` 结构体聚合了二十余个跨领域字段（窗口句柄、渲染管线、相机控制、音频、流送池、模拟调度、转换状态机）；`Schedule` 同时维护现代细粒度读写集 `SimulationSystem` 与兼容早期闭包的粗粒度 `System`（后者独占世界写锁、无法与同域系统并行）。[引擎结构](../../src/engine.rs) · [调度器](../../src/engine/schedule.rs)
- **简化与重构方案**。
  1. 将 `Engine` 拆分为 `WorldRuntime`（世界、时钟调度、移动驱动、区域驻留、地图切换）与 `RenderHost`（提取器、共享页池、管线预热、帧队列通信）两个职责内聚的子结构。
  2. 迁移剩余少量旧式 `System` 闭包至声明式 `SimulationSystem`，彻底删除 `Schedule` 中的粗粒度互斥回退分支，简化拓扑排序、冲突检测与子步回滚代码。

### 3. 渲染提取与绘制核心（`src/render`）

- **现状与痛点**。虚拟阴影目前存在 `TriangleCasters`（普通/蒙皮网格）与 `RegionalCasters`（区域粗细代理 + 常驻轮廓）两套独立 CPU 前端及多套 resolve 着色器（LDR/HDR、城市/区域变体）；`VisibilityRenderer` 与 `ClusterLod` 在透明物体、描边、光线追踪 BLAS 输入收集上仍有多处条件分叉。[阴影前端](../../src/render/vsm.rs) · [可见性渲染器](../../src/render.rs) · [簇级渲染](../../src/render/clusters/gpu.rs)
- **简化与重构方案**。
  1. 统一虚拟阴影前端为单一 `SunVsm` 管线：所有静态实例、区域代理与蒙皮网格写入统一的 GPU 投射体表，共用一套参数化 resolve 着色器（通过特化常量或统一线性 HDR 缓冲消除 LDR/HDR 双份着色器变体）。
  2. 在主渲染路径全面统一为线性 HDR 场景缓冲，移除遗留的直接 LDR 着色分支，使反射、大气透视、TAA/DLSS、阴影合成与色调映射拥有单一颜色契约。

### 4. 渲染依赖图与 Vulkan RHI（`src/rdg` · `src/rhi`）

- **现状与痛点**。`Graph::compile` 每帧在构建线程重新执行完整的资源生命周期扫描、图像别名贪心着色、屏障推导与队列划分，而稳态帧之间的图拓扑往往完全一致；RHI 的每帧槽 `Heap` 在绑定表尺寸或槽位变化时按槽重写描述符。[图编译器](../../src/rdg/compile.rs) · [帧槽准备](../../src/rhi/prepare.rs) · [描述符堆](../../src/rhi/heap.rs)
- **简化与重构方案**。
  1. 引入基于 Pass 序列与资源规格签名的编译计划缓存（Compiled Plan Template）：当帧图拓扑与分辨率未变时跳过重编译，仅替换每帧动态输入数据与物理页句柄，降低构建线程 CPU 开销。
  2. 将全局不变或低频变动的持久资产描述符（材质图集、流送物理页池、静态网格流）固定在描述符堆低位常驻区间，动态帧瞬态资源仅更新高位窗口。

### 5. 物理、角色运动与动画（`src/physics` · `src/movement` · `src/animation`）

- **现状与痛点**。骨骼关节目前作为完整 `Entity` 存储在 `World::entities` 中，导致百人级角色场景中骨骼节点占用了绝大部分实体槽位与保存体积；Silver 实验层持有一套功能丰富的分层姿态图、30 Hz 动作匹配、人形重定向与手足接触 IK，而核心 `animation::playback` 播放器仅执行基础片段状态机，二者尚未合流。[角色提取](../../src/render/scene/pose_space.rs) · [通用播放器](../../src/animation/playback.rs) · [Silver 接触系统](../../src/experiments/motion/silver/contact.rs)
- **简化与重构方案**。
  1. 将骨架内部关节从顶层 `World::entities` 剥离为角色根实体持有的紧凑 `SkeletonPose` 组件（仅需对外挂点暴露 Socket 绑定），可将百人场景的 ECS 实体总量降低一个数量级并消除提取器的子树区间特判。
  2. 将 Silver 中已验证成熟的姿态图宿主、重定向与双骨接触 IK 提炼并入 `animation` 标准运行时，使任意导入的 glTF 角色无需编写实验模块即可获得完整的地形适应与交互姿态能力。

### 6. 资产导入、流送基础设施与交互前端（`src/assets` · `src/import` · `src/streaming` · `src/console` · `src/ui`）

- **现状与痛点**。glTF 导入在运行期同步解码纹理并走 CPU 计算 morph 变形，尚未直接产出 `.clod` 与虚拟纹理页包；`streaming` 的页包与磁盘工作线程目前按几何与森林纹理各自实例化；`console.rs` 采用集中式字符串分支匹配所有引擎与实验命令。[模型导入](../../src/import.rs) · [流送核心](../../src/streaming.rs) · [控制台](../../src/console.rs)
- **简化与重构方案**。
  1. 打通离线/后台统一烘焙管线（`import` → `.clod` 几何页 + BCn 压缩虚拟纹素页），让外部大型 glTF 场景导入后自动接入虚拟几何与虚拟纹理流送预算。
  2. 将控制台命令改为随模块注册表自描述挂载（核心引擎注册 `camera` / `post` / `open` / `regions` / `rebase` / `schedule` / `memory`，各实验模块自注册专属调试动词），彻底消除 `console` 对具体实验子模块的静态枚举依赖。
