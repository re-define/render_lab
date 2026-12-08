# 从世界更新到 Vulkan 提交

当前改动、尚未达标的指标和每一步的验证结果见[引擎重构进度](refactor-progress.md)，各模块尚存的设计债与优先级梳理见[全模块设计审查与问题清单](design-review.md)，当前场景自定义渲染技术的完整实现机制与接口现存问题见[场景自定义渲染技术实现机制与接口现存问题](scene-custom-techniques.md)，面向全场景复用的渲染技术盘点与统一插拔架构规划见[统一模块化渲染架构设计方案](modular-rendering-architecture.md)。

在 Citadel 中，同一帧会用到驻留、角色模拟、蒙皮、植被、光照和显示几个模块。确认开销归属时，先沿 `Engine::tick` 找到执行线程，再看该线程内部的计时。[引擎入口](../../src/engine.rs) · [本机测量](../citadel-benchmark.md)

| 执行端 | 本帧工作 | 交给下游的结果 |
| --- | --- | --- |
| 主线程 | 更新相机和角色周边驻留、音频与模拟时钟，执行到期系统，再提取可见场景所需的数据 | 含相机、分辨率与不可变场景数据的 `Snapshot` |
| 构建线程 | 按当前技术声明 pass，编译资源依赖，准备所需管线 | 可执行的帧计划 |
| RHI 线程 | 为帧槽准备缓冲、图像、描述符及上传，录制命令、提交、回收完成帧 | 显示或离线回读、GPU 时间戳与计数器 |

有界队列限制在途工作。线程可以重叠，CPU 各阶段的中位数与 GPU span 不能相加换算窗口帧率。离线逐帧等待完成的示例还包含回读和等待。[线程与队列](../../src/engine/pipeline.rs) · [RDG 与 RHI](render-graph.md)

## 模块职责与依赖方向

| 模块 | 拥有的状态和决策 | 与相邻模块的交接 |
| --- | --- | --- |
| `config` | L0 零上行依赖配置层：模块配置读取、统一 `config::streaming`（含 `SharedLimits`/`standby_submissions` 校验）与 `SimulationConfig` 显式依赖注入（`embedded`/`load_from_dir` + 错误聚合） | 无对 `physics`/`movement`/`engine` 的反向引用，支持显式注入与进程内 `with_simulation_config` 作用域覆盖。[配置](../../src/config.rs) · [模拟配置](../../src/config/simulation.rs) · [流送配置](../../src/config/streaming.rs) · [配置索引](../configuration.md) |
| `sim` | L1 纯模拟调度框架：`Schedule`、`System`、`SimulationSystem`、跨时钟 `SimResource` 写冲突校验（接入 `Schedule::validate()`）、枚举延迟格式化冲突报告与可复用子步 `Undo` 回滚 | 经 `scene::changes` 与 `World::is_clock_paused` 访问世界状态，消除对 `Entities` 内部与分区的穿透耦合；`TransformBindings::world_with_hierarchy` 严格要求 `Hierarchy`/`World` 权限。[调度核心](../../src/sim.rs) · [世界运行时](world-runtime.md) |
| `scene` | 世界、实体、组件、类型化代数资产池（`scene::assets`）、序列化、变更日志与跨模块钩子注册 | 调度器通过世界 API 发布修改，提取器按日志更新不可变快照；`TypedPool` 提供稠密类型查询与签名同步；通过 `scene::assets`、`scene::keys` 与 `scene::hooks` 实现全仓 **18/18 顶层生产模块零环 DAG**。[世界](../../src/scene.rs) · [资产池](../../src/scene/assets.rs) · [组件键](../../src/scene/keys.rs) · [扩展钩子](../../src/scene/hooks.rs) |
| `scene::regions` | CPU 分区目录、稳定放置 ID、兴趣范围、实体激活、休眠与原子原点平移 | 向模拟提供活跃实体，向提取提供区域代理；接入 RLRP v3 `PackageDependencyManager`（含 SHA-256 校验与 `.clod` 路径）与外部驱动回调（`advance_drivers`），对 `physics`/`movement` 零上行依赖。[分区生命周期](entity-resource-streaming.md) |
| `animation` | 动作求值、骨骼姿态、动画 LOD、通用 UAF 姿态图/动作搜索运行时、独立布娃娃与泛化物理链 | 核心 `animation::runtime` 提供真实 glTF `Track` 采样、动态角色缓存、持久 `InertialState`、`SimLod` 与并行求值，拆分 `SkeletonRig`/`HumanoidSemantics` 与泛化 `ChainSpec`/`PhysicalChains`，布娃娃脱离 `PLAYER` 并接入高度场/胶囊碰撞，对 `movement`/`engine` 零反向依赖。[动画](../../src/animation.rs) · [UAF 运行时](../../src/animation/runtime.rs) · [角色运动](character-motion.md) |
| `movement`（Mover） | 移动意图（多动作通道 `MovementInput`、`FacingMode`）、移动方式、带墙体回夹的角色根运动与动态 OBB 角冲量线性移动驱动 | 通过 `scene::keys::RAGDOLL_OWNER` 与 `RootMotionAdapter` 彻底解耦 `animation`（仅依赖 `config`/`physics`/`scene`/`sim`）；动态 `BoxCollider` 接入 `physics::rigid::box_contact_manifold` 多点接触。[角色运动](character-motion.md) · [移动入口](../../src/movement.rs) |
| `physics` | `PhysicsBackend` 抽象（含全几何 `depenetrate_sphere`）、碰撞形状、空间索引（盒体 + BVH `capsule_index`）、查询、接触、关节与刚体窄相/冲量解算（Sutherland–Hodgman OBB 面裁剪 + 库仑锥 `accumulated_jt` 切向摩擦） | 统一承载刚体动力学与碰撞查询，对 `movement`/`engine` 零反向依赖。[物理模块](../../src/physics.rs) · [刚体解算](../../src/physics/rigid.rs) · [碰撞发布](../../src/physics/world.rs) |
| `audio` | `AudioBackend`（`RodioBackend`/`MemoryAudioBackend`/`NullAudioBackend` 自动降级）、`MixBus` 混音总线、显式 3D 空间化、后端声部回收与异步 `AudioEvent` 队列 | 引擎在世界更新时同步相机听者与事件队列，切换世界时触发 `WorldLoader` 生命周期钩子。[音频生命周期](audio.md) |
| `assets` | 通用资产定位、加载、内容寻址与生成代数门面（底层池由 `scene::assets` 持有） | 单向依赖 `scene`（彻底打破 `assets <-> scene` 环，对 `render`/`import` 零反向依赖）；实验专用烘焙器归 `experiments/shared_assets`。[资产入口](../../src/assets.rs) · [资产目录](../../assets/README.md) |
| `import` | 可插拔 `AssetImporter` / `GltfImporter` / `ImportedScene` 外部模型解析与去重合并 | 独立子图校验后增量合并进活体目标世界，修复动画引用重复重映射，保留 `Entities::journal` 并跳过孤立未引用节点。[导入器](../../src/import.rs) |
| `presets` | 预设名、输入文件与建场入口的映射（复用 `experiments::PRESETS`） | 供 CLI 与外部调用方选择场景（`experiments -> presets` 零反向依赖）。[预设注册](../../src/presets.rs) |
| `experiments` | 实验组件、算法组合、镜头、共享演示资产与专有系统 | 通过 `ConfiguredWorld` 提供技术、材质、调度与 `SnapshotRegistry`。新场景功能在这里登记。[实验装配](../../src/experiments/assembly.rs) |
| `engine` | tick、时钟、核心 `SceneModule` / `SceneModuleRegistry` 与显式 `SpringOwner`、条件变量帧完成通知、任意 N 视图 `ViewId` 交接、非排空副视图回读、无头模式（`open_headless`）和原子世界切换 | 后台切换使用独立暂存 `SharedPagePool` 与取消令牌；通过 `WorldLoader` 暴露 `on_unload`/`on_loaded` 钩子与公开 `TransitionContext::pipelines`，并为含碰撞体世界自动注册 `WORLD_QUERY`。[引擎装配](../../src/engine/assembly.rs) · [切换契约](../../src/engine/transition.rs) · [线程交接](../../src/engine/pipeline.rs) |
| `render` | 提取不可变快照，按宿主装配的 `Technique`、内置 `RenderFeatureRegistry`（`render::features`）与全 12 类 `RenderModuleKind` 直挂的单轨 `PipelineModules` 声明绘制工作 | 消费世界与模拟发布的数据，通过 `FrameProducts`/`SceneLayers`/`FrameBlackboard` 传递可见性/深度/多阴影合并 `ShadowMaskSlot`/HDR 色与排序粒子结果；支持多 `GeometryContributor` 拼装、统一材质着色器光照 ABI v2（`lighting_abi.slang` 固定 Binding `0..14` + 8 B Push）、独立 `engine.lighting.{accel,direct,denoiser,gi}` 配置、原生 5 操作 Mega Geometry、材质分箱并发写、Ping-Pong TAA 与 DLSS 直读色调映射。[渲染流程与边界](#渲染模块的功能) |
| `streaming` | 页文件读取、任意 N 视图需求优先级、多页逐页 IEEE CRC32 校验、满池回包排空、背压计数与预算仲裁 | 交付细节选择、上传源与票据；Vulkan DirectStorage 互操作已下沉至 `rhi/directstorage.rs`，`PooledPage::drop` 免疫锁中毒且无隐式磁盘 I/O。[页策略](../../src/streaming.rs) · [准入](../../src/streaming/policy.rs) |
| `rdg` | 统一 `ResourceMeta` 存储、`AccessMask(u64)`、`ComputeDisjointWrite`、`ImageSubresource`（mip/layer）屏障、`Op::BuildClusterBottom::extra_clusters` 双池依赖、泛化图形管线描述、裁剪后 16 槽 LRU `FrameTemplate` 缓存与纯执行元数据 | 零上行依赖；支持 `VertexFragment`/`TaskMesh`、`GraphicsPipelineDesc`、2D/2DArray/3D/Cube 图像、`ComputeImageWrite`/`ComputeImageReadWrite`、零分配结构指纹与命中跳过 SPIR-V 校验。[编译](../../src/rdg/compile.rs) · [裁剪](../../src/rdg/liveness.rs) · [执行元数据](../../src/rdg/execution.rs) |
| `rhi` | 完整 `RhiBackend` / `NullRhiBackend`、类型化 `WindowHandle`、真 3 硬件队列族（Graphics + Async Compute + DMA Transfer 与 QFOT）、VMA 风格渐进分配器 + `VK_EXT_memory_priority`、专用缓冲持久映射、零分配命令录制、反射规范化 `PipelineKey`、原生 5 操作 CLAS/显式模板代次缓存/PTLAS 按形态回收与 16 MiB 步进池化 Scratch | 仅依赖 `config`/`rdg`/`streaming`（对 `render` 零反向依赖），通过 `FrameSubmission`/`FrameResidency` 接收帧计划、按真实 `ViewId` 追踪退休错误并管理 N 视图历史宽限保留。[后端接口](../../src/rhi/backend.rs) · [执行契约](../../src/rhi/execution.rs) · [队列](../../src/rhi/queues.rs) · [簇加速结构](../../src/rhi/clusters.rs) · [内存压力](../../src/rhi/streaming.rs) |
| CLI、UI | 纯无副作用 CLI 解析；GPUI `Studio::step_frame` 独立帧循环、共享主题 `ui::theme`、EMA 平滑 + 分级节流遥测 `ui::state`（顶栏/HUD 350 ms、检查器 500 ms + `Freeze`/`Capture` 锁定与等宽数字对齐）、按需快捷键条与 `ViewportSurface`/`SceneInspector` 抽象 | `Render::render()` 纯声明式无 `engine.tick()` 重入，不逐帧刷屏也不重算场景详情，支持控制台历史回溯、`Pass` 详情折叠与资源列表分页展示，`ui/` 对 `experiments` 零直接依赖。[CLI](../../src/cli.rs) · [窗口](../../src/ui.rs) · [主题](../../src/ui/theme.rs) · [遥测节流](../../src/ui/state.rs) |
| `console` | Shell 引号分词、链式 `Vec<Arc<dyn CommandExtension>>` + `CommandOutcome`、`ConsoleUiState` 与非阻塞后台任务队列 | 仅依赖核心引擎与 `WorldLoader`；支持交互 UI 后台异步执行 `load`/`import`/`stoprecord`。[控制台](../../src/console.rs) |
| `recording` | 捕获默认值、可配帧率 `LiveRecording::with_fps`、PATH 优先 FFmpeg 与 `stderr` 捕获、非阻塞 `Drop` | 消费帧输出或回读像素，离线等待使用条件变量 `Engine::wait_frame`。[录制](../../src/recording.rs) · [离线入口](../../src/main.rs) |

三类虚拟资源的选择粒度不同。几何与虚拟纹理通过统一的共享磁盘 I/O 服务与 `Streamer` 申请文件细页，在同一帧内通过公平防饿死预算仲裁共享传输配额；几何消费者选择可绘制的簇，虚拟纹理消费者增量注册瓦片包并维护页表。虚拟阴影由 `render::lighting::shadows` 依据接收器与脏页决定当帧重绘，用同一视图的更新预算约束多个阴影生产者。RDG 统一表达其执行依赖。[几何分页](../../src/render/geometry/clusters/paging.rs) · [虚拟纹理流送](../../src/render/material/streamed.rs) · [虚拟阴影](../../src/render/lighting/shadows.rs)

扩展时先确定谁有权改变状态。一个新的实验变形器随快照贡献登记，图形算法读该快照；一个新的页消费者提交需求，由设备时间线证明完成。把实验名加入通用提取器、让选页器构造 pass、或让图编译器根据驱动回报发布驻留，都会绕过上述所有权。改动这些接口时同时验证跨帧引用、失败重试与切换世界的行为。

## 渲染模块的功能

主线程的提取器将世界变更整理成不可变快照。构建线程按宿主选定的技术准备几何和可见性，从可见表面取得光照输入、按材质着色，再合成场景效果、透明表面和显示结果。每个视图建立自己的帧图，同一帧的多个视图可以共享提取后的场景。[提取入口](../../src/render/scene.rs) · [相机与快照](../../src/render/scene/view.rs) · [帧编排](../../src/render/pipeline.rs)

| `render` 子模块 | 它管理的状态和交接 |
| --- | --- |
| `scene` | 消费世界变更、动画姿态和注册的扩展，更新实例、模型槽、姿态和资源引用，向各视图发布 `Snapshot`。模拟实体的创建与休眠归世界分区。[提取与蒙皮](extraction.md) |
| `geometry` | 选择网格与簇的 LOD，准备蒙皮、变形顶点、本帧可复用的网格输入和绘制批次。向可见性目标提交表面，向阴影和光追提供变形表面或代理。簇 BVH 的叶子对应簇组，随几何分页处理。[几何](../../src/render/geometry.rs) · [簇 BVH](../../src/render/geometry/clusters/bvh.rs) |
| `material` | `MaterialPrograms` 注册着色程序及其光照输入，快照持有分配 bin 的注册表。材质绑定管理槽位、贴图图集与 GPU 记录。着色阶段对可见像素分类、散布，再按 bin 间接派发。场景文件保存材质标识。[注册](../../src/render/material.rs) · [绑定](../../src/render/material/bindings.rs) · [着色](../../src/render/material/shading.rs) |
| `visibility` | 持有可见性 ID、深度和表面登记表，将普通绘制与簇绘制的实例、几何地址和前帧引用整理为 `ResolveInputs`。需要时生成表面运动矢量。只写轮廓或不透明批次的绘制函数可以单独取得可见性附件。[可见性](../../src/render/visibility.rs) · [表面记录](../../src/render/visibility/tables.rs) |
| `lights` | 按世界实体 ID 提取全部 7 类物理光源（平行光、点光源/球形光源、聚光灯、矩形/圆形/管状面光源与半球天光），打包为单缓存行 64 字节只读 GPU 灯表与哈希签名，并在浮动原点平移时按有限/无限属性自动保活。普通/透明 PBR、Toon、植被、ReSTIR DI 与 GI-1.2 通过同一入口消费灯表。[光源数据](../../src/scene/light.rs) · [光源与绑定](../../src/render/lights.rs) |
| `accel` | 收集当前几何和遮挡代理，准备软件光追 BVH 或硬件 BLAS/TLAS，并在同一帧复用索引与 BLAS。向 GI、阴影等查询方提供遍历资源。设备端分配、实际构建命令与退役归 RHI。[光追几何](../../src/render/accel.rs) · [查询场景](../../src/render/accel/scene.rs) · [设备执行](../../src/rhi/ray.rs) |
| `lighting` | 按声明的依赖运行直接光（含核心 ReSTIR DI）、间接漫反射及环境光贡献，输出材质需要的光照资源。`lighting::shadows` 管虚拟阴影页、预算与缓存，并向几何发布需要保留投影体的空间范围。算法历史由各自的生产者维护。[光照信号](../../src/render/lighting/stages.rs) · [ReSTIR DI](../../src/render/lighting/restir.rs) · [虚拟阴影](../../src/render/lighting/shadows.rs) |
| `denoise` | 独立时空降噪子系统（对 `render::lighting` 零依赖），封装原生 Slang 移植的 NVIDIA NRD ReLAX（5 阶段 Ping-Pong 双历史降噪，同时覆盖 ReSTIR DI 与 GI-1.2 间接漫反射）、SVGF 2.0、空域 À-trous 与无损直通模式。[降噪入口](../../src/render/denoise.rs) · [NRD ReLAX](../../src/render/denoise/relax.rs) · [算法说明](../algorithms/denoising.md) |
| `post` | 管理视图的时序状态，消费场景颜色、深度和运动矢量，按配置完成 TAA、DLSS 或 DLAA，线性 HDR 路径另做色调映射。[时序重建](../../src/render/post.rs) · [色调映射](../../src/render/post/tone_map.rs) |
| `features` | 自包含核心 `RenderFeature` 与 `RenderFeatureRegistry::builtin()`，向 `DefaultWorldLoader` 与实验加载器统一提供 `ClusterLod`、`RegionalVsm`、`SkinnedVsm`、`Vegetation`（含风动与大气）、`SurfaceEffects`（瀑布/河流/反射）与 `Cartoon`（角色 SDF 与描边）的快照提取、材质注册、模拟时钟与管线安装 | [核心特性](../../src/render/features.rs) · [角色](../../src/render/features/cartoon.rs) · [水体](../../src/render/features/effects.rs) · [植被](../../src/render/features/vegetation.rs) |
| `pipeline` | 统一帧编排骨架（`build_frame_with_staged_modules`），装配多 `GeometryContributor`、多阴影 `ShadowMaskSlot` 合成、单轨 5 槽光照 DAG、粒子、天空背景（`BackdropSlot`）和后处理阶段；各渲染器独立持有 `PipelineModules`（零全局有状态单例），通过 `FrameBlackboard` 与 `ViewId` 组合算法接口并发布 `FrameProducts`。[帧编排](../../src/render/pipeline.rs) · [模块接口与黑板](../../src/render/pipeline/modules.rs) · [组合](../../src/render/pipeline/composition.rs) · [帧产品](../../src/render/pipeline/frame_graph.rs) · [驻留绑定](../../src/render/pipeline/stream_resources.rs) |
| `particles` | 基于 4-pass Slang Compute 的 GPU 计算粒子系统（模拟/curl 噪声/深度碰撞、发射、16×16 屏幕分块裁剪、软深度 HDR 合成），通过 `ParticleAlgorithm` 接口接入 RDG。[GPU 粒子模块](../../src/render/particles.rs) · [架构说明](slang-modules-particles.md) |
| `outline` | 共享几何轮廓（`edges`、`hull`、`quad`）的拓扑构建与蒙皮后外扩，以及显示阶段屏幕空间 `image` 描边与视图选中轮廓渲染。[描边模块](../../src/render/outline.rs) |

`render::clusters` 和 `render::ibl` 保留为公开导出路径，分别指向几何和光照内部的同一个实现。外部技术仍可通过 `Technique` 构建帧图；内置组合器及其写入接口由引擎内部使用。普通网格、蒙皮、Cluster LOD 三角簇、`4×4×4` 稀疏体素砖与区域代理在可见性缓冲、表面重建、阴影和光追上的完整统一机制及当前接缝见[多几何统一管线](unified-geometry.md)。[公开入口](../../src/render.rs) · [技术接口](../../src/render/pipeline.rs)

**光源跨分区。** 同一世界内，`SceneLights` 按稳定实体 ID 排序维护活动光源并发布只读 GPU 灯表与哈希签名（增删其他灯造成的 GPU 槽位变化不影响实体身份）。VSM 支持从活动方向光动态同步太阳方向（无活动方向光时回退投影配置），ReSTIR 以灯表签名维护算法历史。[光源与绑定](../../src/render/lights.rs) · [ReSTIR](../../src/render/lighting/restir/graph.rs) · [阴影配置](../../src/render/lighting/shadows.rs)

**描边**跨越可见性与显示两个阶段。共享几何模块在当前姿态上分类轮廓边，或用 `Hull`、`Quad` 追加轮廓几何，写入可见性和深度。显示阶段的 `Image` 按可见对象筛选参与像素，并将墨线合入输出。每个视图独立保存选择。核心卡通特性给角色提供画法、线宽和面部阴影的默认设置。[共享几何描边](../../src/render/outline.rs) · [显示阶段](../../src/render/pipeline.rs) · [核心角色特性](../../src/render/features/cartoon.rs)

**与流送和设备的交接。** 渲染端根据视图提出几何细节需求，将 Streamer 返回的选择绑定到帧图，也为 VSM 安排本帧要更新的阴影页。文件细页预算、父级回退与租约归 Streamer。`FrameGraph` 保存本帧资源与租约的对应关系，RDG 编译资源访问和复制依赖，RHI 提交 Vulkan 工作并按完成时间线回收物理资源。[帧绑定](../../src/render/pipeline/stream_resources.rs) · [阴影页](../../src/render/lighting/shadows.rs) · [RDG 与 RHI](render-graph.md)

材质定义和共享实例由 `scene` 持有。渲染提取解析定义依赖，几何提交提供实体身份、姿态、染色和顶点属性。表面着色读取光照模块产生的入射光。纹理模块把可见 UV 足迹翻译成虚拟瓦片请求；文件读取、传输配额与在途页租约交给现有流送器，RHI 负责完成与退役。角色实验只提供其着色程序和画风默认值。[材质实例](../../src/scene/material.rs) · [纹理页绑定](../../src/render/material/streamed.rs) · [描边](../../src/render/outline.rs)

## 扩展的接入位置

| 要添加的功能 | 所属模块与约定 |
| --- | --- |
| 可随分区激活的实体或附件 | 用持久放置键标识实例，定义预制体和存档覆盖。实体身份、模拟驻留和渲染代理分别维护。[实体生命周期](entity-resource-streaming.md) |
| 通用角色、动画或物理系统 | 声明时钟、读写数据和变换目标，在内建模拟装配注册。实验模块在自己的注册项中安装专有系统。[基础装配](../../src/engine/assembly.rs) · [实验注册](../../src/experiments/assembly.rs) · [调度](world-runtime.md) |
| 新几何路由或光照贡献 | 几何贡献向共享可见性目标写入。光照贡献声明输入信号和输出，消费可见表面。组合器负责路由冲突、阶段顺序及预热，场景提供相机与算法策略；完整接入机制与接口现存问题见[场景自定义渲染技术](scene-custom-techniques.md)。[渲染组合器](../../src/render/pipeline/composition.rs) · [场景策略](../../src/experiments/composition.rs) · [快照提取](extraction.md) |
| 新的实验控制台命令 | 在实验命令表登记用法及处理函数。帮助文本和查询、修改命令的分发读取同一项。[命令登记](../../src/experiments/commands.rs) |
| 新的 GPU 资源路径 | 在图中声明资源、使用范围及访问模式。后端准备帧槽并按当前绑定信息更新描述符。[RDG 与 RHI](render-graph.md) |

角色专用动作库和数据映射、扩展设计边界、大世界流送预算以及历史实测的适用范围见[角色运动](character-motion.md)、[动作与物理扩展性](motion-extensibility.md)和[无缝大世界](seamless-large-world.md)。
