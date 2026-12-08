# 文档索引

首次运行见 [项目 README](../README.md)。调整默认值先看 [模块配置](configuration.md)，修改实现时遵循 [代码与文档规范](../CONTRIBUTING.md)。

| 要回答的问题 | 从这里读 |
| --- | --- |
| 重构已经做了什么，下一步改哪里，怎样验收？ | [重构待办与实施记录](architecture/refactor-progress.md) · [全模块设计审查与问题清单](architecture/design-review.md) |
| 新功能应该由哪个模块管理？ | [模块职责与依赖方向](architecture/README.md#模块职责与依赖方向) |
| 一次 tick 如何变成图像？ | [线程与帧流程](architecture/README.md) → [提取](architecture/extraction.md) → [RDG 与 RHI](architecture/render-graph.md) |
| 每个实验场景具体的逐阶段渲染流程是什么？ | [全实验场景渲染流程总览](scenes/README.md)（[Citadel](scenes/citadel-pipeline.md) · [Highlands](scenes/highlands-pipeline.md) · [Windward Reach](scenes/windward-reach-pipeline.md) · [Mistwood](scenes/mistwood-pipeline.md)） |
| 普通网格、蒙皮、三角簇与稀疏体素砖怎么统一渲染？ | [多几何统一管线](architecture/unified-geometry.md) |
| 全量 Slang 着色器目录、全模块 RDG 算法接口与 GPU 粒子怎么设计？ | [Slang 统一着色器、模块化 RDG 接口与 GPU 粒子系统](architecture/slang-modules-particles.md) |
| 引擎已实现哪些渲染技术？如何统一模块化复用到所有场景并与引擎各层交互？ | [渲染技术盘点与统一模块化渲染架构设计方案](architecture/modular-rendering-architecture.md) |
| 当前如何为一个场景实现自定义渲染技术？这套自定义接口还有哪些问题没改？ | [场景自定义渲染技术实现机制与接口现存问题](architecture/scene-custom-techniques.md) |
| `World`、`Entity`、资产池和流式推送整体怎么配合？（通俗图解版） | [一文看懂 World、Entity、资源管理与流式推送](architecture/world-entity-assets-streaming-guide.md) |
| 场景几何、碰撞区域、GPU 页如何驻留？ | [区域与流送](architecture/entity-resource-streaming.md) · [Highlands 的驻留、长帧与主线程计时](architecture/seamless-large-world.md) · [虚拟资源](algorithms/virtual-resources.md) |
| 正常窗口的帧率和显示间隔怎么测？ | [Highlands 可见窗口巡游与采样](architecture/seamless-large-world.md#普通窗口的玩家视角采样) |
| 如何测量不经过交换链的吞吐？ | [Highlands 离屏吞吐](architecture/seamless-large-world.md#测量不经过呈现的引擎吞吐) |
| 快速穿越港口时有多少居民真正出现在屏幕上？阴影和跨分区角色连续吗？ | [潮汐港实录、分区与帧时间](windward-reach.md) |
| 谁决定角色移动、碰撞和姿态？ | [世界与时钟](architecture/world-runtime.md) · [角色运动架构](architecture/character-motion.md) · [动画与物理解算](algorithms/animation-physics.md) |
| Mover、动画与物理距离通用框架还缺哪些能力？ | [设计缺口、优先级与验收场景](architecture/motion-extensibility.md) |
| 如何核对光照、阴影和特效？ | [算法索引](algorithms/README.md) |
| 如何巡游完整森林，观察近处叶簇、远景树冠和流式地形？ | [雾溪森林](mistwood.md) |
| 怎么运行实验并复现测量？ | [预设与命令](experiment-catalog.md) · [Citadel 基准](citadel-benchmark.md) · [Citadel 与公开引擎对照](citadel-rendering-comparison.md) |
| 如何区分森林急转卡顿与巡游吞吐量？ | [当前 Mistwood 的运行与性能](mistwood.md) · [历次植被对照](mistwood-benchmarks.md) |
| 其余运行时接口在哪里？ | [音频](architecture/audio.md) · [与 Unreal 术语的对应](unreal/README.md) · [资产署名](../assets/README.md) |
