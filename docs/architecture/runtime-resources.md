# 运行时资源所有权与子步提交

本轮先落实架构审查末尾建议的一致写入和人群热路径，并把运行时 CPU/GPU 资源以及实验自定义资产纳入同一套生命周期设计。现有 Vulkan 三线程流水线、世界时钟及旧场景格式是兼容边界。

## 调研依据

Epic 公布的 UE6 路线描述了 UE 与 UEFN 的整合、模块化和新数据模型。公开路线没有给出一个足以复刻的 UE6 内存分配器。以下具体机制取自 Epic 已公开的引擎文档。[UE6 路线](https://www.unrealengine.com/news/the-road-to-ue-6) · [数据模型与模块化方向](https://www.unrealengine.com/news/an-update-on-blueprints-and-the-path-to-ue6)

UE 的派生数据缓存通过可重建产品降低重复构建开销。Virtual Assets 将大载荷与描述分开，主要解决制作与分发环节。运行时还需要决定谁持有解码结果，以及 GPU 的最后一次访问何时完成。Render Lab 为可重建的共享 CPU 产品使用有版本的键。[派生数据缓存](https://dev.epicgames.com/documentation/unreal-engine/using-derived-data-cache-in-unreal-engine) · [Virtual Assets](https://dev.epicgames.com/documentation/unreal-engine/overview-of-virtual-assets-in-unreal-engine)

UE RDG 根据图内资源生命周期计划瞬态复用，外部资源由调用者持有。Render Resource Viewer 将资源占用与所有者关联。这里沿用已有的 RHI 物理分配计数和队列时间线，将 CPU 资产缓存与图内别名分别计量。[UE RDG](https://dev.epicgames.com/documentation/unreal-engine/render-dependency-graph-in-unreal-engine) · [Render Resource Viewer](https://dev.epicgames.com/documentation/unreal-engine/render-resource-viewer-in-unreal-engine)

## 所有者、身份与释放点

| 类别 | 身份和所有者 | 复用与释放 |
| --- | --- | --- |
| 世界组件和可写模拟状态 | 世界实体与组件键，子步内按依赖顺序提交 | 原始 JSON 或已解码的类型值只允许一个权威写入值。存档逐行输出。失败子步撤销写入。 |
| 姿态和只读渲染快照 | 骨架布局、实体生命期、姿态版本 | 调色板和快照通过 Arc 共享，只有不同结果才能导致写时复制。分别统计变化和复制。 |
| 自定义 CPU 资产 | 种类、构建版本、输入身份及模式 | 只读产品在使用者之间共享。对适合持久化的二进制产品，内容与构建版本决定磁盘身份。活动使用者决定内存生命周期。载入失败允许重试。 |
| 持久 GPU 数据 | 已有 RHI 驻留输入、版本化表、历史或静态 BLAS 各自持有引用 | 相同版本可以跨帧共享。历史依赖视图或几何的语义。模型卸载后仍由在途槽持有 GPU 所需引用直到退役。 |
| 瞬态 GPU 缓冲 | RDG 资源、首末访问和物理队列 | 在已有先行关系覆盖前一资源全部访问时，允许容量足够的兼容缓冲复用。排除地址外泄、持久历史、AS scratch、独立输出和其他特殊用途。物理容量和逻辑长度分别处理。 |

与资源规模无关的小控制数据保留在原模块。CPU 查询、图编译和 GPU 生命周期各自使用合适的数据结构，避免在每个资源访问时争用中央锁。

## 热路径的实施顺序

1. 统一类型化与 JSON 组件的修改语义，变换在进入世界时检查有限性。覆盖替换、旧档、未知组件、实体 ID 重用和失败回滚。
2. 对热组件提交和撤销降低行查找与小分配，按需复制姿态数据。用 500 名角色、六个固定子步、96 个样本统计工作量和 P95，并和独立冷提取核对。
3. 为自定义产品接入共享和版本识别，优先验证动作库及纹理压缩产物。验证同键共享、最后一份引用释放、重建与缓存损坏恢复。磁盘数据可删除后重建。
4. 在 Vulkan 现有瞬态缓冲分配路径实行容量兼容复用。检查跨队列无依赖、同一 pass 同时访问以及实际绑定容量。用真实 GPU 图验证像素或缓冲内容，同时报告设备分配和逻辑复用字节。
5. 森林沿用相机、单树、共享树皮三种输入。测试结果区分 CPU 提取、求解、GPU 跨度、缓存文件和物理显存。
