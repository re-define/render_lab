# Render Lab 手册

[构建与启动](../README.md)给出设备要求和第一条运行命令。[实验目录](experiment-catalog.md)按场景名列出入口、输入与可观察的结果。[资产库](../assets/README.md)列出模型、动作、页包的来源、许可和烘焙方式。

| 阅读目的 | 从这里开始 |
| --- | --- |
| 理解模块边界、线程、世界时钟以及一帧的数据流 | [引擎架构](architecture/README.md) |
| 追踪簇选择、着色、动画或物理的具体计算 | [算法索引](algorithms/README.md) |
| 比较本引擎与虚幻的实现，寻找下一项可验证的改进 | [与虚幻引擎的对照](unreal/README.md) |
| 解释 P95、各 pass 的 GPU 时间与窗口吞吐 | [性能指标和复现](architecture/performance.md) |

## 沿一条数据路径阅读

**一棵流入视野的橡树。** 世界分区先提供放置记录；相机决定可见区域，角色决定哪些树干需要碰撞实体。GPU 请求树冠和贴图细页，太阳阴影页单独维护驻留。先读[实体与资源流送](architecture/entity-resource-streaming.md)，再读[虚拟几何与纹理](algorithms/virtual-resources.md)、[砖构建与光栅](algorithms/cluster-voxels.md)和[虚拟阴影贴图](algorithms/virtual-shadow-maps.md)。[森林联测](forest-library.md)说明哪些计数能证明按需页实际贡献了像素。

**一名走入林道的银狼。** 动画提出根运动，物理求出根变换与支撑，姿态阶段调整脚部，提取器发布关节调色板。沿[角色子步协议](architecture/character-motion.md)、[动作匹配](algorithms/animation-physics.md)、[支撑与 IK](algorithms/physical-animation.md)和[场景提取](architecture/extraction.md)阅读。[巡逻回放](forest-patrol.md)提供同镜头的运动误差、实体访问量和提取耗时。

修改代码时按[开发与验证规范](../CONTRIBUTING.md)选择回归用例。复现实验时保留该页指定的提交、相机路线、预热与样本区间。
