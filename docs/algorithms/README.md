# 核心算法手册索引

本目录按子系统说明引擎中各核心算法的数学模型、数据结构、误差边界与复现实验入口。所有预设名称均对应 [实验目录](../experiment-catalog.md) 中的现行预设。

| 算法专题 | 核心算法与数据结构 | 代表实验预设 | 代码入口 |
| --- | --- | --- | --- |
| [Mover、UAF 动画虚拟机与共享物理](animation-physics.md) | 相机参考系输入投影、临界阻尼轨迹与 24 维 PCA/KD 动作匹配、UAF `TraitStack` 两阶段 `IUpdate/IEvaluate` VM、三级 `SimLod`、扫掠盒体 BVH、六面 `SupportFace`、`SpringSet`、RVO 避障、双骨骼 IK、XPBD `LimbIsland` 与李群中点刚体旋转。 | `citadel` · `silver-contact-duo` · `city` · `forest-library` | [src/animation.rs](../../src/animation.rs) · [src/movement.rs](../../src/movement.rs) · [src/physics.rs](../../src/physics.rs) |
| [Reverse-Z 可见性缓冲、ReSTIR 与 GI-1.2](visibility-lighting.md) | 64 位可见性缓冲、材质分箱延迟求值、ReSTIR DI 时空水塘 + SVGF、GI-1.2 屏幕深度 7 步预追踪 + 硬件光追世界辐射度缓存、Studio HDR IBL、TAA / DLSS / DLAA。 | `citadel` · `city-gi` | [src/render/visibility.rs](../../src/render/visibility.rs) · [src/render/lighting.rs](../../src/render/lighting.rs) · [src/render/ibl.rs](../../src/render/ibl.rs) |
| [通用虚拟阴影图（VSM）](virtual-shadow-maps.md) | 5 级 8×8 接收面标记 Clipmap、物理页哈希复用、静态/风动树冠 `ProxyCasters` 与刚体/蒙皮角色 `TriangleCasters` 增量脏页光栅。 | `citadel` · `forest-library` · `city` · `city-gi` | [src/render/vsm.rs](../../src/render/vsm.rs) |
| [混合网格簇与稀疏体素光栅](cluster-voxels.md) | 层级网格簇 DAG、`CLOD\x02` 常驻根簇与 64 KiB 虚拟分页归档、远景 4³ 稀疏体素砖块保面积拟合、Reverse-Z Hi-Z 双阶段遮挡剔除与 Compute DDA 64 位原子可见性光栅。 | `citadel` · `city` · `river-forest` | [src/render/clusters.rs](../../src/render/clusters.rs) · [src/render/clusters/paging.rs](../../src/render/clusters/paging.rs) · [src/assets/foliage.rs](../../src/assets/foliage.rs) |
| [流式虚拟几何与虚拟纹理](virtual-resources.md) | 统一 `ClusterLod` + `Streamer` 64 KiB 虚拟簇分页、核外树冠 DAG 割集与深度遮挡反馈、12 槽 RGBA8 虚拟树皮/地表纹理页池、收益/字节优先级准入与页池替换。 | `citadel` · `forest-library` | [src/streaming.rs](../../src/streaming.rs) · [src/render/clusters/paging.rs](../../src/render/clusters/paging.rs) · [vegetation/streaming.rs](../../src/experiments/vegetation/streaming.rs) |
| [120 Hz GPU 发丝模拟](hair-simulation.md) | 120 Hz 引导发丝 XPBD 距离与弯曲约束、头部胶囊体推离、切架插值蒙皮与双端 CPU/GPU 一致性验证。 | `hair` | [src/experiments/hair.rs](../../src/experiments/hair.rs) |
| [水体、破碎与神经/Gaussian 纹理](effects-textures.md) | 场景辐射度水体折射/反射与瀑布水团模拟、Voronoi 预破碎与噪声溶解、多分辨率神经特征网格 MLP 与 2D Gaussian 纹理片元求值。 | `citadel` · `river-forest` · `destruction` · `texture` · `gaussian` | [src/experiments/effects.rs](../../src/experiments/effects.rs) · [src/experiments/texture.rs](../../src/experiments/texture.rs) · [src/experiments/gaussian.rs](../../src/experiments/gaussian.rs) |
