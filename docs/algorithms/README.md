# 算法索引

| 输入或问题 | 专题 | 实现入口 |
| --- | --- | --- |
| 输入意图、动作数据库、支撑与碰撞 | [动画、Mover 与物理](animation-physics.md) | [Mover](../../src/movement/character.rs) · [物理查询](../../src/physics/world.rs) |
| 关键帧片段播放、形变目标与布娃娃交接 | [片段播放与布娃娃](clip-playback.md) | [播放器](../../src/animation/playback.rs) · [布娃娃](../../src/animation/playback/ragdoll.rs) |
| 可见表面与场景光源的求值 | [可见性、材质与光照](visibility-lighting.md) | [可见性解析](../../src/render/visibility.rs) |
| 按接收面需求生成阴影页 | [虚拟阴影图](virtual-shadow-maps.md) | [VSM](../../src/render/lighting/shadows.rs) |
| 分层选择网格与亚像素植被 | [簇与体素](cluster-voxels.md) | [GPU 选择](../../src/render/geometry/clusters/gpu.rs) |
| 从根几何细化到按需页 | [虚拟资源](virtual-resources.md) | [Streamer](../../src/streaming.rs) |
| 根据固定时钟重放发丝输入 | [发丝模拟](hair-simulation.md) | [CPU 时间线](../../src/experiments/hair/timeline.rs) · [GPU 求解](../../src/experiments/hair/gpu.rs) |
| 水、程序化破碎、纹理表示 | [效果与纹理](effects-textures.md) | [效果模块](../../src/experiments/effects.rs) · [Gaussian 纹理](../../src/experiments/gaussian.rs) |
