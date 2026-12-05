# 水体效果

**Citadel 瀑布**按流线和水团年龄组织一张网格。每帧在 GPU 推进水团，重建供光栅使用的水面；有可用的上一显示状态时，另算旧位置以生成运动矢量。水面也登记到光线几何表中。地形台阶与水流使用同一组建模尺寸。[瀑布实现](../../src/experiments/effects/water.rs) · [效果绘制](../../src/experiments/effects.rs)

**Mistwood 河道**（`mistwood` 预设 / `vegetation::Preset::River`）使用独立的河道曲线和变形网格。岸线约束地形与植被放置，水面绘制后再采样屏幕上其他表面形成反射。此方法的可见信息受当前视图覆盖范围限制。[河流实现](../../src/experiments/effects/river.rs)
