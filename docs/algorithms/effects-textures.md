# 水体、破碎与纹理实验

**Citadel 瀑布**按流线和水团年龄组织一张网格。每帧在 GPU 推进水团，重建供光栅使用的水面；有可用的上一显示状态时，另算旧位置以生成运动矢量。水面也登记到光线几何表中。地形台阶与水流使用同一组建模尺寸。[瀑布实现](../../src/experiments/effects/water.rs) · [效果绘制](../../src/experiments/effects.rs)

**Mistwood 河道**（`mistwood` 预设 / `vegetation::Preset::River`）使用独立的河道曲线和变形网格。岸线约束地形与植被放置，水面绘制后再采样屏幕上其他表面形成反射。此方法的可见信息受当前视图覆盖范围限制。[河流实现](../../src/experiments/effects/river.rs)

**Destruction** 在建场时将几何切成带内表面的碎片。播放系统用相同时间参数求碎片位姿，写入可动碎片；另一组表面用 dissolve 材质表现消失过程。可用 `effect time 1.5` 跳到指定时刻或用 `effect restart` 从头播放。碎片轨迹由程序给定，与 Citadel 刚体竞技场的接触冲量求解属于两条执行路径。[切割与轨迹](../../src/experiments/effects/fracture.rs) · [播放系统](../../src/experiments/effects.rs)

| 纹理实验 | 输入和可核对行为 |
| --- | --- |
| `texture` | 在 Modern Hall 的指定材质间切换原图与压缩表示，使用 `texture original`、`texture neural`、`texture stats` 对照同一画面。 |
| `gaussian` | 使用内置或指定的 G2T 数据，支持按 tile、BVH、精简表示或全扫描求值。可通过 `gaussian stats` 检查布局，并用同一视角对照输出。 |

材质求值、格式校验与测试分别在 [神经纹理](../../src/experiments/texture.rs) 和 [Gaussian 纹理](../../src/experiments/gaussian.rs)。
