# 发丝的固定步回放

`hair` 创建头部、头发网格和引导曲线。每组引导线有 14 个粒子，共 64 组。头发网格带关节权重，可复用普通蒙皮与可见性流程。新建场景从模块文件读取风、刚度和头部运动开关。[模型](../../src/experiments/hair/model.rs) · [默认值](../../config/hair.json)

1. 主线程按固定时间推进 `Dynamics`，记录 tick、余量与控制变化。恢复旧存档时还可从已保存的粒子状态开始。120 Hz 是时间线的编码约定，决定了如何解释存档中的 tick。[时间线](../../src/experiments/hair/timeline.rs)
2. 提取器把挂载信息与时间线交给渲染端。GPU 以最多八个固定步为一批恢复或推进引导粒子，依据头部变换、风和刚度做约束求解。拉伸和弯曲约束维持形状，头部与肩部使用近似碰撞体。[GPU 建图](../../src/experiments/hair/gpu.rs) · [求解着色器](../../shaders/hair_solve.comp)
3. 引导线生成蒙皮使用的调色板；在有有效历史时，也生成上一显示状态所需的数据。更改风、暂停或回放时，要同时检查时间线连续性、长度误差与运动矢量。[CPU 参考与测试](../../src/experiments/hair/tests.rs)

在控制台用 `hair view guides` 看引导线，`hair view strands` 看最终网格。可执行 `hair wind 4`、`hair stiffness 0.55`、`hair head off`、`hair status` 与 `hair reset`。[命令实现](../../src/experiments/hair.rs)
