# 场景动画播放器

glTF/GLB 导入成功后，场景为该文件的全部动画创建一个播放器，默认从第一段开始循环。目标是文件中实例化的节点 ID。普通层级、机械臂和蒙皮骨架共用这一流程。一次导入失败时，临时世界会被丢弃。使用控制台动态导入时，程序也会重新装配调度。[导入](../../src/import.rs) · [场景装配](../../src/experiments/assembly.rs)

## 播放和切换

先运行 `clip list` 获取播放器 ID、片段 ID 与名称。下列示例假设播放器是 42，另一段片段是 38。所有时间以秒计。

```text
clip pause 42
clip switch 42 38 0.25
clip rate 42 1.5 once
clip resume 42
```

在 Rust 中，`playback::attach(&mut world, &[first_clip, second_clip])?` 可绑定手工创建的轨道资源；导入路径已经完成这一步。`clips` 返回该播放器拥有的片段 ID。`switch` 从片段起点开始，可用零秒淡化立即切换；切换过程中可以再次切换，新过渡从当前已发布姿态开始。`set_rate` 接受有限的非负倍率，循环关闭后停在末键。`set_paused` 同时暂停片段游标和过渡时钟。保存世界会保存游标、状态、过渡起始姿态和剩余进度。[播放接口](../../src/animation/playback.rs)

播放器为目标保存绑定时的局部参考姿态。每次更新从参考姿态出发，将当前片段涉及的通道写入，所以从带缩放的片段切换到无缩放的片段时会回到参考缩放。每个目标只接受一个场景播放器。具有 Mover 根所有权的实体保留运动系统提供的根变换；需要表现关节动画时，请把关节放在根下。[姿态写回](../../src/animation/playback.rs)

STEP 在下一键的准确时刻切换。LINEAR 对平移和缩放做线性插值，对旋转做最短弧球面插值。CUBICSPLINE 使用 glTF 的入切线、值、出切线，按实际相邻键的时间差缩放切线，结果四元数会归一化。morph 权重作用于每个实例自己的基础空间顶点和法线，然后进入蒙皮。权重变化时，Morph 通过声明式调度提交实例网格和已应用权重。CPU 生成新的顶点和法线，失败子步恢复旧网格，当前网格格式仅包含一组纹理坐标且无切线属性。[采样器](../../src/animation/playback/sampler.rs) · [morph](../../src/animation/playback/morph.rs)

## 状态、标记和事件

`attach_machine` 接受可序列化的 `Machine`。例如下面的配置使用已绑定的片段 30、31、32。通过 `trigger(&mut world, player_id, "move")?` 或 `clip signal 42 move` 从 idle 进入 walk。没有匹配的边时返回 false，当前状态继续播放。[状态机](../../src/animation/playback/machine.rs)

```json
{
  "initial": "idle",
  "states": {
    "idle": { "clip": 30, "speed": 1.0, "looping": true },
    "walk": { "clip": 31, "speed": 1.0, "looping": true },
    "stop": { "clip": 32, "speed": 1.0, "looping": false }
  },
  "transitions": [
    { "from": "idle", "on": "move", "to": "walk", "fade_seconds": 0.15 },
    { "from": "walk", "on": "halt", "to": "stop", "fade_seconds": 0.10 }
  ]
}
```

用 `set_markers` 为片段配置具名时间点。给一条过渡设置 `sync_markers: true` 后，播放器会找出源时间两侧的标记，再把它们之间的相对进度映射到目标片段中相邻的同名标记。左右脚可以有不同的落地时间。缺少匹配的标记对会返回错误。`state(&world, id)?.events` 返回最近这一动画更新产生的标记及各自跨过的次数；单次跳过多个循环时，调用者可按次数触发音效或累计计数。需要消费每次更新的系统应安排在播放器之后读取。[标记与事件](../../src/animation/playback.rs)

## 布娃娃与 Mover 的交接

`ragdoll::begin(&mut world, player, profile, extra_velocity)?` 接受带播放器的实体、`Profile { actor, joints, colliders }` 和父空间附加速度。actor 是运动根；首关节是直接挂在根下的骨盆，后续关节以父节点在前的顺序列出。每个关节给出实体、正质量和球半径。可把环境中的盒碰撞体 ID 放入 colliders；根运动和关节约束均在角色父空间求解。物理子步频率及约束迭代次数使用 `config/physics.json` 的肢体求解配置。[物理姿态](../../src/animation/playback/ragdoll.rs) · [物理配置](../../config/physics.json)

进入时继承角色粒子的速度。进入后的角色求解器跳过该根，布娃娃独占根和关节写入。局部原点迁移时，点集跟随角色根平移。正在下落的关节位置、速度和根所有权均随世界保存。`ragdoll::recover(&mut world, player, fade_seconds)?` 按骨盆位置把根交还角色，返回父空间速度，并从最后的物理姿态渐变回正在播放的片段。若调用者从 Silver 的专用角色宿主结合使用，恢复后的 Silver 动作选择仍由该宿主负责。

该求解器适用显式关节树、质量加权骨长约束和盒体接触。多子节点使用首个有效子骨决定父骨显示摆动，扭转参考物理接管时的初始旋转。高保真人形需要补充关节锥限位、肢体自碰撞、角动量与双向刚体接触，以及从趴姿或仰姿选取起身片段。[回归用例](../../src/animation/playback/tests.rs)
