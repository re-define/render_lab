# 流式森林驻留与人群巡逻（`forest-library`）

`forest-library` 用于验证**核外（Out-of-Core）树冠簇/体素流式分页、虚拟树皮/地表纹理页池、代理投射物虚拟阴影图（VSM）以及大规模角色群组在流式碰撞体上的物理巡逻**。场景构建位于 [vegetation/streaming/world.rs](../src/experiments/vegetation/streaming/world.rs)，离线基准入口位于 [examples/world_residency.rs](../examples/world_residency.rs)。

## 三层流式与渲染管线

1. **区域与碰撞驻留**：世界按空间网格划分为独立区域包（[regions.rs](../src/scene/regions.rs)）。相机与巡逻角色共同提交驻留视点；当某个角色所在区域的碰撞盒尚未就绪时，`world.region_waiting` 会挂起 `character` 接触时钟而不阻塞世界渲染与流式 I/O。
2. **树冠混合簇/体素与虚拟纹理分页**：橡树树冠与树干页包由 [cook.rs](../src/experiments/vegetation/streaming/cook.rs) 生成。每帧根据 Reverse-Z Hi-Z 可见性与像素误差阈值向 [streaming.rs](../src/streaming.rs) 提交页请求，按收益/代价优先级在固定容量页池内准入或淘汰；树皮与林地地表共享 12 槽 RGBA8 虚拟纹理图集（[atlas.rs](../src/experiments/vegetation/streaming/atlas.rs)）。
3. **代理投射物 VSM 阴影**：太阳方向光通过 [render/vsm.rs](../src/render/vsm.rs) 的 `ProxyCasters` 维护五级 8×8 Clipmap 虚拟阴影页表。接收面像素先标记所需阴影页，静态帧实现零脏页重绘，仅在新区域流入或风场改变代理包络时增量光栅脏页。

## 林间角色巡逻、避障与仿真 LOD

通过 `--npcs N`（或在 `world_residency` 中指定角色数）可在林间起伏小径上生成 0–128+ 名巡逻角色（[patrol.rs](../src/experiments/motion/silver/contact/patrol.rs)）：
- **地形跟随与弹簧木板耦合**：角色根部在 60 Hz 固定子步上与流式地形支撑面及林间弹簧木板发生动量守恒碰撞；双脚通过解析双骨骼 IK 锁定在支撑面局部坐标上，抑制陡坡滑步。
- **群体避障与三级 `SimLod`**：巡逻角色通过 `CrowdSnapshot` 执行 RVO 速度避让与水平胶囊体分离；近景角色（默认 `<= 28 m`）运行完整 60 Hz 动作匹配、UAF 姿态图与手足 IK，中景角色（`<= 65 m`）裁剪次级物理肢体与手部 IK，远景角色降频至 30 Hz 骨架发布并在重新靠近镜头时以 C1 惯性化平滑过渡。
- **角色空间蒙皮提取**：[render/scene/pose_space.rs](../src/render/scene/pose_space.rs) 在角色根空间缓存蒙皮调色板，纯根部平移或旋转不触发关节矩阵重算；叶节点碰撞盒流式装卸仅增量更新变换表，不会引起整场重绑尖峰。

## 复现命令与验证

```powershell
# 交互打开流式森林并配置 32 名林间巡逻角色
cargo run --release --locked -- --experiment forest-library --npcs 32

# 运行核外流式驻留与巡逻统计（参数：模式 输出目录 [帧数] [宽度] [像素误差] [角色数]）
cargo run --release --locked --example world_residency -- library target/forest-library 180 640 1.25 16

# 运行严苛页池预算下的分页淘汰回归与纯吞吐基准
cargo run --release --locked --example world_residency -- library-paging target/forest-paging
cargo run --release --locked --example world_residency -- library-bench target/forest-bench 180 1280 1.25 32

# 单元测试：橡树页包完整性、等待碰撞体时不丢步、VSM 阴影页缓存
cargo test --release --locked --lib experiments::vegetation::streaming::
cargo test --release --locked --lib file_backed_forest_advances_world_time_while_character_waits_for_colliders
```
