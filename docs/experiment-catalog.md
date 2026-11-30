# 实验目录与控制台参考

所有预设通过 `cargo run --release --locked -- --experiment <名称>` 打开，也可通过 `--record PATH --frames N --fps FPS` 离线导出确定性帧序列。预设注册表位于 [src/presets.rs](../src/presets.rs)。

## 已发布实验预设（14 项）

| 预设名 | 覆盖范围与核心特性 | 代码入口 |
| --- | --- | --- |
| `city` | 14×14 程序化起伏街区、流式建筑立面细节、混合簇/体素行道树、32 名人行道巡逻角色（含 RVO 避障与动态三角形 VSM 太阳阴影）。 | [city.rs](../src/experiments/city.rs) · [场景说明](city-tour.md) |
| `city-gi` | 在 `city` 基础上启用 `light_stack` 的 ReSTIR 直接光与 GI-1.2（7 步屏幕空间深度预追踪 + 硬件光追世界辐射度哈希缓存）。 | [city.rs](../src/experiments/city.rs) · [light_stack.rs](../src/experiments/light_stack.rs) |
| `forest-library` | 核外流式橡树林、虚拟树皮/地表纹理页池、代理投射物 VSM 阴影与可配置规模（`--npcs N`）的地面巡逻角色群。 | [vegetation/streaming.rs](../src/experiments/vegetation/streaming.rs) · [场景说明](forest-library.md) |
| `forest-karst` | 喀斯特石林、风动树冠与草丛、多光源 ReSTIR DI + SVGF 降噪与 GI-1.2 间接漫反射对照场景。 | [restir/studies.rs](../src/experiments/restir/studies.rs) |
| `river-forest` | 密林河道、风场摇曳植被、折射/反射水面与晴空大气散射组合场景。 | [vegetation/river_forest.rs](../src/experiments/vegetation/river_forest.rs) |
| `confluence` | 多模块热插拔合成场景（森林、瀑布水面、卡通描边银狼、HDR IBL 与 ReSTIR 光照栈可独立开关）。 | [composition.rs](../src/experiments/composition.rs) |
| `silver-contact-duo` | 双跑道角色障碍与操控台场景：展示跨缝跳跃、零延迟单手撑杆翻越、低梁钻行、UAF `TraitStack` 姿态图、XPBD 物理肢体、弹簧踏板耦合与异构手腕骨骼绑定。 | [silver/contact/setup.rs](../src/experiments/motion/silver/contact/setup.rs) |
| `clusters` | Dragon 等高模的层级网格簇 DAG、Reverse-Z Hi-Z 双阶段遮挡剔除与像素误差阈值检视（支持 `--scene PATH`）。 | [clusters.rs](../src/experiments/clusters.rs) |
| `movement` | 最小刚体与运动权限实验：静态物体、运动学受控平移体与带陀螺进动（`AngularBody`）及世界碰撞的动力学刚体同场对照。 | [movement_lab.rs](../src/experiments/movement_lab.rs) |
| `hair` | 120 Hz GPU XPBD 引导发丝模拟、头部胶囊体防穿模、切架插值蒙皮与发丝条带着色。 | [hair.rs](../src/experiments/hair.rs) |
| `destruction` | Voronoi 预破碎刚体飞散、噪声溶解边缘发光与粒子特效时间轴回放。 | [effects.rs](../src/experiments/effects.rs) |
| `mixed` | PBR 与卡通描边材质分箱同帧混合渲染、阴影与点光源/太阳光交互编辑。 | [mixed.rs](../src/experiments/mixed.rs) |
| `texture` | Modern Hall 贴图的神经特征网格 + 轻量 MLP 实时片元解码与原图误差对比。 | [texture.rs](../src/experiments/texture.rs) |
| `gaussian` | 2D Gaussian 纹理压缩表示的分块/BVH 片元求值与统计检视（支持 `--scene PATH.g2t`）。 | [gaussian.rs](../src/experiments/gaussian.rs) |

## 交互控制与常用命令

- **视角与漫游**：`Tab` 在 `Orbit` 与 `FreeFly` 间切换；`Orbit` 下左键旋转、中键平移、滚轮缩放；`FreeFly` 下右键转向、`WASD` 平移、`Q/E/Space` 升降、`Shift`/`Ctrl` 调速。
- **角色与刚体驾驶**：`IJKL` 发送相机相对移动意图；控制台 `drive SIDE FORWARD [camera] [orient|strafe]` 可切换父空间/相机空间及朝向速度（`orient`）或锁定镜头横移（`strafe`）；`control [ENTITY]` 切换受控目标；`object` 修改 `MotionPolicy` 或施加偏心冲量。
- **动画、物理与插值调试**：
  - `interp [on|off|status]`：开关固定步长时钟的高刷子步渲染插值。
  - `simlod [status | off | on [FULL_M MEDIUM_M]]`：配置角色三级仿真 LOD 距离阈值。
  - `contact status|physics|limbs|feet|hand|grip|action|graph`：检视或热切换角色接触状态与 UAF 姿态栈。
  - `contact param <name> <float|true|false|clear>`：实时修改角色 `ParameterBag` 黑板参数。
  - `contact inject <slot> <clip> [weight] | additive <slot> <clip> [weight] | clear <slot>`：向 UAF `InjectionSite` 注入遮罩或叠加动作片段。
- **渲染、调度与性能检视**：
  - `camera`、`light`、`post [off|taa|dlss|dlaa|reset|status]`、`rays [hardware|software|normals|distance|off]`、`lod PIXELS`、`lodview [on|off]`。
  - `rdg`、`stats`、`schedule [profile on|off]`、`tick [MODULE HZ|frame|default]`、`memory [idle|alloc|driver]`、`timeline FILE.json`。

## 独立示例程序

```powershell
# 录制城市漫游路线（可选 --gi 启用 GI-1.2，--preview 输出低分辨率快速预览）
cargo run --release --locked --example city_tour -- target/city-tour --gi --preview

# 验证核外森林流式驻留、分页预算与多 NPC 巡逻指标
cargo run --release --locked --example world_residency -- library target/residency 180 640 1.25 16
cargo run --release --locked --example world_residency -- library-paging target/residency-paging
```
