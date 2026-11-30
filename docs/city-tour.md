# 城市街区漫游与 GI-1.2（`city` / `city-gi`）

`city` 与 `city-gi` 在同一座 14×14 街区（单街区边长 56 m）的起伏地形上组合**区域流式建筑立面、混合网格簇/稀疏体素行道树、动态蒙皮角色 VSM 阴影、RVO 人群巡逻避障与 GI-1.2 全局光照**，用于验证大尺度室外场景下的深度精度、阴影缓存与间接光稳定性。代码入口位于 [src/experiments/city.rs](../src/experiments/city.rs) 与 [examples/city_tour.rs](../examples/city_tour.rs)。

## 场景构成与流式组织

- **连续起伏地形与道路网**：[blocks.rs](../src/experiments/city/blocks.rs) 生成无缝拼接的街道走廊、十字路口、坡道与街角公园，相邻地块共享边界顶点与法线，避免接缝漏光。
- **立体建筑立面与区域驻留**：[architecture.rs](../src/experiments/city/architecture.rs) 生成具有真实凹凸深度的窗框、檐口与柱廊网格簇，按街区写入区域流式索引（[regions.rs](../src/scene/regions.rs)），随漫游相机与受控角色位置动态装卸可见几何与碰撞盒。
- **城市绿化**：复用 [vegetation/library.rs](../src/experiments/vegetation/library.rs) 的橡树、白桦与草丛原型，近景走网格着色器簇剔除，远景平滑切换至 4³ 稀疏体素砖块光栅。
- **32 名人行道巡逻角色**：[sidewalk.rs](../src/experiments/motion/silver/contact/patrol/sidewalk.rs) 在人行道闭环航点上布置 32 名银狼角色，共用 `character` 60 Hz 固定时钟，具备 `CrowdSnapshot` RVO 前瞻横向避让、水平胶囊体防重叠推离、双脚地形锁死 IK 以及基于距离的 `SimLod` 三级仿真节流。

## Reverse-Z 深度、动态角色 VSM 阴影与时域稳定

- **Reverse-Z 浮点深度**：主视图全程采用右手系 Reverse-Z 透视投影（近裁剪面映射为 `1.0`，无穷远映射为 `0.0`，见 [render.rs](../src/render.rs)），消除数百米街区尺度下远景窗框与屋檐的 Z-fighting。
- **静态建筑阴影与动态三角形 VSM 叠合**：静态街区高度场提供远距离日照遮挡，同时 [city.rs](../src/experiments/city.rs) 挂载通用虚拟阴影图的 `vsm::TriangleCasters`（[render/vsm.rs](../src/render/vsm.rs)）与 [city_vsm_resolve.comp](../shaders/city_vsm_resolve.comp)，仅对发生位移或姿态变化的蒙皮角色重光栅脏阴影页，使全部 32 名行人在街道与人行道上投射清晰的动态太阳阴影。

## `city-gi`：ReSTIR DI 与 GI-1.2 间接光照

启用 `city-gi`（或在漫游示例中传入 `--gi`）后，照明由 [light_stack.rs](../src/experiments/light_stack.rs) 接管：
1. **直接光**：对太阳立体角与街区光源执行 ReSTIR DI 时空水塘重采样与 SVGF 空域滤波。
2. **GI-1.2 混合追踪**：[gi12_trace.glsl](../shaders/gi12_trace.glsl) 先在当前帧 Reverse-Z 深度缓冲上执行 **7 步屏幕空间深度预追踪（`intersectScreen`）**，捕获窗台、栏杆与角色脚底的高频近场接触遮蔽；未命中或越出屏幕边缘的光线再交由硬件 `rayQueryEXT` 查询 TLAS，并与世界空间哈希辐射度缓存（球谐/水塘重采样）融合，在背光街谷与骑楼下提供稳定的多次反弹漫反射。

## 复现命令与测试

```powershell
# 交互打开城市基础版或 GI-1.2 版
cargo run --release --locked -- --experiment city
cargo run --release --locked -- --experiment city-gi

# 运行固定漫游路线并输出帧序列与统计（追加 --preview 可快速导出低分辨率预览）
cargo run --release --locked --example city_tour -- target/city-tour --gi --preview

# 运行街区几何拼接、立面浮雕深度、漫游走廊与人行道人群单元测试
cargo test --release --locked --lib experiments::city::
cargo test --release --locked --lib sidewalk_removes_ghost_plates
```
