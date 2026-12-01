# Reverse-Z 可见性缓冲、ReSTIR 直接光与 GI-1.2 全局光照

主延迟照明管线由**64 位可见性缓冲（Visibility Buffer）+ 材质分箱着色 + 内核 `LightStack`（ReSTIR DI、SVGF 降噪、GI-1.2 间接漫反射、Studio HDR IBL）+ 时域超分/抗锯齿（TAA / DLSS / DLAA）**组成。代码入口位于 [src/render/visibility.rs](../../src/render/visibility.rs)、[src/render/lighting.rs](../../src/render/lighting.rs) 与 [src/render/ibl.rs](../../src/render/ibl.rs)。

## 1. Reverse-Z 深度与 64 位可见性缓冲

- **Reverse-Z 投影约定**：透视矩阵采用右手系 Reverse-Z（`near -> 1.0`，`far -> 0.0`）。浮点尾数密度集中在远景，既消除了公里级街区与森林的远景深度闪烁，也使 64 位可见性原子最大化（`atomicMax`：高 32 位存 Reverse-Z 深度位模式，低 32 位存实例/簇/图元 ID）天然保留最近表面。
- **多几何源统一汇入**：标准网格簇（`VK_EXT_mesh_shader`）、GPU 64 KiB 流式细节网格与 Compute DDA 4³ 体素砖块（[brick_raster.comp](../../shaders/brick_raster.comp)）写入同一张可见性缓冲，随后按材质着色器类型分箱，仅对屏幕实际可见的像素执行插值与表面属性解包（[restir_surface.comp](../../shaders/restir_surface.comp)）。

## 2. ReSTIR DI 与 SVGF 直接光滤波

- 多点光源、发光网格与具有真实角半径的太阳方向光在 [lighting/stages.rs](../../src/render/lighting/stages.rs) 与 [experiments/restir.rs](../../src/experiments/restir.rs) 中通过流式 RIS 候选采样生成初始光线水塘，经硬件光追管线或 `rayQueryEXT` 验证可见性后，按表面运动向量、法线与深度阈值执行时域重投影与空域邻域水塘复用，最终经边缘保持 SVGF 小波滤波抑制软阴影噪点。

## 3. GI-1.2：屏幕空间预追踪 + 世界辐射度哈希缓存

间接漫反射阶段（[lighting/diffuse_gi.rs](../../src/render/lighting/diffuse_gi.rs)、[gi12_trace.glsl](../../shaders/gi12_trace.glsl)）采用两级混合求交与多层缓存：
1. **7 步屏幕空间深度预追踪（`intersectScreen`）**：漫反射采样光线先在当前帧 Reverse-Z 深度缓冲上执行 7 步自适应步进，精确捕获角色脚底、窗框折角与细小枝叶的屏幕内接触间接遮蔽与色彩溢散。
2. **硬件光追接力与世界空间哈希辐射度缓存**：屏幕步进未命中或越出视口边界的光线无缝接力至硬件光追查询全场景混合 TLAS（[rays.rs](../../src/render/rays.rs) · [ray.rs](../../src/rhi/ray.rs)，同场包含静态/风动代理 BLAS 与经单次合批 `ALLOW_UPDATE` 持久槽位增量更新及 `48 m` 距离裁剪的动态蒙皮角色/刚体 BLAS），命中点查询或更新 131,072 槽多级世界空间哈希网格中的辐射度缓存单元，再经屏幕空间时域水塘重采样输出无闪烁的多次反弹漫反射。

## 4. 时域抗锯齿与超分重建（TAA / DLSS / DLAA）

[src/render/post.rs](../../src/render/post.rs) 生成几何与蒙皮逐像素运动向量（[surface_motion.comp](../../shaders/surface_motion.comp)），支持内置 Reverse-Z 历史钳位 TAA，以及在连接 NGX SDK 时热切换 `post dlss` 或 `post dlaa`。双相机独立 TAA 历史隔离与光线/光栅一致性由 [tests/render_pipeline.rs](../../tests/render_pipeline.rs) 验证。

## 复现与检视命令

```powershell
cargo run --release --locked -- --experiment citadel
# 控制台可切换：restir gi multi|direct · restir reuse · restir denoise · post view motion|reprojection|off
cargo test --release --locked --lib render::lighting::diffuse_gi::tests
```
