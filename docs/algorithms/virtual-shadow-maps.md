# 通用虚拟阴影图（Virtual Shadow Maps）

[src/render/vsm.rs](../../src/render/vsm.rs) 提供全引擎共享的太阳方向光 **5 级 8×8 Clipmap 虚拟阴影图（VSM）**，同时支持核外流式森林的**代理包络投射物（`ProxyCasters`）**与城市/角色场景的**刚体及动态蒙皮三角形投射物（`TriangleCasters`）**。

## Clipmap 结构与四步 GPU 流水线

5 级正交级联围绕主相机视线中心对齐到世界空间阴影页网格（每级 $8 \times 8$ 逻辑页，共 $5 \times 64 = 320$ 逻辑页，物理池固定槽位单页 $128 \times 128$ 32 位深度）：

1. **接收面按需标记**（[vsm_mark.comp](../../shaders/vsm_mark.comp)，含演员掩码变体 `vsm_actor_mark`）：读取主视图 Reverse-Z 深度缓冲反投影至太阳光空间，仅将屏幕可见接收面实际落入的逻辑阴影页置位请求掩码。
2. **物理页哈希复用与脏页分配**（[vsm_allocate.comp](../../shaders/vsm_allocate.comp)）：对比物理槽位中缓存的页坐标 `(level, page_x, page_y)` 与该页投射物集合版本号 `revision`。若页坐标与 `revision` 均未变化，直接命中缓存（静态相机与静止投射物下脏页更新数为 **0**）；否则分配空闲或最旧槽位并写入间接调度参数。
3. **脏页清理与间接光栅**（[vsm_clear.comp](../../shaders/vsm_clear.comp) + [vsm_raster.comp](../../shaders/vsm_raster.comp)）：仅对本帧新分配或内容失效的脏页清零并光栅化深度：
   - `ProxyCasters`：面向 `forest-library` 的流式橡树代理，即使树冠位于主相机视锥外，只要其光空间包围盒穿过活跃阴影页即纳入页版本追踪。
   - `TriangleCasters`：同时支持全 GPU 蒙皮流直读路径与刚体回退路径。当 `SkinBatches` 已在显存中生成 `device_local` 蒙皮顶点（如 `citadel` 160+ 名 NPC、`city` 与 `city-gi`）时，`install_gpu_skinned` 通过 64 位设备地址表直接读取蒙皮缓冲而无需 CPU 重蒙皮或跨 PCIe 顶点上传，依次调度 [vsm_skin_bounds.comp](../../shaders/vsm_skin_bounds.comp)（光空间包围盒归约与顺序无关 `pose_hash` 页版本累加）、`vsm_allocate.comp` / `vsm_clear.comp`、[vsm_skin_jobs.comp](../../shaders/vsm_skin_jobs.comp)（脏页 64 面作业紧凑化）与 [vsm_raster_skinned.comp](../../shaders/vsm_raster_skinned.comp)（逐面原子深度光栅）；未经过 `SkinBatches` 的刚体/独立测试则使用 `vsm_raster_triangles` 增量分箱路径。
4. **4-Tap PCF 采样解析**：照明阶段查询页表获取物理槽位并执行跨纹素滤波。

## 验证命令

```powershell
# CPU 分箱版本追踪与页面失效单元测试
cargo test --release --locked --lib render::vsm::tests

# Vulkan GPU 硬件测试：验证代理投射物与动态三角形投射物的遮挡精度及零脏页缓存命中
cargo test --release --locked --lib render::vsm::tests -- --include-ignored --test-threads=1
```
