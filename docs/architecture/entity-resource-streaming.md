# 区域、碰撞与 GPU 虚拟页三级流式驻留

面向超出一帧显存或主存预算的大场景（如 `forest-library`、`city` 与 `city-gi`），引擎将流式加载拆分为**世界区域实体、物理碰撞体与 GPU 几何/纹理虚拟页**三个独立解耦的驻留层。

## 三级驻留层次与生命周期

| 层级 | 所有者模块 | 驻留粒度与触发条件 | 驱逐与安全保证 |
| --- | --- | --- | --- |
| 1. 区域可见与增量实体 | [src/scene/regions.rs](../../src/scene/regions.rs) | 按二维空间区块（Region）组织可见实例、局部修改增量与目录校验和；由主/副相机视锥与距离触发异步磁盘读取。 | 相机瞬移时自动丢弃过期的在途目录读取；区块文件附带完整性校验，损坏数据在并入 `World` 前拦截。 |
| 2. 活跃物理碰撞区 | [src/scene/regions.rs](../../src/scene/regions.rs) | 围绕所有受控实体与巡逻角色的包围半径独立加载碰撞盒，与相机朝向无关（背对镜头行走的角色同样拥有完整地面支撑）。 | 若角色即将步入的新区块碰撞盒尚未完成磁盘读取，`world.region_waiting` 置位并暂停 `character` 时钟，绝不发生踩空坠落。 |
| 3. GPU 几何簇与虚拟纹理页 | [src/streaming.rs](../../src/streaming.rs) · [rhi/streaming.rs](../../src/rhi/streaming.rs) | GPU 着色器将缺失或需要细化的簇组/纹素页写入反馈缓冲；CPU `Streamer` 结合收益/字节比与最短保留帧数（滞回防抖）执行预算准入。 | 根级粗糙包始终常驻兜底；淘汰子页前保证完整的父级或回退割集可达，杜绝破洞或悬空引用；显式卸载立即丢弃迟到 I/O。 |

## I/O 后端与物理页池

- **异步包读取**：Windows 平台支持 DirectStorage 与可移植多线程文件后端切换，页包采用 4 字节字对齐紧凑编码，单次上传合并写入设备本地页池缓冲。
- **多视图共享预算**：主视图与额外离屏视图可共用同一个 `Streamer` 实例（`bind_view`），次级视图过期请求自动超时回收，不会饿死主相机近景页。

## 验证与基准命令

```powershell
# 区域可见/碰撞分离、瞬移丢弃迟到读取与存档增量恢复单元测试
cargo test --release --locked --lib scene::regions::tests
cargo test --release --locked --lib streaming::tests

# 端到端核外森林流式驻留与严苛预算分页淘汰示例
cargo run --release --locked --example world_residency -- library target/residency 180 640 1.25 16
cargo run --release --locked --example world_residency -- library-paging target/residency-paging
```
