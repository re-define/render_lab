# 修改与验证规范

在仓库根目录工作，使用 Rust 2024 与仓库锁定的 `Cargo.lock`。交互窗口、CLI 离线捕获与集成测试共用同一套场景装配、模拟调度和渲染图入口。修改公开接口或序列化结构时，一并检查存档重绑、跨时钟回滚与控制台命令。[运行说明](README.md) · [源码架构](docs/architecture/README.md)

## 子系统不变量与验证矩阵

| 修改范围 | 必须保持的不变量 | 对应测试套件 |
| --- | --- | --- |
| ECS、类型化组件池与多频调度 | 显式声明组件、模拟资源与局部变换读写集；`TypedPool` 与 JSON 组件双向一致；1 与多 worker 结果一致，单子步报错原子回滚且保留其余时钟相位。 | `--lib` · [tests/simulation_schedule.rs](tests/simulation_schedule.rs) |
| Mover、UAF 动画与共享物理 | 单一根运动所有权（`MotionPolicy` + `RootWriter`）；`ProposedMotion -> ResolvedMotion` 同频 60 Hz 交接；`TraitStack` 编译期校验单写入者与掩码；`SpringSet` 多占据者确定性归约。 | `--lib` · [tests/movement_runtime.rs](tests/movement_runtime.rs) · [tests/uaf_mover_physics.rs](tests/uaf_mover_physics.rs) |
| 场景提取、蒙皮空间与子步插值 | 增量提取与冷启动提取矩阵/调色板一致；角色空间调色板在纯根位移时不重算；高刷子步插值在 `clock_alpha` 推进时平滑更新，瞬移 `set_local` 立即清空历史。 | `--lib` · [tests/ecs_extraction.rs](tests/ecs_extraction.rs) · [tests/uaf_mover_physics.rs](tests/uaf_mover_physics.rs) |
| RDG、Vulkan RHI、簇 LOD 与着色器 | 明确缓冲字节区间与图像 `(mip, layer)` 子资源范围；SPIR-V 反射校验绑定集与 Push Constants；验证帧槽复用、瞬态图像别名、异步计算同步与多视图时域历史隔离。 | `--lib` · [tests/cluster_lod.rs](tests/cluster_lod.rs) · [tests/render_pipeline.rs](tests/render_pipeline.rs) |
| 实验预设与离线工具 | 新预设需在 [src/presets.rs](src/presets.rs) 与 [docs/experiment-catalog.md](docs/experiment-catalog.md) 同步登记（由单元测试强校验）；第三方资产保留原始署名与许可。 | `--lib` · `examples/` |

## 标准检查与测试命令

```powershell
# 代码格式与零警告静态检查
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets -- -D warnings

# 全量 CPU 单元与集成测试
cargo test --release --locked --tests

# Python 资产烘焙与纹理工具单元测试（需 NumPy 与 plyfile）
python -m unittest discover -s tools -p "test_*.py"
```

需要真实 Vulkan 1.4 设备、硬件光追、音频输出或 FFmpeg 编码器的测试在源码中标记为 `#[ignore]`，建议按单线程串行执行以避免多实例争用显卡显存：

```powershell
cargo test --release --locked --test render_pipeline -- --include-ignored --test-threads=1
cargo test --release --locked --test cluster_lod -- --include-ignored --test-threads=1
cargo test --release --locked --lib experiments::motion::silver::contact::tests::frozen_crowd_draws_match_ids_depth_and_motion -- --ignored --exact --nocapture
```

## 着色器构建与基准复现约定

- **SPIR-V 增量编译**：[build.rs](build.rs) 通过编译器 `-MD -MF` 依赖文件追踪所有 `#include` 头文件，并在 `.spv.meta` 中记录编译器版本、宏定义与 HDR 配置哈希，无需手工清理旧 `.spv`；对比不同提交时仍建议分开 `CARGO_TARGET_DIR` 以免反复触发重编。
- **文档与基准记录**：已完成的历史迁移由 Git 记录，现行文档只描述当前代码行为，并使用仓库相对链接指向源码与测试。记录性能数据时需注明硬件、分辨率、渲染模式、预热帧数，并区分模拟耗时、提取耗时、RDG/RHI GPU 时间跨度（`timeline FILE.json` 或 `--benchmark`）与帧间提交间隔。[文档索引](docs/README.md) · [实验目录](docs/experiment-catalog.md) · [资产署名](assets/README.md)
