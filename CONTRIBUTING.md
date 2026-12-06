# 代码与文档规范

## 代码

- **所有权和入口。** 跨模块改动先核对[模块职责与依赖方向](docs/architecture/README.md#模块职责与依赖方向)。L0 契约与配置放在 `config` 与 `sim`，世界与序列化类型放在 `scene`，模拟规则归属 `animation`、`movement`、`physics`，帧产品归属 `render`，资源依赖归属 `rdg`，设备对象归属 `rhi`。渲染子模块的状态和接入位置按[渲染模块的功能](docs/architecture/README.md#渲染模块的功能)核对。外部宿主优先使用 [SDK 门面](src/lib.rs)。新场景在 `experiments` 装配。共享算法通过输入参数或模块接口取得场景数据。新增 CLI 预设时同步更新 [预设注册表](src/presets.rs) 和 [实验目录](docs/experiment-catalog.md)。
- **参数与单位。** 可由场景作者或运行者调整的默认值随所属模块放在 `config/*.json`。配置字段用蛇形命名，距离、角度、时间和屏幕尺度要在字段名或对应文档标明单位。用强类型结构在初始化时解析并校验范围、有限性与字段间约束。每个默认值有一个数据来源；已保存的组件值和显式调用参数有清晰的优先级。每帧、每实体、每像素的路径只接收解析后的值。[读取规则](docs/configuration.md)
- **固定约定。** 着色器绑定、缓冲布局、持久化格式版本与页大小由读写双方共享。修改这些值时一起更新生产者、消费者、兼容策略和回归。几何公式、数学恒等量和由资源布局推导的值就近命名，注释解释用途或推导。
- **增量与失败处理。** 实体编辑走世界 API 或 `SystemContext`，让变更日志、回滚和提取都能看见。组件注册时声明读写集与时钟。场景替换先验证和装配候选世界，再切换运行状态。资源错误通过 `Result` 携带模块、文件或 pass 名称。[调度器](src/sim.rs) · [基础模拟装配](src/engine/assembly.rs) · [实验模块注册](src/experiments/assembly.rs)
- **GPU 代码。** Rust 的缓冲顺序、着色器阶段、图像格式、读写方向和 push 数据必须与 Slang 着色器一致。当前帧、历史帧和多视图资源的生命周期要在图中体现。[绑定校验](src/rdg/spirv.rs) · [着色器构建](build.rs)
- **清理。** 删除或合并实现前，检查库接口、预设注册、着色器变体、示例、测试、序列化键和旧存档。合并后的高层入口保留原来的错误传播、预热和发布顺序。

## 文档

- README 负责构建与首次运行，文档索引负责导航，子系统文档解释实际调用链、输入输出、默认启用条件与限制。每项行为链接到仓库相对路径下的实现或回归测试。
- 推进流式大世界与 ECS 重构时，每完成一个可验证的步骤，同批更新[重构进度](docs/architecture/refactor-progress.md)。勾清当前工作状态，记录实现、验证结果、未达到的指标和下一项具体改动。
- 模块配置文件是默认数值的依据。正文仅在单位、边界条件或复现实验需要时引用具体数值，并说明场景、显式覆盖和生效时机。示例命令从仓库根运行，须与实际参数解析一致。
- 将已实现行为、实测结果和建议分别写清。性能记录注明构建、设备、分辨率、视角或路线、人群规模、开关、预热、样本数及统计口径。驱动缓存、读回、采样或窗口呈现会影响比较时一并记录；跨线程耗时与重叠 GPU pass 不直接相加。
- 修改行为时同批更新对应说明。资产原作者署名及许可位于 [资产目录](assets/README.md) 和各模型随附资料；架构、算法和基准文档引用这些资料。

## 验证

从仓库根执行下列检查。Python 资产工具需要 NumPy。渲染 GPU 套件在支持的设备上串行运行，报告实际执行和跳过的范围。

```powershell
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked --tests
python -m unittest discover -s tools -p "test_*.py"
cargo test --release --locked --test render_pipeline --test cluster_lod -- --include-ignored --test-threads=1
```

修改根运动、动画发布或碰撞求解时，覆盖 [运动](tests/movement_runtime.rs)、[物理与姿态](tests/uaf_mover_physics.rs)、[提取](tests/ecs_extraction.rs) 与 [时钟调度](tests/simulation_schedule.rs)。配置变更至少验证默认、覆盖、错误输入与旧数据的行为。
