# Forest Library 的区域驻留与分页

`forest-library` 使用预制区域和页包生成森林。相机移动时，区域索引选择代理，靠近交互主体时提升实体与碰撞数据。GPU 的地形和树木可以先绘制常驻表示，随后通过反馈请求更精细的几何、树冠或纹理页。NPC 会额外触发沿途的角色模拟与接触驻留。[场景与默认值](../src/experiments/vegetation/streaming.rs) · [区域驻留](architecture/entity-resource-streaming.md) · [流送配置](../config/streaming.json)

```powershell
cargo run --release --locked -- --experiment forest-library --npcs 0
cargo run --release --locked --example world_residency -- library-bench target/forest-bench 120 640
cargo run --release --locked --example world_residency -- library-paging target/forest-pages 450 1280
```

`world_residency` 的位置参数依次为模式、输出目录、采样帧数、宽度、像素误差、NPC 数量。高度按 16∶9 计算，视频需要偶数尺寸。未显式提供的像素误差和人口取 `streaming.json` 的 woodland 默认值。[命令实现](../examples/world_residency.rs)

- `library-bench` 沿路线逐帧回读并写 CSV，适合比较工作量。
- `library` 还生成 MP4，`library-paging` 额外检查流入的体素页是否参与最终绘制。
- 排查细节晚出现时，按顺序看请求、上传、驻留、采到的细节像素，再看 GPU 和 RHI 耗时。固定相机路线、分辨率与 NPC 数量才能比较两次运行。[虚拟资源](algorithms/virtual-resources.md) · [虚拟阴影图](algorithms/virtual-shadow-maps.md)
