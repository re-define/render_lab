# City 街区与相机路线

`city` 以 14 × 14 个街区生成城市，每个街区边长 48 米。场景包含道路、建筑、立面、绿化与 32 名行人。行人使用 Silver 的巡逻、Mover 和接触反馈，立面细节按需分页。静态城市几何用于生成太阳方向的深度纹理，动态角色另外参与阴影绘制。选 `city-gi` 可打开该场景的 GI 组合。[建场](../src/experiments/city.rs) · [立面分页](../src/experiments/city/pages.rs) · [静态阴影](../src/experiments/city/shadow.rs)

```powershell
cargo run --release --locked -- --experiment city
cargo run --release --locked --example city_tour -- target/city-preview --preview
cargo run --release --locked --example city_tour -- target/city-gi --gi
```

预览跳到预设镜头位置，等待反馈与资源发布，再保存关键帧。完整录制按 24 fps、1920×1080 推进并写入 MP4，需要可用的编码器。两种模式都输出几何统计和逐帧 CSV，其中包含世界更新、提取、GPU 时间、行人配对、接地与立面上传。预览省略中间帧，其行走路程不能直接与完整巡游比较。[回放入口和列定义](../examples/city_tour.rs)
