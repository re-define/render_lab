# 潮汐港大世界穿越

`windward-reach` 是一个 12,288 × 1,056 米的海岸场景。地图有 384 × 33 个 32 米格，磁盘每个扇区覆盖 1,024 × 1,024 米。世界原点设在整数格 [31256, −31248]，因此巡检员从局部 x=249 米出发，只需走 7 米就会跨过真实的磁盘包边界。这个布局同时验证远离坐标轴的定位、物理支撑更换与跨包读取。[场景配置](../config/windward-reach.json) · [区域归档](../src/scene/regions/archive.rs)

## 演示路线

镜头先从行人高度跟随巡检员。随后沿港口向前约 2 公里，离开堤道飞入北岸渔村，转身沿内侧车道返回。渔舍、吊车、栈桥、帆船、货摊与钟楼分布在不同岸段。建筑使用屋瓦、木构、窗和帆布材质，沿坡设置地基与院落；松树与榕树分别使用树干和可细化的体素树冠。帝国松冠归档含 43,435 个三角形、41 个体素簇和 205 个砖绘制项，榕树冠含 40,569 个三角形、24 个簇和 122 个砖绘制项。这些是归档的层级总量。[路线截帧](../captures/windward-reach/overview.jpg) · [景观与摆放](../src/experiments/windward/coast.rs) · [树冠烘焙](../src/experiments/citadel/assets.rs)

## 经过分区时发生什么

- **几何体**。视点周围 320 米参与区域显示，再向外预读 128 米。预读按速度偏向前方，一次只读取被请求的小页。地形在常驻和精细表示中采用相同的三角形、标高和法线。远处的村落、树群保留常驻轮廓，近景实例按格接替它们；几何体的细层仍接受页面预算。启动时只用第一个相机位置预备附近资源，模拟时间保持为零，准备耗时单列。[区域流送](../src/scene/regions.rs) · [首屏准备](../src/engine.rs) · [预算](../config/streaming.json)
- **太阳阴影**。合成器执行太阳阴影阶段。场景用真实光源方向和遮挡物轮廓生成虚拟阴影页，从当前可见表面的世界位置查询投影。细页未就绪时采样父级，跨尺度时过滤交界处，最远边缘渐隐。原位替换粗代理和精细实例会复用相同静态投影。每次视图默认最多更新 80 页，页请求数包含可直接命中的缓存页。[场景设置](../config/windward-shadows.json) · [遮挡物与阴影缓存](../src/render/lighting/shadows/regional.rs)
- **人群**。全图布置 3,072 名普通居民，每段主路有 8 人，分为码头工、搬运工、乘客和信使。角色使用共享的 24 相位步态。80 米范围内启用 Mover、碰撞和按实际位移驱动的步态；外围可见居民在上次位置附近按自己的周期来回行走，进入交互距离时平滑交回物理位置。巡检员单独使用骨骼动画，能推开质量为 5.5 公斤的货箱。边界两侧沿用同一角色 ID。普通居民的实际屏幕计数来自最终不透明可见性缓冲，每人至少占一个通过深度测试的像素才计数。[人群设置](../config/windward-residents.json) · [人群实现](../src/experiments/windward/crowd.rs) · [逐像素计数](../src/render/geometry/clusters/count_visible.rs)

## 复现

交互运行 `cargo run --release --locked --bin render-lab -- --experiment windward-reach --command "post taa"`，按 `R` 播放默认 90 秒导览。以下验收将路线压缩为 48 秒，角色仍按物理时间行走。

```powershell
New-Item -ItemType Directory -Force target/windward-harbor
cargo run --release --locked --bin render-lab -- --experiment windward-reach --command "post taa" --tour --duration 48 --fps 30 --size 1920x1080 --record target/windward-harbor/crossing.mp4 --frame-log target/windward-harbor/frames.jsonl
cargo run --release --locked --example windward_pacing -- target/windward-harbor/pacing.jsonl 48 30
cargo run --release --locked --example windward_pacing -- --present target/windward-harbor/present.jsonl 48 30
python tools/windward_report.py target/windward-harbor/frames.jsonl target/windward-harbor/summary.json --video target/windward-harbor/crossing.mp4 --pacing target/windward-harbor/pacing.jsonl --present-pacing target/windward-harbor/present.jsonl
```

录像以固定步长逐帧等待读回和编码；墙钟回放每秒尝试提交 30 帧，分别覆盖有像素读回的离屏路径和无读回的 Win32 Vulkan 交换链呈现。交换链计时截至 Vulkan 呈现请求或 GPU 帧完成。旧版 4.096 × 0.160 公里堤道保留了原始汇总，便于对照真实阴影、远景和人群负载。[验收汇总](../captures/windward-reach/summary.json)
