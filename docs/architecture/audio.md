# 音频混音与场景事件触发

音频子系统（[src/audio.rs](../../src/audio.rs)）采用**核心无锁内存混音器 + 可选 CPAL/Rodio 系统输出设备**双层结构，使离线录制与无声卡测试环境能够走完与真实窗口完全一致的声部生命周期和增益计算。

## 架构与资源生命周期

- **音频资产解码**：`AudioClip`（`audio/clip.rs`）支持加载单声道或立体声 WAV PCM 样本，校验采样率、通道数与有限性后以 `Arc` 共享样本缓冲。
- **多声部混音与暂停同步**：`Engine.audio` 管理有限并发声部槽位，已播完槽位自动回收复用；控制台执行 `pause` 时同步冻结所有在播声部与新触发音效，恢复后从原采样点继续播放。
- **物理与控制台触发**：刚体碰撞冲量等场景提示音可通过 `audio cues on|off` 统一开关（CLI 离线静默基准默认关闭场景提示音，避免干扰后台运行）；控制台提供 `audio status | play PATH | stop [ID] | volume V | cues on|off`。

## 验证命令

```powershell
# 内存混音器多声部增益、暂停冻结与槽位复用测试（无需声卡）
cargo test --release --locked --lib audio::tests

# 真实音频设备短音回放与引擎替换生命周期测试（需音频输出设备）
cargo test --release --locked --lib audio::tests::default_device_consumes_the_clip -- --ignored --exact
```
