# 音频输出与控制

`Audio` 通过可插拔的 `AudioBackend` Trait 解耦底层输出设备，内置三种后端：[音频控制器](../../src/audio.rs) · [音频配置](../../config/audio.json)

- **`RodioBackend`**：默认硬件设备后端，首次播放时惰性打开，设备中断时自动清理声部并在下次播放重新打开；无硬件音频设备（如无头/CI 环境）时自动降级为 `NullAudioBackend` 并记录诊断信息，不再崩溃。
- **`MemoryAudioBackend`**：确定性内存 Rodio 混音器，可在常规构建与单测中采样验证声部混合。
- **`NullAudioBackend`**：无头静默后端（`Engine::open_headless` 默认使用），完整跟踪声部时长、暂停与增益状态而不触碰 OS 音频驱动。

## 混音总线、3D 空间化与事件队列

- **混音总线（`MixBus`）**：提供 `Master`、`Sfx`、`Ambience`、`Music` 独立音量控制（`set_bus_volume` / `audio bus`），`set_volume` 控制 `Master` 总线并实时重算全部活动声部增益。
- **3D 空间化**：`AudioListener` 每帧在 `Engine::advance_world_step` 中自动同步至当前相机位置与朝向；`AudioEmitter` 通过 `play_spatial` 计算反距离衰减与等功率立体声声像（`StereoPanSource`），听者移动时实时更新活动声部的增益与左右声道平移。
- **异步事件队列**：模拟系统可通过 `Audio::enqueue_event(AudioEvent)` 排入播放/空间播放/停止/总线调音事件，主线程在 `Audio::update()` 中统一冲刷执行。

## 音频解码与控制台

`AudioClip` 支持单声道或双声道 WAV，能读取整数 PCM 或 32 位浮点采样，加载时校验采样率、长度与有限性。内置的 `impact` 音效可直接按名字播放。[WAV 解码](../../src/audio/clip.rs)

控制台支持 `audio status`、`audio play impact`、`audio play FILE.wav`、`audio stop ID`、`audio stop all`、`audio volume 0.5`、`audio bus sfx 0.8` 和 `audio cues on/off`。[命令](../../src/console/audio.rs) · [音频测试](../../src/audio/tests.rs)
