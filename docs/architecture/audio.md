# 音频输出与控制

`Engine` 创建音频控制器时读取默认音量和最大声部数。首次调用 `play` 才打开默认输出设备。每个短音使用一个 Rodio `Sink`，音频设备推进采样游标，主线程的 `update` 回收播放完成的声部。设备中断时会清理现有声部，下次播放可以重新打开设备。[音频控制器](../../src/audio.rs) · [音频配置](../../config/audio.json)

`AudioClip` 支持单声道或双声道 WAV，能读取整数 PCM 或 32 位浮点采样。加载时校验采样率、长度与有限性。内置的 impact 音效可以直接按名字播放。[WAV 解码](../../src/audio/clip.rs)

控制台可执行 `audio status`、`audio play impact`、`audio play FILE.wav`、`audio stop ID`、`audio stop all`、`audio volume 0.5` 和 `audio cues on`。场景提示音通过单独开关控制。测试用内存混音器可以在没有声卡时验证声部、增益和暂停。[命令](../../src/console/audio.rs) · [音频测试](../../src/audio/tests.rs)
