# 独立时空降噪模块：原生 NVIDIA NRD ReLAX 与 SVGF 2.0

降噪子系统以独立的渲染顶层模块 `render::denoise`（[src/render/denoise.rs](../../src/render/denoise.rs)）和独立着色器目录 `shaders/denoise/` 组织，与 `render::lighting` 彻底解耦——它仅消费通用可见表面契约 `DenoiseSurface` 与原始光照输入 `DirectDenoiseInput` / `raw_indirect`，不依赖光照估算器的内部结构，可直接对 **ReSTIR DI（直接漫反射 + GGX 高光）** 与 **GI-1.2（后置全分辨率间接漫反射，核心算法零侵入）** 提供时空降噪。

---

## 模块结构与算法选型

| 模式 (`Denoise`) | 配置值 / 控制台 | 实现类 | 覆盖通道 | 源码位置 |
| --- | --- | --- | --- | --- |
| **`Relax`（默认）** | `"relax"` / `restir denoise relax` | `RelaxDenoiser` | **Direct（漫反射 + 高光）+ Indirect（GI-1.2）** | [relax.rs](../../src/render/denoise/relax.rs) |
| **`Svgf`** | `"svgf"` / `restir denoise svgf` | `SvgfDenoiser` | Direct（漫反射 + 高光，5 步 À-trous） | [svgf.rs](../../src/render/denoise/svgf.rs) |
| **`Spatial`** | `"spatial"` / `restir denoise spatial` | `SpatialAtrousDenoiser` | Direct（纯空域 3 步 À-trous） | [svgf.rs](../../src/render/denoise/svgf.rs) |
| **`Off`** | `"off"` / `restir denoise off` | `PassthroughDenoiser` | 无滤波直通（仅提交 ReSTIR 水库历史） | [svgf.rs](../../src/render/denoise/svgf.rs) |

光照 DAG（[lighting.rs](../../src/render/lighting.rs) 与 [stages.rs](../../src/render/lighting/stages.rs)）通过两条正交信号接入 `DenoiserAlgorithm`：
- **直接光**：`Signal::RawDirect → Signal::Direct`（始终先经 `restir_commit_reservoir.comp` 或 `restir_commit.comp` 提交 ReSTIR 空间前时域水库 `R_temp`，确保下一帧重投影与时空复用不受影响）；
- **间接漫反射**：GI-1.2 保持原有 6-Pass 核心算法不变，将全分辨率插值结果发布为 `Signal::RawIndirectDiffuse`；当启用的降噪器满足 `filters_indirect() == true`（`Denoise::Relax`）时自动执行 `Signal::RawIndirectDiffuse → Signal::IndirectDiffuse`，其余模式零开销直通。

---

## 原生 Slang NRD ReLAX 五阶段管线

针对 `render_lab` 的纯 `VK_EXT_descriptor_heap` RHI，NRD ReLAX 完全以原生 Slang Compute 着色器实现（同一套 6 份着色器源码通过 `-DRELAX_INDIRECT` 编译为 Direct 与 Indirect 两套 SPIR-V，零外部 `VkDescriptorSet` 依赖，全部 11 份 Compute 管线均接入 `prewarm_shaders`）：

```mermaid
flowchart LR
    RAW["原始输入\nReSTIR DI (Diff+Spec) 或 GI-1.2 (Indirect)"] --> P1["1. Pre-pass\nrelax_prepass.slang\n3x3 保色萤火虫抑制 + 几何紧致预滤波"]
    P1 --> P2["2. Temporal Accumulation\nrelax_temporal.slang\n2x2 双线性重投影 + Fast/Main 双历史 + Anti-Lag"]
    HIST_IN["Ping-Pong 历史缓冲 (上帧)\nDirect 64 B/px · Indirect 48 B/px"] --> P2
    P2 --> P3["3. History Fix\nrelax_history_fix.slang\nage < 4 像素多半径稀疏双边重建 (stride 4→2→1)"]
    P3 --> P4["4. Variance-Guided À-trous\nrelax_atrous.slang\n3x3 核 · Direct [1,2,4,8] · Indirect [1,2,4]"]
    P4 --> P5["5. History Clamping & Commit\nrelax_history_clamping.slang\n3x3 方差包络稳态锁定 + Ping-Pong 零拷贝写回"]
    HIST_IN --> P5
    P3 --> P5
    P5 --> HIST_OUT["Ping-Pong 历史缓冲 (本帧)"]
    P5 --> OUT["输出\nSignal::Direct (32 B Radiance)\n或 Signal::IndirectDiffuse (16 B float4)"]
```

### 各阶段核心机制

1. **Pre-pass（[relax_prepass.slang](../../shaders/denoise/relax_prepass.slang)）**：
   - 收集几何一致的 `3×3` 邻域统计量，对孤立 1-spp 萤火虫做保色上限钳位（自动跳过 `Sampling::Reference` 确定性真值模式），并叠加轻度几何保边预滤波以稳定后续方差估计。
2. **双历史时域累积与 Anti-Lag（[relax_temporal.slang](../../shaders/denoise/relax_temporal.slang)）**：
   - 使用 Ping-Pong A/B 历史缓冲（每像素 **64 B** 单缓存行存储 Direct，`48 B` 存储 Indirect；头字 `uint4[0].x` 携带帧时钟校验 `curClock - prevClock == 1`，在首帧、切镜、分辨率变更或开关切换时零残留自动重置）。
   - 同时维护 **Fast 历史**（快速跟踪动态光影变化，Direct 2.5 帧 / Indirect 5 帧）与 **Main 历史**（稳态收敛，Direct 32 帧 / Indirect 24 帧）。
   - **Fast-vs-Main Anti-Lag 与 5-tap 移动阴影步进检测**：Indirect 通道沿用原方差归一化 `relaxAntiLag`；Direct 通道针对暗色/金属表面高光阴影降低噪声地板（`0.005`），并在连续不透明接收面（几何有效邻域权重 `≥ 2.2`）叠加 5-tap 几何一致局部均值突变检测 `relaxSpatialAntiLag`（按 `rsqrt(effSamples)` 缩放方差，1-px 远景细柱自动豁免）。Anti-Lag 激活时 `Main` 与 `Fast` 同步迅速追踪（`alpha → 0.98`，消除 sRGB 2.2 伽马下残留 12% 线性历史造成的斜向重影条纹），同时将方差更新率冻结至 `0.04`（既不因阴影入场虚增方差致盲离场检测，也不塌缩斑驳半影方差引发振荡）；`History Fix` 对角色脚后新暴露像素补加直接漫反射亮度保边权重，`À-trous` 宽步长（`stride ≥ 4`）在主太阳拆分模式下同步收紧漫反射与高光亮度阈值，高光分支改用 `min(centerSL, tapSL)` 杜绝亮区高光渗入暗影。
3. **遮挡暴露修复 History Fix（[relax_history_fix.slang](../../shaders/denoise/relax_history_fix.slang)）**：
   - `age >= 4` 的收敛像素零开销直通；`age < 4` 的新暴露/首帧像素按自适应步长 `round(4 / age)`（`4 → 2 → 1`）做稀疏双边重建并补充紧邻 `±1` 回退，消除镜头移动与动态遮挡边缘的闪烁弹跳。
4. **方差引导 À-trous 小波滤波（[relax_atrous.slang](../../shaders/denoise/relax_atrous.slang)）**：
   - 采用原生 NRD ReLAX 的 `3×3`（9-tap）小波核，Direct 执行 4 步 `[1, 2, 4, 8]`，Indirect GI-1.2 执行 3 步 `[1, 2, 4]`；仅在 `stride == 1` 对中心方差做 `3×3` 高斯预滤波（更宽步长直接复用已平滑方差），按法线幂次、平面距离、世界半径、粗糙度（含低粗糙度镜面步长裁剪）与方差引导亮度权重滤波；双面薄树叶（`sky < 0`）启用对称法线权重。
5. **邻域方差钳位稳态化与零拷贝提交（[relax_history_clamping.slang](../../shaders/denoise/relax_history_clamping.slang)）**：
   - 对 À-trous 输出计算 `3×3` 几何一致局部均值/标准差包络，将重投影的上一帧稳态结果软钳位至 `[mean ± γ·std]`（静止收敛时更宽以压制残余微闪，Anti-Lag 激活时收紧防拖影）并做最终混合。
   - 同时向 Ping-Pong 目标缓冲写回**未模糊的 Main 历史**（仅在 `age < 8` 时混入小比例滤波结果加速冷启动，防止 30 帧累积软化锐利阴影）与新的稳态历史，省去额外全屏拷贝 Pass；Direct 通道并将经 `3×3` 均值一致性校验后的移动光照响应掩码写入 `outputDirect.moments.w`，由 `resolve.slang` 经线性场景色 `alpha`（`1 - reactive`）零成本透传给 `taa.slang`。

---

## RTX 5070 实测对比（Solstice Atrium）

回归测试 `render::denoise::tests::nrd_relax_reduces_direct_and_gi12_indirect_flicker_vs_svgf`（[tests.rs](../../src/render/denoise/tests.rs)）在 RTX 5070 上冻结风场，对比 `Solstice`（17 盏全 7 类光源 + IBL + TAA，320×180，第 18–23 帧稳态相邻帧 8-bit 跳变）：

| 组合 | 平均帧间差 `mean` | 跳变 `>5/255` 像素占比 | `p95` | `p99` |
| --- | ---: | ---: | ---: | ---: |
| `SVGF 2.0 + GI-1.2 Multi` | `0.796` | `4.05%` | `5` | `21` |
| `SVGF 2.0`（关闭 GI） | `0.514` | `2.11%` | `3` | `16` |
| **`NRD ReLAX + GI-1.2 Multi`** | **`0.472`（-40.7%）** | **`1.93%`（-52.3%）** | **`3`** | **`15`** |
| `NRD ReLAX`（关闭 GI） | `0.484` | `1.94%` | `3` | `15` |

开启 NRD ReLAX 后，**GI-1.2 带来的额外闪烁跳变从 `+1.94%` 直接归零（`1.93%` vs `1.94%`）**，且开启 GI-1.2 时的整屏稳定性甚至优于关闭 GI 的 SVGF 2.0。
