# 独立时空降噪模块：原生 NVIDIA NRD ReLAX 与 SVGF 2.0

降噪子系统以独立的渲染顶层模块 `render::denoise`（[src/render/denoise.rs](../../src/render/denoise.rs)）和独立着色器目录 `shaders/denoise/` 组织，与 `render::lighting` 彻底解耦——它仅消费通用可见表面契约 `DenoiseSurface` 与原始光照输入 `DirectDenoiseInput` / `raw_indirect`，不依赖光照估算器的内部结构，可直接对 **ReSTIR DI（直接漫反射 + GGX 高光）** 与 **GI-1.2（后置全分辨率间接漫反射，核心算法零侵入）** 提供时空降噪。

---

## 模块结构与算法选型

| 模式 (`Denoise`) | 配置值 / 控制台 | 实现类 | 覆盖通道 | 源码位置 |
| --- | --- | --- | --- | --- |
| **`Relax`（默认）** | `"relax"` / `restir denoise relax` | `RelaxDenoiser` + `sigma` | **SIGMA（主太阳阴影）+ Direct（纯局域光漫反射/高光）+ Indirect（GI-1.2）** | [relax.rs](../../src/render/denoise/relax.rs) · [sigma.rs](../../src/render/denoise/sigma.rs) |
| **`Svgf`** | `"svgf"` / `restir denoise svgf` | `SvgfDenoiser` | Direct（漫反射 + 高光，5 步 À-trous） | [svgf.rs](../../src/render/denoise/svgf.rs) |
| **`Spatial`** | `"spatial"` / `restir denoise spatial` | `SpatialAtrousDenoiser` | Direct（纯空域 3 步 À-trous） | [svgf.rs](../../src/render/denoise/svgf.rs) |
| **`Off`** | `"off"` / `restir denoise off` | `PassthroughDenoiser` | 无滤波直通（仅提交 ReSTIR 水库历史） | [svgf.rs](../../src/render/denoise/svgf.rs) |

光照 DAG（[lighting.rs](../../src/render/lighting.rs) 与 [stages.rs](../../src/render/lighting/stages.rs)）通过两条正交信号接入 `DenoiserAlgorithm`：
- **直接光**：`Signal::RawDirect → Signal::Direct`（始终先经 `restir_commit_reservoir.comp` 或 `restir_commit.comp` 提交 ReSTIR 空间前时域水库 `R_temp`，确保下一帧重投影与时空复用不受影响）；
- **间接漫反射**：GI-1.2 保持原有 6-Pass 核心算法不变，将全分辨率插值结果发布为 `Signal::RawIndirectDiffuse`；当启用的降噪器满足 `filters_indirect() == true`（`Denoise::Relax`）时自动执行 `Signal::RawIndirectDiffuse → Signal::IndirectDiffuse`，其余模式零开销直通。

---

## 原生 Slang NRD SIGMA（主太阳阴影）+ 感知空间 NRD ReLAX 五阶段管线

针对 `render_lab` 的纯 `VK_EXT_descriptor_heap` RHI，默认 `Denoise::Relax` 组合了 **2-Pass NRD SIGMA 太阳阴影降噪器**（仅当场景拆分出主平行光时按需派发，室内无太阳场景 0 Pass 零开销）与 **5-Pass NRD ReLAX 管线**（同一套 6 份源码通过 `-DRELAX_INDIRECT` 编译为 Direct 与 Indirect 两套 SPIR-V，零外部 `VkDescriptorSet` 依赖，全部 **13 份** Compute 管线接入 `prewarm_shaders`）：

```mermaid
flowchart LR
    SUN["主太阳原始通道\nfloat2(vis, hitDist)"] --> S1["SIGMA 1. Spatial\nsigma_spatial.slang\n物理半影接触硬化 + 9-tap Vogel"]
    S1 --> S2["SIGMA 2. Temporal\nsigma_temporal.slang\n16 B/px Ping-Pong + 移动阴影 Anti-Lag"]
    RAW["原始输入\nReSTIR 纯局域光 或 GI-1.2 Indirect"] --> P1["1. Pre-pass\nrelax_prepass.slang\n3x3 保色萤火虫抑制 + 几何紧致预滤波"]
    P1 --> P2["2. Temporal Accumulation\nrelax_temporal.slang\n2x2 重投影 + 感知空间 Fast/Main Anti-Lag"]
    HIST_IN["Ping-Pong 历史缓冲 (上帧)\nDirect 64 B/px · Indirect 48 B/px"] --> P2
    P2 --> P3["3. History Fix\nrelax_history_fix.slang\nage < 4 像素多半径稀疏双边重建 (stride 4→2→1)"]
    P3 --> P4["4. Variance-Guided À-trous\nrelax_atrous.slang\n3x3 核 · Direct 感知空间 [1,2,4,8] · Indirect [1,2,4]"]
    P4 --> P5["5. History Clamping & Compose\nrelax_history_clamping.slang\n提交纯局域光历史 + 解析合成 sunEv·sigmaVis"]
    S2 --> P5
    HIST_IN --> P5
    P3 --> P5
    P5 --> HIST_OUT["Ping-Pong 历史缓冲 (本帧)"]
    P5 --> OUT["输出\nSignal::Direct (32 B Radiance, w=统一 reactive)\n或 Signal::IndirectDiffuse (16 B float4)"]
```

### 各阶段核心机制

0. **NRD SIGMA 物理接触硬化太阳阴影通道（[sigma.rs](../../src/render/denoise/sigma.rs) · [sigma_spatial.slang](../../shaders/denoise/sigma_spatial.slang) · [sigma_temporal.slang](../../shaders/denoise/sigma_temporal.slang)）**：
   - ReSTIR Pass 5 的 4 套光追后端统一使用 4 B `float hitDist` 载荷，不透明表面主太阳射线记录精确最近遮挡距离（米，VSM 全遮挡写 `0.05 m` 并跳过射线）；薄双面树叶卡片保持走 ReLAX 独立树叶等价类以消除子像素叶面法线翻转闪烁并跳过最近命中着色器。
   - **Pass 1（`sigma_spatial.slang`）**：在 3×3 几何一致邻域（及软半影外缘 4 路 stride-2 探测）搜索最小遮挡距离 `minHitDist`，按物理投影公式 `penumbraPx = (minHitDist * sin(sunAngularRadius)) / (viewZ * invFocalPx)` 计算屏幕半影半径；当 `penumbraPx < 0.75 px` 时滤波半径严格塌缩为 `0`（靴底/柱基零漏光），更宽软半影采用 IGN 旋转 9-tap Vogel 圆盘与像素尺度平面/线性深边停。
   - **Pass 2（`sigma_temporal.slang`）**：使用紧凑 **16 B/px** Ping-Pong 历史与带曲率软回退的 2×2 双线性重投影；仅在连续接收面（`wSum ≥ 2.2`）基于 3×3 空间均值偏移触发 `shadowMotion` 单帧重置，输出打包 4 B/px `half2(denoisedVis, shadowReactive)`，杜绝静态 Halton 边缘误触发的同时令移动角色阴影单帧无残影。
1. **Pre-pass（[relax_prepass.slang](../../shaders/denoise/relax_prepass.slang)）**：
   - 收集几何一致的 `3×3` 邻域统计量，对孤立 1-spp 萤火虫做保色上限钳位（自动跳过 `Sampling::Reference` 确定性真值模式），并叠加轻度几何保边预滤波以稳定后续方差估计。
2. **双历史时域累积与感知空间 Anti-Lag（[relax_temporal.slang](../../shaders/denoise/relax_temporal.slang) · [relax_common.slang](../../shaders/denoise/relax_common.slang)）**：
   - 使用 Ping-Pong A/B 历史缓冲（每像素 **64 B** 单缓存行存储 Direct，`48 B` 存储 Indirect；头字 `uint4[0].x` 携带帧时钟校验 `curClock - prevClock == 1`，在首帧、切镜、分辨率变更或开关切换时零残留自动重置）。
   - 同时维护 **Fast 历史**（Direct 2.5 帧 / Indirect 5 帧）与 **Main 历史**（Direct 32 帧 / Indirect 24 帧）。Indirect 通道 100% 沿用原 `relaxAntiLag`；Direct 通道现在仅处理纯局域光 + 天光，采用尺度无关的**可逆 Reinhard 感知空间 Anti-Lag**（`relaxPerceptualLuma(l) = l / (1 + l)` 与 Delta 方法方差变换 `σ_p = σ / (1 + l)²`），无需任何场景线性 HDR 地板常数或 `local5TapLuma` 补丁。
3. **遮挡暴露修复 History Fix（[relax_history_fix.slang](../../shaders/denoise/relax_history_fix.slang)）**：
   - `age >= 4` 的收敛像素零开销直通；`age < 4` 的新暴露/首帧像素按自适应步长 `round(4 / age)`（`4 → 2 → 1`）做稀疏双边重建并补充紧邻 `±1` 回退，消除镜头移动与动态遮挡边缘的闪烁弹跳。
4. **方差引导 À-trous 小波滤波（[relax_atrous.slang](../../shaders/denoise/relax_atrous.slang)）**：
   - 采用原生 NRD ReLAX 的 `3×3`（9-tap）小波核，Direct 执行 4 步 `[1, 2, 4, 8]`，Indirect GI-1.2 执行 3 步 `[1, 2, 4]`；Direct 通道完全在感知空间执行亮度边停（高光仍用 `min(centerSL, tapSL)` 防渗漏）并按 `pixelWorld = viewZ * invFocalPx` 动态缩放平面与半径容差（彻底移除 `splitSun` / `stride ≥ 4` 硬截断）；Indirect 通道保持不变。
5. **邻域方差钳位稳态化、零拷贝提交与解析太阳合成（[relax_history_clamping.slang](../../shaders/denoise/relax_history_clamping.slang)）**：
   - 先对纯局域光完成 `3×3` 邻域方差钳位并写回 `nextHistoryRaw`（保持历史 100% 纯净零太阳污染），再在 Direct 输出端对不透明表面精确解析求值主太阳漫反射与 GGX 高光（`sampleUv = (0, 0)` 零太阳盘高光抖动）乘以 SIGMA `denoisedVis` 叠加，并将 `max(localReactive, shadowReactive)` 写入 `outputDirect.moments.w`，经 `resolve.slang`（`hdrColor.a = 1 - reactive`）统一喂给 **TAA 与 DLSS**。

---

## RTX 5070 实测对比（Solstice Atrium）

回归测试 `render::denoise::tests::nrd_relax_reduces_direct_and_gi12_indirect_flicker_vs_svgf`（[tests.rs](../../src/render/denoise/tests.rs)）在 RTX 5070 上冻结风场，对比 `Solstice`（17 盏全 7 类光源 + IBL + TAA，320×180，第 18–23 帧稳态相邻帧 8-bit 跳变）：

| 组合 | 平均帧间差 `mean` | 跳变 `>5/255` 像素占比 | `p95` | `p99` |
| --- | ---: | ---: | ---: | ---: |
| `SVGF 2.0 + GI-1.2 Multi` | `0.929` | `4.75%` | `6` | `24` |
| `SVGF 2.0`（关闭 GI） | `0.497` | `1.90%` | `3` | `16` |
| **`NRD SIGMA + ReLAX + GI-1.2 Multi`** | **`0.566`（-39.1%）** | **`2.03%`（-57.3%）** | **`3`** | **`16`** |
| `NRD SIGMA + ReLAX`（关闭 GI） | `0.550` | `1.99%` | `3` | `16` |

开启 NRD SIGMA + ReLAX 后，**GI-1.2 带来的额外 `>5/255` 闪烁跳变从 `+2.85%` 压至 `+0.04%`（`2.03%` vs `1.99%`）**，整屏跳变相对 SVGF 2.0 下降 **57.3%**，同时不透明表面接触阴影零漏光、移动角色阴影零拖影。
