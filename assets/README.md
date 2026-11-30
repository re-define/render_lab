# 场景资产、训练输入与署名

## 可复用资产库

在仓库根目录运行以下命令。工具逐项导入或生成网格、材质与绑定，写成引擎场景，重新加载校验，再生成 `index.json`。索引列出场景相对路径、源文件、顶点和三角形数、实例、纹理、蒙皮与植被骨架数。可以把单个场景通过 `--scene` 打开。大体积派生文件由本机生成，仓库保存原文件、生成配方和[本次烘焙清单](library-inventory.json)。

```powershell
cargo run --release --locked --example asset_library -- target/asset-library
cargo run --release --locked -- --scene target/asset-library/oak.json
```

| 类别 | 资产 ID 与处理 |
| --- | --- |
| 角色 | `silver-wolf` 导入 glTF 节点层级、蒙皮权重、逆绑定矩阵、材质和纹理。动作库与卡通着色由对应实验加载。 |
| 模型与场景网格 | `dragon`、`modern-hall`、`cornell-box` 保留各自的图元、材质与实例。`limestone-outcrops` 从岩柱生成器烘焙带 UV、平滑法线和扫描材质的网格。 |
| 基础网格 | `unit-box` 和 `unit-sphere` 也供 IBL、光照、接触场地和特效实验共用。 |
| 树木 | `spruce`、`pine`、`birch`、`oak` 分别生成树干和树冠，共享风动骨架，准备簇层级。森林页包使用同一个橡树配方。 |
| 草 | `grass-meadow-green`、`grass-meadow-gold`、`grass-meadow-dark`、`woodland-short-grass`、`meadow-panicle-grass`、`riverbank-sedge` 各自生成叶片、骨架和簇层级。流式森林的大面积草地使用轻量网格着色器代理。 |

[模型索引](../src/assets/library.rs) · [植被配方](../src/experiments/vegetation/library.rs) · [处理与往返校验](../examples/asset_library.rs)

从仓库根运行实验，资源路径由预设解析。glTF 导入后生成实体；几何、材质和贴图通过实体 ID 共享。下表保留原作署名，随附许可可查阅 [Dragon](scenes/dragon/LICENSE.txt)、[Modern Hall](scenes/modern-hall/LICENSE.txt)、[Cornell Box](scenes/cornell-box/LICENSE.txt) 和[银狼](characters/silver-wolf/license.txt)。

## 美术资产

| 路径 | 原作、许可与用途 |
| --- | --- |
| [Dragon](scenes/dragon/dragon_core.gltf) | Delatronic，CC BY 3.0。用于层级簇、可见性和普通几何对照。[原作](https://blendswap.com/blend/15891) |
| [Modern Hall](scenes/modern-hall/modern_hall_core.gltf) | NewSee2l035，CC BY 3.0。提供室内场景以及神经网格与 Gaussian 拟合的纹理来源；衍生数据沿用署名和许可。[原作](https://blendswap.com/blend/6304) |
| [Cornell Box](scenes/cornell-box/cornell_box_core.gltf) | Benedikt Bitterli，CC0。上述场景基于 Rendering Resources 的 glTF 转换，随附原始许可。[场景集](https://benedikt-bitterli.me/resources/) |
| [银狼](characters/silver-wolf/scene.gltf) | 基于 X9_YT 的 “Star Rail - Silver Wolf”，CC BY 4.0，用于着色、重定向、蒙皮和接触测试。[原作](https://sketchfab.com/3d-models/star-rail-silver-wolf-7fc76dd8fe5444ccb559cc497d4bfb23) · [作者](https://sketchfab.com/X9_YT) · [许可](https://creativecommons.org/licenses/by/4.0/) |
| [Studio Small 02](environments/studio_small_02_1k.hdr) | Greg Zaal，Poly Haven，CC0。用作 IBL 的环境光照输入。[来源](https://polyhaven.com/a/studio_small_02) |
| [Rock Face 03](environments/rock_face_03_diff_1k.jpg) | Dario Barresi 摄影，Rico Cilliers 处理，Poly Haven，CC0。用于岩壁反照率。[来源](https://polyhaven.com/a/rock_face_03) |
| [Rocky Terrain](environments/rocky_terrain_diff_1k.jpg) | Amal Kumar，Poly Haven，CC0。用于林地反照率。[来源](https://polyhaven.com/a/rocky_terrain) |

## 音效

[撞击音](audio/impact.wav)为本仓库合成的短音，由衰减振荡和噪声组成。格式是 24 kHz 单声道 16 位 PCM，时长 240 毫秒，用于刚体冲量反馈和控制台试听。

## 动作与纹理数据

`motion/source` 保存 39 段 SOMA 源动作。`motion/bank.json`、`poses.bin`、`search.json` 用于银狼检索和重定向，`motion/traversal` 存放另行生成的跳跃、翻越和钻行动作。生成器使用 NVIDIA Kimodo-SOMA-RP-v1.2。[项目](https://github.com/nv-tlabs/kimodo) · [模型说明及许可](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) · [引擎中的使用方式](../docs/algorithms/animation-physics.md)

[texture](texture/) 和 [gaussian](gaussian/) 存放 Modern Hall 纹理的压缩实验数据。有关训练、解码路径和运行预设，见[实验目录](../docs/experiment-catalog.md)。
