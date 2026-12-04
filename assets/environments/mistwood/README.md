# Mistwood 扫描资产

| 文件 | 原作者与来源 | 本仓库的处理 |
|---|---|---|
| `tree-small-02.glb` | Rico Cilliers，[Tree Small 02](https://polyhaven.com/a/tree_small_02) | 取官方 2K glTF，分别简化枝、叶和树干，烘入材料 UV 变换，保留 117,998 个三角形。基色、法线及 ARM 纹理缩至最长边 768 像素。源 glTF 叶面绑定 RGB JPEG，有效覆盖为不透明。 |
| `floor-base.jpg`、`floor-arm.jpg` | eye-candy.xyz，[Forest Floor](https://polyhaven.com/a/forest_floor) | 使用发布的 1K JPG 基色和打包的 AO、粗糙度、金属度纹理，保留原文件。 |

两项资产均由 Poly Haven 以 CC0 发布。已有的 Boulder 01、Tree Stump 01、植物原型和角色另见[总资产清单](../../README.md)。[Poly Haven 许可](https://polyhaven.com/license)

从官方 glTF 下载项取得 `.gltf`、其引用的 `.bin` 与 `textures/`，保持相对目录。使用带 NumPy、Pillow 的 Python 和 Blender 4.3.2，在仓库根目录运行下方命令即可重新生成紧凑版。运行场景直接使用仓库里已生成的 GLB。[处理脚本](../../../tools/prepare_mistwood_tree.py) · [官方下载清单](https://api.polyhaven.com/files/tree_small_02)

```powershell
python tools/prepare_mistwood_tree.py path/to/tree_small_02.gltf --blender path/to/blender.exe
```
