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

## 原始精度与替换树

处理器支持 Poly Haven 的 Tree Small 02 和 Island Tree 01。取官方 glTF 与清单中的同版本二进制、贴图，保持相对路径。`--full-detail` 跳过减面，以原字节嵌入基色、法线和 ARM 的 RGB JPEG，并把枝条材质的 UV 变换烘入顶点。输出的三个材质分别以 `_trunk`、`_branches`、`_leaves` 结尾。在一份独立的 `mistwood.json` 中设置 `scan_tree_model` 为生成的 GLB 路径，运行相同的 Mistwood 巡游即可。相对路径从程序的工作目录解析，树干使用原有放置与碰撞尺寸。两棵源树均约五米高。[Island Tree 01](https://polyhaven.com/a/island_tree_01) · [Island Tree 01 下载清单](https://api.polyhaven.com/files/island_tree_01) · [CC0](https://polyhaven.com/license)

```powershell
python tools/prepare_mistwood_tree.py path/to/island_tree_01.gltf --full-detail --blender path/to/blender.exe --output target/pbr-worlds/island_tree_01/full-island-tree-01.glb
```

| 实际读取的 2K glTF | 整树三角形 | 叶片三角形 | 适用的对照 |
| --- | ---: | ---: | --- |
| Tree Small 02 | 2,062,487 | 1,939,380 | 与仓库约 11.8 万三角形的同一棵树对比 |
| Island Tree 01 | 1,599,403 | 1,060,032 | 不同枝杈和树皮的阔叶树，测近景覆盖与细层流送 |

两份 glTF 将 RGB JPEG 接在叶片基色上。Poly Haven 另行提供叶片透明度图。按源三角形面积加权，各采样 20 万个叶表面点，用官方 2K 透明度图的 0.5 阈值测试，Tree Small 02 约 4.12%、Island Tree 01 约 14.81% 的采样点落在透明区。当前 GLB 复现 glTF 绑定的覆盖；树冠的真实孔隙仍值得单独处理。另一个已核验的林下候选 [Fern 02](https://polyhaven.com/a/fern_02) 的 glTF 含四丛、共 6,232 个三角形，单独提供的遮罩对叶齿轮廓影响更大。[原始树清单](https://api.polyhaven.com/files/tree_small_02) · [蕨类清单](https://api.polyhaven.com/files/fern_02)
