# 在 render_lab 中复测

所有命令从引擎仓库根目录执行。报告、录像、关键截图与数据压缩包保存在 `captures/pbr-vegetation-audit`。资产、已烘焙分页和测试工具位于 `target/pbr-worlds`。Cargo 清理会删除该缓存。压缩包中的源码解压到 `target/pbr-worlds` 后即可重新构建测试程序。测试使用当前工作树上的引擎与配置。

世界基准依赖 `target/pbr-worlds/native-v1` 的烘焙页。若已清理此目录但仍保留 `native-input`，先构建以下测试程序，再运行 `target/release/pbr_world_cook_audit.exe` 生成分页。若原始输入也需恢复，请按下文从公开源重建。

## 当前工作区

```powershell
cargo build --offline --locked --manifest-path target/pbr-worlds/benchmark/Cargo.toml --target-dir target --release --bins
target/release/pbr_world_test_audit.exe bench
target/release/pbr_world_test_audit.exe full
target/release/pbr_world_test_audit.exe video
$env:PBR_PLANT_1080='1'
target/release/pbr_plant_audit.exe tree_small_02 tri 16 1
target/release/pbr_plant_audit.exe tree_small_02 vox 16 1
target/release/pbr_plant_audit.exe tree_small_02 auto 16 1 fly
```

植物测试命令依次接受资产、模式、方阵边长和重复编号。边长 16 表示 256 株。`raw` 渲染原始面片并生成画质参照。`empty` 渲染同机位天空。`pure` 独立烘焙 1 px 纯三角形 DAG。`pure02` 和 `pure005` 共用该纯三角形归档，阈值分别为 0.2 和 0.05 px，请先运行一次同资产的 `pure`。`even` 使用 1 px 混合 DAG。`tri`、`auto`、`vox` 是引擎对同一棵混合烘焙树提供的三种正常运行模式。可选的 `fly` 启动固定路径的三线程无呈现测试。删除当前 PowerShell 会话中的 `PBR_PLANT_1080` 环境变量即可切换至 720p。世界测试的分辨率固定为 720p。

相同参数会覆盖缓存中的同名测量。已归档的实测值可在 `captures` 的数据包内查看。单项世界材质验证还支持 `no-normal` 和 `no-rough`。

## 从公开源重建

1. 从 Poly Haven 下载官方 Namaqualand 场景包，将 `Namaqualand.blend` 和 `textures` 解包至 `target/pbr-worlds/namaqualand/source`。从 ambientCG Terrain001 下载 4K 高程 EXR 与 4K JPG 纹理压缩包，保存为 `terrain001/Terrain001_4K.exr` 和 `terrain001/Terrain001_4K-JPG.zip`。[Namaqualand 下载](https://dl.polyhaven.org/file/ph-assets/Scenes/namaqualand.zip) · [Terrain001](https://ambientcg.com/view?id=Terrain001)
2. 使用 Blender 4.3.2 依次运行下方的两个脚本。两个脚本都使用真实 Blender 场景作为输入。Python 辅助脚本依赖 NumPy、Pillow 和 requests。
3. 植物下载器从 Poly Haven 官方 API 读取每个 glTF、二进制块和贴图的 MD5 并校验。然后分离树干和叶冠并烘焙原生归档。

```powershell
$benchRoot='target/pbr-worlds'
$blendFile="$benchRoot/namaqualand/source/Namaqualand.blend"
blender -b --factory-startup --disable-autoexec $blendFile --python-exit-code 1 --python "$benchRoot/extract_native.py"
blender -b --factory-startup --disable-autoexec $blendFile --python-exit-code 1 --python "$benchRoot/extract_patch.py"
python "$benchRoot/prepare_images.py"
python "$benchRoot/prepare_patch.py"
target/release/pbr_world_cook_audit.exe
python "$benchRoot/get_plants.py"
python "$benchRoot/plant_source.py"
target/release/pbr_plant_audit.exe tree_small_02 cook
target/release/pbr_plant_audit.exe quiver_tree_01 cook
```

首次构建需要 Rust 项目本身的 Vulkan 与原生编译依赖。记录 MP4 需要引擎可找到 FFmpeg。本次实际运行的 EXE 在 `target/release` 下。replay 源码包不包含第三方资产和可执行文件。
