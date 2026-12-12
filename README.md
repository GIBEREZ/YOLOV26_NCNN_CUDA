<div align="center">

# YOLOV26_NCNN_CUDA

**用 C++17 运行 Ultralytics YOLO26，实测同一块显卡上的 CUDA 和 Vulkan 推理速度**

[![YOLO26](https://img.shields.io/badge/YOLO26-35%20models-675DF5)](https://docs.ultralytics.com/models/yolo26/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C)](CMakeLists.txt)
[![ncnn](https://img.shields.io/badge/ncnn-CUDA%20%2B%20Vulkan-18866B)](https://github.com/GIBEREZ/ncnn-cuda)
[![Platform](https://img.shields.io/badge/Windows-x64-0078D4)](#build)
[![Benchmark](https://img.shields.io/badge/Benchmark-FP32%20%C2%B7%20batch%201-36445F)](RESULTS.md)

[快速开始](#build) · [模型与输出](#models) · [性能实测](#bench) · [完整报告](RESULTS.md) · [测试数据](benchmarks/summary.csv)

</div>

从官方 `.pt` 权重导出 NCNN 模型，在 C++ 里完成图像预处理、推理和后处理。支持 **7 项任务 × 5 个规格**，可切换 CPU、Vulkan 和 CUDA，也可用同一份输入一次跑完三个后端。

[![RTX 4080 SUPER 上 35 个模型的 Vulkan 平均耗时除以 CUDA 平均耗时，33 项超过 1，n 和 s 分类模型低于 1](benchmarks/speedup.svg)](RESULTS.md)

图中数值为 **Vulkan 平均耗时 ÷ CUDA 平均耗时**。大于 1 表示 CUDA 更快。本轮比较中，CUDA 在 33 个模型上领先 Vulkan，`yolo26n-cls` 和 `yolo26s-cls` 两项落后。三轮补测中，前者仍全部落后，后者有两轮领先。[查看逐轮数据](benchmarks/repeats.csv)

<a id="build"></a>

## 🚀 快速开始

以下命令在 Windows x64 的 **Visual Studio 2026 Developer PowerShell** 中运行。先准备 Git、CMake 4.3、Ninja、Python 3.12、CUDA Toolkit 13.3 和 cuDNN。确认 `nvcc`、`ninja` 和 `curl.exe` 在 PATH 中，驱动可使用 CUDA 和 Vulkan，CMake 能找到 `cudnn.lib`。

### 1. 构建 ncnn-cuda 和 C++ 程序

将两个仓库放在同一父目录。示例固定了测试所用的 [ncnn-cuda 版本](https://github.com/GIBEREZ/ncnn-cuda/commit/ba820bfb07cf27b110932db6539076f1ee286c04)。已有对应静态库时，可从配置本项目的 `cmake -S .` 开始。

```powershell
git clone https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA.git
git clone https://github.com/GIBEREZ/ncnn-cuda.git
git -C ncnn-cuda checkout --detach ba820bfb07cf27b110932db6539076f1ee286c04
git -C ncnn-cuda submodule update --init --recursive
Set-Location YOLOV26_NCNN_CUDA

cmake -S ..\ncnn-cuda -B ..\ncnn-cuda\cmake-build-release -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DNCNN_SHARED_LIB=OFF -DNCNN_CUDA=ON `
  -DNCNN_VULKAN=ON -DNCNN_BUILD_TESTS=ON -DNCNN_OPENMP=ON
cmake --build ..\ncnn-cuda\cmake-build-release --target ncnn --parallel 4

cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --parallel 4
```

默认查找 `../ncnn-cuda/cmake-build-release` 下的静态库。自定义目录可在配置本项目时加上 `-DNCNN_DIR=源码目录` 和 `-DNCNN_BUILD=构建目录`。运行程序时请把工作目录设为本项目根目录。

### 2. 导出并运行 YOLO26n

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py download.py yolo26n
& $py convert.py yolo26n

$exe = '.\build\Release\CUDA_YOLOV26.exe'
& $exe yolo26n weights/bus.jpg cuda 1 runs/demo
Get-Content runs/demo/yolo26n.tsv
```

[download.py](download.py) 下载官方示例图和权重，并校验 SHA-256。[convert.py](convert.py) 在 `weights/yolo26n_ncnn_model/` 下生成原始模型、GPU 参数和类别信息。完成导出后，C++ 推理无需 Python。示例图上得到 1 辆公交车和 4 名行人，前两条结果如下。

| 类别 | 置信度 | 左上角 (x, y) | 右下角 (x, y) |
| --- | ---: | ---: | ---: |
| bus | 0.9035 | (10.0, 230.6) | (801.2, 747.8) |
| person | 0.8555 | (47.1, 397.7) | (237.5, 861.3) |

### 3. 验证输出并测速

```powershell
& $py verify.py yolo26n
& $py benchmark.py --output runs/bench-n yolo26n
```

省略模型名可依次处理全部 35 个模型。每轮测速请使用新目录，防止覆盖已有计时表。

```powershell
& $py download.py
& $py convert.py
& $py verify.py
& $py benchmark.py --repeats 20 --output runs/all-01
```

<a id="models"></a>

## 🧩 模型与输出

将示例中的 `n` 替换为 `s`、`m`、`l` 或 `x` 即可切换规格。[权重清单](weights.sha256) 对应 [Ultralytics Assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 的 35 份权重，范围不含 YOLOE、其他数据集的变体和仅提供 YAML 的架构。

| 任务 | 模型示例 | 输入 | C++ 输出 |
| --- | --- | ---: | --- |
| 目标检测 | `yolo26n` | 640² | 类别、分数和原图 xyxy 坐标 |
| 实例分割 | `yolo26n-seg` | 640² | 检测框和逐实例二值 PNG |
| 姿态估计 | `yolo26n-pose` | 640² | 每人 17 组关键点坐标和置信度 |
| 旋转目标检测 | `yolo26n-obb` | 1024² | 中心、宽高和旋转角（弧度） |
| 图像分类 | `yolo26n-cls` | 224² | Top-5 类别和概率 |
| 语义分割 | `yolo26n-sem` | 1024² | 原图尺寸的类别 ID 灰度 PNG 和各类像素数 |
| 深度估计 | `yolo26n-depth` | 768² | FP32 深度图、可视化 PNG 和数值范围 |

```powershell
& $exe yolo26s-seg weights/bus.jpg cuda 1 runs/seg
& $exe yolo26m-pose weights/bus.jpg vulkan 1 runs/pose
& $exe yolo26n-cls weights/bus.jpg cpu 1 runs/cls
& $exe yolo26x weights/bus.jpg bench 20 runs/compare
```

参数依次为 `模型名 图片路径 模式 次数 输出目录`。默认执行 `yolo26n` 的 CUDA 推理。`bench` 用指定次数比较三后端，`dump` 额外保存 CUDA 输入和输出 FP32 张量，其他模式执行一次。同一目录内同名预测结果会更新。

<details>
<summary><strong>预处理、GPU 计算图与后处理</strong></summary>

- [main.cpp](main.cpp) 读取 RGB 图并将像素除以 255。分类使用中心裁剪，深度估计直接缩放，其他任务保持宽高比并填充 114。NCNN 的缩放插值和 PIL、OpenCV 可能略有差异。
- [prepare.py](prepare.py) 为两个 GPU 后端生成同一份 `gpu.param`，保留 CPU 原图，三者共用 `model.ncnn.bin`。将匹配的 MatMul → Softmax → MatMul 子图改为 Permute 和 SDPA。Q 已缩放，SDPA 使用 1.0。张量减法展开为乘以负一后相加。
- [decode.h](decode.h) 处理 NCNN 导出的一对多预测头，置信度阈值为 0.25，按类执行 IoU 阈值为 0.7 的 NMS，最多保留 300 项。OBB 使用概率 IoU 和 Fast NMS。实例分割由原型和系数恢复掩码，语义分割去除填充后还原到原图，深度图按 align_corners 还原。

</details>

<a id="bench"></a>

## 📊 目标检测实测

**RTX 4080 SUPER · Ryzen 5 7500F（6 线程）· 640 × 640 · FP32 · batch 1**

每个后端预热 1 次，正式测量 20 次。耗时单位为 ms，P50 为中位数，FPS 按 `1000 / CUDA 平均耗时` 换算。

| 模型 ↓ | CPU 均值 | Vulkan 均值 | CUDA 均值 | CUDA P50 | CUDA FPS | 相对 Vulkan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [yolo26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) | 31.13 | 5.27 | **5.002** | 4.632 | 199.9 | 1.05× |
| [yolo26s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) | 82.25 | 6.65 | **5.004** | 4.444 | 199.9 | 1.33× |
| [yolo26m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt) | 194.60 | 9.71 | **6.980** | 6.827 | 143.3 | 1.39× |
| [yolo26l](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt) | 234.42 | 11.91 | **8.983** | 8.830 | 111.3 | 1.33× |
| [yolo26x](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt) | 406.53 | 32.27 | **12.568** | 12.396 | 79.6 | 2.57× |

计时覆盖创建 Extractor、输入上传、网络执行、同步和主机回读，不含加载模型、图像预处理、解码预测、NMS 或写盘。GPU 通过 UUID 配对，程序检查各层后端支持标志。`yolo26x` 的 Vulkan 均值为 32.27 ms，P50 为 18.27 ms，建议结合[逐次耗时](benchmarks/samples.csv)判断波动。

**正确性**　35 个模型均通过 NCNN CPU 与 GPU 的样例对比。用相同 C++ 输入对照 PyTorch，40 个原始输出张量全部通过，最大相对 L2 误差为 `4.19e-6`。单图检查不能推断数据集 mAP、mIoU 或深度精度。

[全部 35 个模型的结果](RESULTS.md) · [逐张量验证](benchmarks/pytorch.csv) · [用 Python 复核数据](benchmarks/report.py)

## 🤝 项目来源

本项目由 [GIBEREZ](https://github.com/GIBEREZ) 维护。感谢 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)、[Tencent/ncnn](https://github.com/Tencent/ncnn)、[ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda) 和 [PNNX](https://github.com/pnnx/pnnx)。仓库仅包含推理与转换代码、校验清单和测试数据。使用或分发模型前，请查看 [Ultralytics 许可条款](https://www.ultralytics.com/license)及各依赖的许可证。
