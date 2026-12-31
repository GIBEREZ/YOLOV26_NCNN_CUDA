# YOLOV26_NCNN_CUDA

[English](README.md) | **简体中文**

[![ncnn CUDA](https://img.shields.io/badge/ncnn-CUDA-blue.svg?style=for-the-badge)](https://github.com/GIBEREZ/ncnn-cuda)

使用 **C++17** 和 [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda) 在 NVIDIA GPU 上运行 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)。
目标检测、分割、姿态估计等 **7 类任务、35 个模型** 共用同一套推理接口。

---

## 快速上手

[main.cpp](main.cpp) 默认优先用 CUDA 运行 YOLO26n，识别 `bus.jpg` 中的目标。CUDA 不可用或推理失败时，程序会自动切换到 CPU，后续图片继续使用 CPU。处理多张图片时，复用同一个 `Runner`，逐张调用 `predict` 即可。

```cpp
#include "yolo26.h"

int main()
{
    yolo26::Runner model("weights/yolo26n_ncnn_model");
    model.predict("weights/bus.jpg", "runs/yolo26n");
}
```

请把自己的图片和 Ultralytics 导出的标准 NCNN 模型放在 `weights/` 下。仓库不包含权重和示例图片。

```text
weights/
├── bus.jpg
└── yolo26n_ncnn_model/
    ├── model.ncnn.param
    ├── model.ncnn.bin
    └── metadata.yaml
```

模型应使用正方形 RGB 输入、**FP32**、batch 1，导出时关闭内置 NMS。程序按 Ultralytics NCNN 导出的分块格式直接读取 `metadata.yaml` 中的 `task`、`imgsz` 和 `names`。如果目录中已有 `info.txt`，会优先读取它。

`predict` 的第二个参数是输出路径前缀。示例会自动创建 `runs/`，将类别编号、名称、置信度和原图像素坐标写入 `runs/yolo26n.tsv`。

---

## 构建

在 Windows x64 上安装 CMake 4.3、Ninja、CUDA Toolkit 和 cuDNN，打开 Visual Studio 2026 Developer PowerShell。两个仓库放在同一父目录下。已有 ncnn-cuda 静态 Release 库时可跳过依赖构建。

```powershell
git clone --recursive https://github.com/GIBEREZ/ncnn-cuda.git
git clone https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA.git
cd YOLOV26_NCNN_CUDA
cmake -S ../ncnn-cuda -B ../ncnn-cuda/cmake-build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_SHARED_LIB=OFF -DNCNN_CUDA=ON -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON
cmake --build ../ncnn-cuda/cmake-build-release --target ncnn --parallel 4
```

准备好 `weights/` 后，在项目根目录构建并运行示例。

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --parallel 4
.\build\Release\CUDA_YOLOV26.exe
Get-Content runs/yolo26n.tsv
```

自定义 ncnn-cuda 路径时，用 `NCNN_DIR` 指定源码目录，`NCNN_BUILD` 指定构建目录。若使用已安装的 SDK，用 `ncnn_DIR` 指定 CMake 包目录，`STB_INCLUDE_DIR` 指定包含 `stb_image.h` 和 `stb_image_write.h` 的目录。

### 接入 C++ 项目

使用 `add_subdirectory(YOLOV26_NCNN_CUDA)` 引入项目，再通过 `target_link_libraries(my_app PRIVATE yolo26)` 链接推理库。作为子项目时仅构建库，接口见 [yolo26.h](yolo26.h)。

默认使用 `Backend::Auto`。构造 `Runner` 时，第二个参数可传入 `yolo26::Backend::CPU` 或 `yolo26::Backend::CUDA` 来指定后端。显式指定 CUDA 时，失败会直接报错。使用未启用 CUDA 的 ncnn 构建时，默认示例可直接在 CPU 上运行。

需要原始输出张量时，将预处理后的 RGB `ncnn::Mat` 传给 `Runner::run`。Vulkan 仅用于可选的对比测试。

---

## 模型与任务

修改 [main.cpp](main.cpp) 中的模型目录即可切换任务。每类任务均支持 **n、s、m、l、x** 五种规格。

| 任务 | 模型示例 | 输入 | 输出 |
| --- | --- | ---: | --- |
| 目标检测 | `yolo26n` | 640 × 640 | 检测框、类别和置信度 |
| 实例分割 | `yolo26n-seg` | 640 × 640 | 检测框及每个实例的 PNG 掩码 |
| 姿态估计 | `yolo26n-pose` | 640 × 640 | 检测框和 17 个关键点 |
| 旋转框检测 | `yolo26n-obb` | 1024 × 1024 | 旋转框，角度单位为弧度 |
| 图像分类 | `yolo26n-cls` | 224 × 224 | 概率最高的 5 个类别 |
| 语义分割 | `yolo26n-sem` | 1024 × 1024 | 像素类别图 |
| 深度估计 | `yolo26n-depth` | 768 × 768 | 深度图 |

### YOLO26 性能测试

下表列出 5 个 YOLO26 目标检测模型在 640 × 640 输入下的平均推理耗时。三个后端均使用 FP32，批大小为 1。CUDA 关闭了 TF32。

| 模型 | CPU (ms) | Vulkan (ms) | CUDA (ms) |
| --- | ---: | ---: | ---: |
| YOLO26n | 30.119 | 4.347 | 1.935 |
| YOLO26s | 78.587 | 6.032 | 2.940 |
| YOLO26m | 220.462 | 9.532 | 5.109 |
| YOLO26l | 269.330 | 18.059 | 6.484 |
| YOLO26x | 492.898 | 26.502 | 10.361 |

测试使用 ncnn-cuda [`32675d75`](https://github.com/GIBEREZ/ncnn-cuda/commit/32675d75875230ff642f438f6535e8984d30d81e) 的 Windows x64 Release 构建。CPU 为 AMD Ryzen 5 7500F，使用 6 个线程。CUDA 和 Vulkan 通过设备 UUID 配对，均在同一块 NVIDIA GeForce RTX 4080 SUPER 上运行。

每个模型使用 `bus.jpg`，各后端预热 1 次、正式计时 20 次。GPU 耗时包含输入上传和输出回读。所有计时均排除模型加载、预处理、后处理和文件写入。

均值保留了全部 20 次测量。部分较慢的 Vulkan 样本拉高了 YOLO26l 和 YOLO26x 的均值，两者的 Vulkan 中位数分别为 11.525 ms 和 17.398 ms。

[测试方法](test/README.md) · [早期 35 个模型的测试报告](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA/blob/8227cdc93e3726d52558cbd571d1b034fd808e98/RESULTS.md)

---

## 测试

默认构建只生成推理库和示例。三后端测试需在构建 ncnn-cuda 时同时开启 `NCNN_CUDA=ON` 和 `NCNN_VULKAN=ON`。单模型推理、张量导出、CPU 参考校验和 35 个模型的批量测速均见 [test/](test/README.md)。

## 致谢

感谢 [Ultralytics](https://github.com/ultralytics/ultralytics)、[ncnn](https://github.com/Tencent/ncnn) 和 [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda)。模型使用条款见 [Ultralytics 许可说明](https://www.ultralytics.com/license)。
