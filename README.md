# YOLOV26_NCNN_CUDA

**English** | [简体中文](README.zh.md)

[![ncnn CUDA](https://img.shields.io/badge/ncnn-CUDA-blue.svg?style=for-the-badge)](https://github.com/GIBEREZ/ncnn-cuda)

Run [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) on NVIDIA GPUs with **C++17** and [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda).
The same two calls run **35 models across seven tasks**, including detection, segmentation and pose estimation.

使用 C++17 和 ncnn-cuda 在 NVIDIA GPU 上运行 YOLO26。7 类任务、35 个模型共用同一套推理接口。

---

## Quick Start

[main.cpp](main.cpp) loads YOLO26n once and runs it on `bus.jpg`. The default `Runner` tries CUDA first. If CUDA is unavailable or inference fails, it retries on CPU and keeps using CPU for later images. Reuse the same `Runner` for more images.

```cpp
#include "yolo26.h"

int main()
{
    yolo26::Runner model("weights/yolo26n_ncnn_model");
    model.predict("weights/bus.jpg", "runs/yolo26n");
}
```

Place your image and standard Ultralytics NCNN export under `weights/` as shown below. The repository does not include these files.

```text
weights/
├── bus.jpg
└── yolo26n_ncnn_model/
    ├── model.ncnn.param
    ├── model.ncnn.bin
    └── metadata.yaml
```

Use a square RGB **FP32** export with batch size 1 and no embedded NMS. The loader reads `task`, `imgsz` and `names` in the block format emitted by the Ultralytics NCNN exporter. An existing `info.txt` takes precedence over `metadata.yaml`.

The second argument to `predict` is an output prefix. The example creates `runs/` and writes class IDs, labels, scores and box coordinates in original image pixels to `runs/yolo26n.tsv`.

---

## Build

On Windows x64, use Visual Studio 2026 Developer PowerShell with CMake 4.3, Ninja, the CUDA Toolkit and cuDNN. Keep both repositories in the same parent directory. Skip the dependency build if the ncnn-cuda static Release library is already available.

```powershell
git clone --recursive https://github.com/GIBEREZ/ncnn-cuda.git
git clone https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA.git
cd YOLOV26_NCNN_CUDA
cmake -S ../ncnn-cuda -B ../ncnn-cuda/cmake-build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_SHARED_LIB=OFF -DNCNN_CUDA=ON -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON
cmake --build ../ncnn-cuda/cmake-build-release --target ncnn --parallel 4
```

Build and run the example from the project root after placing the files in `weights/`.

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --parallel 4
.\build\Release\CUDA_YOLOV26.exe
Get-Content runs/yolo26n.tsv
```

For a different ncnn-cuda location, set `NCNN_DIR` to the source tree and `NCNN_BUILD` to its build directory. For an installed SDK, set `ncnn_DIR` to its CMake package directory and `STB_INCLUDE_DIR` to the directory containing `stb_image.h` and `stb_image_write.h`.

### Use the C++ library

Add this project with `add_subdirectory(YOLOV26_NCNN_CUDA)` and link `target_link_libraries(my_app PRIVATE yolo26)`. Only the library is included in a parent build. See [yolo26.h](yolo26.h) for the API.

The default `Backend::Auto` selects CUDA or CPU. To require a specific backend, pass `yolo26::Backend::CPU` or `yolo26::Backend::CUDA` as the second constructor argument. Explicit CUDA mode reports errors without switching to CPU. A build of ncnn without CUDA runs the example on CPU.

For raw outputs, call `Runner::run` with a preprocessed RGB `ncnn::Mat`. Vulkan is used only by the optional comparison tests.

---

## Model and Workload Coverage

Replace the model directory in [main.cpp](main.cpp) to change tasks. Each family supports **n, s, m, l and x**.

| Task | Example model | Input | Output |
| --- | --- | ---: | --- |
| Detection | `yolo26n` | 640 × 640 | Boxes and class scores |
| Instance segmentation | `yolo26n-seg` | 640 × 640 | Boxes and a PNG mask per instance |
| Pose estimation | `yolo26n-pose` | 640 × 640 | Boxes and 17 keypoints |
| Oriented detection | `yolo26n-obb` | 1024 × 1024 | Rotated boxes with angles in radians |
| Classification | `yolo26n-cls` | 224 × 224 | Top five classes |
| Semantic segmentation | `yolo26n-sem` | 1024 × 1024 | Class map |
| Depth estimation | `yolo26n-depth` | 768 × 768 | Depth map |

### YOLO26 benchmark

The table shows mean inference latency for the five YOLO26 object detectors at 640 × 640. All three backends used FP32 with a batch size of 1. TF32 was disabled on CUDA.

| Model | CPU (ms) | Vulkan (ms) | CUDA (ms) |
| --- | ---: | ---: | ---: |
| YOLO26n | 30.119 | 4.347 | 1.935 |
| YOLO26s | 78.587 | 6.032 | 2.940 |
| YOLO26m | 220.462 | 9.532 | 5.109 |
| YOLO26l | 269.330 | 18.059 | 6.484 |
| YOLO26x | 492.898 | 26.502 | 10.361 |

We tested ncnn-cuda [`32675d75`](https://github.com/GIBEREZ/ncnn-cuda/commit/32675d75875230ff642f438f6535e8984d30d81e) in a Windows x64 Release build. The CPU used six threads on an AMD Ryzen 5 7500F. CUDA and Vulkan ran on the same NVIDIA GeForce RTX 4080 SUPER, matched by device UUID.

Each backend ran one warm-up followed by 20 timed runs per model on `bus.jpg`. GPU timings include input upload and output readback. All timings exclude model loading, preprocessing, postprocessing and file output.

The means include all 20 samples. Slower Vulkan runs raised the means for YOLO26l and YOLO26x. Their Vulkan medians were 11.525 ms and 17.398 ms, respectively.

[Benchmark instructions](test/README.md) · [Earlier 35-model benchmark](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA/blob/8227cdc93e3726d52558cbd571d1b034fd808e98/RESULTS.md)

---

## Tests

The default build produces the library and example. For three-backend tests, build ncnn-cuda with both `NCNN_CUDA=ON` and `NCNN_VULKAN=ON`. See [test/](test/README.md) for single-model inference, tensor dumps, CPU reference checks and the full benchmark.

## Acknowledgments

Thanks to [Ultralytics](https://github.com/ultralytics/ultralytics), [ncnn](https://github.com/Tencent/ncnn) and [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda). See the [Ultralytics license](https://www.ultralytics.com/license) for model terms.
