# YOLO26 tests

[Back to the example](../README.md) · [简体中文](../README.zh.md)

Run these commands from the repository root after [configuring the project](../README.md#build). The example and tests link the same `yolo26` library. The tests use `weights/` by default. To point them to another directory containing `bus.jpg` and the model folders, set `$env:YOLO26_WEIGHTS` to its absolute path.

## Test one model

```powershell
cmake --build build --config Release --target test_yolo26
$exe = '.\build\test\Release\test_yolo26.exe'
& $exe --help
& $exe yolo26n weights/bus.jpg cuda 1 runs/test
& $exe yolo26n weights/bus.jpg bench 20 runs/compare
& $exe yolo26n weights/bus.jpg dump 1 runs/dump
```

```text
test_yolo26 [model] [image] [cuda|cpu|vulkan|bench|dump] [iterations] [output_dir]
```

The positional defaults are `yolo26n`, `bus.jpg` under the weights directory, `cuda`, `20` and `runs/test`. An explicit image path is relative to the working directory unless absolute. The model name omits `_ncnn_model`.

| Mode | Behavior |
| --- | --- |
| `cuda`, `cpu`, `vulkan` | Run one prediction and save the decoded results. |
| `bench` | Check both GPU outputs against CPU and print one CSV row to standard output. Only this mode uses the iteration count. |
| `dump` | Save the CUDA input and outputs as contiguous FP32 tensors in `input.f32`, `out0.f32` and, for instance segmentation, `out1.f32`. |

Use a separate output directory for each dump to avoid overwriting tensors. The example build in the main README disables Vulkan. For three-backend tests, configure ncnn-cuda with `NCNN_CUDA=ON` and `NCNN_VULKAN=ON`, rebuild `ncnn`, then reconfigure this project. The test executable requests each backend explicitly and never retries CUDA errors on CPU.

## Benchmark all 35 models

Prepare all [model families](../README.md#model-and-workload-coverage) in all five sizes. This optional target builds the test executable and runs [benchmark.cmake](benchmark.cmake) with 20 iterations per backend.

```powershell
cmake --build build --config Release --target benchmark_yolo26
```

For a one-iteration correctness check, build `test_yolo26` first and run the driver directly.

```powershell
cmake "-DEXE=build/test/Release/test_yolo26.exe" -DREPEATS=1 -P test/benchmark.cmake
```

Each model runs in a fresh process. A timestamped directory under `runs/` contains `timings.csv`, a log per model with per-iteration latencies, and the decoded CUDA predictions. Failures are reported at the end and cause a nonzero exit code.

## Measurement

- [test_yolo26.cpp](test_yolo26.cpp) pairs the CUDA and Vulkan devices by UUID and supplies all three backends with the same FP32 input. Batch size is 1, TF32 is disabled and CPU inference uses six threads.
- Each backend runs one warmup. For both GPU backends, the warmup and final outputs must match the CPU reference shape, contain finite values and have relative L2 error below `1e-3` per tensor.
- Wall time covers `Runner::run`, including input upload and output readback. The timer excludes model loading, preprocessing, comparisons, decoding and file output.
- The CSV reports mean milliseconds per backend, CUDA FPS, Vulkan/CUDA and CPU/CUDA latency ratios, and the maximum absolute and relative L2 errors across output tensors. Use repeated measurements for performance comparisons.
