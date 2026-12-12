"""Run the C++ benchmark in separate processes to isolate GPU allocations across models."""
import argparse
from pathlib import Path
import subprocess
import sys

from download import MODELS, ROOT

HEADER = ("model,task,size,repeats,cpu_ms,vulkan_ms,cuda_ms,cuda_fps,vs_vulkan,vs_cpu,"
          "cuda_max_abs,cuda_relative_l2,vulkan_max_abs,vulkan_relative_l2")


def benchmark(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    errors = []
    with (directory / "timings.csv").open("x", encoding="utf-8") as csv:
        print(HEADER, file=csv, flush=True)
        for name in args.models or MODELS:
            command = [args.exe.resolve(), name, args.image.resolve(), "bench", str(args.repeats), directory]
            with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True)
            if result.returncode or not result.stdout.startswith(name + ","):
                print("FAILED", name, result.returncode, flush=True)
                errors.append(name)
                continue
            print(result.stdout.strip(), file=csv, flush=True)
            print(result.stdout.strip(), flush=True)
    if errors:
        sys.exit(f"Failed models: {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=ROOT / "build/Release/CUDA_YOLOV26.exe")
    parser.add_argument("--image", type=Path, default=ROOT / "weights/bus.jpg")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("models", nargs="*")
    benchmark(parser.parse_args())
