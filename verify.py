"""Check C++ CUDA tensors against the FP32 PyTorch export heads on identical RGB input."""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from download import MODELS, ROOT, WEIGHTS, check_weight, fetch

os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache")
os.environ["YOLO_AUTOINSTALL"] = "false"

from ultralytics import YOLO
from ultralytics.nn.modules import C2f, Detect, SPPF
from ultralytics.utils.nms import non_max_suppression

EXE = ROOT / "build/Release/CUDA_YOLOV26.exe"
BUS = WEIGHTS / "bus.jpg"
BOATS = WEIGHTS / "boats.jpg"
RUN = ROOT / "runs/verification"


def metrics(a, b):
    delta = np.subtract(a, b, dtype=np.float64)
    ratio = np.linalg.norm(delta.ravel()) / max(1.e-15, np.linalg.norm(a.ravel()))
    return float(np.max(np.abs(delta))), float(ratio)


@torch.inference_mode()
def verify(name, writer):
    side = MODELS[name]
    image = BOATS if name.endswith("-obb") else BUS
    if image == BOATS and not image.exists():
        fetch("https://ultralytics.com/images/boats.jpg", image)
    weight = WEIGHTS / f"{name}.pt"
    check_weight(weight, weight.name)
    model = YOLO(str(weight)).model.eval().float()
    head = model.model[-1]
    if isinstance(head, Detect):
        model.end2end = False
        head.dynamic = False
        head.xyxy = False
        head.shape = None
    model.fuse(verbose=False, imgsz=[side, side])
    head.export, head.format = True, "ncnn"
    for layer in model.modules():
        if isinstance(layer, SPPF):
            layer.export = True
        if isinstance(layer, C2f):
            layer.forward = layer.forward_split

    with tempfile.TemporaryDirectory(dir=RUN) as folder:
        work = Path(folder)
        subprocess.run([EXE, name, image, "dump", "1", work], check=True, cwd=ROOT)
        data = np.fromfile(work / "input.f32", np.float32).reshape(1, 3, side, side)
        result = model(torch.from_numpy(data))
        tensors = [result] if isinstance(result, torch.Tensor) else list(result)
        checks = []
        for i, tensor in enumerate(tensors):
            ref = tensor.numpy()
            actual = np.fromfile(work / f"out{i}.f32", np.float32).reshape(ref.shape)
            peak, err = metrics(ref, actual)
            checks.append(err < 1.e-3)
            row = [name, image.name, i, "x".join(map(str, ref.shape)), peak, err]
            if i == 0 and isinstance(head, Detect):
                classes = slice(4, 4 + head.nc)
                score_error = np.max(np.abs(ref[:, classes] - actual[:, classes]))
                detections = non_max_suppression(tensor.clone(), conf_thres=0.25, iou_thres=0.7,
                                                  nc=head.nc, rotated=model.task == "obb")[0]
                with (work / f"{name}.tsv").open(encoding="utf-8") as f:
                    records = list(csv.DictReader(f, delimiter="\t"))
                categories = sorted(int(r["class_id"]) for r in records)
                checks.extend([score_error < 1.e-3, categories == sorted(detections[:, 5].int().tolist())])
                row += [score_error, len(detections), len(records)]
            else:
                row += ["", "", ""]
            writer.writerow(row + [all(checks)])
            print(*row, all(checks), flush=True)
        if image == BOATS:
            (RUN / f"{name}.tsv").write_bytes((work / f"{name}.tsv").read_bytes())
        return all(checks)


if __name__ == "__main__":
    torch.set_num_threads(6)
    RUN.mkdir(parents=True, exist_ok=True)
    failed = []
    with (RUN / "pytorch.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "image", "output", "shape", "max_abs", "relative_l2", "max_score_error",
                         "pytorch_objects", "cuda_objects", "passed"])
        for name in sys.argv[1:] or MODELS:
            if not verify(name, writer):
                failed.append(name)
            f.flush()
    if failed:
        sys.exit(f"Check failed: {failed}")
