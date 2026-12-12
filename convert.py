"""Export original NCNN files and prepare alternative GPU parameters sharing the same weights."""
import gc
import os
import sys
import traceback

from download import MODELS, ROOT, WEIGHTS, check_weight
from prepare import prepare

os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("OMP_NUM_THREADS", "4")

from ultralytics import YOLO
from ultralytics.utils import YAML


def convert(name):
    resolution = MODELS[name]
    weight = WEIGHTS / f"{name}.pt"
    directory = WEIGHTS / f"{name}_ncnn_model"
    files = ("metadata.yaml", "model.ncnn.param", "model.ncnn.bin")
    if not all((directory / f).is_file() and (directory / f).stat().st_size for f in files):
        check_weight(weight, weight.name)
        YOLO(str(weight)).export(format="ncnn", imgsz=resolution, device="cpu", batch=1)
    metadata = YAML.load(directory / "metadata.yaml")
    if metadata["imgsz"] != [resolution] * 2 or metadata["batch"] != 1 or metadata.get("end2end"):
        raise ValueError(f"Unexpected metadata in {directory}")
    labels = metadata["names"]
    with (directory / "info.txt").open("w", encoding="utf-8") as f:
        print(metadata["task"], resolution, len(labels), file=f)
        for i in range(len(labels)):
            print(labels[i], file=f)
    prepare(directory)
    print("READY", name, metadata["task"], resolution, flush=True)


if __name__ == "__main__":
    failed = []
    for name in sys.argv[1:] or MODELS:
        try:
            convert(name)
        except Exception:
            traceback.print_exc()
            failed.append(name)
        gc.collect()
    if failed:
        sys.exit(f"Failed: {failed}")
