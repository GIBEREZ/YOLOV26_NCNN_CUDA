"""Download the 35 official YOLO26 checkpoints from the Ultralytics assets v8.4.0 release."""
import concurrent.futures
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
TASKS = {"": 640, "-seg": 640, "-pose": 640, "-obb": 1024, "-cls": 224, "-sem": 1024, "-depth": 768}
MODELS = {f"yolo26{size}{task}": resolution for size in "nsmlx" for task, resolution in TASKS.items()}
CHECKSUMS = {file: digest for digest, file in
             (line.split() for line in (ROOT / "weights.sha256").read_text("ascii").splitlines())}


def fetch(url, path):
    subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "--connect-timeout", "20", "--max-time", "480",
                    "--proto", "=https", url, "-o", str(path)], check=True)


def check_digest(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum failed for {path}")
    return digest


def check_weight(path, filename):
    return check_digest(path, CHECKSUMS[filename])


def sample_image():
    revision = "9e763e85f24b9c8cdacef86aae5e5f6ce72199d7"
    expected = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"
    dst = WEIGHTS / "bus.jpg"
    path = dst if dst.is_file() else dst.with_suffix(".jpg.part")
    if path != dst:
        fetch(f"https://raw.githubusercontent.com/ultralytics/ultralytics/{revision}/ultralytics/assets/bus.jpg", path)
    check_digest(path, expected)
    if path != dst:
        path.replace(dst)


def download(name):
    if name not in MODELS:
        raise ValueError(name)
    dst = WEIGHTS / f"{name}.pt"
    path = dst if dst.is_file() else dst.with_suffix(".pt.part")
    if path != dst:
        fetch(f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{dst.name}", path)
    digest = check_weight(path, dst.name)
    if path != dst:
        path.replace(dst)
    print(name, dst.stat().st_size, digest, flush=True)


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    sample_image()
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(download, name) for name in (sys.argv[1:] or MODELS)]
        for job in concurrent.futures.as_completed(jobs):
            job.result()
