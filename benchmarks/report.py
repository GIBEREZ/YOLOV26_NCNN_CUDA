"""Audit the published samples and regenerate the README chart with the standard library."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
TASKS = {
    "detect": ("Detect", "", 640),
    "segment": ("Instance seg.", "-seg", 640),
    "pose": ("Pose", "-pose", 640),
    "obb": ("Rotated boxes", "-obb", 1024),
    "classify": ("Classify", "-cls", 224),
    "semantic": ("Semantic seg.", "-sem", 1024),
    "depth": ("Depth", "-depth", 768),
}
SIZES = "nsmlx"
BACKENDS = ("cpu", "vulkan", "cuda")


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check_value(row, key, expected):
    require(math.isclose(float(row[key]), expected, abs_tol=1e-14 if key == "pt_relative_l2" else 5.1e-7, rel_tol=0),
            f"{row['model']} {key} mismatch, expected {expected}")


def audit():
    expected = {f"yolo26{s}{suffix}": (task, side) for task, (_, suffix, side) in TASKS.items() for s in SIZES}
    rows = read_csv("summary.csv")
    models = {r["model"]: r for r in rows}
    require(len(rows) == len(expected) and models.keys() == expected.keys(), "Unexpected model set")
    samples = defaultdict(list)
    for r in read_csv("samples.csv"):
        name, backend, value = r["model"], r["backend"], float(r["ms"])
        seq = samples[name, backend]
        require(name in models and backend in BACKENDS and int(r["iteration"]) == len(seq) + 1,
                f"Unexpected sample {name}/{backend}")
        require(math.isfinite(value) and value > 0, f"Invalid duration {name}/{backend}")
        seq.append(value)

    tensors = defaultdict(dict)
    for r in read_csv("pytorch.csv"):
        name, index = r["model"], int(r["output"])
        require(name in models and index not in tensors[name] and r["passed"] == "True", f"Invalid output {name}")
        rel = float(r["relative_l2"])
        require(0 <= rel < 1e-3, f"PyTorch comparison failed for {name}")
        if index == 0 and models[name]["task"] in ("detect", "segment", "pose", "obb"):
            require(0 <= float(r["max_score_error"]) < 1e-3 and
                    int(r["pytorch_objects"]) == int(r["cuda_objects"]), f"Detection mismatch for {name}")
        tensors[name][index] = rel

    for name, r in models.items():
        require((r["task"], int(r["size"])) == expected[name], f"Task or input mismatch {name}")
        require(tensors[name].keys() == ({0, 1} if r["task"] == "segment" else {0}), f"Output set {name}")
        check_value(r, "pt_relative_l2", max(tensors[name].values()))
        avg = {}
        for backend in BACKENDS:
            seq = samples[name, backend]
            require(len(seq) == int(r["repeats"]) == 20, f"Incomplete samples {name}/{backend}")
            avg[backend] = mean(seq)
            check_value(r, backend + "_ms", avg[backend])
            check_value(r, backend + "_p50_ms", median(seq))
            if backend != "cpu":
                require(0 <= float(r[backend + "_relative_l2"]) < 1e-3, f"CPU comparison failed {name}/{backend}")
        check_value(r, "vs_cpu", avg["cpu"] / avg["cuda"])
        check_value(r, "vs_vulkan", avg["vulkan"] / avg["cuda"])
        check_value(r, "cuda_fps", 1000 / avg["cuda"])
    print(f"{len(rows)} models, {sum(map(len, samples.values()))} samples, {sum(map(len, tensors.values()))} tensors OK")
    return models


def chart(models):
    wins = sum(float(r["vs_vulkan"]) > 1 for r in models.values())
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 572" role="img">',
           '<title>YOLO26 inference speedup by task and model size</title>',
           '<desc>Mean Vulkan latency divided by mean CUDA latency. Values above one favor CUDA.</desc>',
           '<rect width="1080" height="572" rx="22" fill="#10172a"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="#f5f8ff">']

    def label(x, y, value, size=18, color="#f5f8ff", weight=500, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    label(38, 52, "YOLO26", 34, "#59ead3", 750)
    label(198, 52, "CUDA vs Vulkan", 34, weight=700)
    label(39, 86, "RTX 4080 SUPER   /   FP32   /   batch 1   /   20 runs per backend", 18, "#b6c7e1")
    label(1040, 51, f"{wins} / {len(models)}", 34, "#59ead3", 750, "end")
    label(1040, 84, "lower latency on CUDA", 18, "#b6c7e1", 500, "end")
    out.append('<path d="M38 108H1042" stroke="#33425e"/>')
    label(39, 143, "TASK", 15, "#aebfe0", 700)
    label(221, 143, "INPUT", 15, "#aebfe0", 700, "middle")
    for j, size in enumerate(SIZES):
        label(351 + 154 * j, 143, size, 22, weight=700, anchor="middle")
    for i, (name, suffix, side) in enumerate(TASKS.values()):
        y = 158 + i * 51
        label(39, y + 29, name, 19, weight=600)
        label(221, y + 29, str(side), 18, "#b6c7e1", anchor="middle")
        for j, size in enumerate(SIZES):
            ratio = float(models[f"yolo26{size}{suffix}"]["vs_vulkan"])
            x = 351 + 154 * j
            color = ("#713b34" if ratio < 1 else "#233e5d" if ratio < 1.25 else
                     "#18536c" if ratio < 1.5 else "#0b666b" if ratio < 2 else "#087269")
            out.append(f'<rect x="{x-73}" y="{y}" width="146" height="44" rx="7" fill="{color}"/>')
            label(x, y + 30, f"{ratio:.2f}×", 22, "#ffdfbf" if ratio < 1 else "#ffffff", 650, "middle")
    label(39, 547, "Mean latency ratio   =   Vulkan ms / CUDA ms", 18, "#b6c7e1")
    label(1040, 547, "Above 1× favors CUDA", 18, "#59ead3", 600, "end")
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the SVG without writing files")
    svg = ROOT / "speedup.svg"
    content = chart(audit())
    if parser.parse_args().check:
        require(svg.read_text(encoding="utf-8") == content, "Stale speedup.svg")
    else:
        svg.write_text(content, encoding="utf-8", newline="\n")
