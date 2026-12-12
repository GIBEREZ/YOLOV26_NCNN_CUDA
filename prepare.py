"""Create a GPU-compatible NCNN graph while keeping the official FP32 weights and reference graph."""
import sys
from download import MODELS, WEIGHTS


def prepare(directory):
    magic, counts, *lines = (directory / "model.ncnn.param").read_text().splitlines()
    assert magic == "7767517" and int(counts.split()[0]) == len(lines)
    graph = [line.split() for line in lines]
    result = []
    i = 0
    while i < len(graph):
        node = graph[i]
        if node[0] == "MatMul":
            # PNNX emits softmax(Q @ K) followed by V @ attention.T. Q already includes the scale.
            a, soft, b = graph[i : i + 3]
            assert a[2:4] == ["2", "1"] and not a[7:]
            assert soft[0] == "Softmax" and soft[4] == a[6] and "0=2" in soft[6:]
            assert b[0] == "MatMul" and b[5] == soft[5] and b[7:] == ["0=1"]
            result.extend([
                f"Permute key{i} 1 1 {a[5]} k{i} 0=1",
                f"Permute value{i} 1 1 {b[4]} v{i} 0=1",
                f"SDPA attn{i} 3 1 {a[4]} k{i} v{i} ctx{i} 6=1.0",
                f"Permute context{i} 1 1 ctx{i} {b[6]} 0=1",
            ])
            i += 3
            continue
        if node[0] == "BinaryOp" and node[7:] == ["0=1"]:
            # The CUDA backend supports tensor addition and scalar multiplication.
            result.append(f"BinaryOp neg{i} 1 1 {node[5]} neg{i} 0=2 1=1 2=-1.0")
            node[5], node[7] = f"neg{i}", "0=0"
        result.append(" ".join(node))
        i += 1
    blobs = sum(int(line.split()[3]) for line in result)
    (directory / "gpu.param").write_text(f"{magic}\n{len(result)} {blobs}\n" + "\n".join(result) + "\n")
    print(directory.name, len(result), blobs)


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        prepare(WEIGHTS / f"{name}_ncnn_model")
