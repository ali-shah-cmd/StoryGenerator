import onnx, numpy as np
from onnx import TensorProto

total = 0
for f in [r"D:\StoryGenerator\models\tts\graph_a.onnx",
          r"D:\StoryGenerator\models\tts\graph_b.onnx"]:
    m = onnx.load(f, load_external_data=False)   # shapes only, no .data needed
    n, by_dtype = 0, {}
    for t in m.graph.initializer:
        c = int(np.prod(t.dims)) if len(t.dims) else 1
        name = TensorProto.DataType.Name(t.data_type)
        by_dtype[name] = by_dtype.get(name, 0) + c
        if name in ("FLOAT", "FLOAT16", "BFLOAT16", "DOUBLE"):   # weights only
            n += c
    print(f"{f}\n  weights: {n:,}   all: {by_dtype}")
    total += n
print(f"TOTAL weights: {total:,} ({total/1e6:.2f}M)")