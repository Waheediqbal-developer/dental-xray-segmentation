"""Halve an ONNX model's download size by storing its weights as float16.

Each large float32 weight is stored as float16 and turned back into float32 by a
Cast node when the model loads, so the arithmetic stays float32. Only the weight
rounding changes, which keeps predictions practically identical (unlike int8).

    python -m dentalseg.compress model.onnx model-fp16w.onnx
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def fp16_weights(src: str, dst: str, min_elements: int = 1024) -> None:
    model = onnx.load(src)
    graph = model.graph
    casts, keep = [], []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32 or arr.size < min_elements:
            keep.append(init)
            continue
        half = init.name + "__fp16"
        keep.append(numpy_helper.from_array(arr.astype(np.float16), half))
        casts.append(helper.make_node("Cast", [half], [init.name], to=onnx.TensorProto.FLOAT,
                                      name=init.name + "__cast"))
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


if __name__ == "__main__":
    fp16_weights(sys.argv[1], sys.argv[2])
