"""Store large float32 initializers as float16 and cast them back to float32 in the graph (weight-only fp16:
the model file halves, every computation stays float32). usage: fp16_weights.py <in.onnx> <out.onnx>"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
new_inits, casts, n_conv = [], [], 0
for init in g.initializer:
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 4096:
        arr = numpy_helper.to_array(init)
        h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        new_inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        n_conv += 1
    else:
        new_inits.append(init)
del g.initializer[:]
g.initializer.extend(new_inits)
nodes = list(g.node)
del g.node[:]
g.node.extend(casts + nodes)
onnx.save(m, dst)
print("converted", n_conv, "initializers")
