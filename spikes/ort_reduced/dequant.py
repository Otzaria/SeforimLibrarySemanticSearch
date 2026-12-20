# int8 MatMulNBits graph -> fp32 MatMul graph with the same weights dequantized (proxy for the fp32 package's op set).
import sys, numpy as np, onnx
from onnx import numpy_helper, helper
m = onnx.load(sys.argv[1])
inits = {t.name: t for t in m.graph.initializer}
new_nodes, drop = [], set()
for n in m.graph.node:
    if n.op_type != 'MatMulNBits':
        new_nodes.append(n); continue
    at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    K, N, bits, bs = at['K'], at['N'], at['bits'], at['block_size']
    assert bits == 8 and len(n.input) in (3, 4)
    B = numpy_helper.to_array(inits[n.input[1]]).astype(np.float32)  # [N, nblk, bs]
    nblk = B.shape[1]
    sc = numpy_helper.to_array(inits[n.input[2]]).reshape(N, nblk, 1).astype(np.float32)
    zp = (numpy_helper.to_array(inits[n.input[3]]).reshape(N, nblk, 1).astype(np.float32)
          if len(n.input) == 4 and n.input[3] else np.full((N, nblk, 1), 128, np.float32))
    W = ((B - zp) * sc).reshape(N, nblk * bs)[:, :K].T.copy()  # [K, N]
    wname = n.input[1] + '_dq'
    m.graph.initializer.append(numpy_helper.from_array(W, wname))
    drop.update(n.input[1:])
    new_nodes.append(helper.make_node('MatMul', [n.input[0], wname], list(n.output), name=n.name + '_dq'))
del m.graph.node[:]; m.graph.node.extend(new_nodes)
keep = [t for t in m.graph.initializer if t.name not in drop]
del m.graph.initializer[:]; m.graph.initializer.extend(keep)
onnx.save(m, sys.argv[2], save_as_external_data=False)
print('saved', sys.argv[2])
