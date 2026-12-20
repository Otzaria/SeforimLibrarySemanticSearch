import sys, onnxruntime as ort
src, dst = sys.argv[1], sys.argv[2]
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.optimized_model_filepath = dst
so.add_session_config_entry("session.x64quantprecision", sys.argv[3] if len(sys.argv) > 3 else "0")
ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
print(ort.__version__, "ok", dst)
