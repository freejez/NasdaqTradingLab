from pathlib import Path

import onnx
from onnx import helper, TensorProto

path = Path("models/hardware_test")
path.mkdir(parents=True, exist_ok=True)

x = helper.make_tensor_value_info(
    "input", TensorProto.FLOAT, [1, 128]
)

y = helper.make_tensor_value_info(
    "output", TensorProto.FLOAT, [1, 128]
)

node = helper.make_node(
    "Relu",
    inputs=["input"],
    outputs=["output"]
)

graph = helper.make_graph(
    [node],
    "HardwareTest",
    [x],
    [y]
)

model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 13)],
    ir_version=9
)

onnx.checker.check_model(model)

destination = path / "hardware_test.onnx"

onnx.save(model, destination)

print("Model saved:", destination)