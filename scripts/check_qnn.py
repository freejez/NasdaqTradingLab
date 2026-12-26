import os
import onnxruntime as ort
import onnxruntime_qnn as qnn

print("ONNX Runtime:", ort.__version__)
print("QNN:", qnn.__version__)

print("\nQNN libraries:")

paths = {
    "Plugin": qnn.get_library_path(),
    "CPU": qnn.get_qnn_cpu_path(),
    "GPU": qnn.get_qnn_gpu_path(),
    "HTP": qnn.get_qnn_htp_path(),
}

for name, path in paths.items():
    print(f"{name}: {path}")
    print(f"Exists: {os.path.exists(path)}")

print("\nRegistering QNN provider...")

ort.register_execution_provider_library(
    qnn.get_ep_name(),
    qnn.get_library_path()
)

print("\nAvailable providers:")
print(ort.get_available_providers())

print("\nAvailable execution devices:")

for device in ort.get_ep_devices():
    print(device)