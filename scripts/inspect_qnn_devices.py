import onnxruntime as ort
import onnxruntime_qnn as qnn

ort.register_execution_provider_library(
    qnn.get_ep_name(),
    qnn.get_library_path()
)

print("ONNX Runtime:", ort.__version__)
print("QNN:", qnn.__version__)

for index, ep in enumerate(ort.get_ep_devices()):

    print(f"\n===== DEVICE {index} =====")

    for name in [
        "ep_name",
        "ep_vendor",
        "ep_metadata",
        "ep_options",
    ]:
        print(f"{name}: {getattr(ep, name, None)}")

    device = ep.device

    for name in [
        "type",
        "vendor",
        "vendor_id",
        "device_id",
        "metadata",
    ]:
        print(f"{name}: {getattr(device, name, None)}")