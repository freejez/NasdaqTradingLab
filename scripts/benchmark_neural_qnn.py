import argparse
import time
import json
from pathlib import Path
from collections import Counter

import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn


parser = argparse.ArgumentParser()

parser.add_argument("--model", required=True)
parser.add_argument("--warmup", type=int, default=100)
parser.add_argument("--iterations", type=int, default=2000)

args = parser.parse_args()

model_path = Path(args.model)

output_dir = model_path.parent / "hardware_benchmark"
output_dir.mkdir(parents=True, exist_ok=True)

ort.register_execution_provider_library(
    qnn.get_ep_name(),
    qnn.get_library_path()
)

rng = np.random.default_rng(42)

print("ONNX Runtime:", ort.__version__)
print("QNN:", qnn.__version__)
print("Model:", model_path)
print("Model size:", model_path.stat().st_size)


# CPU reference

cpu_options = ort.SessionOptions()
cpu_options.intra_op_num_threads = 1

reference = ort.InferenceSession(
    str(model_path),
    sess_options=cpu_options,
    providers=["CPUExecutionProvider"]
)

inputs = {}

print("\n===== MODEL INPUTS =====")

for item in reference.get_inputs():

    shape = [
        dim if isinstance(dim, int) and dim > 0 else 1
        for dim in item.shape
    ]

    x = rng.standard_normal(shape).astype(np.float32)

    # First 12 channels: normalized market features.
    # Last 12 channels: availability masks.

    if len(shape) == 3 and shape[1] == 24:
        x[:, 12:, :] = 1.0

    if item.name == "static" and shape == [1, 2]:
        x = np.array([[1.0, 20.0]], dtype=np.float32)

    inputs[item.name] = x

    print(item.name, shape, item.type)


print("\n===== MODEL OUTPUTS =====")

for item in reference.get_outputs():
    print(item.name, item.shape, item.type)


expected = reference.run(None, inputs)

results = []

devices = sorted(
    ort.get_ep_devices(),
    key=lambda d: d.ep_name != "CPUExecutionProvider"
)

for device in devices:

    device_type = str(device.device.type)
    name = device_type.split(".")[-1]

    print("\n" + "=" * 60)
    print("Device:", name)
    print("Provider:", device.ep_name)

    result = {
        "device": name,
        "provider": device.ep_name
    }

    try:

        options = ort.SessionOptions()

        options.intra_op_num_threads = 1

        provider_options = {}

        if device.ep_name == "QNNExecutionProvider":

            options.add_session_config_entry(
                "session.disable_cpu_ep_fallback",
                "1"
            )

            if name == "NPU":
                provider_options["backend_path"] = (
                    qnn.get_qnn_htp_path()
                )

            elif name == "GPU":
                provider_options["backend_path"] = (
                    qnn.get_qnn_gpu_path()
                )

        options.add_provider_for_devices(
            [device],
            provider_options
        )

        start = time.perf_counter()

        session = ort.InferenceSession(
            str(model_path),
            sess_options=options
        )

        result["session_creation_s"] = (
            time.perf_counter() - start
        )

        for _ in range(args.warmup):
            session.run(None, inputs)

        timings = []

        for _ in range(args.iterations):

            start = time.perf_counter_ns()

            outputs = session.run(None, inputs)

            timings.append(
                (time.perf_counter_ns() - start) / 1e6
            )

        timings = np.asarray(timings)

        result.update({
            "status": "OK",
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)),
            "mean_ms": float(np.mean(timings)),
            "inferences_per_second": float(
                1000 / np.mean(timings)
            ),
            "max_error": float(max(
                np.max(np.abs(a - b))
                for a, b in zip(outputs, expected)
            )),
            "mean_error": float(np.mean([
                np.mean(np.abs(a - b))
                for a, b in zip(outputs, expected)
            ]))
        })

        # Separate profiling session to avoid
        # distorting latency measurements.

        options.enable_profiling = True

        options.profile_file_prefix = str(
            output_dir / f"profile_{name}"
        )

        profiling_session = ort.InferenceSession(
            str(model_path),
            sess_options=options
        )

        for _ in range(10):
            profiling_session.run(None, inputs)

        profile_path = profiling_session.end_profiling()

        with open(profile_path, encoding="utf-8") as f:
            events = json.load(f)

        providers = Counter(
            event.get("args", {}).get("provider")
            for event in events
            if event.get("args", {}).get("provider")
        )

        result["profile_providers"] = dict(providers)

    except Exception as exc:

        result["status"] = "FAILED"
        result["error"] = str(exc)

    results.append(result)

    print(json.dumps(result, indent=2))


destination = output_dir / "benchmark.json"

with open(destination, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nResults saved:", destination)