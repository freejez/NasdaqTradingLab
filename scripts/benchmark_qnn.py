import time
import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn

MODEL = "models/hardware_test/hardware_test.onnx"

WARMUP = 50
ITERATIONS = 1000

ort.register_execution_provider_library(
    qnn.get_ep_name(),
    qnn.get_library_path()
)

rng = np.random.default_rng(42)

x = rng.standard_normal(
    (1, 128)
).astype(np.float32)

expected = np.maximum(x, 0)

for device in ort.get_ep_devices():

    device_type = str(device.device.type)

    print("\n" + "=" * 60)
    print("Device:", device_type)
    print("Provider:", device.ep_name)

    try:
        options = ort.SessionOptions()

        options.intra_op_num_threads = 1

        provider_options = {}

        if device.ep_name == "QNNExecutionProvider":

            options.add_session_config_entry(
                "session.disable_cpu_ep_fallback",
                "1"
            )

            if "NPU" in device_type:
                provider_options["backend_path"] = (
                    qnn.get_qnn_htp_path()
                )

            elif "GPU" in device_type:
                provider_options["backend_path"] = (
                    qnn.get_qnn_gpu_path()
                )

        options.add_provider_for_devices(
            [device],
            provider_options
        )

        start = time.perf_counter()

        session = ort.InferenceSession(
            MODEL,
            sess_options=options
        )

        print(
            "Session creation:",
            round(time.perf_counter() - start, 3),
            "s"
        )

        for _ in range(WARMUP):
            session.run(None, {"input": x})

        timings = []

        for _ in range(ITERATIONS):

            start = time.perf_counter_ns()

            output = session.run(
                None,
                {"input": x}
            )[0]

            elapsed = time.perf_counter_ns() - start

            timings.append(elapsed / 1_000_000)

        timings = np.asarray(timings)

        error = np.max(
            np.abs(output - expected)
        )

        expected_fp16 = np.maximum(
          x.astype(np.float16),
          np.float16(0)
        ).astype(np.float32)

        print(
          "Max FP16 error:",
          np.max(np.abs(output - expected_fp16))
        )

        print(
          "FP16 validation:",
          np.allclose(
            output,
            expected_fp16,
            atol=1e-5
          )
        )

        print(
          "FP32 relaxed validation:",
          np.allclose(
            output,
            expected,
            atol=1e-3,
            rtol=1e-3
          )
        )

        print("Providers:", session.get_providers())
        print("P50:", round(np.percentile(timings, 50), 4), "ms")
        print("P95:", round(np.percentile(timings, 95), 4), "ms")
        print("P99:", round(np.percentile(timings, 99), 4), "ms")
        print("Mean:", round(np.mean(timings), 4), "ms")
        print("Max error:", error)

        print(
            "Numerical validation:",
            np.allclose(output, expected, atol=1e-5)
        )

    except Exception as exc:

        print("FAILED:", type(exc).__name__)
        print(str(exc))