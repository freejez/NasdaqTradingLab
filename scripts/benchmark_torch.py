import time
import platform
import torch
from torch import nn

BATCH_SIZE = 256
ITERATIONS = 100

print("PyTorch:", torch.__version__)
print("Architecture:", platform.machine())

for threads in [1, 2, 4, 6, 8, 10]:

    torch.set_num_threads(threads)
    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Conv1d(12, 32, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.Conv1d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 15)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    loss_fn = nn.MSELoss()

    x = torch.randn(BATCH_SIZE, 12, 120)
    y = torch.randn(BATCH_SIZE, 15)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = loss_fn(prediction, y)
        loss.backward()
        optimizer.step()

    # Warm-up
    for _ in range(10):
        train_step()

    start = time.perf_counter()

    for _ in range(ITERATIONS):
        train_step()

    elapsed = time.perf_counter() - start

    samples_per_second = (
        BATCH_SIZE * ITERATIONS / elapsed
    )

    print(
        f"Threads={threads:2d} | "
        f"Duration={elapsed:8.3f}s | "
        f"Batch={elapsed / ITERATIONS * 1000:8.2f}ms | "
        f"Samples/s={samples_per_second:10.2f}"
    )