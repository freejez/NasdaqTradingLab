from test_neural import *
from src.ml.neural_v11 import *
def test_tasks():
 for task in TASKS:
  z=torch.zeros(2,33,requires_grad=True);task_loss(z,torch.ones(2,15),torch.zeros(2,6,dtype=torch.long),torch.zeros(15),torch.ones(15),task).backward();assert torch.isfinite(z.grad).all()

def test_split():
    t = pd.date_range(
        "2025-12-01",
        "2026-03-31",
        freq="D",
        tz="UTC"
    ).as_unit("ms").asi8

    r = pd.DataFrame({
        "available_ms": t,
        "label_end_ms": t + 600000
    })

    parts = split4(r, "2026-03")

    assert len(parts) == 4

    for name, part in zip(
        ["training", "early_stopping", "calibration", "test"],
        parts
    ):
        assert len(part) > 0, f"Empty partition: {name}"

    for a, b in zip(parts, parts[1:]):
        assert a.label_end_ms.max() < b.available_ms.min(), (
            "Temporal overlap detected between partitions"
        )

def test_metrics():
 y=np.arange(45).reshape(3,15);m=metrics(y,y,y.mean(0),[0]);assert m.mae.iloc[0]==0 and m.r2.iloc[0]==1
