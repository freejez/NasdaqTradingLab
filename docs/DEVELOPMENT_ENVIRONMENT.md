# DEVELOPMENT ENVIRONMENT

Windows PowerShell, .venv/Scripts/python.exe 3.13.7 ARM64, Polars 2.2.0, sklearn 1.10.0, NumPy 2.5.5. Use six threads. AGENTS.md assigns MT5, Torch and QNN to .venv-mt5, .venv-dl and .venv-npu respectively. No terminal needed for historical forecasting.

From project root in PowerShell

```powershell
.venv\Scripts\python.exe scripts/train_shocks.py
.venv\Scripts\python.exe scripts/train_shocks.py --full
.venv\Scripts\python.exe scripts/train_shocks.py --full --resume reports/shock_v12d1_<run_id>
```

Replace the placeholder with the directory printed at startup. Default runs March 60 s only.
