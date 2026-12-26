import json
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]

report = max(
    (ROOT / "reports").glob(
        "adaptive_2025-12-01_2026-10-01_*"
    ),
    key=lambda p: p.stat().st_mtime,
)

files = sorted((report / "dataset").glob("*.parquet"))

if not files:
    raise RuntimeError("No dataset partitions found")

output = report / "audit"
output.mkdir(exist_ok=True)

schemas = {
    p.name: {
        name: str(dtype)
        for name, dtype in pl.read_parquet_schema(p).items()
    }
    for p in files
}

reference = schemas[files[0].name]

schema_differences = {
    name: schema
    for name, schema in schemas.items()
    if schema != reference
}

(output / "schema.json").write_text(
    json.dumps(reference, indent=2),
    encoding="utf-8",
)

(output / "schema_differences.json").write_text(
    json.dumps(schema_differences, indent=2),
    encoding="utf-8",
)

statistics = []
daily = []

for path in files:
    df = pl.read_parquet(path)

    daily.append({
        "date": path.stem,
        "rows": df.height,
        "columns": df.width,
        "unique_signals": df.select(
            pl.struct(["available_ms", "side"]).n_unique()
        ).item(),
        "invalid_entry_time": df.filter(
            pl.col("entry_ms") < pl.col("available_ms")
        ).height,
        "invalid_exit_time": df.filter(
            pl.col("exit_ms") < pl.col("entry_ms")
        ).height,
    })

    for name, dtype in df.schema.items():
        col = df[name]

        row = {
            "date": path.stem,
            "column": name,
            "dtype": str(dtype),
            "rows": df.height,
            "nulls": col.null_count(),
            "nan": 0,
            "infinite": 0,
        }

        if dtype.is_float():
            row["nan"] = int(col.is_nan().sum())
            row["infinite"] = int(col.is_infinite().sum())

        statistics.append(row)

    print(path.stem, df.height, "rows", flush=True)

daily_df = pl.DataFrame(daily)
stats_df = pl.DataFrame(statistics)

daily_df.write_csv(output / "daily_audit.csv")

coverage = (
    stats_df
    .group_by("column", "dtype")
    .agg(
        pl.col("rows").sum(),
        pl.col("nulls").sum(),
        pl.col("nan").sum(),
        pl.col("infinite").sum(),
    )
    .with_columns(
        (
            100 * (
                1 - (
                    pl.col("nulls")
                    + pl.col("nan")
                    + pl.col("infinite")
                ) / pl.col("rows")
            )
        ).alias("coverage_pct")
    )
    .sort("coverage_pct")
)

coverage.write_csv(output / "feature_coverage.csv")

stats_df.write_csv(output / "daily_feature_coverage.csv")

pl.read_parquet(files[0]).head(500).write_csv(
    output / "sample_rows.csv"
)

summary = {
    "partitions": len(files),
    "rows": int(daily_df["rows"].sum()),
    "unique_signals": int(daily_df["unique_signals"].sum()),
    "columns": len(reference),
    "schema_differences": len(schema_differences),
    "invalid_entry_time": int(
        daily_df["invalid_entry_time"].sum()
    ),
    "invalid_exit_time": int(
        daily_df["invalid_exit_time"].sum()
    ),
}

(output / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print(json.dumps(summary, indent=2))
print(f"Audit saved to: {output}")