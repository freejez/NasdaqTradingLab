import argparse,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import polars as pl
from src.ml.engine import RAW,aggregate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path); p.add_argument('--output',type=Path,default=ROOT/'data/ml_v1'); p.add_argument('--limit',type=int); a=p.parse_args()
    source=a.source or max((ROOT/'reports').glob('adaptive_2025-12-01_2026-10-01_*'),key=lambda x:x.stat().st_mtime)
    files=sorted((source/'dataset').glob('*.parquet')); files=files[:a.limit] if a.limit else files
    if not files: raise RuntimeError('No partitions')
    a.output.mkdir(parents=True,exist_ok=True)
    if list(a.output.glob('*.parquet')): raise RuntimeError('Output already contains partitions; use a new --output')
    stats=[]
    import pandas as pd
    for f in files:
        if not '2025-12-01'<=f.stem<'2026-10-01': raise ValueError('Reserved date')
        d=pd.DataFrame(pl.read_parquet(f,columns=RAW).to_dict(as_series=False)); out=aggregate(d)
        pl.DataFrame(out.astype(object).where(out.notna(),None).to_dict('list'),infer_schema_length=None).write_parquet(a.output/f.name,compression='zstd'); stats.append(dict(date=f.stem,raw=len(d),unique=len(out))); print(stats[-1],flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(source=str(source),partitions=stats),indent=2))
if __name__=='__main__': main()
