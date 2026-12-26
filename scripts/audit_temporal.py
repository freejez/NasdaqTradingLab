import argparse
from pathlib import Path
import numpy as np, polars as pl
p=argparse.ArgumentParser();p.add_argument('--source',type=Path);a=p.parse_args();root=a.source or max(Path('reports').glob('temporal_*'),key=lambda x:x.stat().st_mtime)
rows=[]
for d in sorted(root.glob('????-??-??')):
 f=d/'targets.parquet'
 if not f.exists():continue
 x=pl.read_parquet(f);t=np.load(d/'times.npy',mmap_mode='r');c=np.load(d/'channels.npy',mmap_mode='r');s=np.load(d/'segments.npy',mmap_mode='r');bad=0
 for i in range(1,7):
  k=f'b{i}_';bad+=x.filter((pl.col(k+'exit_ms')<pl.col('entry_ms'))|(pl.col(k+'exit_ms')>pl.col('label_end_ms'))|(~pl.col(k+'pnl').is_finite())|(~pl.col(k+'reason').is_in(['tp','sl','timeout']))).height
 rows.append(dict(date=d.name,rows=x.height,bad_barriers=bad,bad_times=x.filter((pl.col('entry_ms')<pl.col('available_ms')+200)|(pl.col('label_end_ms')!=pl.col('entry_ms')+600000)).height,duplicates=x.height-x.select('available_ms','side').unique().height,ordered=bool(np.all(np.diff(t)>0)),shape_ok=len(t)==len(s)==len(c) and c.shape[1]==12,missing=int(np.isnan(c).sum())))
pl.DataFrame(rows).write_csv(root/'neural_audit.csv');print(root/'neural_audit.csv')
