import argparse
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ('M1','M5','M15','M30','H1','H4','D1')


def days(start, end):
    while start < end:
        yield start
        start += timedelta(days=1)


def bounds(day):
    start = datetime.combine(day, datetime.min.time(), timezone.utc)
    return start, start + timedelta(days=1)


def safe(value):
    return re.sub(r'[^a-zA-Z0-9._-]', '_', value)


def fetch(mt5, symbol, kind, day):
    start, end = bounds(day)
    for attempt in range(3):
        if kind == 'ticks':
            rows = mt5.copy_ticks_range(symbol, start, end, mt5.COPY_TICKS_ALL)
        else:
            rows = mt5.copy_rates_range(symbol, getattr(mt5, 'TIMEFRAME_'+kind), start, end)
        if rows is not None:
            key, scale = ('time_msc',1000) if kind == 'ticks' else ('time',1)
            rows = rows[(rows[key] >= int(start.timestamp()*scale)) & (rows[key] < int(end.timestamp()*scale))]
            return rows
        error = mt5.last_error()
        time.sleep(2**attempt)
    raise RuntimeError(str(error))


def save(rows, kind, path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    key = 'time_msc' if kind == 'ticks' else 'time'
    ordered = bool(np.all(rows[key][1:] >= rows[key][:-1]))
    if not ordered:
        rows = rows[np.argsort(rows[key], kind='stable')]
    quality = {'count': len(rows), 'originally_ordered': ordered}
    if len(rows):
        quality.update(first=int(rows[key][0]), last=int(rows[key][-1]), max_gap=int(np.max(np.diff(rows[key]))) if len(rows)>1 else None)
    if kind == 'ticks':
        quality['invalid_quotes'] = int(np.sum(~(np.isfinite(rows['bid']) & np.isfinite(rows['ask']) & (rows['bid']>0) & (rows['ask']>=rows['bid']))))
    table = pa.table({name: pa.array(rows[name].copy()) for name in rows.dtype.names})
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    pq.write_table(table, temp, compression='zstd')
    temp.replace(path)
    return quality


def main():
    p = argparse.ArgumentParser(description='Read-only MT5 historical collector; end date exclusive, UTC.')
    p.add_argument('--symbol', required=True)
    p.add_argument('--start', type=date.fromisoformat)
    p.add_argument('--end', type=date.fromisoformat, default=datetime.now(timezone.utc).date())
    p.add_argument('--incremental', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--ticks-only', action='store_true')
    p.add_argument('--terminal')
    p.add_argument('--expected-account', choices=['demo','live'], required=True)
    args = p.parse_args()
    if args.end > datetime.now(timezone.utc).date(): p.error('Only completed UTC days are supported')
    if not args.start and not args.incremental: p.error('--start or --incremental required')
    import MetaTrader5 as mt5
    if not (mt5.initialize(args.terminal) if args.terminal else mt5.initialize()):
        raise RuntimeError(mt5.last_error())
    failures = 0
    try:
        account = mt5.account_info()
        if account is None: raise RuntimeError(mt5.last_error())
        mode = {0:'demo',2:'live'}.get(account.trade_mode,'other')
        if mode != args.expected_account: raise RuntimeError(f'Expected {args.expected_account}, connected to {mode}')
        if not mt5.symbol_select(args.symbol, True): raise RuntimeError(mt5.last_error())
        base = ROOT/'data'/'raw'/mode/safe(account.server)/safe(args.symbol)
        base.mkdir(parents=True, exist_ok=True)
        manifest = base/'manifest.jsonl'
        start = args.start
        if start is None:
            if not manifest.exists(): p.error('First run requires --start')
            entries = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
            start = min(date.fromisoformat(e['date']) for e in entries)
        if start >= args.end: p.error('start must precede end')
        for day in days(start,args.end):
            for kind in ('ticks',) if args.ticks_only else ('ticks',*FRAMES):
                path = base/kind/f'year={day.year}'/f'month={day.month:02}'/f'day={day.day:02}.parquet'
                if path.exists() and not args.force: continue
                entry = {'date':day.isoformat(),'kind':kind,'timestamp':datetime.now(timezone.utc).isoformat()}
                try:
                    current = mt5.account_info()
                    if current is None or current.login != account.login or current.server != account.server:
                        raise RuntimeError('Account changed during collection')
                    rows = fetch(mt5,args.symbol,kind,day)
                    if len(rows):
                        entry.update(save(rows,kind,path), status='saved')
                    else:
                        entry.update(status='empty',count=0)
                except Exception as exc:
                    failures += 1
                    entry.update(status='error',error=str(exc))
                with manifest.open('a',encoding='utf-8') as f: f.write(json.dumps(entry)+'\n')
                print(day,kind,entry['status'],entry.get('count',entry.get('error','')),flush=True)
    finally:
        mt5.shutdown()
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
