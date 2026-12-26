"""D.31 reconcile one demo Expert session against a completed bounded run."""
import argparse
import json
import re
from pathlib import Path
from uuid import uuid4

if __package__:
    from .bridge_drill import stats
else:
    from bridge_drill import stats

TRACE = re.compile(r"NTL30 sample=(\d+) state=(connected|missing|invalid_or_stale) frame_ms=(-?\d+) interval_us=(\d+) read_us=(\d+)")


def reconcile(frames, lines):
    ids = [row["frame_ms"] for row in frames]
    if (not 1 <= len(ids) <= 300 or ids != sorted(set(ids)) or min(ids)<=0
            or [r["seq"] for r in frames] != list(range(1,len(ids)+1))):
        raise ValueError("invalid writer journal")
    reads, intervals, seen, foreign, stale, missing = [], [], [], [], 0, 0
    for line in lines:
        if "NTL30 sample=" not in line:
            continue
        match = TRACE.search(line)
        if not match:
            raise ValueError("malformed trace")
        sample, state, stamp, interval, duration = match.groups()
        if int(sample)!=len(reads)+1 or int(sample)>300:
            raise ValueError("expected one continuous session from sample 1")
        reads.append(int(duration))
        if len(reads)>1:
            intervals.append(int(interval))
        if state=="missing":
            missing+=1
        elif state=="invalid_or_stale":
            stale+=1
        elif int(stamp) not in ids:
            foreign.append(int(stamp))
        else:
            seen.append(int(stamp))
    if not reads:
        raise ValueError("no NTL30 samples")
    return dict(frames=len(ids), samples=len(reads), matched=len(set(seen)),
                unseen=sorted(set(ids)-set(seen)), repeats=len(seen)-len(set(seen)),
                foreign=foreign, stale_or_invalid=stale, missing=missing,
                read_us=stats(reads), interval_us=stats(intervals) if intervals else None,
                publish_us=stats([r["publish_us"] for r in frames]))


def load_run(root):
    count = json.loads((root/"complete.json").read_text())["frames"]
    frames = [json.loads(line) for line in (root/"frames.jsonl").read_text().splitlines()]
    if len(frames)!=count:
        raise ValueError("incomplete journal")
    return frames


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("trace",type=Path)
    args = parser.parse_args()
    raw = args.trace.read_bytes()
    codec = "utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig"
    result = reconcile(load_run(args.run),raw.decode(codec).splitlines())
    out = args.run/("comparison_"+uuid4().hex+".json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(out)
    print(out,result)
