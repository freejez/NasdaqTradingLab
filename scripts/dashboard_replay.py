"""Read-only replay of the archived D.25 September drill."""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import uuid
from shadow_dashboard import liquidity, publish

source = Path("reports/receiver_v12d25_e97302e2166f4a33b6143e6aa3266da8/control.sqlite")


def replay():
    wal = Path(str(source)+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("uncheckpointed archive")
    root = Path("reports")/("dashboard_replay_v12d28_"+uuid.uuid4().hex)
    root.mkdir()
    counts = Counter()
    db = sqlite3.connect(source.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        with (root/"observations.jsonl").open("x") as log:
            for stamp,arrival,missing in db.execute("SELECT stamp,arrival,missing FROM delivery ORDER BY stamp"):
                if not 1788220800000<=stamp<=arrival<1788307200000:
                    raise ValueError("outside September 1")
                risk = liquidity(db,arrival)
                if stamp<arrival:
                    assert liquidity(db,arrival-1)[1]!=stamp
                if missing:
                    assert risk[2] is None
                counts[risk[0]]+=1
                macro=dict(at=arrival,health={"REPLAY":"TEST"},upcoming=None,alerts=[])
                publish(root,macro,risk,"NAS100.r")
                lines=(root/"NTL_dashboard.txt").read_text().splitlines()
                assert len(lines)==9 and (lines[4]=="-")==(risk[2] is None)
                log.write(json.dumps(dict(stamp=stamp,arrival=arrival,risk=risk,decision="OBSERVE_ONLY"))+"\n")
    finally:
        db.close()
    assert sum(counts.values())==1570
    tmp=root/"status.tmp"
    tmp.write_text(json.dumps(dict(source=str(source),counts=counts)))
    tmp.replace(root/"status.json")
    print(root,counts)


if __name__=="__main__":
    replay()
