"""Retrospective bridge check only. No prospective archive writes."""
from calendar_liquidity import schedule
import macro_monitor as mon
import macro_archive as m
from datetime import datetime, timezone
from pathlib import Path
import uuid
import json

if __name__ == "__main__":
    frame = schedule()
    root = Path("reports") / ("macro_bridge_v12d27_" + uuid.uuid4().hex)
    root.mkdir()
    for row in frame.itertuples():
        event = dict(scheduled_ms=row.cluster_ms, title=row.codes)
        mon.export(dict(at=row.cluster_ms-60000, health={"RETROSPECTIVE":"TEST"},
                        upcoming=event, alerts=[]), root)
        lines = (root/"NTL_macro.txt").read_text(encoding="utf8").splitlines()
        utc = datetime.fromtimestamp(row.cluster_ms/1000, timezone.utc)
        assert len(lines)==5 and lines[3].startswith(f"{utc:%Y-%m-%d %H:%M} UTC ")
        assert int(lines[1]) == row.cluster_ms//1000-60
    report = dict(rows=len(frame), first_ms=int(frame.cluster_ms.min()),
                  last_ms=int(frame.cluster_ms.max()), retrospective=True,
                  health=mon.tick(m.DB, root/"health.sqlite", m.now_ms())["health"])
    temp = root/"status.tmp"
    temp.write_text(json.dumps(report), encoding="utf8")
    temp.replace(root/"status.json")
    print(root,report)
