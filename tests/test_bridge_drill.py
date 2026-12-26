import json
import pytest
from scripts import bridge_drill as b


def test_specs_identity(tmp_path):
    for prefix,name in (("live","NAS100.r"),("demo","NAS100")):
        path=tmp_path/f"{prefix}_{name}_inspection.json"
        symbol=dict.fromkeys(b.FIELDS,1)
        symbol.update(name=name,bid=999)
        path.write_text(json.dumps(dict(symbol=symbol)))
    assert "bid" not in b.specs(tmp_path)["NAS100"]
    path.write_text(json.dumps(dict(symbol=dict(symbol,name="OTHER"))))
    with pytest.raises(ValueError):
        b.specs(tmp_path)


def test_file_pause_and_recovery(tmp_path,monkeypatch):
    clock=[10000]
    monkeypatch.setattr(b.mon.archive,"now_ms",lambda:clock[0])
    def emit():
        b.publish(tmp_path,dict(at=clock[0],upcoming=None,health={"feed":"NEVER"},alerts=[]),
                  ("offline",None,None),"NONE")
    emit()
    assert b.read(tmp_path)["status"]=="connected"
    clock[0]+=12000
    assert b.read(tmp_path)["status"]=="offline"
    emit()
    assert b.read(tmp_path)["status"]=="connected"
    (tmp_path/"NTL_dashboard.txt").write_text("truncated")
    with pytest.raises(ValueError):
        b.read(tmp_path)


def test_summary():
    assert b.stats(range(1,21))==dict(n=20,p50=10,p95=19,maximum=20)
    with pytest.raises(ValueError):
        b.drill(10)
