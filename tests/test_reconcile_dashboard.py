import json
import pytest
from scripts.reconcile_dashboard import reconcile, load_run

FRAMES = [dict(seq=i,frame_ms=i*1000,publish_us=10) for i in range(1,4)]


def trace(i,stamp,state="connected"):
    return f"EA NTL30 sample={i} state={state} frame_ms={stamp} interval_us=1000000 read_us=25"


def test_reconcile():
    result = reconcile(FRAMES, ["header",trace(1,1000),trace(2,1000),trace(3,0,"missing"),
                                trace(4,2000,"invalid_or_stale"),trace(5,3000),trace(6,4000)])
    assert result["matched"]==2 and result["unseen"]==[2000]
    assert result["repeats"]==result["missing"]==result["stale_or_invalid"]==1
    assert result["foreign"]==[4000] and result["interval_us"]["n"]==5


@pytest.mark.parametrize("lines",[[],["NTL30 sample=broken"],[trace(2,1000)],
                                  [trace(1,1000),trace(1,1000)]])
def test_bad_session(lines):
    with pytest.raises(ValueError):
        reconcile(FRAMES,lines)


def test_partial_run(tmp_path):
    (tmp_path/"complete.json").write_text('{"frames":3}')
    (tmp_path/"frames.jsonl").write_text(json.dumps(FRAMES[0]))
    with pytest.raises(ValueError):
        load_run(tmp_path)


def test_duplicate_time():
    with pytest.raises(ValueError):
        reconcile([FRAMES[0],dict(FRAMES[1],frame_ms=1000)], [trace(1,1000)])
