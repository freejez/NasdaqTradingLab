import pytest
from scripts.exception_mask import candles, compare, verify_m5, overlaps, np, pl, score, MODELS


def test_reconstruction():
    q=pl.DataFrame(dict(time_msc=[1,2,3,60000,120000,180000,240000],
                        bid=[10.,12.,9.,10.,11.,10.,11.]))
    bars=candles(q)
    assert bars.row(0)==(0,10.,12.,9.,9.,3)
    assert compare(bars,bars.slice(1))==[(0,"missing_M1")]
    assert compare(bars.slice(1),bars)==[(0,"missing_ticks")]
    ref=pl.DataFrame(dict(time=[0],open=[10.],high=[12.],low=[9.],close=[11.]))
    assert verify_m5(bars,ref)==1
    with pytest.raises(ValueError):
        verify_m5(bars.slice(1),ref)
    with pytest.raises(ValueError):
        verify_m5(bars,ref.with_columns(pl.lit(13.).alias("high")))


def test_closed_horizon():
    flags=[(100,200,"gap"),(120,180,"price")]
    assert overlaps(np.array([0,0,180,200]),np.array([99,100,199,210]),flags).tolist()==[False,True,True,False]


def test_scoring(tmp_path):
    for month in range(3,10):
        folder=tmp_path/f"2026-{month:02d}"
        folder.mkdir()
        pl.DataFrame(dict(available_ms=[0,70000,140000],label_end_ms=[60000,130000,200000],
                          label=[1.,0.,float("nan")],**{m:[.5,0.,.9] for m in MODELS})).write_parquet(folder/"predictions_60.parquet")
    stats,_=score([(60000,61000,"missing_M1")],tmp_path)
    assert stats["all"]["unknown"]==7
    assert stats["tick_review"]["n"]==14 and stats["strict"]["n"]==7
    assert stats["strict"]["brier"][MODELS[0]]==0
    assert stats["all"]["brier"][MODELS[1]]==.125
