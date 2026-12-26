from datetime import date
import polars as pl
import pytest
from scripts.clock_provenance import DATES, metadata, reconcile

DAY=date(1970,1,1)


def ticks():
    return pl.DataFrame(dict(time_msc=[10,20,60000,120001],time=[0,0,60,120],
                             bid=[10.,11.,12.,13.],ask=[11.,12.,13.,14.]))


def bars():
    return pl.DataFrame(dict(time=[0,60,180],open=[10.,12.,1.],high=[11.,12.,1.],
                             low=[10.,12.,1.],close=[11.,12.,1.],tick_volume=[2,2,1]))


def test_scope_and_bounds():
    assert len(DATES)==304 and str(DATES[0])=="2025-12-01" and str(DATES[-1])=="2026-09-30"
    assert metadata(ticks(),"ticks",DAY)["max_gap"]==60001
    with pytest.raises(ValueError):
        metadata(ticks().reverse(),"ticks",DAY)
    with pytest.raises(ValueError):
        metadata(ticks().with_columns(pl.lit(86400000).alias("time_msc")),"ticks",DAY)
    with pytest.raises(ValueError):
        metadata(bars().with_columns(pl.lit(0).alias("time")),"M1",DAY)


def test_one_sided_and_counts():
    result=reconcile(ticks(),bars())
    assert result["common"]==2
    assert result["ticks_only"]==result["bars_only"]==result["volume_mismatch"]==1
    assert result["bid_ohlc_mismatch"]==0 and result["gaps_gt30s"]==2
    assert result["examples"]["bars_only"]==[180]


def test_clock_and_price_mismatch():
    result=reconcile(ticks().with_columns(pl.lit(0).alias("time")),
                     bars().with_columns(pl.lit(33.).alias("high")))
    assert result["seconds_mismatch"]==result["bid_ohlc_mismatch"]==2


def test_five_minutes():
    frame=pl.DataFrame(dict(time=[0],open=[10.],high=[13.],low=[10.],close=[13.],tick_volume=[4]))
    result=reconcile(ticks(),frame,300)
    assert result["common"]==1 and result["bid_ohlc_mismatch"]==0
