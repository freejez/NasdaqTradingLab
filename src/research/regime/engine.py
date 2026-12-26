import numpy as np
import polars as pl


def features(ticks, gap_seconds=30, *, include_candles=True):
    # Each row represents a completed UTC second; never use future quotes.
    t=ticks.sort('time_msc', maintain_order=True).filter((pl.col('bid')>0)&(pl.col('ask')>=pl.col('bid')))
    t=t.with_columns((pl.col('time_msc')//1000).alias('second'), ((pl.col('bid')+pl.col('ask'))/2).alias('mid'), (pl.col('ask')-pl.col('bid')).alias('spread'))
    t=t.with_columns((pl.col('mid').diff()>0).fill_null(False).cast(pl.Int64).alias('up'),(pl.col('mid').diff()<0).fill_null(False).cast(pl.Int64).alias('down'))
    a=t.group_by('second',maintain_order=True).agg(pl.col('mid').last(),pl.col('mid').first().alias('open'),pl.col('mid').max().alias('high'),pl.col('mid').min().alias('low'),pl.col('spread').last(),pl.len().alias('ticks'),pl.col('up').sum(),pl.col('down').sum(),pl.col('time_msc').last().alias('quote_ms'),pl.col('time_msc').first().alias('first_quote_ms'))
    if a.is_empty(): return a
    a=a.with_columns(((pl.col('first_quote_ms')-pl.col('quote_ms').shift(1)).fill_null(0)>gap_seconds*1000).cast(pl.Int64).cum_sum().alias('segment'))
    out=[]
    for g in a.partition_by('segment',maintain_order=True):
        grid=pl.DataFrame({'second':np.arange(g['second'][0],g['second'][-1]+1,dtype=np.int64)})
        g=grid.join(g,on='second',how='left').with_columns(pl.col('mid','spread','quote_ms','segment').forward_fill(),pl.col('ticks','up','down').fill_null(0))
        g=g.with_columns(pl.when(pl.col('second')==pl.col('second').min()).then(0).otherwise(pl.col('up')).alias('up'),pl.when(pl.col('second')==pl.col('second').min()).then(0).otherwise(pl.col('down')).alias('down'))
        g=g.with_columns(pl.col('open','high','low').fill_null(pl.col('mid')),pl.col('mid').diff().alias('r'))
        g=g.with_columns(pl.col('r').abs().alias('abs_r'),(pl.col('r')**2).alias('r2'),(pl.col('second')+1).mul(1000).alias('available_ms'))
        expr=[]
        for w in [1,5,10,30,60]:
            expr.append(((pl.col('mid')-pl.col('mid').shift(w))/w).alias(f'velocity_{w}'))
        for w in [30,60,300,900]: expr.append(pl.col('r2').rolling_sum(w).sqrt().alias(f'rv_{w}'))
        for w in [60,300,900]: expr.append(((pl.col('mid')-pl.col('mid').shift(w)).abs()/pl.col('abs_r').rolling_sum(w).replace(0,None)).alias(f'efficiency_{w}'))
        for w in [1,5,10,30,60]:
            u=pl.col('up').rolling_sum(w); d=pl.col('down').rolling_sum(w)
            expr.extend([(pl.col('ticks').rolling_sum(w)/w).alias(f'tick_frequency_{w}'),((u-d)/(u+d).replace(0,None)).alias(f'imbalance_{w}')])
        g=g.with_columns(expr)
        expr=[]
        for w in [1,5,10,30]: expr.append(((pl.col(f'velocity_{w}')-pl.col(f'velocity_{w}').shift(w))/w).alias(f'acceleration_{w}'))
        for w in [5,10,30,60]:
            sigma=pl.col('r').shift(w).rolling_std(900).replace(0,None)
            expr.append((pl.col(f'velocity_{w}')*np.sqrt(w)/sigma).alias(f'brownian_{w}'))
            lo=pl.col('mid').rolling_min(w); hi=pl.col('mid').rolling_max(w)
            expr.append(((pl.col('mid')-lo)/(hi-lo).replace(0,None)).alias(f'recovery_{w}'))
        g=g.with_columns(*expr, (pl.col('rv_60')/pl.col('rv_900').replace(0,None)*np.sqrt(15)).alias('volatility_ratio'))
        shock=(pl.col('velocity_60').abs()>=1.25).fill_null(False)
        g=g.with_columns((shock & ~shock.shift(1).fill_null(False)).cast(pl.Int64).alias('shock_start'))
        g=g.with_columns([pl.col('shock_start').rolling_sum(w).alias(f'shock_frequency_{w}') for w in [300,900,1800,3600]])
        g=g.with_columns((pl.col('spread')/(pl.col('rv_60')/np.sqrt(60)).replace(0,None)).alias('spread_ratio'))
        g=g.with_columns(pl.when(pl.col('volatility_ratio').is_null()).then(pl.lit('UNKNOWN')).when(pl.col('volatility_ratio')>=2).then(pl.lit('EXTREME')).when(pl.col('volatility_ratio')>=1.3).then(pl.lit('HIGH')).when(pl.col('volatility_ratio')<0.7).then(pl.lit('LOW')).otherwise(pl.lit('NORMAL')).alias('volatility_regime'),pl.when(pl.col('efficiency_300').is_null()).then(pl.lit('UNKNOWN')).when(pl.col('efficiency_300')>=0.35).then(pl.lit('TRENDING')).otherwise(pl.lit('RANGING')).alias('structure'),pl.when(pl.col('velocity_60').is_null()).then(pl.lit('UNKNOWN')).when(pl.col('velocity_60')>0.1).then(pl.lit('BULLISH')).when(pl.col('velocity_60')< -0.1).then(pl.lit('BEARISH')).otherwise(pl.lit('NEUTRAL')).alias('direction'))
        if not include_candles:
            out.append(g.filter(pl.col('ticks')>0))
            continue
        # Completed, aligned candles only; join on availability, not opening time.
        for w in [5,10,30,60,300,900]:
            c=g.with_columns((pl.col('second')//w*w+w).alias('close_second')).group_by('close_second').agg(pl.col('open').first(),pl.col('high').max(),pl.col('low').min(),pl.col('mid').last().alias('close'),pl.len().alias('count')).sort('close_second').filter(pl.col('count')==w)
            c=c.with_columns(((pl.col('close')-pl.col('open')).abs()/(pl.col('high')-pl.col('low')).replace(0,None)).alias(f'body_ratio_{w}'))
            cols=[f'body_ratio_{w}']
            if w>=60:
                c=c.with_columns(pl.max_horizontal(pl.col('high')-pl.col('low'),(pl.col('high')-pl.col('close').shift(1)).abs(),(pl.col('low')-pl.col('close').shift(1)).abs()).alias('tr'))
                c=c.with_columns(pl.col('tr').rolling_mean(14).alias(f'atr_{w}'),*[pl.col('close').ewm_mean(span=n,adjust=False,min_samples=n).alias(f'ema_{w}_{n}') for n in [20,50,200]])
                cols.append(f'atr_{w}')
                for n in [20,50,200]:
                    name=f'ema_{w}_{n}'; c=c.with_columns(pl.col(name).diff().alias(name+'_slope'),(pl.col('close')-pl.col(name)).alias(name+'_distance')); cols.extend([name,name+'_slope',name+'_distance'])
            g=g.with_columns((pl.col('second')+1).alias('close_second')).join_asof(c.select('close_second',*cols),on='close_second',strategy='backward').drop('close_second')
        out.append(g.filter(pl.col('ticks')>0))
    return pl.concat(out)

