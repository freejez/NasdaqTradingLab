"""D.24 instrument availability and in-order quote delivery, offline only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import session_delivery as delivery
from session_delivery import dr,st,li,pl,d,v,diag,save,uuid,lc,pd
from liquidity_durable import START,DAY,json,time,np,T

PLAN=Path("docs/plans/V1.2D.24_AVAILABILITY.md")
DAYS=["2026-09-04","2026-09-07"]
NOTICE="https://www.nasdaqtrader.com/TraderNews.aspx?id=ETS2026-47"


class Receiver(delivery.Ordered):
    """Emit explicit missing markers after the deadline, even without arrivals."""
    def __init__(self,begin):
        super().__init__(begin)
        self.rejected=0

    def expire(self,now):
        if now<self.last:
            raise ValueError("clock reversal")
        self.last=now
        rows=[]
        while now-self.next>3000:
            rows.append((self.next,None))
            self.next+=1000
            while self.next in self.waiting:
                rows.append((self.next,self.waiting.pop(self.next)))
                self.next+=1000
        return rows

    def receive(self,now,t,packet):
        rows=self.expire(now)
        if t<self.next:
            self.rejected+=1
            return rows
        return rows+self.push(now,t,packet)


def availability(previous,rebuild,t,packet,closures=()):
    for a,b,symbol,source in closures:
        if symbol=="NAS100.r" and source and a<t<=b:
            return "closed",0
    if packet is None:
        return "missing",0
    if not packet:
        if previous is None:
            return ("silent" if rebuild==0 else "waiting"),rebuild
        return ("silent",0) if t-previous>30000 else ("empty",rebuild)
    first=packet[0][0]
    if rebuild==0 or (previous is not None and first-previous>30000):
        rebuild=first+st.SPAN
    if rebuild and t<rebuild:
        return "rebuilding",rebuild
    return "ready",None


class Guard(dr.Publisher):
    def __init__(self,path,key,model=None):
        super().__init__(path,key,model)
        if not hasattr(self.c,"rebuild"):
            self.c.rebuild=None
        self.raw=[]
        self.transitions=[]
        self.suppressed=[]
        self.state=None

    def allow(self,t,p):
        if p is None:
            return None
        self.raw.append((t,p))
        if self.state!="ready":
            self.suppressed.append((t,self.state))
            return None
        return p

    def feature(self,cut,packet):
        return self.allow(cut,super().feature(cut,packet))

    def timed(self,t,packet,raw=None,closures=()):
        if self.c.packet and t<=self.c.packet[0]:
            raise ValueError("already released")
        previous=self.c.quote
        status,self.c.rebuild=availability(previous,self.c.rebuild,t,packet,closures)
        if status in ("silent","missing","closed"):
            for path in self.paths:
                path["bad"]=True
            if self.stream and status!="silent":
                self.stream=st.Stream(self.stream.model)
        changed=status!="empty" and status!=self.state
        if changed:
            self.transitions.append((t,status,self.c.rebuild))
            self.state=status
        if status in ("missing","closed"):
            packet=[]
        result=self.step(t,packet,self.allow(t,raw))
        if changed and self.cursor<t:
            self.commit()
        return result


def ordered(q,start,stop):
    receiver=Receiver(start)
    # Source is a fixture. Delivery order is independent of historical signal time.
    packets=sorted((t+(3000 if (t-start)%1800000==0 else 0),t,p)
                   for t,p in dr.packets(q,start,stop))
    for arrival,t,packet in packets:
        yield from receiver.receive(arrival,t,packet)
    if receiver.waiting or receiver.next!=stop+1000:
        raise ValueError("unfinished delivery")


def run_day(out,day,model,key,incremental):
    start=d.stamp(day)
    if day not in DAYS:
        raise ValueError(day)
    path=diag.build.path_for(day)
    q=pl.read_parquet(path,columns=st.COLS)
    mode="ticks" if incremental else "day"
    name=mode+day
    pub=Guard(out/(name+".sqlite"),key+name,model if incremental else None)
    if incremental:
        ranges=([(15*60+38,16*60+8)] if day==DAYS[0] else [(100,138),(1198,1440)])
    else:
        ranges=[(0,1440)]
    raw=lc.extract(st.Stream(model),q,start,4096) if not incremental else {}
    windows=[]
    for left,right in ranges:
        begin=start+left*60000
        stop=min(start+right*60000,start+DAY-1000)
        if incremental:
            # Prime only earlier ticks. Separate windows have independent journals.
            if windows:
                pub.commit()
                pub.db.close()
                pub=Guard(out/(name+"_tail.sqlite"),key+name+"tail",model)
            prefix=q.filter(pl.col("time_msc")<begin)
            pub.stream.candidates(prefix,begin)
            pub.stream.tail=prefix.filter(pl.col("time_msc")>=begin-st.SPAN)
            pub.stream.cut=begin
            pub.stream.last=int(prefix["time_msc"][-1])
            pub.c.quote=pub.stream.last
        before=len(pub.raw)
        for t,packet in ordered(q,begin,stop):
            pub.timed(t,packet,raw.get(t))
        pub.commit()
        windows.append((begin,stop,pub.raw[before:],pub.transitions[:],pub.suppressed[:],
            pub.db.execute("SELECT COUNT(*) FROM signals WHERE forecast IS NOT NULL").fetchone()[0]))
    pub.db.close()
    ref=pl.read_parquet(lc.SOURCE/"scores_4096.parquet")
    records=[]
    for begin,stop,observed,changes,held,published in windows:
        expected=ref.filter((pl.col("signal")>begin)&(pl.col("signal")<=stop)).select("signal","raw").rows()
        if observed!=expected:
            raise ValueError((name,len(observed),len(expected),next(((a,b) for a,b in zip(observed,expected) if a!=b),None)))
        if len(observed)!=published+len(held):
            raise ValueError("unaccounted signals")
        if held:
            save(out,name+str(begin)+"_held.csv",pd.DataFrame(held,columns=["cut","state"]))
        records.append(dict(day=day,mode=mode,begin=begin,stop=stop,seconds=(stop-begin)//1000,
            candidates=len(observed),held=len(held),published=published))
        save(out,name+str(begin)+".csv",pd.DataFrame(changes,columns=["cut","state","ready_ms"]))
        print(records[-1],flush=True)
    return records


def main():
    out=d.R/("availability_v12d24_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    cfg=dr.configuration()
    for day in DAYS:
        if v.sha(diag.build.path_for(day))!=cfg["days"][day]:
            raise ValueError(day)
    d.atomic(out/"config.json",dict(settings=cfg,days=DAYS,plan=v.sha(PLAN),script=v.sha(Path(__file__)),
        holiday=NOTICE,confirmed_cfd_closures=[],warmup=st.SPAN,delivery_limit=3000))
    key=v.sha(out/"config.json")
    model=li.load()
    start=time.monotonic()
    rows=[]
    for incremental in [False,True]:
        for day in DAYS:
            rows+=run_day(out,day,model,key,incremental)
    save(out,"summary.csv",pd.DataFrame(rows))
    import session_monitor as monitor
    gaps=monitor.silences({day:cfg["days"][day] for day in DAYS})
    schedule=li.study.schedule()
    events=pd.concat([schedule[schedule.cluster_ms.between(d.stamp(day),d.stamp(day)+DAY-1)] for day in DAYS])
    gaps["near_event"]=monitor.near_event(gaps.last_ms.to_numpy(),events.cluster_ms.to_numpy())
    save(out,"context.csv",gaps)
    save(out,"events.csv",events)
    d.atomic(out/"complete.json",dict(seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
