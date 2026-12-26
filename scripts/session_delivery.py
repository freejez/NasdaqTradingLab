"""D.23 delivery drill. No external feed. Packet times are simulated."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liquidity_session as session
from liquidity_session import BEGIN,END,START,li,pl,d,v,diag,save,uuid,st,lc,dr,pd


class Ordered:
    def __init__(self,begin):
        self.next=begin+1000
        self.last=begin
        self.waiting={}
        self.peak=0
        self.held=0

    def push(self,arrival,cut,packet):
        if arrival<self.last or cut>arrival or cut%1000 or cut<self.next:
            raise ValueError("late, invalid or released packet")
        if arrival-self.next>3000:
            raise TimeoutError("missing second")
        if cut in self.waiting:
            if self.waiting[cut]!=packet:
                raise ValueError("conflicting duplicate")
            return []
        self.last=arrival
        if cut!=self.next:
            self.held+=1
        self.waiting[cut]=packet
        out=[]
        while self.next in self.waiting:
            out.append((self.next,self.waiting.pop(self.next)))
            self.next+=1000
        self.peak=max(self.peak,len(self.waiting))
        return out


def main():
    out=d.R/("delivery_v12d23_"+uuid.uuid4().hex)
    out.mkdir()
    print(out,flush=True)
    path=diag.build.path_for("2026-09-01")
    cfg=dr.configuration()
    if v.sha(path)!=cfg["days"]["2026-09-01"]:
        raise ValueError("input")
    d.atomic(out/"config.json",dict(settings=cfg,script=v.sha(Path(__file__)),delay=3000,period=1800000))
    q=pl.scan_parquet(path).select(st.COLS).filter(pl.col("time_msc")<END).collect()
    raw=lc.extract(st.Stream(li.load()),q,START,4096)
    pub=dr.Publisher(out/"delivery.sqlite",v.sha(out/"config.json"))
    for t,p in dr.packets(q,START,BEGIN):
        pub.step(t,p,raw.get(t))
    arrivals=sorted((t+(3000 if (t-BEGIN)%1800000==0 else 0),t,p) for t,p in dr.packets(q,BEGIN,END))
    buffer=Ordered(BEGIN)
    rows=[]
    for arrival,cut,packet in arrivals:
        for t,p in buffer.push(arrival,cut,packet):
            pub.step(t,p,raw.get(t))
            if t!=arrival:
                rows.append(dict(cut=t,release=arrival,delay=arrival-t,ticks=len(p)))
    if buffer.next!=END+1000 or buffer.waiting:
        raise ValueError("unfinished queue")
    pub.commit()
    session.verify(pub)
    pub.db.close()
    save(out,"delayed.csv",pd.DataFrame(rows))
    d.atomic(out/"complete.json",dict(held=buffer.held,peak=buffer.peak,late_release=len(rows),beats=len(arrivals)))


if __name__=="__main__":
    main()
