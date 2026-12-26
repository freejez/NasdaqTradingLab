import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from build_economic_context import read

def audit(root):
    groups=defaultdict(dict)
    for r in read(root/'alignment.csv'):groups[int(r['cluster_ms'])][int(r['offset_s'])]=r
    offsets=sorted({o for g in groups.values() for o in g}); common=[g for g in groups.values() if all(o in g for o in offsets)]
    alignment=[{'offset_s':o,'n':len(common),'median_ratio':float(np.median([float(g[o]['post_rv'])/max(float(g[o]['pre_rv']),1e-9) for g in common])) if common else None} for o in offsets]
    pairs=defaultdict(list)
    for r in read(root/'matched.csv'):pairs[int(r['cluster_ms'])].append(r)
    days=defaultdict(list)
    for t,rs in pairs.items():days[t//86400000].append(float(rs[0]['event_rv'])-np.median([float(r['control_rv']) for r in rs]))
    rng=np.random.default_rng(42); blocks=list(days.values()); boot=[float(np.mean(np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]))) for _ in range(1000)] if blocks else []
    return {'alignment_common_events':alignment,'matched_clusters':len(pairs),'mean_difference':float(np.mean(np.concatenate(blocks))) if blocks else None,'exploratory_event_day_bootstrap_ci95':np.percentile(boot,[2.5,97.5]).tolist() if boot else None,'warning':'Reused controls across days not accounted for; not causal; no timezone selection.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--impact',type=Path,default=Path('reports/economic_impact_v121'));p.add_argument('--output',type=Path,default=Path('reports/economic_context_audit.json'));a=p.parse_args();r=audit(a.impact);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
