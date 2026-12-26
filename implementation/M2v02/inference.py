"""Paired confidence intervals conditional on stream or resampling independent teachers."""
from collections import defaultdict
import numpy as np
from optimizer import METHODS
from streams import REAL


def contrasts(rows):
    results=[]
    all_boot={}
    for stream in sorted({r["stream"] for r in rows}):
        methods=defaultdict(dict)
        for r in rows:
            if r["stream"]==stream:
                methods[r["method"]][r["teacher"],r["seed"]]=r
        for method in METHODS:
            if method=="carry-bc":
                continue
            paired=methods[method]
            reference=methods["carry-bc"]
            assert paired.keys()==reference.keys()
            for stat in ("gain","start","end","retention"):
                deltas={k:paired[k][stat]-reference[k][stat] for k in sorted(paired)}
                if stream in REAL:
                    unit=list(deltas.values())
                else:
                    unit=[np.mean([v for k,v in deltas.items() if k[0]==t]) for t in sorted({k[0] for k in deltas})]
                unit=np.asarray(unit)*100.
                coverage=.975 if stream in REAL and method=="reset-bc" and stat=="gain" else .95
                draws=np.random.default_rng(7701).choice(unit,(10000,len(unit)),replace=True).mean(axis=1)
                lo,hi=np.quantile(draws,[(1-coverage)/2,(1+coverage)/2])
                name=f"{stream}__{method}__{stat}"
                all_boot[name]=draws
                results.append(dict(stream=stream,statistic=stat,method=method,reference="carry-bc",
                                    delta_pp=unit.mean(),low_pp=lo,high_pp=hi,coverage=coverage,n_units=len(unit)))
    return results,all_boot
