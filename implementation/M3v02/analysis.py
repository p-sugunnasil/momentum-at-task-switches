"""Paired contrasts with switches nested within optimizer seeds and teacher worlds."""
from collections import defaultdict
import numpy as np

from forks import POLICIES
from panels import REGIMES3

CONTRASTS = (("reset","carry"),("projected","carry"),("zero-old-age","carry"),("reset","zero-old-age"))


def metrics(r: dict) -> dict:
    a={k:r[k+"_correct"]/r[k+"_n"] for k in ("cur0","cur4","cur16","cur32","old0","old32")}
    return dict(early=50*(a["cur4"]+a["cur16"]), current32=100*a["cur32"],
                old32=100*a["old32"], old_change=100*(a["old32"]-a["old0"]))


def inference(rows: list[dict], full: bool) -> tuple[list, list, dict]:
    cases=defaultdict(dict)
    for r in rows:
        key=(r["stream"], r["teacher"], r["seed"], r["period"])
        assert r["policy"] not in cases[key]
        cases[key][r["policy"]]=r
    switches, aggregated=[],defaultdict(lambda:defaultdict(list))
    for (stream,teacher,seed,period), forks in cases.items():
        assert set(forks)==set(POLICIES)
        for f in ("checkpoint","weights","batches","cur0_pred","old0_pred"):
            assert len({r[f] for r in forks.values()})==1
        value={k:metrics(r) for k,r in forks.items()}
        for metric in value["carry"]:
            for treatment,control in CONTRASTS:
                effect=value[treatment][metric]-value[control][metric]
                contrast=treatment+"__"+control
                switches.append(dict(stream=stream,teacher=teacher,seed=seed,period=period,
                                     contrast=contrast,metric=metric,effect_pp=effect))
                aggregated[stream,contrast,metric][teacher,seed].append(effect)
            total=value["reset"][metric]-value["carry"][metric]
            diff=(value["reset"][metric]-value["zero-old-age"][metric])+(value["zero-old-age"][metric]-value["carry"][metric])
            assert abs(total-diff)<1.e-10
    rng=np.random.default_rng(18813)
    indices={}; summary=[]
    for (stream,contrast,metric), by_seed in sorted(aggregated.items()):
        units=defaultdict(list)
        for (teacher,seed), episodes in sorted(by_seed.items()):
            units[teacher if stream in REGIMES3 else seed].append(np.mean(episodes))
        expected=(8 if stream in REGIMES3 else 12) if full else (2 if stream in REGIMES3 else 1)
        assert len(units)==expected
        k="n"+str(expected)
        if k not in indices:
            indices[k]=rng.integers(expected,size=(20_000,expected))
        vals=np.asarray([np.mean(v) for _,v in sorted(units.items())])
        alpha=.05/3 if stream not in REGIMES3 and contrast=="reset__carry" and metric=="early" else .05
        lo,hi=np.quantile(vals[indices[k]].mean(axis=1),[alpha/2,1-alpha/2])
        summary.append(dict(stream=stream,contrast=contrast,metric=metric,units=expected,
                            interval_level=1-alpha,mean_pp=float(vals.mean()),lo_pp=float(lo),hi_pp=float(hi)))
    return switches,summary,indices

