"""Historical rate calibration, paired trajectories, retention and causal state controls."""
from __future__ import annotations
from time import perf_counter
import numpy as np
from optimizer import Learner,METHODS,transpose,EYE
from streams import Panel,fingerprint

GEOM = (.01,.1,1.,10.,100.)
ADAM = (.0001,.001,.01,.1,1.)


def schedule(panel: Panel, seed: int, period: int,fit: np.ndarray,steps: int,size: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed,period,1911])).choice(fit,(steps,size))


def calibrate(p: Panel,small: bool) -> tuple[dict,list]:
    steps,size=(4,3) if small else (32,64)
    orders=schedule(p,7301,0,p.cal_fit,steps,size)
    rates={}
    records=[]
    for group,candidates,methods in [
        ("geom",GEOM,("rsgd","carry","carry-bc","projected-bc")),("adam",ADAM,("block-adam",))]:
        costs=[]
        for rate in candidates:
            losses=[]
            for method in methods:
                learner=Learner(p.x.shape[1]*3,p.classes,7301,method,rate)
                for batch in orders:
                    learner.update(p.x[batch],p.y[batch])
                _,n,ce,pred=learner.score(p.x,p.y,p.cal_probe)
                assert np.isfinite(ce)
                losses.append(ce)
                records.append(dict(stream=p.name,teacher=p.teacher,group=group,method=method,rate=rate,
                                    loss=ce,probe_n=n,prediction_sha256=pred,schedule_sha256=fingerprint(p.row[orders])))
            costs.append(np.mean(losses))
        rates[group]=candidates[int(np.argmin(costs))]
    return rates,records


def fit_sequence(p: Panel,seed: int,method: str,rates: dict,small: bool,weights: dict) -> tuple[list,dict]:
    started=perf_counter()
    steps,size=(4,3) if small else (32,64)
    probes=(0,1,2,4) if small else (0,4,16,32)
    learner=Learner(p.x.shape[1]*3,p.classes,seed,method,rates["adam" if method=="block-adam" else "geom"])
    key=dict(stream=p.name,teacher=p.teacher,seed=seed,method=method)
    records=[]
    gains=[]
    starts=[]
    ends=[]
    endpoint={}
    max_ortho=0.
    reset_first=[]
    for index,(period,fit,probe) in enumerate(p.tasks):
        learner.boundary()
        orders=schedule(p,seed,period,fit,steps,size)
        order_hash=fingerprint(p.row[orders])
        accuracy=[]
        for step in range(steps+1):
            if step:
                batch=orders[step-1]
                learner.update(p.x[batch],p.y[batch])
                orth=float(np.max(np.abs(transpose(learner.w)@learner.w-EYE)))
                max_ortho=max(max_ortho,orth)
            if step in probes:
                correct,n,loss,dig=learner.score(p.x,p.y,probe)
                accuracy.append(correct/n)
                records.append(dict(**key,period=period,kind="current",step=step,correct=correct,n=n,
                                    loss=loss,prediction_sha256=dig,schedule_sha256=order_hash))
        endpoint[period]=accuracy[-1]
        if index:
            gains.append(.5*(accuracy[1]+accuracy[2])-accuracy[0])
            starts.append(accuracy[0]); ends.append(accuracy[-1])
        else:
            reset_first=[r["prediction_sha256"] for r in records]
    retention=[]
    for period,fit,probe in p.tasks[:-1]:
        correct,n,loss,dig=learner.score(p.x,p.y,probe)
        retention.append(correct/n-endpoint[period])
        records.append(dict(**key,period=period,kind="retention",step=steps,correct=correct,n=n,
                            loss=loss,prediction_sha256=dig,schedule_sha256=""))
    assert len(gains)==len(p.tasks)-1 and all(np.isfinite(retention))
    if method!="block-adam":
        assert max_ortho<1e-8 and np.all(np.linalg.det(learner.w)>0)
    assert learner.max_violation<1e-8
    name=f"{p.name}__{p.teacher}__{seed}__{method}"
    weights[name+"__block"]=learner.w
    weights[name+"__head"]=learner.head
    out=dict(**key,gain=float(np.mean(gains)),start=float(np.mean(starts)),end=float(np.mean(ends)),
             retention=float(np.mean(retention)),active=learner.active,updates=learner.tick,
             max_violation=learner.max_violation,cumulative_violation=learner.cumulative_violation,max_ortho=max_ortho,
             seconds=perf_counter()-started,first_fingerprints="|".join(reset_first))
    return records,out
