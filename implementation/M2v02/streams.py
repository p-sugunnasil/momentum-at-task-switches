"""Acquisition identity, temporal boundaries and stationary timing surrogates."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from generators import REGIMES,location

REAL = ("uci-gas-drift","uci-beijing-air")


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@dataclass
class Panel:
    name: str
    teacher: int
    x: np.ndarray
    y: np.ndarray
    row: np.ndarray
    classes: int
    cal_fit: np.ndarray
    cal_probe: np.ndarray
    tasks: list[tuple[int,np.ndarray,np.ndarray]]
    source_sha256: str
    identity: dict


def checked(path: Path,root: Path,inputs: dict) -> str:
    rel=path.relative_to(root).as_posix()
    expected=inputs["files"][rel]
    if path.stat().st_size!=expected["bytes"] or digest(path)!=expected["sha256"]:
        raise ValueError(f"Changed input {rel}")
    return expected["sha256"]


def partition(ids: np.ndarray, period: int, clock: np.ndarray|None) -> tuple[np.ndarray,np.ndarray]:
    if clock is None:
        ordered=np.random.default_rng(8100+period).permutation(ids)
        cut=int(.7*len(ids))
        return ordered[:cut],ordered[cut:]
    hours=np.unique(clock[ids])
    cut=hours[int(.7*len(hours))]
    return ids[clock[ids]<cut],ids[clock[ids]>=cut+48]


def prepare(name: str,teacher: int,rawx: np.ndarray,y: np.ndarray,row: np.ndarray,
            period: np.ndarray,clock: np.ndarray|None,classes: int,sha: str,
            mode: str,pilot: bool) -> Panel:
    assert rawx.ndim==2 and rawx.shape[0]==len(y)==len(row)==len(period) and np.isfinite(rawx).all()
    assert len(np.unique(row))==len(row) and np.issubdtype(y.dtype,np.integer)
    all_periods=np.unique(period)
    ncal=4 if name==REAL[1] else 1
    divided=[partition(np.flatnonzero(period==k),int(k),clock) for k in all_periods]
    for tr,pr in divided:
        assert len(tr)>0 and len(pr)>0 and np.intersect1d(tr,pr).size==0
        if clock is not None:
            assert clock[tr].max()+48<clock[pr].min()
    cal_fit=np.concatenate([pair[0] for pair in divided[:ncal]])
    cal_probe=np.concatenate([pair[1] for pair in divided[:ncal]])
    tasks=[(int(k),fi,pr) for k,(fi,pr) in zip(all_periods[ncal:],divided[ncal:])]
    if mode=="test":
        # Development diagnostics use exactly 20 calibration records, with disjoint roles.
        ids=np.random.default_rng(409).choice(cal_fit,20,replace=False)
        cal_fit,cal_probe=ids[:5],ids[5:8]
        tasks=[(1,ids[8:11],ids[11:14]),(2,ids[14:17],ids[17:20])]
    ids=np.concatenate([cal_fit,cal_probe]+[v for _,tr,pr in tasks for v in (tr,pr)])
    assert len(np.unique(ids))==len(ids) and (mode!="test" or len(ids)==20)
    if pilot and name in REAL:
        # Pilot scoring and fitting use historical surrogate labels and features.
        # Match scientific fit/probe lengths to retain scoring and training costs.
        rng=np.random.default_rng(99341)
        copied=np.empty_like(rawx)
        surrogate=np.empty_like(y)
        copied[cal_fit],copied[cal_probe]=rawx[cal_fit],rawx[cal_probe]
        surrogate[cal_fit],surrogate[cal_probe]=y[cal_fit],y[cal_probe]
        for _,tr,pr in tasks:
            for dest,source in ((tr,cal_fit),(pr,cal_probe)):
                take=rng.choice(source,len(dest),replace=True)
                copied[dest],surrogate[dest]=rawx[take],y[take]
        rawx=copied[ids]
        y=surrogate[ids]
        row=row[ids]
        inverse=np.full(int(ids.max())+1,-1)
        inverse[ids]=np.arange(len(ids))
        cal_fit,cal_probe=inverse[cal_fit],inverse[cal_probe]
        tasks=[(k,inverse[tr],inverse[pr]) for k,tr,pr in tasks]
    mean=rawx[cal_fit].mean(axis=0,dtype=np.float64)
    scale=rawx[cal_fit].std(axis=0,dtype=np.float64)
    scale=np.where(scale>1e-8,scale,1.)
    x=(rawx-mean)/scale
    x=np.pad(x,((0,0),(0,(-x.shape[1])%3))).reshape(len(x),-1,3)
    assert np.isfinite(x).all()
    identity={"origin":sha,"cal_fit":fingerprint(row[cal_fit]),"cal_probe":fingerprint(row[cal_probe]),
              "mean":fingerprint(mean),"scale":fingerprint(scale),"tasks":[
                  {"period":k,"fit_n":len(tr),"probe_n":len(pr),"fit_sha":fingerprint(row[tr]),
                   "probe_sha":fingerprint(row[pr])} for k,tr,pr in tasks]}
    if mode=="test":
        identity["development_ids"]=row[np.concatenate([cal_fit,cal_probe]+[v for _,tr,pr in tasks for v in (tr,pr)])].tolist()
    return Panel(name,teacher,x,y,row,classes,cal_fit,cal_probe,tasks,sha,identity)


def real(root: Path, name: str, inputs: dict,mode: str,pilot: bool) -> Panel:
    path=root/"Data"/name/"Processed/ICLR_methodology/panel-v1/panel.npz"
    sha=checked(path,root,inputs)
    with np.load(path,allow_pickle=False) as source:
        x=source["X"]; y=source["y"]; row=source["row_id"]; t=source["period"]; clock=source["time"]
    gas=name==REAL[0]
    assert x.shape[1]==(128 if gas else 7)
    assert np.array_equal(np.unique(t),np.arange(1,11 if gas else 17))
    assert np.all((y>=0)&(y<(6 if gas else 2)))
    return prepare(name,0,x,y,row,t,None if gas else clock,6 if gas else 2,sha,mode,pilot)


def teachers(root: Path,teacher: int,inputs: dict,mode: str):
    path=location(root,teacher)
    sha=checked(path,root,inputs)
    with np.load(path,allow_pickle=False) as source:
        x,y=source["X"],source["y"]
    assert x.shape==(5,7,256,12) and y.shape==x.shape[:3]
    assert np.array_equal(y[0],y[4]) and np.all((y>=0)&(y<4))
    row=np.arange(7*256,dtype=np.int64)
    for i,regime in enumerate(REGIMES):
        yield prepare(regime,teacher,x[i].reshape(-1,12),y[i].ravel(),row,np.repeat(np.arange(7),256),
                      None,4,sha,mode,False)
