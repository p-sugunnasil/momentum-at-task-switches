"""Factorial clock intervention on identical archived carry states and input sequences."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"M3v02"
sys.path.insert(0,str(BASE))
import panels
from panels import ARCHIVE, MNIST, REGIMES3
from forks import array_state, geometry, identity, scoreboard
from optimizer import Learner
from experiment import schedule
from streams import REAL, digest, fingerprint, prepare

ARTICLE="Manuscript/ICLR_methodology"
SELECTION=("branches.csv","checkpoint_states.npz","splits.json","split_ids.npz","generated_panels.npz","bootstrap_indices.npz","teachers.json")
INTERVENTIONS={
    "age_given_keep":("age-only","carry"),
    "age_given_delete":("reset","zero-old-age"),
    "delete_given_old":("zero-old-age","carry"),
    "delete_given_reset":("reset","age-only"),
}


def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def restore(p,r,bank):
    learner=Learner(p.x.shape[1]*3,p.classes,int(r["seed"]),"carry-bc",float(r["rate"]))
    arrays={k:bank[r["archive_key"]+"__"+k].copy() for k in array_state(learner)}
    assert identity(arrays)==r["checkpoint"]
    learner.w,learner.head,learner.m=(arrays[k] for k in ("block","head","moment"))
    learner.head_opt.first,learner.head_opt.second=arrays["head_first"],arrays["head_second"]
    learner.block_opt.first,learner.block_opt.second=arrays["block_first"],arrays["block_second"]
    learner.tick,learner.age,learner.active=map(int,arrays["counters"])
    learner.max_violation,learner.cumulative_violation=map(float,arrays["safeguards"])
    assert learner.tick==learner.age>0 and identity(array_state(learner))==r["checkpoint"]
    return learner


def branch(p,episode_index,group,bank,split_archive):
    r=group["carry"];e,fit,probe=p.tasks[episode_index]; previous=p.tasks[episode_index-1][2]
    assert e==int(r["period"]) and episode_index>0
    for role,ids in (("fit",fit),("probe",probe)):
        np.testing.assert_array_equal(p.row[ids],split_archive[f"{p.name}__{p.teacher}__{e}__{role}"])
    batches=schedule(p,int(r["seed"]),e,fit,32,64)
    assert fingerprint(p.row[batches])==r["batches"]
    output={}
    for policy in ("carry","age-only"):
        model=restore(p,r,bank)
        starting=identity(array_state(model))
        if policy=="age-only":model.age=0
        row={k:r[k] for k in ("stream","teacher","seed","period","archive_key","checkpoint","weights","batches","rate")}
        row.update(policy=policy, starting_age=model.age, starting_tick=model.tick, starting_moment=fingerprint(model.m))
        assert starting==r["checkpoint"] and row["starting_moment"]==r["starting_moment"]
        row.update(scoreboard(model,p,probe,"cur0"));row.update(scoreboard(model,p,previous,"old0"))
        max_ortho=0.
        for step,batch in enumerate(batches,1):
            model.update(p.x[batch],p.y[batch])
            max_ortho=max(max_ortho,geometry(model))
            if step in (4,16,32):row.update(scoreboard(model,p,probe,"cur"+str(step)))
        row.update(scoreboard(model,p,previous,"old32"))
        row.update(end_state=identity(array_state(model)),updates=model.tick-int(r["starting_tick"]),max_ortho=max_ortho)
        assert row["updates"]==32
        for stem in ("cur0","old0") if policy=="age-only" else ("cur0","old0","cur4","cur16","cur32","old32"):
            for suffix,convert in (("n",int),("correct",int),("ce",float),("pred",str)):
                key=stem+"_"+suffix
                assert row[key]==convert(r[key]), (p.name,r["seed"],e,policy,key)
        if policy=="carry":assert row["end_state"]==r["end_state"]
        output[policy]=row
    return output


def metrics(r):
    a={k:int(r[k+"_correct"])/int(r[k+"_n"]) for k in ("cur0","cur4","cur16","cur32","old0","old32")}
    return dict(early=50*(a["cur4"]+a["cur16"]),current32=100*a["cur32"],
                old32=100*a["old32"],old_change=100*(a["old32"]-a["old0"]))


def factorial(key,five):
    n,t,s,e=key
    four={k:metrics(five[k]) for k in ("carry","age-only","zero-old-age","reset")}
    rows=[]
    for metric in four["carry"]:
        values={label:four[left][metric]-four[right][metric] for label,(left,right) in INTERVENTIONS.items()}
        values["interaction"]=values["age_given_delete"]-values["age_given_keep"]
        assert abs(values["interaction"]-(values["delete_given_reset"]-values["delete_given_old"]))<1.e-10
        for label,value in values.items():
            rows.append(dict(stream=n,teacher=t,seed=s,period=e,metric=metric,contrast=label,effect_pp=value))
    return rows


def aggregate(effects,indices):
    sets=defaultdict(lambda:defaultdict(list))
    for r in effects:
        sets[r["stream"],r["contrast"],r["metric"]][r["teacher"],r["seed"]].append(r["effect_pp"])
    out=[]
    for (n,contrast,metric),d in sorted(sets.items()):
        units=defaultdict(list)
        for (t,s),episodes in sorted(d.items()):units[t if n in REGIMES3 else s].append(np.mean(episodes))
        v=np.array([np.mean(values) for _,values in sorted(units.items())])
        ix=indices["n"+str(len(v))]
        lo,hi=np.quantile(v[ix].mean(axis=1),[.025,.975])
        out.append(dict(stream=n,contrast=contrast,metric=metric,units=len(v),mean_pp=float(v.mean()),lo_pp=float(lo),hi_pp=float(hi)))
    return out


def from_archive(raw,t,i):
    x,y=raw[f"{t}_X"][i],raw[f"{t}_y"][i]
    row=np.arange(7*256)
    assert x.shape==(7,256,12) and y.shape==(7,256)
    return prepare(REGIMES3[i],t,x.reshape(-1,12),y.ravel(),row,np.repeat(np.arange(7),256),
                   None,4,fingerprint(y)+":"+fingerprint(x),"full",False)


