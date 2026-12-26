"""Offline reconstruction of paper endpoints from integer prediction counts."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
E=ROOT/"evidence"
REAL=("uci-gas-drift","uci-beijing-air","mnist-rotated")
PERIOD=["stream","teacher","seed","period"]
HIST=["stream","teacher","seed","method"]
FIELDS=("block","head","moment","head_first","head_second","block_first","block_second","counters","safeguards")

def check(x, label):
    if not x: raise ValueError(label)

def verify_package():
    files=json.loads((ROOT/"MANIFEST.json").read_text())
    for path,meta in files.items():
        f=ROOT/path
        check(f.stat().st_size==meta["bytes"] and hashlib.sha256(f.read_bytes()).hexdigest()==meta["sha256"],path)
    return len(files)

def historical():
    frame=pd.read_csv(E/"historical/measurements.csv")
    check(len(frame)==3680 and not frame.duplicated(["panel","method","seed","year","target","step"]).any(),"historical measurement keys")
    x=frame.query("panel=='ogbn-arxiv' and step in [8,32] and method in ['cayley-momentum','cayley-rsgd']").copy()
    check(len(x)==200 and (x.target.astype(str)==x.year.astype(str)).all(),"historical early probes")
    x["accuracy"]=x.correct/x.n
    wide=x.pivot(index=["seed","year","step"],columns="method",values="accuracy")
    score=wide["cayley-momentum"]-wide["cayley-rsgd"]
    ref=json.loads((E/"historical/primary.json").read_text())
    units=score.groupby("seed").mean().sort_index()
    np.testing.assert_allclose(units,ref["paired_differences"],atol=1e-14)
    draws=np.random.default_rng(2109).choice(units,(10000,len(units)),replace=True).mean(axis=1)
    limits=np.quantile(draws,[.025,.975])
    np.testing.assert_allclose(limits,ref["bootstrap_percentile_95"],atol=1e-14)
    annual=score.groupby("year").mean()*100
    return dict(early_five_year_pp=100*units.mean(),paired_95_pp=(100*limits).tolist(),
                first_year_pp=annual.iloc[0],later_four_year_pp=annual.iloc[1:].mean(),
                five_by_year_pp={str(k):float(v) for k,v in annual.items()})

def histories():
    data=pd.read_csv(E/"histories/measurements.csv")
    check(len(data)==23450 and (data.correct.between(0,data.n)&(data.n>0)).all(),"history measurement range")
    data["acc"]=data.correct/data.n
    cur=data.query("kind=='current'").pivot(index=HIST+["period"],columns="step",values="acc")
    check(cur.columns.tolist()==[0,4,16,32] and cur.notna().all().all(),"complete history probes")
    cur=cur.sort_index()
    current=cur[cur.groupby(level=HIST).cumcount()>0]
    results=pd.DataFrame({"gain":((current[4]+current[16])/2-current[0]).groupby(level=HIST).mean(),
                          "start":current[0].groupby(level=HIST).mean(),"end":current[32].groupby(level=HIST).mean()})
    ret=data.query("kind=='retention'").set_index(HIST+["period"],verify_integrity=True)
    results["retention"]=(ret.acc-cur.loc[ret.index,32]).groupby(level=HIST).mean()
    check(len(results)==700 and results.notna().all().all(),"history grid")
    recorded=pd.read_csv(E/"histories/trajectories.csv").set_index(HIST,verify_integrity=True).sort_index()
    np.testing.assert_allclose(results,recorded[results.columns],rtol=0,atol=2e-13)
    ref=pd.read_csv(E/"histories/contrasts.csv").set_index(["stream","statistic","method"],verify_integrity=True)
    contrasts=[]
    for metric in results:
        wide=results[metric].unstack("method")
        for stream,block in wide.groupby(level="stream"):
            for method in block.columns.drop("carry-bc"):
                effects=(block[method]-block["carry-bc"])*100
                units=effects.groupby(level="seed" if stream in REAL else "teacher").mean().sort_index()
                a=.025 if stream in REAL and metric=="gain" and method=="reset-bc" else .05
                draws=np.random.default_rng(7701).choice(units,(10000,len(units))).mean(axis=1)
                lo,hi=np.quantile(draws,[a/2,1-a/2])
                rr=ref.loc[(stream,metric,method)]
                np.testing.assert_allclose([units.mean(),lo,hi,len(units),1-a],[rr.delta_pp,rr.low_pp,rr.high_pp,rr.n_units,rr.coverage],rtol=0,atol=2e-12)
                contrasts.append(dict(study="complete_histories",stream=stream,metric=metric,comparison=method+" minus carry-bc",mean_pp=units.mean(),lo_pp=lo,hi_pp=hi,coverage=1-a))
    check(len(contrasts)==len(ref)==168,"history contrast coverage")
    return contrasts

def state_digest(arrays):
    digest=hashlib.sha256()
    for name,array in arrays.items():
        digest.update(name.encode());digest.update(array.dtype.str.encode())
        digest.update(np.array(array.shape,dtype="<i8").tobytes());digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()

def paired():
    parent=pd.read_csv(E/"matched/branches.csv")
    child=pd.read_csv(E/"clock/branches.csv")
    start=parent.query("policy=='carry'").set_index(PERIOD,verify_integrity=True).sort_index()
    replay=child.query("policy=='carry'").set_index(PERIOD,verify_integrity=True).sort_index()
    age=child.query("policy=='age-only'").set_index(PERIOD,verify_integrity=True).sort_index()
    check(len(parent)==3072 and len(child)==1536 and len(start)==768 and age.index.equals(start.index),"four-plus-one arms")
    check((parent.groupby(PERIOD).policy.nunique()==4).all(),"complete independent branches")
    for col in ["checkpoint","weights","batches","cur0_pred","old0_pred"]:
        check((parent.groupby(PERIOD)[col].nunique()==1).all(),col)
        pd.testing.assert_series_equal(start[col],age[col])
    fields=["end_state","checkpoint","starting_moment"]+[x+"_"+y for x in ("cur0","cur4","cur16","cur32","old0","old32") for y in ("correct","n","pred","ce")]
    pd.testing.assert_frame_equal(start[fields],replay[fields])
    check((age.starting_age==0).all() and start.starting_moment.equals(age.starting_moment),"isolated clock treatment")
    prev=start.groupby(level=PERIOD[:3]).end_state.shift(1).dropna()
    check(len(prev)==636 and (start.loc[prev.index,"checkpoint"]==prev).all(),"carry ancestry")
    with np.load(E/"matched/checkpoint_states.npz",allow_pickle=False) as states:
        check(len(states.files)==768*len(FIELDS),"archived states")
        for rec in start.itertuples():
            state={k:states[rec.archive_key+"__"+k] for k in FIELDS}
            check(state_digest(state)==rec.checkpoint and state_digest({k:state[k] for k in ("block","head")})==rec.weights,"pre-switch state")
    total=pd.concat([parent,age.reset_index()],ignore_index=True)
    for step in ("cur0","cur4","cur16","cur32","old0","old32"):
        check((total[step+"_correct"].between(0,total[step+"_n"])&(total[step+"_n"]>0)).all(),"score range")
    total["early"]=50*(total.cur4_correct/total.cur4_n+total.cur16_correct/total.cur16_n)
    total["current32"]=100*total.cur32_correct/total.cur32_n
    total["old32"]=100*total.old32_correct/total.old32_n
    total["old_change"]=100*(total.old32_correct/total.old32_n-total.old0_correct/total.old0_n)
    summaries=[]
    tables={k:pd.read_csv(E/k/"contrasts.csv").set_index(["stream","metric","contrast"],verify_integrity=True) for k in ("matched","clock")}
    with np.load(E/"matched/bootstrap_indices.npz",allow_pickle=False) as indices:
        for metric in ("early","current32","old32","old_change"):
            v=total.pivot(index=PERIOD,columns="policy",values=metric)
            effects={"reset__carry":v.reset-v.carry,"projected__carry":v.projected-v.carry,"zero-old-age__carry":v["zero-old-age"]-v.carry,
                     "reset__zero-old-age":v.reset-v["zero-old-age"],"age_given_keep":v["age-only"]-v.carry,
                     "age_given_delete":v.reset-v["zero-old-age"],"delete_given_old":v["zero-old-age"]-v.carry,
                     "delete_given_reset":v.reset-v["age-only"],"interaction":(v.reset-v["age-only"])-(v["zero-old-age"]-v.carry)}
            for label,series in effects.items():
                study="matched" if "__" in label else "clock"
                for stream,group in series.groupby(level="stream"):
                    per_seed=group.groupby(level=["teacher","seed"]).mean()
                    units=per_seed.groupby(level="seed" if stream in REAL else "teacher").mean().sort_index()
                    n=len(units)
                    check(n==(12 if stream in REAL else 8) and indices["n"+str(n)].shape==(20000,n),"paired sampling unit")
                    a=.05/3 if stream in REAL and metric=="early" and label=="reset__carry" else .05
                    lo,hi=np.quantile(units.to_numpy()[indices["n"+str(n)]].mean(axis=1),[a/2,1-a/2])
                    rr=tables[study].loc[(stream,metric,label)]
                    np.testing.assert_allclose([units.mean(),lo,hi,n],[rr.mean_pp,rr.lo_pp,rr.hi_pp,rr.units],atol=2e-12,rtol=0)
                    summaries.append(dict(study=study,stream=stream,comparison=label,metric=metric,mean_pp=units.mean(),lo_pp=lo,hi_pp=hi,coverage=1-a))
    check(len(summaries)==324 and [len(tables[k]) for k in ("matched","clock")]==[144,180],"all reported contrasts")
    return summaries

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="new directory for all 492 reconstructed contrast rows, with percentage-point units")
    opt=p.parse_args()
    files=verify_package()
    old=historical()
    print(json.dumps({"verified_input_files":files,"historical":old},indent=2))
    rows=histories()+paired()
    tab=pd.DataFrame(rows)
    print(tab.query("study=='matched' and comparison=='reset__carry' and metric=='early' and stream in @REAL").to_string(index=False))
    print("Verified 700 complete histories; 168 + 144 + 180 effect estimates and interval pairs; 768 optimizer states and 636 carry links.")
    if opt.out:
        opt.out.mkdir(parents=True,exist_ok=False)
        tab.to_csv(opt.out/"effects.csv",index=False)
        (opt.out/"historical.json").write_text(json.dumps(old,indent=2)+"\n",encoding="utf8")

