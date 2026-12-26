"""Rerun published optimizer kernels and check their resulting prediction counts."""
import argparse
import csv
import importlib.util
import json
import os
import sys
from zipfile import ZipFile
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
E=ROOT/"evidence"
sys.path.insert(0,str(ROOT/"implementation/M3v02"))
sys.path.insert(0,str(ROOT/"implementation/M2v02"))
import panels, generators, experiment, forks, streams
from optimizer import METHODS

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

clock=load_module("clock_kernels",ROOT/"implementation/M3age01/clock_kernels.py")
historical=load_module("historical_kernels",ROOT/"implementation/v02/model.py")
preparation=load_module("release_preparation",ROOT/"implementation/preparation/panels_uci.py")

def uci(data,name):
    inventory=json.loads((ROOT/"implementation/preparation/public_inputs.json").read_text())[name]
    path=data/"Data"/name/"Processed/ICLR_methodology/panel-v1/panel.npz"
    with np.load(path,allow_pickle=False) as z:
        arrays=tuple(z[k] for k in preparation.KEYS)
        if preparation.checked(name,arrays)!=inventory["arrays"]: raise ValueError("Prepared array fingerprint")
    x,y,period,time,site,ids=arrays
    is_gas=name=="uci-gas-drift"
    return streams.prepare(name,0,x,y,ids,period,None if is_gas else time,6 if is_gas else 2,inventory["panel_sha256"],"full",False)

def real(data,name):
    return panels.image_panel(data,False) if name==panels.MNIST else uci(data,name)

def archive_records(path):
    with path.open(encoding="utf8",newline="") as f: return list(csv.DictReader(f))

def matched(data,names,from_state,entire):
    groups={}
    for slot in ("matched","clock"):
        for row in archive_records(E/slot/"branches.csv"):
            key=(row["stream"],int(row["teacher"]),int(row["seed"]),int(row["period"]))
            if slot=="matched" or row["policy"]=="age-only":
                groups.setdefault(key,{})[row["policy"]]=row
    fields=("cur0","cur4","cur16","cur32","old0","old32")
    def compare(row,ref):
        for k in fields:
            for col in ("_n","_correct"):
                if int(row[k+col])!=int(ref[k+col]): raise ValueError(k+col)
            if row[k+"_pred"]!=ref[k+"_pred"]: raise ValueError(k+" prediction sequence")
            np.testing.assert_allclose(float(row[k+"_ce"]),float(ref[k+"_ce"]),rtol=2e-7,atol=1e-9)
    count=0
    with np.load(E/"matched/checkpoint_states.npz",allow_pickle=False) as bank, np.load(E/"matched/generated_panels.npz",allow_pickle=False) as raw, np.load(E/"matched/split_ids.npz",allow_pickle=False) as split:
        for name in names:
            teachers=sorted({t for stream,t,s,e in groups if stream==name})
            for teacher in teachers if entire else teachers[:1]:
                p=real(data,name) if teacher==0 else clock.from_archive(raw,teacher,panels.REGIMES3.index(name))
                keys=sorted(k for k in groups if k[:2]==(name,teacher))
                seeds=sorted({k[2] for k in keys})
                for seed in seeds if entire else seeds[:1]:
                    selected=[k for k in keys if k[2]==seed]
                    if not from_state:
                        # Rate selection is historical only, and all synthetic regimes share these rows.
                        rates,_=experiment.calibrate(p,False)
                        if rates["geom"]!=float(groups[selected[0]]["carry"]["rate"]): raise ValueError("Historical rate changed")
                        fitted=forks.fork_sequence(p,seed,rates["geom"],{})
                        for row in fitted:
                            compare(row,groups[name,teacher,seed,row["period"]][row["policy"]])
                        count+=len(fitted)
                        continue
                    for key in selected if entire else selected[:1]:
                        group=groups[key];reference=group["carry"]
                        pos=next(i for i,(e,_,_) in enumerate(p.tasks) if e==key[3])
                        episode,fit,probe=p.tasks[pos]
                        previous=p.tasks[pos-1][2]
                        orders=experiment.schedule(p,seed,episode,fit,32,64)
                        if streams.fingerprint(p.row[orders].astype("<i8",copy=False))!=reference["batches"]: raise ValueError("Scheduled rows")
                        for role,ids in (("fit",fit),("probe",probe)):
                            np.testing.assert_array_equal(p.row[ids],split[f"{name}__{teacher}__{episode}__{role}"])
                        for policy,record in group.items():
                            anchor=clock.restore(p,reference,bank)
                            learner=forks.initialize(anchor,"carry" if policy=="age-only" else policy,reference["checkpoint"])
                            if policy=="age-only": learner.age=0
                            if learner.age!=int(record["starting_age"]) or streams.fingerprint(learner.m)!=record["starting_moment"]:
                                raise ValueError("Intervention changed the wrong state")
                            scores={**forks.scoreboard(learner,p,probe,"cur0"),**forks.scoreboard(learner,p,previous,"old0")}
                            for i,batch in enumerate(orders,1):
                                learner.update(p.x[batch],p.y[batch]);forks.geometry(learner)
                                if i in (4,16,32): scores.update(forks.scoreboard(learner,p,probe,"cur"+str(i)))
                            scores.update(forks.scoreboard(learner,p,previous,"old32"))
                            compare(scores,record)
                            count+=1
    return count

def histories(data,names,entire):
    reference=pd.read_csv(E/"histories/measurements.csv").set_index(["stream","teacher","seed","method","period","kind","step"])
    count=0
    if set(names).intersection(generators.REGIMES): generators.generate(data)
    for name in names:
        teachers=[0] if name in streams.REAL else list(range(5201,5209)) if entire else [5201]
        for teacher in teachers:
            if teacher:
                path=generators.location(data,teacher)
                with np.load(path,allow_pickle=False) as saved:
                    x,y=saved["X"],saved["y"]
                idx=generators.REGIMES.index(name)
                p=streams.prepare(name,teacher,x[idx].reshape(-1,12),y[idx].ravel(),np.arange(1792),np.repeat(np.arange(7),256),None,4,streams.digest(path),"full",False)
            else: p=uci(data,name)
            rates,_=experiment.calibrate(p,False)
            seeds=[4101,4102] if teacher else list(range(3101,3111))
            for seed in seeds if entire else seeds[:1]:
                for method in METHODS:
                    rows,_=experiment.fit_sequence(p,seed,method,rates,False,{})
                    for row in rows:
                        ref=reference.loc[(name,teacher,seed,method,row["period"],row["kind"],row["step"])]
                        if row["correct"]!=ref.correct or row["n"]!=ref.n or row["prediction_sha256"]!=ref.prediction_sha256: raise ValueError("History replay differs")
                    count+=1
    return count

def earlier(data,names,entire):
    records=pd.read_csv(E/"historical/measurements.csv",dtype={"target":str})
    count=0
    for name in names:
        panel=historical.prepare(data/"Data",name,False)
        terminal=[]
        for method in historical.METHODS:
            rate=historical.calibrate(panel,method,False)
            for seed in range(1101,1111) if entire else [1101]:
                learner,rows=historical.fit_sequence(panel,method,rate,seed,False)
                data_rows=records.query("panel==@name and method==@method and seed==@seed")
                lookup=data_rows.set_index(["year","target","step"])
                for row in rows:
                    ref=lookup.loc[(row["year"],str(row["target"]),row["step"])]
                    if row["correct"]!=ref.correct or row["n"]!=ref.n: raise ValueError("Historical replay differs")
                if name=="ogbn-arxiv": terminal.append((seed,method,learner))
                count+=1
        if terminal:
            with ZipFile(data/"Data"/historical.ARCHIVE) as archive:
                labels=historical.select_labels(archive,np.concatenate(list(panel.future.values())),len(panel.x))
            for seed,method,learner in terminal:
                for target,ids in panel.future.items():
                    expect=records.query("panel==@name and method==@method and seed==@seed and target==@target")
                    if len(expect)!=1 or learner.correct(panel,ids,labels)!=int(expect.correct.iloc[0]):
                        raise ValueError("Official terminal held-out score differs")
    return count

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run without -O so all numerical checks are active")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("from-state","matched","histories","historical"))
    parser.add_argument("--stream",default="synthetic",help="synthetic, all, or one named domain")
    parser.add_argument("--data",type=Path,default=Path("reviewer-data"))
    parser.add_argument("--all-seeds",action="store_true",help="all registered teachers, seeds and windows")
    args=parser.parse_args()
    if args.study=="historical": names=list(historical.PANELS);synthetic=names[1:]
    elif args.study=="histories": names=list(streams.REAL)+list(generators.REGIMES);synthetic=list(generators.REGIMES)
    else: names=list(streams.REAL)+[panels.MNIST]+list(panels.REGIMES3);synthetic=list(panels.REGIMES3)
    if args.stream=="synthetic": names=synthetic
    elif args.stream!="all":
        if args.stream not in names: parser.error("Unknown domain for study")
        names=[args.stream]
    if args.study=="historical": n=earlier(args.data.resolve(),names,args.all_seeds)
    elif args.study=="histories": n=histories(args.data.resolve(),names,args.all_seeds)
    else: n=matched(args.data.resolve(),names,args.study=="from-state",args.all_seeds)
    print(f"{args.study}: {n} recomputed branches or trajectories; all evaluated prediction counts matched for domains {', '.join(names)}.")

