"""Regenerate the method tables and figure from the verified full-run folder."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import csv
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
RUN=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[2]/"Artifact/r2M-full01"
meta=json.loads((RUN/"manifest.json").read_text())
assert meta["slurm_job"]=="86663" and meta["trajectories"]==700
for f in ("trajectories.csv","contrasts.csv"):
    assert sha256((RUN/f).read_bytes()).hexdigest()==meta["files"][f]

def records(name):
    with (RUN/name).open(encoding="utf8",newline="") as handle: return list(csv.DictReader(handle))

def table(file,fmt,head,rows):
    (HERE/file).write_text("\n".join([r"\begin{tabular}{"+fmt+"}",r"\toprule",head+r"\\",r"\midrule",
                                      *[r+"\\\\" for r in rows],r"\bottomrule",r"\end{tabular}"])+"\n",encoding="utf8")

names={"rsgd":"Zero momentum","carry":"Raw carry","reset":"Raw reset","carry-bc":"Corrected carry",
       "reset-bc":"Corrected reset","projected-bc":"Projected carry","block-adam":"Block Adam"}
g,b="uci-gas-drift","uci-beijing-air"
sim=["stationary","abrupt","gradual","recurring","nuisance"]
rows=defaultdict(list)
for r in records("trajectories.csv"): rows[(r["stream"],r["method"])].append(r)
contr={(r["stream"],r["method"],r["statistic"]):r for r in records("contrasts.csv")}
def estimates(stream,method):
    return [float(contr[stream,method,"gain"][k]) for k in ("delta_pp","low_pp","high_pp")]
def avg(stream,method,key):
    return 100*np.mean([float(t[key]) for t in rows[stream,method]])
def signed(x): return f"{x:+.2f}" if x else "0.00"
real=[]
for method,label in names.items():
    real.append(" & ".join([label]+[f"{avg(s,method,key):.2f}" for s in [g,b] for key in ["start","gain","end","retention"]]))
table("real_rows.tex","lrrrrrrrr",r" & \multicolumn{4}{c}{Gas} & \multicolumn{4}{c}{Beijing}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9} Policy & $A_0$ & $g$ & $A_{32}$ & BWT & $A_0$ & $g$ & $A_{32}$ & BWT",real)
synt=[]
for stream in sim:
    synt.append(" & ".join([stream.capitalize()]+[signed(avg(stream,method,"gain")) for method in names]))
table("synth_rows.tex","lrrrrrrr","Regime & Zero & Carry & Reset & Carry-c & Reset-c & Project & Adam",synt)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.linewidth":.55})
fig,axes=plt.subplots(1,2,figsize=(7.35,2.65),gridspec_kw={"width_ratios":[.91,1.09]},layout="constrained")
color1,color2="#194D70","#AC511F"
def interval(ax,y,vals,color,marker):
    center,lower,upper=vals
    ax.errorbar(center,y,xerr=[[center-lower],[upper-center]],fmt=marker,color=color,capsize=2.2,ms=4.1,lw=1.5,zorder=5)
for ax in axes:
    ax.axvline(0,color="#757575",ls=":",lw=.85)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",color=".91",lw=.55)
    ax.set_xlabel("Difference in post-switch gain (pp)",fontsize=8)
ax=axes[0]
for y,stream in enumerate([b,g]):
    ref={r["seed"]:float(r["gain"]) for r in rows[stream,"carry-bc"]}
    delta=[100*(float(r["gain"])-ref[r["seed"]]) for r in rows[stream,"reset-bc"]]
    ax.scatter(delta,y+np.linspace(-.13,.13,10),s=10,color="#8AABB9",zorder=3)
    interval(ax,y,estimates(stream,"reset-bc"),color1,"o")
ax.set_ylim(-.57,1.58); ax.set_yticks([0,1],["Beijing","Gas"]); ax.set_title("A   Corrected reset on real streams",loc="left",weight="bold",fontsize=9)
ax=axes[1]
for j,stream in enumerate(sim[::-1]):
    for shift,method,color,symbol in [(.12,"reset-bc",color1,"o"),(-.12,"projected-bc",color2,"s")]:
        interval(ax,j+shift,estimates(stream,method),color,symbol)
ax.set_yticks(range(5),[s.capitalize() for s in sim[::-1]]); ax.set_ylim(-.72,4.78)
ax.set_title("B   Reset and projection by regime",loc="left",weight="bold",fontsize=9)
ax.plot([],[],marker="o",color=color1,label="Reset"); ax.plot([],[],marker="s",color=color2,label="Project")
ax.legend(loc="lower center",bbox_to_anchor=(.5,-.50),ncol=2,frameon=False,handlelength=1.2)
fig.savefig(HERE/"policy_effects.pdf",bbox_inches="tight",pad_inches=.03)
plt.close(fig)
print("full inputs",meta["files"]["trajectories.csv"],meta["files"]["contrasts.csv"])
for s in [g,b]: print(s,[(m,signed(avg(s,m,"gain"))) for m in names])
