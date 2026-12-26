"""Averaged fixed-switch contrasts and raw paired seed variation, in percentage points."""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot(run: Path, output: Path):
    data=defaultdict(lambda:defaultdict(list))
    with (run/"switch_effects.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            if r["metric"]=="early" and r["contrast"]=="reset__carry" and int(r["teacher"])==0:
                data[r["stream"]][int(r["period"])].append(float(r["effect_pp"]))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.05),sharey=True,gridspec_kw={"width_ratios":[8,11,5]})
    for a,(stream,title) in zip(axes,[("uci-gas-drift","Gas batch"),("uci-beijing-air","Beijing quarter"),("mnist-rotated","Handwriting episode")]):
        d=data[stream];xs=sorted(d)
        for e in xs:
            points=np.asarray(d[e])
            assert len(points)==12
            a.scatter(e+np.linspace(-.14,.14,12),points,s=7,color="#b5c6ce",alpha=.82,edgecolors="none",rasterized=False)
        a.plot(xs,[np.mean(d[e]) for e in xs],marker="o",ms=3.4,lw=.9,color="#194969")
        a.axhline(0,color="#333333",linewidth=.65,linestyle="--")
        a.set_xticks(xs);a.tick_params(axis="x",pad=2);a.set_xlabel(title)
        a.spines[["left","bottom"]].set_color("#888888")
    axes[0].set_ylabel("Reset minus carry (pp)")
    fig.tight_layout(pad=.3,w_pad=1.0)
    fig.savefig(output,bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

