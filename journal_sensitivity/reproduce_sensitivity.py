"""Rebuild R2 post-switch descriptive summaries from the archived integer probe counts."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

RELEASE_HASH = "f9cd9d72ea61fa2c7bb594607c5fc46f4a3a3dcc022d18c3b9f71d073ba9645d"
SEEDS = tuple(range(3101, 3111))
STEPS = (0, 4, 16, 32)
POST_SWITCHES = {"uci-gas-drift":tuple(range(3, 11)), "uci-beijing-air":tuple(range(6, 17))}
POLICIES = ("carry-bc", "reset-bc", "projected-bc")

def leave_one_mean(differences: np.ndarray, axis: int) -> np.ndarray:
    totals = differences.sum(axis=axis)
    kept = (differences.sum() - totals) / (differences.size - differences.shape[axis])
    return kept

def reconstruct(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if hashlib.sha256(source.read_bytes()).hexdigest() != RELEASE_HASH:
        raise ValueError("The supplied input does not match the archived R2 measurements.")
    measurements = pd.read_csv(source, usecols=["stream","teacher","seed","method","period","kind","step","correct","n"])
    summary, omitted = [], []
    for stream, switches in POST_SWITCHES.items():
        selected = measurements.loc[(measurements["stream"]==stream) & (measurements["kind"]=="current") & (measurements["teacher"]==0) & measurements["period"].isin(switches) & measurements["method"].isin(POLICIES)]
        actual = selected.set_index(["method","seed","period","step"], verify_integrity=True)
        design = pd.MultiIndex.from_product([POLICIES, SEEDS, switches, STEPS], names=actual.index.names)
        if len(actual) != len(design) or not design.isin(actual.index).all():
            raise ValueError(f"Incomplete seed by switch by step design for {stream}")
        indexed = actual.reindex(design)
        count = indexed["correct"].to_numpy().reshape(3,10,len(switches),4)
        total = indexed["n"].to_numpy().reshape(count.shape)
        if not np.issubdtype(count.dtype,np.integer) or not np.issubdtype(total.dtype,np.integer):
            raise TypeError("Probe counts must be integers.")
        if np.any(total<=0) or np.any(count<0) or np.any(count>total) or not np.all(total==total[0:1,0:1,:,0:1]):
            raise ValueError("Invalid probe counts or unpaired denominators.")
        accuracy = 100.0 * count / total
        for k, policy in enumerate(POLICIES[1:], 1):
            delta = accuracy[k] - accuracy[0]
            gain = (delta[:,:,1] + delta[:,:,2])/2 - delta[:,:,0]
            deleted_seed = leave_one_mean(gain,axis=1)
            deleted_switch = leave_one_mean(gain,axis=0)
            np.testing.assert_allclose(deleted_seed.mean(),gain.mean(),rtol=0,atol=1e-11)
            np.testing.assert_allclose(deleted_switch.mean(),gain.mean(),rtol=0,atol=1e-11)
            record = {"stream":stream,"policy":policy,"reference":"carry-bc","seeds":len(SEEDS),"switches":len(switches),"mean_gain_pp":gain.mean()}
            record.update({f"step{step}_accuracy_difference_pp":number for step,number in zip(STEPS,delta.mean(axis=(0,1)))})
            record.update(leave_one_seed_min_pp=deleted_seed.min(),leave_one_seed_max_pp=deleted_seed.max(),leave_one_switch_min_pp=deleted_switch.min(),leave_one_switch_max_pp=deleted_switch.max())
            summary.append(record)
            for kind, identifiers, values in (("seed",SEEDS,deleted_seed),("switch",switches,deleted_switch)):
                omitted.extend({"stream":stream,"policy":policy,"omitted_unit":kind,"identifier":identifier,"gain_difference_pp":value} for identifier,value in zip(identifiers,values))
    return pd.DataFrame(summary),pd.DataFrame(omitted)

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements",type=Path)
    parser.add_argument("output",type=Path,help="a new directory")
    args=parser.parse_args()
    summary,omitted=reconstruct(args.measurements)
    args.output.mkdir(parents=True,exist_ok=False)
    summary.to_csv(args.output/"summary.csv",index=False,lineterminator="\n",float_format="%.14g")
    omitted.to_csv(args.output/"leave_one.csv",index=False,lineterminator="\n",float_format="%.14g")
    print(f"Reproduced {len(summary)} stream-policy summaries and {len(omitted)} deletions.")

if __name__=="__main__":
    main()
