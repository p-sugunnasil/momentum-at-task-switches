"""Obtain provider originals and regenerate UCI arrays with independent content checks."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"implementation/preparation"))
import panels_uci as preparation

RELEASES={
 "uci-gas-drift":("https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip","Data/uci-gas-drift/Origin/uci-224/release.zip","91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"),
 "uci-beijing-air":("https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip","Data/uci-beijing-air/Origin/uci-501/release.zip","b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"),
 "mnist-rotated":("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz","Data/mnist/Origin/keras-v1/mnist.npz","731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
 "ogbn-arxiv":("https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip","Data/ogbn-arxiv/Origin/v1/arxiv.zip","49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276")
}
INVENTORY=json.loads((ROOT/"implementation/preparation/public_inputs.json").read_text())
def materialize(base,domain,download):
    url,relative,sha=RELEASES[domain]
    path=base/relative
    if not path.is_file():
        if not download: raise FileNotFoundError(f"Place provider original at {relative}, or add --download.")
        path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
            temp=Path(out.name)
        try:
            with urlopen(url,timeout=120) as source,temp.open("wb") as dest: shutil.copyfileobj(source,dest)
            if preparation.digest(temp)!=sha: raise ValueError("Incorrect original archive checksum")
            temp.replace(path)
        finally: temp.unlink(missing_ok=True)
    if preparation.digest(path)!=sha: raise ValueError(f"Incorrect checksum for {relative}")
    if domain not in INVENTORY: return
    builder=preparation.gas_panel if domain=="uci-gas-drift" else preparation.beijing_panel
    arrays,detail=builder(path)
    converted=tuple(np.ascontiguousarray(x,dtype=t) for x,t in zip(arrays,preparation.DTYPES))
    if preparation.checked(domain,converted)!=INVENTORY[domain]["arrays"]: raise ValueError("Canonical array fingerprints differ")
    out=base/"Data"/domain/"Processed/ICLR_methodology/panel-v1/panel.npz"
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        with np.load(out,allow_pickle=False) as saved:
            if preparation.checked(domain,tuple(saved[k] for k in preparation.KEYS))!=INVENTORY[domain]["arrays"]:
                raise ValueError("Existing prepared arrays differ")
    else:
        with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as handle:
            temp=Path(handle.name)
        try:
            with temp.open("wb") as handle: np.savez_compressed(handle,**dict(zip(preparation.KEYS,converted)))
            temp.replace(out)
        finally: temp.unlink(missing_ok=True)
    print(domain,len(converted[0]),"source and prepared arrays verified")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run without -O to enable numerical invariants.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--download",action="store_true")
    p.add_argument("domains",nargs="+",choices=list(RELEASES))
    a=p.parse_args()
    for name in a.domains: materialize(a.data.resolve(),name,a.download)

