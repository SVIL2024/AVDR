"""Paired AVDR minus baseline differences for one archived alarm budget."""
import argparse
from pathlib import Path
import numpy as np
from evaluate import read
from avdr.model import curves,decision,CAL,config
from tools.checksum import digest

def flags(z,method,budget):
    role=z["kinds"]
    alarm=np.zeros(len(role),bool)
    hit=np.zeros(len(role),bool)
    for i in range(len(role)):
        loc=decision(*curves(z,i),method,budget)
        alarm[i]=bool(loc)
        if loc:
            hit[i]=z['truth'][z['offsets'][i]+loc[0]]
    wrong=z['videos'][alarm & (role==1)]
    selective=hit & ~np.isin(z['videos'],wrong)
    return np.column_stack([alarm,alarm,alarm,hit,selective])
def paired(groups,role,diff,draws=5000):
    names,g=np.unique(groups,return_inverse=True)
    g=g.ravel()
    n=len(names)
    rng=np.random.default_rng(2024)
    mask=role[:,None]==np.array([0,1,2,2,2])[None,:]
    den=np.zeros((n,5))
    num=np.zeros_like(den)
    np.add.at(den,g,mask)
    np.add.at(num,g,diff*mask)
    if (den.sum(0)==0).any():raise ValueError("Missing trial types")
    values=[]
    while len(values)<draws:
        w=np.bincount(rng.integers(0,n,n),minlength=n)
        d=w@den
        if (d>0).all():values.append(100*(w@num)/d)
    return np.stack([100*num.sum(0)/den.sum(0),*np.percentile(values,[2.5,97.5],axis=0)],axis=1)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--budget",default="5/5",choices=CAL["budgets"])
    p.add_argument("--baseline",default="loose_joint",choices=CAL["budgets"]["5/5"])
    opt=p.parse_args()
    for split in ["xd","msad","ucf"]:
        f=opt.folder/(split+"_native_evidence.npz")
        if digest(f)!=next(x["sha256"] for x in config("files") if x["name"]==f.name):raise ValueError(f)
        z=read(f)
        result=paired(z["groups"],z["kinds"],flags(z,"window_guided",opt.budget).astype(int)-flags(z,opt.baseline,opt.budget))
        print(split,"AVDR minus",opt.baseline,"(percentage points)")
        for name,(d,l,h) in zip(["F_N","F_X","R_A","R_L","R_S"],result):
            print(f"{name} {d:+.2f} [{l:.2f}, {h:.2f}]")
