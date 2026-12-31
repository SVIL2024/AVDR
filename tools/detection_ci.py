"""Paired confidence intervals for full-length detection. No model fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from verify import SPLITS,checked,read,vector_scores,csv_rows,require


def metric_by_draw(scores,y,groups,w,ap):
    order=np.argsort(-scores,kind='stable')
    score,roles,g=scores[order],y[order],groups[order]
    pos=score[roles]
    gp,gn=g[roles],g[~roles]
    if not ap:
        values=-score[~roles]
        # Count negatives below each positive, giving tied negatives half credit.
        first=np.searchsorted(values,-pos,'left')
        last=np.searchsorted(values,-pos,'right')
        def auroc(r):
            neg=np.r_[0,np.cumsum(r[gn],dtype=np.int64)]
            return 100.-50.*np.sum(r[gp]*(neg[first]+neg[last]))/(r[gp].sum()*neg[-1])
        return np.array([auroc(r) for r in w])
    end=np.searchsorted(-score,-pos,'right')-1
    endp=np.searchsorted(-pos,-pos,'right')-1
    def precision(r):
        count=r[gp]
        tp=np.cumsum(count,dtype=np.int64)
        total=np.cumsum(r[g],dtype=np.int64)[end]
        return 100.*np.sum(count*tp[endp]/np.maximum(total,1))/tp[-1]
    return np.array([precision(r) for r in w])


def calculate(root,s):
    z=read(checked(root,'target/'+s+'_point_predictions.npz'))
    return calculate_scores(s,z,vector_scores(z),strict=True)

def calculate_scores(s,z,scores,strict=True):
    unique,g=np.unique(z['groups'],return_inverse=True)
    n=len(unique)
    groups=np.repeat(g.ravel(),np.diff(z['snippet_offsets']))
    y=z['temporal_labels'].astype(bool)
    rng=np.random.default_rng(2024)
    w=np.ones((5001,n),dtype=np.int32)
    for i in range(1,len(w)):
        w[i]=np.bincount(rng.integers(n,size=n),minlength=n)
    require((w@np.bincount(groups[y],minlength=n)>0).all() and
            (w@np.bincount(groups[~y],minlength=n)>0).all(),'Empty label class in bootstrap')
    result={}
    for m,x in scores.items():
        print(s,m,'5000 paired draws',flush=True)
        result[m]=metric_by_draw(x,y,groups,w,s=='xd')
    ci={}
    for row in csv_rows('detection'):
        m=row['comparator']
        if row['target']!=s or m not in result:
            continue
        delta=result['AVDR']-result[m]
        ci[m]=[float(delta[0]),*np.percentile(delta[1:],[2.5,97.5]).tolist()]
        reference=[float(row[k]) for k in ('difference','ci_low','ci_high')]
        if strict:
            np.testing.assert_allclose(ci[m],reference,rtol=0,atol=1e-6)
        else:
            # Fresh floating-point inference can perturb metric ties. Report actual
            # intervals, don't substitute archive values, and reject a visible drift.
            np.testing.assert_allclose(ci[m],reference,rtol=0,atol=.02)
    print(s,ci,flush=True)
    return ci


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifacts',type=Path)
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    res={s:calculate(a.artifacts,s) for s in SPLITS}
    if a.report:
        a.report.parent.mkdir(exist_ok=True,parents=True)
        a.report.write_text(json.dumps(res,indent=2),encoding='utf8')
