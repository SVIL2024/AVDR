"""Source training from the archived PreVAD shards. Optional, not needed for replay."""
from pathlib import Path
import argparse
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from evaluate import read,source
from avdr.model import config,sigmoid,anomaly
from tools.checksum import digest as file_digest
SEED=2024
TRAINED=("scalar",)
REF=config("training")
def require(ok,msg):
    if not ok:raise ValueError(msg)

def logit(x):
    return np.log(x)-np.log1p(-x)

def recover(x,z,used):
    """Stored channels are 2*sigmoid(b+j*p)-1 (j=0,2,5), plus z=b+5p.
    Pick the better-conditioned of the two independent inverse equations."""
    probs=(np.asarray(x[...,:3],float)+1)/2
    z=np.asarray(z,float)
    # j=0: p=(z-logit(B))/5; j=2: p=(z-logit(F2))/3.
    margin=np.minimum(probs[...,:2],1-probs[...,:2])
    j=np.argmax(margin*np.array([5.,3.]),axis=-1)
    prob=np.take_along_axis(probs[...,:2],j[...,None],axis=-1)[...,0]
    good=used&(prob>=1e-5)&(prob<=1-1e-5)
    q=logit(np.clip(prob,1e-5,1-1e-5))
    p=(z-q)/(5-2*j)
    b=z-5*p
    pred=sigmoid(b[...,None]+p[...,None]*np.array([0,2,5]))
    err=np.max(abs(pred-probs),axis=-1)
    # Quantized source cache, not raw logits. Reject poorly conditioned rows.
    good&=(err<=2e-5)&(abs(p)<=2.005)
    return np.where(good,b,0.),np.where(good,p,0.),good

def read_source(path):
    expected=REF['part_hashes']
    require(set(p.name for p in path.glob('part_*.npz'))==set(expected),'Train shard roster mismatch')
    arrays=[];ids=[];total=kept=sampled=positive=observed=pc=0
    for i,(name,digest) in enumerate(sorted(expected.items()),1):
        f=path/name
        require(file_digest(f)==digest,'Wrong training shard')
        q=read(f); n=int(q['kept'].sum())
        require(q['kept'].dtype.kind=='b' and q['ids'].shape==q['kept'].shape,'Bad train IDs')
        for k,shape in {'xd':(n,64,12),'zd':(n,64),'used':(n,64),'md':(n,64),'y':(n,64)}.items():
            require(q[k].shape==shape and np.isfinite(q[k]).all(),'Train cache shape '+k)
        m=q['used']; y=q['y']
        require(all(q[k].dtype.kind=='b' for k in ('used','md','y')) and not (y&~m).any() and not(q['md']&~m).any(),'Bad masks')
        b,p,a=recover(q['xd'],q['zd'],m)
        # Donors within each original clip among ordered sampled positions.
        donor=np.broadcast_to(np.arange(64),(n,64)).copy()
        for r,mask in enumerate(a):
            points=np.flatnonzero(mask)
            if len(points)>=5:
                shifted=np.roll(points,len(points)//2)
                keep=abs(points-shifted)>=4
                donor[r,points[keep]]=shifted[keep]
        arrays.append(dict(b=b,p=p,m=a,y=y,donor=donor))
        ids.extend(q['ids'].tolist())
        total+=len(q['ids']);kept+=n;sampled+=int(m.sum());positive+=int(y.sum());observed+=int(q['md'].sum());pc+=int(y.any(1).sum())
        if i%10==0 or i==len(expected):print('TRAIN CACHE',i,'/',len(expected),flush=True)
    require(len(set(ids))==total==REF['binding']['n'] and kept==REF['kept'],'Train roster mismatch')
    require((sampled,positive,observed,pc)==(REF['total_sampled_points'],REF['positive_audio_samples'],REF['observed_det_points'],REF['positive_audio_clips']),'Train sample counts differ')
    d={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    meta=dict(cache_id=REF['cache_id'],clips=kept,cached_points=sampled,recovered_points=int(d['m'].sum()),excluded_ill_conditioned=sampled-int(d['m'].sum()),positive_recovered=int((d['m']&d['y']).sum()),source_path=str(path))
    require(meta['positive_recovered'] and meta['recovered_points']>meta['positive_recovered'],'No usable training classes')
    print('TRAIN DATA',meta,flush=True)
    return d,meta

def init(kind,seed):
    return {"log_scale":np.zeros(1)}
def forward(kind,w,p,grad=False):
    k=np.exp(w["log_scale"][0])
    r=(k-1.)*p
    return (r,k) if grad else r
def back(kind,w,p,state,g):
    return {"log_scale":np.array([np.sum(g*p*state)])}

def loss(kind,w,d,ranking=True,gradient=True):
    b,p,m,y,donor=(d[k] for k in ('b','p','m','y','donor'))
    r,st=forward(kind,w,p,True)
    z=b+2*(p+r)
    pos=m&y;neg=m&~y
    wt=(pos/max(1,pos.sum())+neg/max(1,neg.sum()))/max(1,int(pos.any())+int(neg.any()))
    bce=float(np.sum(wt*(np.logaddexp(0,z)-z*y)))
    keep=float(np.sum(m*r*r)/max(1,m.sum()))
    g=2*wt*(sigmoid(z)-y)+2*m*r/max(1,m.sum())
    row=np.arange(len(p))[:,None]
    support=m&m[row,donor]&y&(donor!=np.arange(p.shape[1]))&(p>0)&(p-p[row,donor]>=.02)
    hinge=.05-2*(r-r[row,donor])
    rank=float(np.sum(np.maximum(hinge,0)*support)/max(1,support.sum()))
    if ranking:
        v=-.5*(support&(hinge>0))/max(1,support.sum())
        g+=v
        np.add.at(g,(np.broadcast_to(row,g.shape),donor),-v)
    return bce+keep+(.25*rank if ranking else 0),back(kind,w,p,st,g),dict(bce=bce,keep=keep,rank=rank,pairs=int(support.sum()))

def fit(d,design_score,epochs=6,seed=SEED):
    """One seed, same minibatches and objectives; source-design native AP + AUROC for epoch only."""
    w={k:init(k,seed) for k in TRAINED};m={k:{n:np.zeros_like(a) for n,a in v.items()} for k,v in w.items()}
    v={k:{n:np.zeros_like(a) for n,a in q.items()} for k,q in w.items()}
    best={};hist=[];rng=np.random.default_rng(seed);step=0
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(d['p']));losses={k:[] for k in w}
        for start in range(0,len(order),128):
            ix=order[start:start+128];batch={k:a[ix] for k,a in d.items()};step+=1
            for kind in w:
                l,g,_=loss(kind,w[kind],batch);losses[kind].append(l)
                for n in g:
                    gg=np.clip(g[n],-5,5);m[kind][n]=.9*m[kind][n]+.1*gg
                    v[kind][n]=.999*v[kind][n]+.001*gg*gg
                    w[kind][n]-=.003*(m[kind][n]/(1-.9**step))/(np.sqrt(v[kind][n]/(1-.999**step))+1e-8)
                    require(np.isfinite(w[kind][n]).all(),'Nonfinite optimizer state')
                if 'log_scale' in w[kind]:w[kind]['log_scale']=np.clip(w[kind]['log_scale'],-4,4)
        for kind in w:
            ap,auc=design_score(kind,w[kind])
            row=dict(method=kind,epoch=epoch,loss=float(np.mean(losses[kind])),design_AP=ap,design_AUROC=auc)
            hist.append(row);score=(ap+auc)/2
            if kind not in best or score>best[kind][0]:
                best[kind]=(score,epoch,{n:a.copy() for n,a in w[kind].items()})
            print('SOURCE',row,flush=True)
    return {k:v[2] for k,v in best.items()},hist,{k:v[1] for k,v in best.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    root=parser.parse_args().artifacts
    path=root/"native/dev_native_evidence.npz"
    require(file_digest(path)==next(x["sha256"] for x in config("files") if x["name"]==path.name),"Wrong source")
    z=read(path)
    design=source(z)
    chosen={}
    for i,v in enumerate(z["videos"]):
        if z["groups"][i] in design and (v not in chosen or z["kinds"][i]==2):
            chosen[v]=i
    windows=[slice(*z["offsets"][i:i+2]) for i in chosen.values()]
    y=np.concatenate([z["truth"][w] for w in windows])
    def score(kind,weights):
        k=np.exp(weights["log_scale"][0])
        values=np.concatenate([anomaly(z["b"][w].astype(float),z["p"][w].astype(float),k) for w in windows])
        return 100*average_precision_score(y,values),100*roc_auc_score(y,values)
    weights,history,selected=fit(read_source(root/"train")[0],score)
    import json
    dest=Path("generated")
    dest.mkdir(exist_ok=True)
    (dest/"refit.json").write_text(json.dumps({"log_scale":weights["scalar"]["log_scale"].tolist(),"epoch":selected["scalar"],"history":history},indent=2))
    print("Saved generated/refit.json")
