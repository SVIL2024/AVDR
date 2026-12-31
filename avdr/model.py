"""AVDR inference on native observations. No annotation enters the decision."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def config(name):
    return json.loads((ROOT/'configs'/(name+'.json')).read_text(encoding='utf-8-sig'))
GAIN=config('gain')
CAL=config('thresholds')
K=np.exp(GAIN['weights']['scalar']['log_scale'][0])
def top(x):
    k=min(5,len(x))
    return float(np.partition(x,len(x)-k)[-k:].mean()) if k else -np.inf
def norm(x,key):
    lo,span=CAL['scale'][key]
    return (x-lo)/span
def smooth(x):
    t=np.arange(len(x))
    lo=np.maximum(0,t-2);hi=np.minimum(t+3,len(x))
    sums=np.r_[0.,np.cumsum(x,dtype=float)]
    return (sums[hi]-sums[lo])/(hi-lo)
def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-np.asarray(x,float)))
def anomaly(b,p,k=K):
    return smooth(sigmoid(b+GAIN['lambda_test']*(p+(k-1.)*p)))
def curves(z,i):
    sl=slice(*z['offsets'][i:i+2])
    b,p,v,a=[z[key][sl].astype(float) for key in ['b','p','v','a']]
    m=z['active'][sl].astype(bool)
    if 0<m.sum()<5: raise ValueError('Check the audio eligibility mask')
    def scale(x,which):
        r=GAIN['semantic_scales'][which]
        return (x-r['lo'])/r['span']
    s=(scale(v,'V')+np.where(m,scale(a,'A'),0.))/(1.+m)
    return anomaly(b,np.where(m,p,0.)),s
def nearby(d,w):
    return np.maximum.reduce([d[np.clip(np.arange(len(d))+j,0,len(d)-1)] for j in range(-w,w+1)])
def decision(d,s,method='window_guided',budget='5/5'):
    """Return up to three zero-based locations, or [] if the request is rejected."""
    f=CAL['budgets'][budget][method]
    c=f.get('config',{})
    near=nearby(d,c.get('radius',0))
    joint=norm(s,'S')+c.get('eta',0)*norm(near,'scalar')
    loc=s
    if 'threshold' in f:
        if c:
            value=top(joint);loc=joint
        else:
            S,D=norm(top(s),'S'),norm(top(d),'scalar')
            value=S+f['beta']*D if f['scheme']=='sum' else sigmoid(S)*sigmoid(D)**f['beta']
        if not value>f['threshold']:return []
    else:
        if top(d)<=f['dn']:return []
        if method in ('guided_only','loose_joint'):
            if top(s)<=f['sx']:return []
            if method=='guided_only':loc=joint
        else:
            eligible=near>f['dn']
            if top(s[eligible])<=f['sx']:return []
            ok=eligible & (s>f['sx'])
            loc=np.where(ok,joint if c['eta'] else s,-np.inf)
    return [int(t) for t in np.argsort(-loc,kind='stable')[:3] if np.isfinite(loc[t])]
def cutoff(values,k):
    return np.sort(values)[-1-k] if len(values)>k else -np.inf
def calibrate(negatives,budget='5/5'):
    """Input triples (d,s,kind) for the source calibration requests. 0 normal, 1 mismatch."""
    r=list(negatives)
    groups=[[q for q in r if q[2]==i] for i in (0,1)]
    if not all(groups): raise ValueError('Need both kinds of negatives')
    w=CAL['budgets'][budget]['window_guided']['config']['radius']
    dn=cutoff([top(d) for d,s,i in groups[0]],len(groups[0])//10)
    cuts=[]
    for group,pct in zip(groups,map(float,budget.split('/'))):
        vals=[top(s[nearby(d,w)>dn]) for d,s,i in group if top(d)>dn]
        cuts.append(cutoff(vals,int(pct*len(group)/100)))
    return dn,max(cuts)
