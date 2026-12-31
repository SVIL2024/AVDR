"""Replay recorded configurations. Does not train a model or choose target parameters."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from avdr.model import ROOT,config,curves,decision,anomaly,calibrate,CAL
from tools.checksum import digest
def read(p):
    with np.load(p,allow_pickle=False) as fp:return dict(fp)
def metrics(split,z,method,budget):
    rows=[];bad=set()
    for i,v in enumerate(z['videos']):
        d,s=curves(z,i)
        loc=decision(d,s,method,budget)
        kind=int(z['kinds'][i]);sl=slice(*z['offsets'][i:i+2])
        if kind==1 and loc:bad.add(v)
        rows.append((v,kind,bool(loc),bool(loc and z['truth'][sl][loc[0]])))
    n=[x for x in rows if x[1]==0];m=[x for x in rows if x[1]==2];other=[x for x in rows if x[1]==1]
    if len(other)!=3*len(m) or not n or not m: raise ValueError('Check query roster')
    return [sum(x[2] for x in g) for g in [n,other,m]]+[sum(x[3] for x in m),sum(x[3] and x[0] not in bad for x in m)]
def scores(split,z,mode):
    if mode=='shared':a=z['scalar']
    else:
        def logit(p):
            if np.any((p<=0)|(p>=1)): raise ValueError('Saturated prediction')
            return np.log(p)-np.log1p(-p)
        b=logit(z['lagovad'].astype(float));p=(logit(z['fixed_clap'].astype(float))-b)/2
        o=z['snippet_offsets']
        a=np.concatenate([anomaly(b[i:j],p[i:j]) for i,j in zip(o,o[1:])])
    return 100*(average_precision_score if split=='xd' else roc_auc_score)(z['temporal_labels'],a)
def source(z):
    ids=np.unique(z['groups'])
    order=sorted(ids,key=lambda v:hashlib.sha256(('decoupled-2024|'+str(v)).encode()).digest())
    design=set(order[:int(.65*len(ids))])
    return design
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=['target','shared','native','calibrate'])
    a.add_argument('folder',type=Path,help='folder containing the requested NPZ files')
    a.add_argument('--budget',choices=CAL['budgets'],default='5/5')
    a.add_argument('--method',choices=CAL['budgets']['5/5'],default='window_guided')
    o=a.parse_args()
    expected={p['output']:p['sha256'] for p in config('files')}
    for split in (['dev'] if o.mode=='calibrate' else ['xd','msad','ucf']):
        key='native' if o.mode=='calibrate' else o.mode
        path=o.folder/(split+dict(target='_point_predictions.npz',shared='_scalar_full_points.npz',native='_native_evidence.npz')[key])
        if digest(path)!=expected[key+'/'+path.name]:raise ValueError('Wrong file or changed bytes: '+str(path))
        z=read(path)
        if o.mode=='calibrate':
            design=source(z)
            neg=[(*curves(z,i),int(k)) for i,k in enumerate(z['kinds']) if k in (0,1) and z['groups'][i] not in design]
            got=calibrate(neg,o.budget)
            f=CAL['budgets'][o.budget]['window_guided']
            print('source cutoffs',got)
            np.testing.assert_allclose(got,[f['dn'],f['sx']],atol=1e-8,rtol=0)
        elif key=='native':
            got=metrics(split,z,o.method,o.budget)
            with (ROOT/'results/alarm_metrics.csv').open(encoding='utf-8-sig') as fp:
                row=next(r for r in csv.DictReader(fp) if r['split']==split and r['method']==o.method and
                    [float(r[c]) for c in ('budget_normal','budget_mismatch')]==list(map(float,o.budget.split('/'))))
            want=[int(row[c+'_hits']) for c in ['normal_fpr','mismatch_fpr','recall','RL_top1','RS_top1']]
            print(split,'normal, mismatch, accepted, located, selective:',got)
            if got!=want:raise ValueError(f'Archived counts are {want}')
        else:
            print(split,'AP' if split=='xd' else 'AUROC',f'{scores(split,z,key):.4f}%')
