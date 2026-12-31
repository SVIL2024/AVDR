"""Independent score and decision audit for the AVDR manuscript."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from avdr.model import ROOT, config, CAL, K, GAIN, smooth, top, decision, curves, calibrate
from evaluate import read, source
from tools.checksum import digest

SPLITS = ('xd', 'msad', 'ucf')
HASHES = {r['output']: r['sha256'] for r in config('files')}
NAMES = ('normal_fpr','mismatch_fpr','recall','RL_top1','RS_top1','RL_top3','RS_top3')
ROLES = np.array([0,1,2,2,2,2,2])


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def checked(root, key):
    f = root/key
    require(f.is_file(), 'Missing '+str(f))
    if digest(f) != HASHES[key]:
        if key.startswith("protocol/"):
            # Zip compression metadata can differ across NumPy/zlib builds; every
            # dtype, shape and array byte must still match the archived content.
            from preparation.protocol import validate_arrays
            with np.load(f,allow_pickle=False) as z:
                validate_arrays(Path(key).stem,dict(z))
            print("PASS exact protocol array hashes (different ZIP serialization)",key,flush=True)
        else:
            raise ValueError('Wrong SHA-256 for '+key)
    return f


def csv_rows(name):
    with (ROOT/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def vector_scores(z):
    """Undo the original factor of two before applying the experiment weight."""
    def logit(name):
        x = np.asarray(z[name], float)
        require(np.all((x>0)&(x<1)), name+' invalid probabilities')
        return np.log(x)-np.log1p(-x)
    b = logit('lagovad')
    p = (logit('fixed_clap')-b)/2
    g = (logit('temporal')-b)/2
    require(np.array_equal(z['temporal_off'], z['lagovad']), 'Audio-off mismatch')
    offsets = z['snippet_offsets']
    def combine(signal):
        x = 1/(1+np.exp(-(b+GAIN['lambda_test']*signal)))
        return np.concatenate([smooth(x[i:j]) for i,j in zip(offsets,offsets[1:])])
    return {'visual_smooth':combine(0.), 'fixed':combine(p),
            'temporal':combine(g), 'AVDR':combine(K*p)}


def measure(split, y, scores, tolerance=1e-6):
    metric = average_precision_score if split=='xd' else roc_auc_score
    expected = {r['comparator']:float(r['score']) for r in csv_rows('detection') if r['target']==split}
    expected['AVDR'] = next(float(r['AVDR']) for r in csv_rows('detection') if r['target']==split)
    got = {m:100*float(metric(y,q)) for m,q in scores.items()}
    print(split, 'AP' if split=='xd' else 'AUROC', {m:round(v,6) for m,v in got.items()},flush=True)
    for method, value in got.items():
        require(abs(value-expected[method])<=tolerance and f'{value:.2f}'==f'{expected[method]:.2f}',
                f'{split}/{method} expected {expected[method]}, received {value}')
    return got


def archived_points(root, split):
    z = read(checked(root,'target/'+split+'_point_predictions.npz'))
    return measure(split,z['temporal_labels'],vector_scores(z))


def trial_flags(index, kinds, trigger, loc, truths):
    """Recover all seven endpoints from returned locations, with no saved hit flags."""
    require(loc.shape==(len(index),3) and trigger.shape==index.shape,'Trial shape mismatch')
    require(np.array_equal(loc[:,0]>=0,trigger),'Inconsistent rejection sentinel')
    require(np.all(loc>=-1) and not np.any((~trigger)&(loc[:,1:]>=0).any(1)), 'Bad locations')
    wrong = set(index[(kinds==1)&trigger])
    selective = np.array([v not in wrong for v in index])
    hits = np.zeros_like(loc,dtype=bool)
    for i in np.flatnonzero(trigger):
        y = truths[i]
        valid = loc[i]>=0
        require(np.all(loc[i,valid]<len(y)), 'Location outside video')
        hits[i,valid] = y[loc[i,valid]]
    h1,h3 = hits[:,0],hits.any(1)
    return np.column_stack([trigger,trigger,trigger,h1,h1&selective,h3,h3&selective])


def roster(index,kinds,queries):
    require(len(set(zip(index,queries)))==len(index),'Repeated requests')
    for v in set(index):
        require(sorted(kinds[index==v]) in ([0,0,0],[1,1,1,2]), 'Incorrect alternatives')


def false_alarm_summary(kinds, counts):
    """Pool negative requests by count, keeping both protocol rates visible."""
    n, x = (int(np.count_nonzero(kinds == role)) for role in (0, 1))
    a, b = map(int, counts[:2])
    require(n > 0 and x > 0 and 0 <= a <= n and 0 <= b <= x, 'Invalid request counts')
    def rate(hits, total):
        return dict(hits=hits, total=total, percent=100.0 * hits / total)
    return dict(ordinary=rate(a, n), mismatch=rate(b, x), pooled=rate(a+b, n+x))


def check_counts(split, budget, kinds, flags):
    limits = tuple(map(float,budget.split('/')))
    refs = {r['method']:r for r in csv_rows('alarm_metrics') if r['split']==split
            and (float(r['budget_normal']),float(r['budget_mismatch']))==limits}
    mask = kinds[:,None]==ROLES
    totals = mask.sum(0)
    result = {}
    for m,x in flags.items():
        counts = (mask & x).sum(0)
        for j,k in enumerate(NAMES):
            want=(int(refs[m][k+'_hits']),int(refs[m][k+'_total']))
            require((counts[j],totals[j])==want,
                    f'{split} {budget} {m} {k} got {counts[j]}/{totals[j]} expected {want}')
        result[m]=[int(v) for v in counts]
    if budget=='5/5':
        print(split, '5/5 AVDR',dict(zip(NAMES,result['window_guided'])),flush=True)
        rates = false_alarm_summary(kinds, result['window_guided'])
        print(split, 'AVDR false alarms', ', '.join(
            f"{label} {r['hits']}/{r['total']} ({r['percent']:.2f}%)" for label, r in rates.items()))
    return result


def paired_controls(split,groups,kinds,flags):
    """Use the same source-group draws for all 5/5 comparisons."""
    _,g = np.unique(groups,return_inverse=True)
    g=g.ravel()
    n = int(g.max())+1
    den = np.zeros((n,3))
    np.add.at(den,g,kinds[:,None]==np.arange(3))
    names=list(flags)
    count = np.zeros((n,len(names)))
    np.add.at(count,g,np.column_stack([flags[m][:,4] & (kinds==2) for m in names]))
    rng=np.random.default_rng(2024)
    weights=[]
    while len(weights)<5000:
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        if (w@den>0).all():
            weights.append(w)
    W=np.stack(weights)
    rates=100*(W@count)/(W@den)[:,2:3]
    base=names.index('window_guided')
    ci={}
    rows = [r for r in csv_rows('alarm_paired') if r['split']==split and r['candidate']=='window_guided'
            and r['metric']=='RS_top1' and float(r['budget_normal'])==float(r['budget_mismatch'])==5]
    for row in rows:
        m=row['baseline']
        if m not in names:
            continue
        vals=rates[:,base]-rates[:,names.index(m)]
        limits=np.percentile(vals,[2.5,97.5])
        np.testing.assert_allclose(limits,[float(row['ci_low']),float(row['ci_high'])],rtol=0,atol=1e-7)
        ci[m]=limits.tolist()
    require('loose_joint' in ci,'Missing global-dual comparison')
    print(split,'5,000 paired draws, AVDR minus global dual CI',np.round(ci['loose_joint'],3))
    return ci


def archived_decisions(root,s):
    p=read(checked(root,'protocol/'+s+'.npz'))
    a=read(checked(root,'decisions/'+s+'.npz'))
    idx,kinds=p['video_index'],p['kinds']
    roster(idx,kinds,p['queries'])
    offsets=p['snippet_offsets']
    y=[p['temporal_labels'][offsets[i]:offsets[i+1]] for i in idx]
    flags={str(m):trial_flags(idx,kinds,a['trigger'][:,j],a['locations'][:,j],y)
           for j,m in enumerate(a['methods'])}
    require(set(flags)==set(CAL['budgets']['5/5']), 'Incomplete method set')
    counts=check_counts(s,'5/5',kinds,flags)
    return dict(counts=counts,
                avdr_false_alarms_5_5=false_alarm_summary(kinds, counts['window_guided']),
                paired=paired_controls(s,p['alarm_groups'],kinds,flags))


def native_test(s,z,all_limits=False):
    ids,kinds=z['videos'],z['kinds']
    roster(ids,kinds,z['queries'])
    seq=[curves(z,i) for i in range(len(ids))]
    truth=[z['truth'][i:j] for i,j in zip(z['offsets'],z['offsets'][1:])]
    best=np.array([top(q) for d,q in seq])
    def rank(x):
        return sum(bool(x[i]>x[(ids==ids[i])&(kinds==1)].max()) for i in np.flatnonzero(kinds==2))
    ranks={'semantic_raw_VA':rank(best)}
    if 'archive_score' in z:
        ranks['archived_clip']=rank(z['archive_score'])
    for r in csv_rows('query_rank'):
        if r['split']==s and r['method'] in ranks:
            require(ranks[r['method']]==round(float(r['strict_query_top1'])*int(r['videos'])/100),s+' rank mismatch')
    output={'rank':ranks}
    for budget in (CAL['budgets'] if all_limits else ['5/5']):
        flags={}
        for m in CAL['budgets'][budget]:
            loc=np.full((len(ids),3),-1,int)
            for i,(d,q) in enumerate(seq):
                at=decision(d,q,m,budget)
                loc[i,:len(at)]=at
            flags[m]=trial_flags(ids,kinds,loc[:,0]>=0,loc,truth)
        output[budget]=check_counts(s,budget,kinds,flags)
        if budget=='5/5':
            output['avdr_false_alarms_5_5']=false_alarm_summary(kinds, output[budget]['window_guided'])
            output['paired']=paired_controls(s,z['groups'],kinds,flags)
    if all_limits:
        output['budget_summary']=check_integrals(s,output,kinds)
    return output


def check_integrals(split,output,kinds):
    limits=[(b,*map(float,b.split('/'))) for b in CAL['budgets']]
    sym=sorted((n,b) for b,n,x in limits if n==x)
    counts=np.bincount(kinds.astype(int),minlength=3)
    refs={r['method']:r for r in csv_rows('budget_integral') if r['split']==split}
    result={}
    for m in CAL['budgets']['5/5']:
        passed=sum(100*output[b][m][0]<=n*counts[0]+1e-8 and
                   100*output[b][m][1]<=x*counts[1]+1e-8 for b,n,x in limits)
        y=[(n,100*output[b][m][4]/counts[2]) for n,b in sym]
        area=sum((x2-x1)*(y1+y2)/2 for (x1,y1),(x2,y2) in zip(y,y[1:]))/(y[-1][0]-y[0][0])
        require(abs(float(refs[m]['RS_top1'])-area)<1e-7 and int(refs[m]['budgets_passed'])==passed,
                'Budget comparison failed '+split+' '+m)
        result[m]={'mean':float(area),'passed':int(passed)}
    return result


def check_native(root,all_limits):
    z=read(checked(root,'native/dev_native_evidence.npz'))
    design=source(z)
    neg=[(*curves(z,i),int(k)) for i,k in enumerate(z['kinds']) if k in (0,1) and z['groups'][i] not in design]
    require(len(neg)==1170,'Unexpected calibration sample')
    for budget in CAL['budgets']:
        f=CAL['budgets'][budget]['window_guided']
        np.testing.assert_allclose(calibrate(neg,budget),[f['dn'],f['sx']],atol=1e-8,rtol=0)
    print('Verified 15 source calibration pairs')
    return {s:native_test(s,read(checked(root,'native/'+s+'_native_evidence.npz')),all_limits) for s in SPLITS}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['points','decisions','replay','native'])
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('--all-budgets',action='store_true')
    parser.add_argument('--report',type=Path)
    a=parser.parse_args()
    if a.all_budgets and a.mode!='native':
        parser.error('--all-budgets requires native')
    report={'mode':a.mode,'version':'18.12','passed':False,'checkpoint_forward':False}
    try:
        if a.mode in ('points','replay'):
            report['scores']={s:archived_points(a.artifacts,s) for s in SPLITS}
        if a.mode in ('decisions','replay'):
            report['decisions_5_5']={s:archived_decisions(a.artifacts,s) for s in SPLITS}
        if a.mode=='native':
            report['evidence']=check_native(a.artifacts,a.all_budgets)
        report['passed']=True
    except Exception as e:
        report['error']=str(e)
        raise
    finally:
        if a.report:
            a.report.parent.mkdir(parents=True,exist_ok=True)
            a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print('PASS', a.mode, 'No checkpoint inference was performed.')


if __name__=='__main__':
    main()
