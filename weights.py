"""Run frozen checkpoints on aligned visual/audio features. No score files are required."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
import numpy as np

from avdr.model import ROOT, config, K, smooth, sigmoid
from verify import SPLITS, checked, measure, native_test, require, read
from tools.checksum import digest

ACOUSTIC = config('acoustics')
PROTOTYPE = np.asarray(ACOUSTIC['contrast'], np.float32)
DEFS = config('definitions')
TEXT = config('text_snapshot')


def key(s):
    return str(s).replace('\\','/').casefold()


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def audio_index(pilot,s,artifacts=None):
    base=pilot/('ucf_audio_full_out' if s=='ucf' else 'audio_full_out')
    meta=json.loads((base/'full_protocol.json').read_text(encoding='utf-8-sig'))
    require(float(meta['silence_dbfs'])==-50,'Wrong silence rule')
    for field,value in [('sample_rate',48000),('embedding_dim',512),('first_frame_index',4),('stride_frames',8),
                        ('window_seconds',2.),('hop_seconds',1.),('silence_window_seconds',.25)]:
        if field in meta:
            require(meta[field]==value,'Wrong audio geometry '+field)
    if meta['model_sha256']!=ACOUSTIC['model_sha256']:
        from preparation.encoders import CLAP_REF,CLAP_META,hashes
        require(meta.get('model_origin')=='official_full_clap' and
                meta.get('source_revision')==CLAP_META['revision'] and
                meta['model_sha256'].get('pytorch_model.bin')==CLAP_REF['source_weights_sha256'],
                'Wrong CLAP protocol')
        root=(artifacts or pilot.parent)/'encoders/clap_full'
        require(hashes(root,('config.json','preprocessor_config.json','pytorch_model.bin'))==meta['model_sha256'],
                'Official CLAP source files differ from extraction manifest')
    with (base/'full_alignment.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['dataset']==s]
    lookup={key(r['video_id']):r for r in rows}
    require(len(lookup)==len(rows),'Duplicate video ID')
    return base,lookup


def grid(vfile,afile,vid,n,eligible):
    v=np.load(vfile,allow_pickle=False).astype(np.float32,copy=False)
    with np.load(afile,allow_pickle=False) as f:
        require(key(f['video_id'])==vid and np.array_equal(f['frame_indices'],4+8*np.arange(n)), 'ID/time grid mismatch '+vid)
        m=f['audio_valid'].copy()
        a=f['audio_features'].astype(np.float32,copy=False)
        require(int(f['audio_stream_count'])>0 or not m.any(),'Missing audio stream '+vid)
    require(a.shape==v.shape==(n,512) and m.dtype==bool and m.shape==(n,), 'Feature dimensions '+vid)
    require(np.isfinite(a).all() and np.isfinite(v).all() and np.any(v) and not np.any(a[~m]), 'Invalid features '+vid)
    require(bool(m.sum()>=5)==eligible,'Audio eligibility changed '+vid)
    if not eligible:
        m[:]=False
    return v,a,m


def inputs(args,s,p):
    base,byid=audio_index(args.audio,s,args.artifacts)
    require(set(byid)==set(p['video_ids']), 'Audio inventory differs on '+s)
    lengths=np.diff(p['snippet_offsets'])
    for i,vid in enumerate(p['video_ids']):
        row=byid[vid]
        n=int(lengths[i])
        require(int(row['visual_rows'])==n and row['status'] in ('ok','no_audio','visual_only'),'Index error '+vid)
        af=(base/row['output_npz'].replace('\\','/')).resolve()
        require(af.is_relative_to(base.resolve()) and af.is_file(),'Audio file missing or outside root '+str(af))
        name=PurePosixPath(row['feature'].replace('\\','/')).name
        require(name.lower().endswith('.npy'),'Expected .npy in feature column')
        vf=args.visual/s/name
        require(vf.is_file(),'Missing visual feature '+str(vf))
        v,a,m=grid(vf,af,vid,n,bool(p['eligible'][i]))
        count=int(row['valid_audio_points'])
        require(m.sum()==(count if count>=5 else 0), 'Audio count mismatch '+vid)
        yield i,v,a,m


def load_state(path):
    import torch
    from src.models.LaGoVAD.configs import LaGoVADModelConfig, LaGoVADTrainingConfig
    from transformers import RoFormerConfig
    safe=[LaGoVADModelConfig,LaGoVADTrainingConfig,RoFormerConfig]
    if tuple(int(x) for x in torch.__version__.split('.')[:2]) >= (2,6):
        safe += [(c,'models.LaGoVAD.configs.'+c.__name__) for c in safe[:2]]
    with torch.serialization.safe_globals(safe):
        obj=torch.load(path,map_location='cpu',weights_only=True)
    state=obj.get('state_dict',obj.get('model_state_dict',obj.get('model',obj)))
    for prefix in ('module.','model.','_orig_mod.'):
        if state and all(k.startswith(prefix) for k in state):
            state={k[len(prefix):]:v for k,v in state.items()}
    return state


def load_detector(args,path):
    import torch
    from src.models.LaGoVAD import LaGoVADLightModel,LaGoVADModelConfig,LaGoVADTrainingConfig
    spec=config('visual')
    spec['model_config'].update(clip_name=str(args.text.resolve()),pretrained_weight_path=None)
    torch.manual_seed(2024)
    net=LaGoVADLightModel(LaGoVADModelConfig(**spec['model_config']),LaGoVADTrainingConfig(**spec['training_config']))
    diff=net.load_state_dict(load_state(path),strict=False)
    missing=[k for k in diff.missing_keys if not k.startswith('clip_text_model.model.')]
    require(not missing and not diff.unexpected_keys,'Checkpoint mismatch '+str(diff))
    return net.eval().requires_grad_(False).to(args.device)


def detect(model,v,prompts):
    import torch
    parts=[]
    for lo in range(0,len(v),512):
        x=torch.as_tensor(v[lo:lo+512],device=model.device)[None]
        batch={'v_feat':x,'v_feat_l':torch.tensor([x.shape[1]],device=model.device)}
        out=model(batch=batch,class_names=prompts())
        parts.append(out['cls_bin_logits'].flatten().cpu().numpy())
    b=np.concatenate(parts)
    require(b.shape==(len(v),) and np.isfinite(b).all(),'Invalid LaGoVAD logits')
    return b


def full(args,s,p,model):
    import torch
    import torch.nn.functional as F
    from src.models.LaGoVAD.verbalizer import DatasetSpecVerbalizer
    bank=DatasetSpecVerbalizer()
    bank.set_dataset(s)
    classes=p['classes'].tolist()
    parts={'visual_smooth':[],'fixed':[],'AVDR':[]}
    if args.ablation:
        state=load_state(checked(args.artifacts,'models/temporal/best_'+s+'.ckpt'))
        w,u=[state['late_audio.readout.'+k+'.weight'].to(args.device) for k in ('0','2')]
        require(tuple(w.shape)==(64,512) and tuple(u.shape)==(1,64),'Invalid correction head')
        del state
        parts['temporal']=[]
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    with torch.inference_mode():
        for i,v,a,m in inputs(args,s,p):
            b=detect(model,v,lambda:bank(classes))
            ac=np.zeros(len(v),np.float32)
            ac[m]=unit(a[m])@PROTOTYPE
            parts['visual_smooth'].append(smooth(sigmoid(b)))
            parts['fixed'].append(smooth(sigmoid(b.astype(float)+4.*ac.astype(float))))
            parts['AVDR'].append(smooth(sigmoid(b.astype(float)+4.*K*ac.astype(float))))
            if args.ablation:
                x=F.normalize(torch.as_tensor(a,device=args.device),dim=-1)
                extra=.25*F.linear(F.gelu(F.linear(x,w)),u).squeeze(-1).tanh()
                adj=(x*torch.as_tensor(PROTOTYPE,device=args.device)).sum(-1)+extra
                parts['temporal'].append(smooth(sigmoid(b.astype(float)+4*np.where(m,adj.cpu().numpy(),0.).astype(float))))
            if args.action=='smoke':
                return {'first_video_points':len(v)}
            if (i+1)%100==0: print(s,'detection',i+1,flush=True)
    signals={k:np.concatenate(q) for k,q in parts.items()}
    metrics=measure(s,p['temporal_labels'],signals,tolerance=.005)
    if getattr(args,'detection_ci',False):
        from tools.detection_ci import calculate_scores
        return dict(scores=metrics,paired=calculate_scores(s,p,signals,strict=False))
    return metrics


def vectors(args,s):
    z=read(args.artifacts/'queries'/(s+'.npz'))
    require(z['labels'].tolist()==list(DEFS[s]) and z['text'].tolist()==list(DEFS[s].values()),'Changed descriptions')
    for k in ['image_text','audio_text']:
        require(z[k].shape==(len(DEFS[s]),512) and np.isfinite(z[k]).all(),'Bad text vectors')
        np.testing.assert_allclose(np.linalg.norm(z[k],axis=1),1,atol=1e-5)
    return z['image_text'],z['audio_text']-np.asarray(ACOUSTIC['normal'],np.float32)


def alarms(args,s,p,model):
    import torch
    import torch.nn.functional as F
    image_text,audio_text=vectors(args,s)
    text=torch.as_tensor(image_text,device=args.device)
    prompts=['Normal',*DEFS[s].values()]
    idx=p['video_index']
    records=[None]*len(idx)
    labels=list(DEFS[s])
    with torch.inference_mode():
        for i,v,a,m in inputs(args,s,p):
            rows=np.flatnonzero(idx==i)
            if not len(rows):
                continue
            b=detect(model,v,lambda:prompts)
            x=F.normalize(torch.as_tensor(v,device=args.device),dim=-1)
            cols=[labels.index(p['queries'][j]) for j in rows]
            vc=(text[cols]@x.T).cpu().numpy()
            ac=unit(a[m])
            generic=np.zeros(len(v),np.float32)
            generic[m]=ac@PROTOTYPE
            for row,visual,col in zip(rows,vc,cols):
                aa=np.zeros(len(v),np.float32)
                aa[m]=ac@audio_text[col]
                records[row]=dict(v=visual,a=aa,b=b,p=generic,active=m)
            if args.action=='smoke':
                return {'first_video_points':len(v),'requests':len(rows)}
            if (i+1)%100==0: print(s,'alarm evidence',i+1,flush=True)
    require(all(r is not None for r in records),'Incomplete alarm inputs')
    starts=p['snippet_offsets']
    truth=[p['temporal_labels'][starts[i]:starts[i+1]] for i in idx]
    z={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    z.update(videos=p['video_ids'][idx],queries=p['queries'],groups=p['alarm_groups'],
             kinds=p['kinds'],truth=np.concatenate(truth),offsets=np.r_[0,np.cumsum(list(map(len,truth)))])
    return native_test(s,z,args.all_budgets)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','smoke','run'])
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('--audio',type=Path)
    parser.add_argument('--visual',type=Path)
    parser.add_argument('--text',type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--task',choices=['full','alarms','both'],default='both')
    parser.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    parser.add_argument('--ablation',action='store_true')
    parser.add_argument('--all-budgets',action='store_true')
    parser.add_argument('--detection-ci',action='store_true',help='Also calculate 5,000 fresh video/group-paired detection intervals')
    parser.add_argument('--report',type=Path)
    a=parser.parse_args()
    a.audio=a.audio or a.artifacts/'audio'
    a.visual=a.visual or a.artifacts/'visual'
    a.text=a.text or a.artifacts/'clip_text'
    tasks=['full','alarms'] if a.task=='both' else [a.task]
    output={'mode':a.action,'tasks':tasks,'device':a.device,'passed':False,'runs':{}}
    try:
        from preparation.encoders import exact,check_rebuilt_text
        if not exact(a.text,TEXT):
            check_rebuilt_text(a.text,a.artifacts)
            output['text_snapshot']='rebuilt from verified OpenAI CLIP tensors'
        else:
            output['text_snapshot']='exact archived export' 
        if a.action!='check':
            os.environ['HF_HUB_OFFLINE']='1'
            os.environ['TRANSFORMERS_OFFLINE']='1'
            sys.path.insert(0,str(ROOT/'vendor/lagovad'))
            import torch
            if a.device.startswith('cuda'):
                torch.cuda.set_device(torch.device(a.device))
            torch.set_float32_matmul_precision('high')
        for s in a.splits:
            p=read(checked(a.artifacts,'protocol/'+s+'.npz'))
            for task in tasks:
                keyname='models/target/best_'+s+'.ckpt' if task=='full' else 'models/shared/best_prevad.ckpt'
                ck=checked(a.artifacts,keyname)
                if task=='full' and a.ablation:
                    checked(a.artifacts,'models/temporal/best_'+s+'.ckpt')
                if task=='alarms':
                    vectors(a,s)
                if a.action=='check':
                    continue
                model=load_detector(a,ck)
                output['runs'][s+'_'+task]=(full if task=='full' else alarms)(a,s,p,model)
                del model
                gc.collect()
                if a.device.startswith('cuda'):
                    torch.cuda.empty_cache()
                print('OK',s,task,a.action,flush=True)
            if a.action=='check':
                n=sum(1 for _ in inputs(a,s,p))
                print('Checked audio and visual grids',s,n,flush=True)
                output['runs'][s]={'videos':n}
        output['passed']=True
    except Exception as e:
        output['error']=str(e)
        raise
    finally:
        if a.report:
            a.report.parent.mkdir(parents=True,exist_ok=True)
            a.report.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf8')
    print('PASS',a.action, a.task,' '.join(a.splits))


if __name__=='__main__':
    main()
