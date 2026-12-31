"""Prepare AVDR reader inputs from provider data; no retraining or saved prediction files."""
import argparse
import csv
import filecmp
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing,contextmanager
import subprocess
import sys
import numpy as np

from avdr.model import config
from tools.checksum import digest
from tools.inventory import scan
from preparation import audio, encoders, protocol

SPLITS=("xd","msad","ucf")
FEATURE_DIR={"xd":"xd_features_center_crop","msad":"msad_features","ucf":"ucf_features_center_crop"}

def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+".tmp")
    pending.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    pending.replace(path)

def csv_write(path,rows):
    if not rows:raise ValueError("Empty manifest")
    pending=path.with_suffix(".tmp")
    with pending.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    pending.replace(path)

def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

@contextmanager
def lock(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(folder/".prep.sqlite3",timeout=0)) as db:
        db.execute("BEGIN EXCLUSIVE")
        yield

def stage_file(src,dst):
    if src.resolve()==dst.resolve():return
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if not src.samefile(dst) and not filecmp.cmp(src,dst,shallow=False):
            raise ValueError("Refusing to overwrite different file: "+str(dst))
        return
    try:os.link(src,dst)
    except OSError:shutil.copy2(src,dst)

def stage_models(args):
    # If the archive already has the target layout, scanning is still safe.
    hits,missing=scan(args.weights_dir,args.ablation)
    if missing:raise ValueError("Missing required paper checkpoint(s); check the Quark archive")
    for relative,src in hits.items():stage_file(src,args.artifacts/relative)

def annotation(args,s):
    p=args.annotations/(s+"_test_anno.json")
    rows=json.loads(p.read_text(encoding="utf-8-sig"))
    ids=np.array([protocol.video_key(r["video_path"]) for r in rows])
    if protocol.array_sha(ids)!=protocol.ROSTER[s]["video_order_sha256"]:
        raise ValueError(f"{s}: wrong annotation list/order: {p}")
    return rows

def locate_all(root,names):
    if not root.is_dir():raise FileNotFoundError(root)
    wanted={n.casefold() for n in names}
    if len(wanted)!=len(names):raise ValueError("Nonunique expected basenames")
    found=audio_files(root,wanted)
    result={}
    for name in names:
        paths=found.get(name.casefold(),[])
        if len(paths)==1:result[name]=paths[0];continue
        if not paths:raise FileNotFoundError(f"{root}: missing {name}")
        if all(filecmp.cmp(paths[0],p,shallow=False) for p in paths[1:]):
            result[name]=paths[0]
        else:
            raise ValueError(f"Ambiguous {name}: {paths}; select the correct dataset directory")
    return result

def audio_files(folder,names):
    out={}
    for root,dirs,files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.casefold() in names:out.setdefault(f.casefold(),[]).append(Path(root)/f)
    return out

def jobs(args,s):
    rows=annotation(args,s)
    # Features come from the provider, using the historically selected crop.
    feature_root=getattr(args,s+"_features")
    video_root=getattr(args,s+"_videos")
    if video_root is None:
        raise ValueError(f"Pass --{s}-videos with the extracted original videos")
    vnames=[Path(r["video_path"].replace("\\","/")).name for r in rows]
    fnames=[Path(r["path"].replace("\\","/").strip()).name for r in rows]
    vv=locate_all(video_root,vnames)
    ff=locate_all(feature_root,fnames)
    planned=[]
    lengths=protocol.ROSTER[s]["lengths"]
    for i,(row,v,f) in enumerate(zip(rows,vnames,fnames)):
        original=ff[f]
        if np.load(original,mmap_mode="r",allow_pickle=False).shape!=(lengths[i],512):
            raise ValueError(f"{s}: wrong visual feature grid {original}")
        staged=args.artifacts/"visual"/s/f
        stage_file(original,staged)
        planned.append(audio.Trial(s,row["video_path"],row["class_name"],vv[v],staged))
    return planned

def stamp(path):
    st=path.stat()
    return [str(path.resolve()),st.st_size,st.st_mtime_ns]

def audio_root(args,s):
    return args.artifacts/"audio"/("ucf_audio_full_out" if s=="ucf" else "audio_full_out")

def run_audio(args,s):
    planned=jobs(args,s)
    base=audio_root(args,s)
    batch=4 if s=="ucf" else 8
    with lock(base):
        # Match original CLI defaults. Every output is resumable and bound to source
        # files, the model and extraction code. No raw WAVs are retained.
        net, provenance=encoders.load_audio(args,batch)
        meta=dict(**provenance,sample_rate=audio.RATE,embedding_dim=audio.DIMENSION,
                  first_frame_index=audio.FIRST_FRAME,stride_frames=audio.STRIDE,
                  window_seconds=audio.WINDOW_SECONDS,hop_seconds=audio.HOP_SECONDS,
                  silence_dbfs=audio.SILENCE_DBFS,silence_window_seconds=audio.SILENCE_WINDOW_SECONDS,
                  code_sha256=digest(Path(audio.__file__)),encoder_code_sha256=digest(Path(encoders.__file__)))
        meta_file=base/"full_protocol.json"
        if meta_file.exists() and json.loads(meta_file.read_text(encoding="utf8"))!=meta:
            raise ValueError(f"Extraction/model settings changed; use a fresh audio folder: {base}")
        atomic_json(meta_file,meta)
        state_path=base/(s+"_progress.json")
        state=json.loads(state_path.read_text(encoding="utf8")) if state_path.is_file() else {}
        rows=[]
        for i,job in enumerate(planned,1):
            old=state.get(job.video_id,{})
            binding=[stamp(job.video),stamp(job.feature),meta,args.device,batch,str(net.torch.__version__)]
            path=base/old.get("row",{}).get("output_npz","")
            if old.get("inputs")==binding and path.is_file() and digest(path)==old.get("sha256"):
                row=old["row"]
            else:
                row=dict(dataset=s,video_id=job.video_id,class_name=job.class_name,feature=str(job.feature))
                row.update(audio.extract(job,base,net))
                if [stamp(job.video),stamp(job.feature)]!=binding[:2]:
                    raise ValueError("Input changed during extraction")
                state[job.video_id]={"inputs":binding,"row":row,"sha256":digest(base/row["output_npz"])}
                atomic_json(state_path,state)
            rows.append(row)
            print(f"{s} {i}/{len(planned)} {row['status']}: {job.video_id}",flush=True)
        eligible=[int(r["valid_audio_points"])>=5 for r in rows]
        if np.flatnonzero(eligible).tolist()!=protocol.ROSTER[s]["eligible"]:
            raise ValueError(f"{s}: extracted audio coverage differs from archive; inspect {state_path}")
        csv_write(base/(s+"_alignment.csv"),rows)
        merged=[]
        for t in (("ucf",) if s=="ucf" else ("xd","msad")):
            p=base/(t+"_alignment.csv")
            if p.is_file():merged.extend(csv_rows(p))
        csv_write(base/"full_alignment.csv",merged)
        print(f"PASS {s} audio: {sum(eligible)}/{len(rows)} eligible",flush=True)
    del net
    gc.collect()
    if args.device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()

def build_protocol(args,s):
    arr=annotation(args,s)
    root=audio_root(args,s)
    data=[r for r in csv_rows(root/"full_alignment.csv") if r["dataset"]==s]
    by={protocol.video_key(r["video_id"]):r for r in data}
    if len(by)!=len(data) or len(data)!=len(arr):raise ValueError(f"{s}: incomplete audio manifest")
    lengths=[];eligible=[]
    for x in arr:
        r=by[protocol.video_key(x["video_path"])]
        if r["class_name"]!=x["class_name"] or r["status"] not in ("ok","no_audio","visual_only"):
            raise ValueError("Invalid annotation/audio status")
        v=args.artifacts/"visual"/s/Path(r["feature"]).name
        n=len(np.load(v,mmap_mode="r",allow_pickle=False))
        ap=(root/r["output_npz"]).resolve()
        if not ap.is_relative_to(root.resolve()):raise ValueError("Unsafe audio path")
        with np.load(ap,allow_pickle=False) as z:
            if (protocol.video_key(z["video_id"])!=protocol.video_key(x["video_path"]) or
                z["audio_features"].shape!=(n,512) or z["audio_valid"].shape!=(n,) or
                not np.array_equal(z["frame_indices"],4+8*np.arange(n)) or
                int(z["audio_valid"].sum())!=int(r["valid_audio_points"])):
                raise ValueError("Wrong audio/video alignment: "+str(ap))
            eligible.append(int(z["audio_valid"].sum())>=5)
        lengths.append(n)
    arrays=protocol.assemble(s,arr,lengths,eligible)
    h=protocol.save_protocol(args.artifacts/"protocol"/(s+".npz"),s,arrays)
    print(f"PASS {s}: {len(arr)} videos, {len(arrays['kinds'])} requests, all array hashes match; archive SHA-256 {h}",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","models","download","audio","protocol","queries","all","reproduce"))
    p.add_argument("--artifacts",type=Path,default=Path("../artifacts"))
    p.add_argument("--lagovad",type=Path,default=Path("../LaGoVAD-PreVAD"))
    p.add_argument("--annotations",type=Path)
    p.add_argument("--weights-dir",type=Path)
    p.add_argument("--splits",nargs="+",choices=SPLITS,default=list(SPLITS))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--ablation",action="store_true")
    p.add_argument("--detection-ci",action="store_true",help="During reproduce, also compute fresh 5,000-draw detection intervals")
    p.add_argument("--clap-audio",type=Path,help="Optional exact archived audio-only export")
    p.add_argument("--no-download",action="store_true",help="For all: use already downloaded encoder source files")
    for s in SPLITS:
        p.add_argument("--"+s+"-videos",type=Path)
        p.add_argument("--"+s+"-features",type=Path)
    a=p.parse_args()
    reproduce=a.action=="reproduce"
    if reproduce:a.action="all"
    if len(set(a.splits))!=len(a.splits):p.error("Repeated split")
    a.artifacts=a.artifacts.resolve()
    a.lagovad=a.lagovad.resolve()
    a.annotations=(a.annotations or a.lagovad/"data/other_datasets").resolve()
    a.weights_dir=(a.weights_dir or a.artifacts/"models").resolve()
    a.openai_clip=a.artifacts/"encoders/ViT-B-16.pt"
    a.clap_full=a.artifacts/"encoders/clap_full"
    a.clip_hf=a.artifacts/"encoders/clip_hf"
    a.clip_text=a.artifacts/"clip_text"
    if a.clap_audio:a.clap_audio=a.clap_audio.resolve()
    for s in SPLITS:
        attr=s+"_features";f=getattr(a,attr)
        setattr(a,attr,(f or a.annotations/FEATURE_DIR[s]).resolve())
    if a.action in ("all","plan"):
        for s in a.splits:print("READY",s,len(jobs(a,s)),"video-feature pairs",flush=True)
    if a.action in ("all","models"):stage_models(a)
    if a.action=="download" or (a.action=="all" and not a.no_download):encoders.download_sources(a)
    if a.action in ("all","audio","queries"):
        import torch
        if a.device.startswith("cuda"):
            torch.cuda.set_device(torch.device(a.device))
        # Query inference used high precision on the authors' system; original audio
        # extraction used the default precision (reset in audio phase below).
        if a.action in ("all","audio"):
            torch.set_float32_matmul_precision("highest")
            for executable in ("ffmpeg","ffprobe"):
                if not shutil.which(executable):raise FileNotFoundError(executable+" must be on PATH")
            for s in a.splits:run_audio(a,s)
        if a.action in ("all","queries"):
            torch.set_float32_matmul_precision("high")
            encoders.make_queries(a)
    if a.action in ("all","protocol"):
        for s in a.splits:build_protocol(a,s)
    if a.action=="all":
        flags=["--ablation"] if a.ablation else []
        subprocess.run([sys.executable,str(Path(__file__).with_name("weights.py")),"check",str(a.artifacts),
                        "--splits",*a.splits,*flags],check=True)
        print("PASS prepared inputs. Run weights.py run for independent inference and reference validation.",flush=True)
        if reproduce:
            subprocess.run([sys.executable,str(Path(__file__).with_name("weights.py")),"run",str(a.artifacts),
                            "--device",a.device,"--splits",*a.splits,*flags,"--all-budgets",
                            *(["--detection-ci"] if a.detection_ci else []),
                            "--report",str(Path(__file__).parent/"generated/forward.json")],check=True)

if __name__=="__main__":
    main()
