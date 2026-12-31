"""Construct the exact evaluation roster from official annotations and local feature grids."""
import hashlib
from pathlib import Path, PurePosixPath
import numpy as np
from avdr.model import config
from tools.checksum import digest

ROSTER = config("protocol_roster")
DEFINITIONS = config("definitions")
FIELDS = ("video_ids","groups","eligible","snippet_offsets","temporal_labels",
          "classes","video_index","queries","kinds","alarm_groups")

def video_key(s):
    return str(s).replace("\\","/").casefold()

def array_sha(arr):
    arr=np.ascontiguousarray(arr)
    h=hashlib.sha256()
    h.update(arr.dtype.str.encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    return h.hexdigest()

def validate_arrays(split, arrays):
    expected=ROSTER[split]["arrays"]
    if set(arrays)!=set(FIELDS):
        raise ValueError(f"{split}: wrong protocol fields")
    for key in FIELDS:
        if array_sha(arrays[key]) != expected[key]:
            raise ValueError(f"{split}: reference protocol content differs: {key}")
    return True

def label_grid(spans, n):
    raw=np.asarray(spans,dtype=np.float64).reshape(-1,2)
    if not np.isfinite(raw).all() or np.any(raw<0):
        raise ValueError("Invalid annotation span")
    raw[:,1]=np.minimum(raw[:,1],1.)
    raw=raw[raw[:,0]<raw[:,1]]
    y=np.zeros(n,dtype=bool)
    # np.float32 * Python int, exactly as in the original truth_for().
    for lo,hi in np.rint(np.asarray(raw,np.float32)*int(n)).astype(int):
        y[lo:hi]=True
    return y

def assemble(split, annotations, lengths, eligible):
    meta=ROSTER[split]
    ids=np.array([video_key(r["video_path"]) for r in annotations])
    if len(set(ids))!=len(ids) or array_sha(ids)!=meta["video_order_sha256"]:
        raise ValueError(f"{split}: original test order/IDs differ")
    if list(lengths)!=meta["lengths"]:
        raise ValueError(f"{split}: visual grid length(s) differ")
    eligible=np.asarray(eligible,dtype=bool)
    if np.flatnonzero(eligible).tolist()!=meta["eligible"]:
        raise ValueError(f"{split}: audio eligibility differs from the paper. Inspect extraction; do not force masks.")
    groups=np.array([PurePosixPath(v).stem.split("__#")[0] for v in ids]) if split=="xd" else ids.copy()
    req=meta["requests"]
    index=np.array([i for i,_,_ in req],dtype=np.int64)
    queries=np.array([q for _,q,_ in req])
    roles=np.array([k for _,_,k in req],dtype=meta["roles_dtype"])
    alarm_groups=groups[index] if split=="xd" else np.array([PurePosixPath(ids[i]).stem for i in index])
    for i,q,k in req:
        label=annotations[i]["class_name"]
        if q not in DEFINITIONS[split] or (k==0 and label!="Normal") or (k==2 and label!=q) or (k==1 and (label=="Normal" or label==q)):
            raise ValueError(f"{split}: request/annotation mismatch at video index {i}")
    offsets=np.cumsum([0]+list(lengths),dtype=np.int64)
    arrays=dict(video_ids=ids,groups=groups,eligible=eligible,snippet_offsets=offsets,
                temporal_labels=np.concatenate([label_grid(r["anomaly_span"],n) for r,n in zip(annotations,lengths)]),
                classes=np.array(meta["classes"]),video_index=index,queries=queries,kinds=roles,alarm_groups=alarm_groups)
    validate_arrays(split, arrays)
    return arrays

def save_protocol(path, split, arrays):
    validate_arrays(split, arrays)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**{k: arrays[k] for k in FIELDS})
    tmp.replace(path)
    return digest(path)
