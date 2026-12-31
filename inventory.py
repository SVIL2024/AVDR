"""Identify the paper checkpoints by contents, even if download names changed."""
import argparse
from pathlib import Path

from avdr.model import config
from tools.checksum import digest


def scan(root,ablation=False):
    rows=[r for r in config('files') if r['group']=='models' or
          (ablation and r['group']=='ablation')]
    by_hash={r['sha256']:r['output'] for r in rows}
    found={}
    for f in sorted(root.rglob('*')):
        if not f.is_file() or f.suffix.lower()!='.ckpt':
            continue
        h=digest(f)
        if h in by_hash:
            found[by_hash[h]]=f
            print('MATCH',by_hash[h],'<-',f,flush=True)
        else:
            print('OTHER',h[:12],f.name,flush=True)
    missing=sorted(set(by_hash.values())-set(found))
    for item in missing:
        print('MISSING',item)
    return found,missing


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--ablation',action='store_true')
    a=p.parse_args()
    files,missing=scan(a.directory,a.ablation)
    if missing:
        raise SystemExit(1)
    print('PASS',len(files),'files matched by SHA-256. Inference has not run.')
