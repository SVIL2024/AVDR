"""Fetch the official encoders, or use the archived exports, and recreate query embeddings.

The official full CLAP weights and OpenAI projected CLIP weights are checked before
loading. The original audio-only/text-only export byte hashes remain supported.
Rebuilt text serialization is verified from the original OpenAI learned tensors.
"""
import gc
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from avdr.model import config
from tools.checksum import digest
from .audio import Clap

CLAP_REF=config("query_text_reference")
CLAP_META=config("final_clap_prompt_bank")
CLAP_ORIGINAL=config("acoustics")["model_sha256"]
TEXT_ORIGINAL=config("text_snapshot")
CLIP_SHA=config("provenance")["projected_clip_sha256"]
DEFS=config("definitions")

def hashes(folder, names):
    return {name:digest(folder/name) for name in names}

def exact(folder, expected):
    return all((folder/n).is_file() and digest(folder/n)==h for n,h in expected.items())

def full_clap(folder):
    if digest(folder/"pytorch_model.bin")!=CLAP_REF["source_weights_sha256"]:
        raise ValueError("Wrong full CLAP weight SHA-256 (use the pinned official revision)")
    cfg=json.loads((folder/"config.json").read_text(encoding="utf8"))
    if cfg.get("model_type")!="clap" or not isinstance(cfg.get("text_config"),dict) or not isinstance(cfg.get("audio_config"),dict):
        raise ValueError("Full CLAP config required, not an audio-only export")
    return cfg

def strict_tower(folder, kind):
    import torch
    from transformers import ClapConfig, ClapAudioModelWithProjection, ClapTextModelWithProjection
    cfg=ClapConfig.from_dict(full_clap(folder))
    net=(ClapAudioModelWithProjection(cfg.audio_config) if kind=="audio" else ClapTextModelWithProjection(cfg.text_config))
    src=torch.load(folder/"pytorch_model.bin",map_location="cpu",weights_only=True)
    state={}
    parameters=set(dict(net.named_parameters()))
    for key,ref in net.state_dict().items():
        if key in src and src[key].shape==ref.shape:
            state[key]=src[key]
        elif key not in parameters and key.endswith((".position_ids",".token_type_ids")):
            state[key]=ref
        else:
            raise ValueError(f"Missing or incompatible CLAP {kind} tensor: {key}")
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)

class FullAudio(Clap):
    def __init__(self, folder, device, batch):
        import torch
        from transformers import AutoFeatureExtractor
        self.torch=torch
        self.device=device
        self.encoder=strict_tower(folder,"audio").to(device)
        self.extractor=AutoFeatureExtractor.from_pretrained(str(folder),local_files_only=True)
        if self.extractor.sampling_rate!=48000 or self.encoder.config.projection_dim!=512:
            raise ValueError("Wrong CLAP geometry")
        self.batch=batch
        self.name=CLAP_META["repo"]
        self.revision=CLAP_META["revision"]

def load_audio(args,batch):
    local=args.clap_audio
    if local is not None:
        if not exact(local,CLAP_ORIGINAL):
            raise ValueError("The supplied audio-only export differs; use the official full CLAP instead")
        return Clap(str(local),args.device,batch),dict(model_sha256=CLAP_ORIGINAL,model_origin="archived_audio_export")
    folder=args.clap_full
    full_clap(folder)
    files=hashes(folder,("config.json","preprocessor_config.json","pytorch_model.bin"))
    return FullAudio(folder,args.device,batch),dict(model_sha256=files,model_origin="official_full_clap",
                                                   source_revision=CLAP_META["revision"])

def import_original_clip(lagovad):
    # Load the upstream CLIP package in isolation, without importing LaGoVAD's training code.
    path=lagovad/"src/models/clip"
    spec=importlib.util.spec_from_file_location("avdr_pretrained_clip",path/"__init__.py",
                                               submodule_search_locations=[str(path)])
    if spec is None or spec.loader is None or not (path/"__init__.py").is_file():
        raise FileNotFoundError("Missing LaGoVAD src/models/clip; clone the upstream repository")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module

def download_sources(args):
    from huggingface_hub import snapshot_download
    args.clap_full.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=CLAP_META["repo"],revision=CLAP_META["revision"],
                      local_dir=str(args.clap_full),
                      allow_patterns=["config.json","pytorch_model.bin","preprocessor_config.json",
                                      "tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"])
    full_clap(args.clap_full)
    # Need only the text config and tokenizer: learned text tensors are copied from the
    # hash-verified official OpenAI ViT-B/16 checkpoint, not a random HF initialization.
    args.clip_hf.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id="openai/clip-vit-base-patch16",local_dir=str(args.clip_hf),
                      allow_patterns=["config.json","tokenizer.json","tokenizer_config.json",
                                      "special_tokens_map.json","vocab.json","merges.txt"])
    if not args.openai_clip.is_file():
        mod=import_original_clip(args.lagovad)
        model_dir=args.openai_clip.parent
        model_dir.mkdir(parents=True,exist_ok=True)
        mod.clip._download(mod.clip._MODELS["ViT-B/16"],str(model_dir))
    if digest(args.openai_clip)!=CLIP_SHA:
        raise ValueError("Wrong official OpenAI ViT-B/16 SHA-256")

def original_clip(args):
    if digest(args.openai_clip)!=CLIP_SHA:
        raise ValueError("Wrong official OpenAI ViT-B/16 SHA-256")
    mod=import_original_clip(args.lagovad)
    model,_=mod.load(str(args.openai_clip),device="cpu",jit=False)
    return mod,model.float().eval().requires_grad_(False)

def map_clip_state(source, target):
    """Convert the OpenAI text tower to the exact HF parameter layout."""
    out={}
    def assign(dst,src,value=None):
        if dst not in target:
            raise ValueError("Unexpected HF text tensor "+dst)
        x=source[src] if value is None else value
        if target[dst].shape!=x.shape:
            raise ValueError("CLIP shape "+dst)
        out[dst]=x.detach().cpu()
    prefix="text_model."
    assign(prefix+"embeddings.token_embedding.weight","token_embedding.weight")
    assign(prefix+"embeddings.position_embedding.weight","positional_embedding")
    for p in ("weight","bias"):
        assign(prefix+"final_layer_norm."+p,"ln_final."+p)
    for i in range(12):
        a=f"transformer.resblocks.{i}."
        b=prefix+f"encoder.layers.{i}."
        for suf in ("weight","bias"):
            for j,k in enumerate(("q_proj","k_proj","v_proj")):
                v=source[a+"attn.in_proj_"+suf].chunk(3,dim=0)[j]
                assign(b+"self_attn."+k+"."+suf,"",v)
            for dst,src in (("self_attn.out_proj","attn.out_proj"),("layer_norm1","ln_1"),
                            ("layer_norm2","ln_2"),("mlp.fc1","mlp.c_fc"),("mlp.fc2","mlp.c_proj")):
                assign(b+dst+"."+suf,a+src+"."+suf)
    for k,v in target.items():
        if k not in out:
            if not k.endswith(".position_ids"):
                raise ValueError("Unmapped CLIP learned tensor "+k)
            out[k]=v
    return out

def prepare_clip_text(args, clip, mod):
    from transformers import CLIPTextConfig,CLIPTextModel,AutoTokenizer
    dest=args.clip_text
    if exact(dest,TEXT_ORIGINAL):
        print("Using exact archived CLIP text snapshot",flush=True)
        return
    if (dest/"avdr_rebuilt.json").is_file():
        check_rebuilt_text(dest,args.artifacts)
        print("Using previously rebuilt CLIP text tower",flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("CLIP text output already exists but differs from archive. Move it aside or use a fresh directory.")
    # Validate tokenizer vocabulary/merge order separately from serialization metadata.
    if not all(digest(args.clip_hf/name)==TEXT_ORIGINAL[name] for name in ("merges.txt","vocab.json")):
        # The same vocabulary may have different JSON formatting. Compare with
        # the original BPE vocabulary and order, not just a filename.
        tok=mod.clip._tokenizer
        vocab=json.loads((args.clip_hf/"vocab.json").read_text(encoding="utf8"))
        merges=(args.clip_hf/"merges.txt").read_text(encoding="utf8").splitlines()
        pairs=[tuple(x.split()) for x in merges if x.strip() and not x.startswith("#")]
        if vocab!=tok.encoder or any(len(x)!=2 for x in pairs) or dict(zip(pairs,range(len(pairs))))!=tok.bpe_ranks:
            raise ValueError("Official tokenizer vocabulary/merge order differs from original OpenAI BPE")
    cfg=CLIPTextConfig.from_pretrained(str(args.clip_hf),local_files_only=True)
    if (cfg.hidden_size,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.max_position_embeddings,cfg.hidden_act)!=(512,12,8,77,"quick_gelu"):
        raise ValueError("Unexpected official CLIP text architecture")
    net=CLIPTextModel(cfg)
    net.load_state_dict(map_clip_state(clip.state_dict(),net.state_dict()),strict=True)
    dest.mkdir(parents=True,exist_ok=True)
    net.save_pretrained(str(dest),safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.clip_hf),local_files_only=True).save_pretrained(str(dest))
    sha=hashes(dest,TEXT_ORIGINAL)
    (dest/"avdr_rebuilt.json").write_text(json.dumps(dict(source_sha256=CLIP_SHA,
        conversion="openai_clip_vit_b16_text_v1",tokenizer_semantics_checked=True,files=sha),indent=2)+"\n",encoding="utf8")
    print("Rebuilt CLIP text tower from original OpenAI tensors; archival byte match:",sha==TEXT_ORIGINAL,flush=True)

def make_queries(args):
    import torch
    from transformers import AutoTokenizer,RobertaTokenizerFast
    from torch.nn.functional import normalize
    mod,clip=original_clip(args)
    prepare_clip_text(args,clip,mod)
    clip=clip.to(args.device)
    visual={}
    with torch.inference_mode():
        for s in args.splits:
            x=mod.tokenize(list(DEFS[s].values()),truncate=True).to(args.device)
            v=clip.encode_text(x)
            if isinstance(v,dict):
                v=v["pooler_output"]
            visual[s]=normalize(v.float(),dim=-1).cpu().numpy()
    del clip
    gc.collect()
    if args.device.startswith("cuda"):torch.cuda.empty_cache()
    try:
        tok=AutoTokenizer.from_pretrained(str(args.clap_full),local_files_only=True)
    except (ValueError,OSError):
        tok=RobertaTokenizerFast.from_pretrained(str(args.clap_full),local_files_only=True)
    tower=strict_tower(args.clap_full,"text").float().to(args.device)
    # Match the original UCF CLAP text-bank batch order and then use the archived
    # exact target prompt vectors for XD/MSAD. These are text prompt parameters,
    # not media-derived dataset features.
    entries=[(s,k,q) for s in ("prevad","xd","msad","ucf") for k,q in DEFS[s].items()]
    texts=list(dict.fromkeys(q for _,_,q in entries))
    result={}
    with torch.inference_mode():
        for off in range(0,len(texts),32):
            batch=texts[off:off+32]
            x=tok(batch,padding=True,truncation=True,max_length=77,return_tensors="pt")
            vec=normalize(tower(input_ids=x["input_ids"].to(args.device),
                                attention_mask=x["attention_mask"].to(args.device)).text_embeds.float(),dim=-1)
            result.update(zip(batch,vec.cpu().numpy()))
    known=CLAP_REF["datasets"]
    checks=[]
    for s,k,q in entries:
        if s=="ucf":continue
        ref=known["dev" if s=="prevad" else s][k]
        if ref["definition"]!=q:raise ValueError("Changed query definitions")
        checks.append(float(np.asarray(ref["embedding"],np.float32)@result[q]))
    if min(checks)<.9999:raise ValueError("CLAP text reproduction cosine mismatch")
    print("CLAP text cross-check minimum cosine",min(checks),flush=True)
    out=args.artifacts/"queries"
    out.mkdir(parents=True,exist_ok=True)
    for s in args.splits:
        vectors=np.asarray([known[s][k]["embedding"] if s in known else result[q] for k,q in DEFS[s].items()],np.float32)
        np.savez_compressed(out/(s+".npz"),labels=np.array(list(DEFS[s])),text=np.array(list(DEFS[s].values())),
                            image_text=visual[s],audio_text=vectors)
    del tower
    gc.collect()
    if args.device.startswith("cuda"):torch.cuda.empty_cache()

def check_rebuilt_text(text,artifacts):
    """Accept a regenerated export only with the original source hash and file binding."""
    meta=json.loads((text/"avdr_rebuilt.json").read_text(encoding="utf8"))
    if meta.get("conversion")!="openai_clip_vit_b16_text_v1" or meta.get("source_sha256")!=CLIP_SHA:
        raise ValueError("Unrecognized text conversion")
    src=artifacts/"encoders"/"ViT-B-16.pt"
    if digest(src)!=CLIP_SHA:
        raise ValueError("Keep hash-verified source CLIP at artifacts/encoders/ViT-B-16.pt")
    if set(meta["files"])!=set(TEXT_ORIGINAL) or hashes(text,TEXT_ORIGINAL)!=meta["files"]:
        raise ValueError("Rebuilt CLIP text file changed")
    if not meta.get("tokenizer_semantics_checked") and any(meta["files"][k]!=TEXT_ORIGINAL[k] for k in ("merges.txt","vocab.json")):
        raise ValueError("Rebuilt tokenizer differs")
