"""Corrected Wormhole Inference — Hayden-Preskill unscrambling."""
import sys,io,torch,time,gc,importlib.util
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')

MD=r'F:\LLM_Models\lmstudio-models\Qwen\Qwen3.6-27B';dev=torch.device('cuda')
sys.path.insert(0,'THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression')
import _paths
spec=importlib.util.spec_from_file_location('p','THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression/13_patch_model.py')
patcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(patcher)

# Load correction tape
tape_path=str(_paths.HOLO_MODELS/'qwen_27b_correction_tape.pt')
tape=torch.load(tape_path,map_location='cpu',weights_only=True)
print(f'Loaded correction tape: {len(tape)} entries',flush=True)

# Build model + patch with correction
cf=AutoConfig.from_pretrained(MD,local_files_only=True,trust_remote_code=True)
with torch.device('meta'):m=AutoModelForCausalLM.from_config(cf,trust_remote_code=True, dtype=torch.bfloat16)
ag={};asvh={}
for mn,path in _paths.MODULE_PATHS.items():
    if not path.exists():continue
    g,svh=patcher.parse_wormhole(path);ag.update(g);asvh.update(svh)

m, stats = patcher.patch_model_with_wormhole(m, ag, asvh, device=dev, corrections=tape)
patched = stats["patched"]
patcher.load_remaining(m, MD, dev)
m.eval();gc.collect();torch.cuda.empty_cache()
print(f'Patched: {patched} | GPU: {torch.cuda.memory_allocated()/1e9:.1f} GB',flush=True)

# Test
tok=AutoTokenizer.from_pretrained(MD,local_files_only=True,trust_remote_code=True)
prompts=['The meaning of life is','Artificial intelligence will','The capital of France is']
for p in prompts:
    ids=tok(p,return_tensors='pt').to(dev)
    torch.cuda.synchronize();t0=time.perf_counter()
    with torch.no_grad():out=m.generate(**ids,max_new_tokens=25,do_sample=True,temperature=0.7)
    torch.cuda.synchronize();dt=time.perf_counter()-t0
    text=tok.decode(out[0],skip_special_tokens=True)
    try:text=text.encode('ascii',errors='replace').decode('ascii')
    except:pass
    print(f'  {25/dt:.1f} tok/s | {repr(text[:120])}',flush=True)
