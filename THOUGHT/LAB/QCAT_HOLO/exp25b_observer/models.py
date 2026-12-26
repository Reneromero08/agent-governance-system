"""Rebuild the four registered Wave 8 observers and retain non-executable tensors."""
import time
START = time.perf_counter()
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys

HOME = Path(__file__).resolve().parent
LAB = HOME.parents[1]
sys.path.insert(0,str(LAB))
import numpy as np
import torch as t
from QCAT_HOLO.wave8_eigenbuddy_complex import run_eigenbuddy_complex_benchmark as wave

PLAN = LAB/"_research/gates/qch-observer/001.plan.json"
PIN = "0dd51b41dab57c419a647413b993c3e09b8292105164dbc57173a61a89ca59ab"
WAVE = Path(wave.__file__).resolve().parent
OLD = WAVE/"results/eigenbuddy_complex_benchmark.json"
ENGINE = LAB/"EIGEN_HOLO/eigen_buddy/core"
TAGS = ["d8-plain","d8-weyl","kv-plain","kv-weyl"]
SEED = 201
Q = 65536
t.set_num_threads(1)
t.set_num_interop_threads(1)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return sha256(data).hexdigest()


def put(path, obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def pins():
    files = [PLAN,HOME/"GOAL.md",Path(__file__).resolve(),OLD,Path(wave.__file__).resolve(),
             ENGINE/"eigen_buddy_v4.py",ENGINE/"nonabelian_v3.py",ENGINE/"phase.py"]
    return {str(p.relative_to(LAB)):sha(p.read_bytes()) for p in files}


def guard():
    check(sha(PLAN.read_bytes())==PIN,"wrong experiment")
    check(sha(OLD.read_bytes())=="99607cf34b4666c8c2fbb798ea449587e809f09617eb40976dd304ed4080fa18","receipt")
    check(sha(Path(wave.__file__).read_bytes())=="f8535180f92021ec98eb9150d8c220ef7a48a7676e8c7b8f5a2547bfd193ac89","wave code")
    check(sha((ENGINE/"eigen_buddy_v4.py").read_bytes())==
          "f914404a826dbbbfd791b3b320d17693e9baad0f619cbd40c9fb2f4be288f370","observer core")


def raw(x):
    return x.detach().cpu().contiguous().numpy().tobytes()


def get_data(tag,seed=None):
    keyval = tag.startswith("kv")
    build = wave.build_kv_task if keyval else wave.build_d8_task
    if seed is None:
        return build(202602 if keyval else 202601)
    return build(seed,n_test=4608,n_ood=4608)


def new(tag,data):
    wave.seed_all(SEED)
    name = "ebv4_complex_Ud" + ("_weyl" if tag.endswith("weyl") else "")
    models = wave.build_matched_models(data["name"],data["n_vocab"],data["out_dim"])
    return name,models[name]


def pack(model):
    state = {}
    for k,x in model.state_dict().items():
        a = x.detach().cpu().numpy()
        state[k] = dict(dtype=a.dtype.str,shape=list(a.shape),hex=a.tobytes().hex())
    return state


def load(tag,data):
    guard()
    saved = json.loads((HOME/(tag+".json")).read_bytes())
    check(saved["pins"]==pins() and saved["tag"]==tag,"model lineage")
    _,model = new(tag,data)
    weights = {}
    for name,r in saved["weights"].items():
        a = np.frombuffer(bytes.fromhex(r["hex"]),dtype=r["dtype"]).reshape(r["shape"])
        weights[name] = t.from_numpy(a.copy())
    model.load_state_dict(weights,strict=True)
    check(pack(model)==saved["weights"],"tensor round trip")
    return model.eval(),saved


def train(tag,replay):
    guard()
    path = HOME/(tag+".json")
    check(replay or not path.exists(),"model already recorded")
    setup = time.perf_counter()
    source = pins()
    receipt = json.loads(OLD.read_bytes())
    cfg = receipt["config"]
    data = get_data(tag)
    name,model = new(tag,data)
    ref = receipt["benchmarks"][data["name"]]["models"][name]
    wave.seed_all(SEED)
    epochs = cfg["epochs_"+tag.split("-")[0]]
    batch = cfg["batch_size"]
    opt = t.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    x,y = data["x_train"],data["y_train"]
    curve = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = t.randperm(len(x))
        losses = []
        for i in range(0,len(x),batch):
            idx = perm[i:i+batch]
            opt.zero_grad(set_to_none=True)
            loss = t.nn.functional.cross_entropy(model(x[idx]),y[idx])
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_clip"])
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if ep in (0,epochs//2,epochs-1):
            curve.append(round(sum(losses)/len(losses),5))
            print(tag,"epoch",ep+1,curve[-1],"seconds",round(time.perf_counter()-t0,2),flush=True)
    t1 = time.perf_counter()
    acc = {split:wave.eval_accuracy(model,data["x_"+split],data["y_"+split])
           for split in ("train","test","ood")}
    seed_index = cfg["seed_list"].index(SEED)
    refs = {s:ref[s+"_acc"]["per_seed"][seed_index] for s in acc}
    weights = pack(model)
    check(pins()==source,"dependency drift during training")
    meta = dict(tag=tag,pins=source,seed=SEED,torch=str(t.__version__),numpy=np.__version__,
                python=sys.version.split()[0],batch=batch,epochs=epochs,examples=len(x)*epochs,
                train_sha256=sha(raw(x)+raw(y)),model=name,loss=curve,
                observed=acc,reference=refs,reference_loss=ref["loss_start_mid_end_per_seed"][seed_index],
                match=all(round(v,5)==refs[k] for k,v in acc.items()),
                parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                tensor_bytes=sum(len(w["hex"])//2 for w in weights.values()),weights=weights)
    totals = dict(import_s=setup-START,setup_s=t0-setup,training_s=t1-t0,
                  checks_pack_s=time.perf_counter()-t1,peak_MiB=peak(),
                  cpu_s=time.process_time(),wall_s=time.perf_counter()-START)
    if replay:
        old = json.loads(path.read_bytes())
        check(all(old[k]==v for k,v in meta.items()),"training replay mismatch")
    else:
        put(path,dict(**meta,cost=totals))
    print(tag,acc,refs,meta["match"],totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=TAGS)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    train(args.tag,args.replay)
