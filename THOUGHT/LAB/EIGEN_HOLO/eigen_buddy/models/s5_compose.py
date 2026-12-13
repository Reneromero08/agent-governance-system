"""Section 5: Function Composition — nesting f(g(x)).
Given f(x) and g(x) definitions, compute f(g(x)).
Model must compute g(x) internally, then feed result into f.
This is hierarchical structure — nested clauses in mathematics.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class ComposeModel(nn.Module):
    def __init__(self,max_val=20,d=32,H=4,L=3):
        super().__init__()
        self.emb_r=nn.Embedding(max_val+1,d); self.emb_i=nn.Embedding(max_val+1,d)
        self.pe=CPE(d); self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,1)
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)
    def forward(self,tokens):
        z=torch.complex(self.emb_r(tokens),self.emb_i(tokens))
        z=self.pe(z)
        for l in self.attns: z=z+l(z)
        return self.out(z.mean(1).real).squeeze(-1)

# Data: f(x)=ax+b, g(x)=cx+d. Input: [a,b,c,d,x] -> output f(g(x))=a(cx+d)+b
def gen_compose(n,max_val=6):
    data=[]
    for _ in range(n):
        a=random.randint(1,max_val); b=random.randint(0,max_val)
        c=random.randint(1,max_val); d=random.randint(0,max_val)
        x=random.randint(0,max_val)
        gx=c*x+d; fgx=a*gx+b
        # Tokens: [a, b, c, d, x] — f coefficients, g coefficients, x
        data.append(([a,b,c,d,x],fgx))
    return data


if __name__ == "__main__":

    max_val=6
    data=gen_compose(10000)
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]
    max_emb=max_val; max_y=max_val*(max_val*max_val+max_val)+max_val  # rough max

    print("="*60)
    print("SECTION 5: FUNCTION COMPOSITION — f(g(x))")
    print(f"  Train: {len(tr)}  Test: {len(te)}")
    print("="*60)

    for d,H,L in [(32,4,3),(48,6,4)]:
        m=ComposeModel(max_emb,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                x_t=torch.tensor([x[0] for x in b])
                tgt=torch.tensor([x[1]/max_y for x in b],dtype=torch.float32)
                loss=F.mse_loss(m(x_t),tgt)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            x_t=torch.tensor([x[0] for x in te])
            tgt=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=m(x_t)*max_y
            th=torch.maximum(tgt.abs()*0.05,torch.tensor(3.0))
            acc=((pred-tgt).abs()<th).float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.80 else ''}")
