"""Section 6: Sequences — detect pattern, predict next term.
Arithmetic, geometric, Fibonacci sequences. Model must detect the
phase relationship between consecutive terms and extend it.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class SeqModel(nn.Module):
    def __init__(self,max_val=50,d=32,H=4,L=3):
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

# Data: predict next term from prefix of 5 terms
def gen_seq(n,max_val=20):
    data=[]
    for _ in range(n):
        t=random.randint(0,2)
        if t==0:  # arithmetic: a, a+d, a+2d, ...
            a=random.randint(0,max_val//2); d=random.randint(1,5)
            seq=[a+d*i for i in range(6)]
        elif t==1:  # geometric: a, a*r, a*r^2, ...
            a=random.randint(1,5); r=random.randint(2,4)
            seq=[a*(r**i) for i in range(6)]
            seq=[min(s,max_val) for s in seq]
        else:  # Fibonacci-like: a, b, a+b, b+(a+b), ...
            a=random.randint(0,max_val//3); b=random.randint(0,max_val//3)
            seq=[a,b]
            for i in range(4): seq.append(seq[-1]+seq[-2])
            seq=[min(s,max_val) for s in seq]
        data.append((seq[:5],seq[5]))
    return data


if __name__ == "__main__":

    max_val=30; max_emb=60  # double for safety
    data=gen_seq(8000,max_val)
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]

    print("="*60)
    print("SECTION 6: SEQUENCES — predict next term")
    print("="*60)

    for d,H,L in [(32,4,3),(48,6,4)]:
        m=SeqModel(max_emb,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                x_t=torch.tensor([x[0] for x in b])
                tgt=torch.tensor([x[1]/max_val for x in b],dtype=torch.float32)
                loss=F.mse_loss(m(x_t),tgt)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            x_t=torch.tensor([x[0] for x in te])
            tgt=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=(m(x_t)*max_val).round().clamp(0,max_val)
            acc=(pred==tgt).float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.85 else ''}")
