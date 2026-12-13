"""Section 3: Linear Equations — Inversion. Solve ax + b = c for x.

The model must undo the forward transform. Given (a, b, c), predict x.
Teaches: inversion, backward mapping, the first step toward reasoning.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)
from math import pi

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class InvModel(nn.Module):
    def __init__(self,max_val=50,d=32,H=4,L=2):
        super().__init__()
        self.emb_r=nn.Embedding(max_val+1,d); self.emb_i=nn.Embedding(max_val+1,d)
        self.pe=CPE(d); self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,1)
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)
    def forward(self, a_t, b_t, c_t):
        va=torch.complex(self.emb_r(a_t),self.emb_i(a_t)).unsqueeze(1)
        vb=torch.complex(self.emb_r(b_t),self.emb_i(b_t)).unsqueeze(1)
        vc=torch.complex(self.emb_r(c_t),self.emb_i(c_t)).unsqueeze(1)
        z=torch.cat([va,vb,vc],1); z=self.pe(z)
        for l in self.attns: z=z+l(z)
        return self.out(z.mean(1).real).squeeze(-1)

# Data: solve ax + b = c for x, where a,b,c,x are integers
def gen_linear(n,max_val=8):
    data=[]
    for _ in range(n):
        a=random.randint(1,max_val); x=random.randint(0,max_val)
        b=random.randint(0,max_val)
        c=a*x+b
        data.append((a,b,c,x))
    return data


if __name__ == "__main__":

    max_val=8
    data=gen_linear(5000)
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]
    mr=max_val; max_emb=max_val*max_val+max_val  # a*x+b max

    print("="*60)
    print("SECTION 3: LINEAR EQUATIONS — Inversion (ax+b=c, find x)")
    print("="*60)
    print(f"  Train: {len(tr)}  Test: {len(te)}  max_emb: {max_emb}")

    for d,H,L in [(32,4,2),(48,6,3)]:
        m=InvModel(max_emb,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-3)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(25):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                a_t=torch.tensor([x[0] for x in b]); b_t=torch.tensor([x[1] for x in b])
                c_t=torch.tensor([x[2] for x in b])
                tgt=torch.tensor([x[3]/mr for x in b],dtype=torch.float32)
                loss=F.mse_loss(m(a_t,b_t,c_t),tgt)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        with torch.no_grad():
            a_t=torch.tensor([x[0] for x in te]); b_t=torch.tensor([x[1] for x in te])
            c_t=torch.tensor([x[2] for x in te])
            tgt=torch.tensor([x[3] for x in te],dtype=torch.float32)
            pred=(m(a_t,b_t,c_t)*mr).round().clamp(0,mr)
            acc=(pred==tgt).float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.90 else ''}")
