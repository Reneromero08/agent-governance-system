"""Section 8: Basic Calculus — derivatives of polynomials, limits.
Derivative = infinitesimal phase difference (power rule).
Model learns: d/dx (a*x^n) = a*n*x^(n-1).
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)
from math import pi
if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class CalcModel(nn.Module):
    def __init__(self,max_val=30,d=32,H=4,L=3):
        super().__init__()
        self.emb_r=nn.Embedding(max_val+1,d); self.emb_i=nn.Embedding(max_val+1,d)
        self.pe=CPE(d); self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,2)  # predict [derivative_coeff, derivative_power]
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)
    def forward(self,tokens):
        z=torch.complex(self.emb_r(tokens),self.emb_i(tokens))
        z=self.pe(z)
        for l in self.attns: z=z+l(z)
        return self.out(z.mean(1).real)

# Data: [coeff, power] -> derivative [coeff*power, power-1]
def gen_calc(n,max_coeff=10,max_pow=4):
    data=[]
    for _ in range(n):
        a=random.randint(1,max_coeff); n_pow=random.randint(1,max_pow)
        da=a*n_pow; dp=n_pow-1
        data.append(([a,n_pow],[da,dp]))
    return data


if __name__ == "__main__":

    data=gen_calc(5000,10,6)
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]
    max_emb=60

    print("="*60)
    print("SECTION 8: BASIC CALCULUS — derivatives (power rule)")
    print("="*60)

    for d,H,L in [(32,4,3),(48,6,4)]:
        m=CalcModel(max_emb,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                x_t=torch.tensor([x[0] for x in b])
                tgt=torch.tensor([x[1] for x in b],dtype=torch.float32)/max_emb
                loss=F.mse_loss(m(x_t),tgt)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            x_t=torch.tensor([x[0] for x in te])
            tgt=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=(m(x_t)*max_emb).round()
            d_ok=(pred[:,0]==tgt[:,0])&(pred[:,1]==tgt[:,1])
            acc=d_ok.float().mean().item()
        print(f"  d={d} L={L}: deriv={acc:.1%} P={P:>6,} {'PASS' if acc>.80 else ''}")
