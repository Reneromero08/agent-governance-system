"""Section 10: Complex multiplication — separate embeddings for operands.
The Core's Q·K† IS complex multiplication: Q(a)·K†(b) = a*conj(b).
With separate embeddings, a and b route through different pathways."""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)
from math import pi

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class SepMultModel(nn.Module):
    def __init__(self,max_v=20,d=32,H=4,L=3):
        super().__init__()
        # SEPARATE embeddings for first operand vs second operand
        self.a_r=nn.Embedding(max_v+1,d); self.a_i=nn.Embedding(max_v+1,d)
        self.b_r=nn.Embedding(max_v+1,d); self.b_i=nn.Embedding(max_v+1,d)
        self.pe=CPE(d); self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out_r=nn.Linear(d,1); self.out_i=nn.Linear(d,1)
        for w in [self.a_r,self.a_i,self.b_r,self.b_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out_r.weight,std=0.02); nn.init.normal_(self.out_i.weight,std=0.02)
    def forward(self,a_rt,a_it,b_rt,b_it):
        va=torch.complex(self.a_r(a_rt),self.a_i(a_it)).unsqueeze(1)
        vb=torch.complex(self.b_r(b_rt),self.b_i(b_it)).unsqueeze(1)
        z=torch.cat([va,vb],1); z=self.pe(z)
        for l in self.attns: z=z+l(z)
        z=z.mean(1)
        return self.out_r(z.real).squeeze(-1), self.out_i(z.real).squeeze(-1)


if __name__ == "__main__":

    # Data: complex multiplication only
    data=[]
    for _ in range(20000):
        ar=random.randint(-10,10);ai=random.randint(-10,10)
        br=random.randint(-10,10);bi=random.randint(-10,10)
        tr=ar*br-ai*bi;ti=ar*bi+ai*br
        data.append((ar+10,ai+10,br+10,bi+10,tr,ti))
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]
    print(f"  Train: {len(tr)}  Test: {len(te)}")

    print("="*60)
    print("SECTION 10: COMPLEX NUMBERS — separate operand embeddings")
    print("="*60)

    for d,H,L in [(48,6,4),(64,8,4)]:
        m=SepMultModel(30,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                # Input: (real_a, imag_a, real_b, imag_b) — 4 tokens with separate embeddings
                a_rt=torch.tensor([x[0] for x in b]); a_it=torch.tensor([x[1] for x in b])
                b_rt=torch.tensor([x[2] for x in b]); b_it=torch.tensor([x[3] for x in b])
                tgt_r=torch.tensor([x[4]/50 for x in b],dtype=torch.float32)
                tgt_i=torch.tensor([x[5]/50 for x in b],dtype=torch.float32)
                pr,pi=m(a_rt,a_it,b_rt,b_it)
                loss=F.mse_loss(pr,tgt_r)+F.mse_loss(pi,tgt_i)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            a_rt=torch.tensor([x[0] for x in te]); a_it=torch.tensor([x[1] for x in te])
            b_rt=torch.tensor([x[2] for x in te]); b_it=torch.tensor([x[3] for x in te])
            tgt_r=torch.tensor([x[4] for x in te],dtype=torch.float32)
            tgt_i=torch.tensor([x[5] for x in te],dtype=torch.float32)
            pr,pi=m(a_rt,a_it,b_rt,b_it); pr=pr*50; pi=pi*50
            th_r=torch.maximum(tgt_r.abs()*0.1,torch.tensor(2.0))
            th_i=torch.maximum(tgt_i.abs()*0.1,torch.tensor(2.0))
            ok=((pr-tgt_r).abs()<th_r)&((pi-tgt_i).abs()<th_i)
            acc=ok.float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.95 else ''}")
