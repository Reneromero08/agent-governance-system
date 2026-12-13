"""Section 9: Trigonometry — evaluate sin(x), cos(x), tan(x).
Periodic structure IS phase. Model learns the fundamental periodic operations.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)
from math import pi

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class TrigModel(nn.Module):
    def __init__(self,d=32,H=4,L=3):
        super().__init__()
        self.emb_r=nn.Embedding(361,d); self.emb_i=nn.Embedding(361,d)
        self.fn_r=nn.Embedding(3,d); self.fn_i=nn.Embedding(3,d)
        self.pe=CPE(d); self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,1)
        for w in [self.emb_r,self.emb_i,self.fn_r,self.fn_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)
    def forward(self,deg,fn):
        vd=torch.complex(self.emb_r(deg),self.emb_i(deg)).unsqueeze(1)
        vf=torch.complex(self.fn_r(fn),self.fn_i(fn)).unsqueeze(1)
        z=torch.cat([vd,vf],1); z=self.pe(z)
        for l in self.attns: z=z+l(z)
        return self.out(z.mean(1).real).squeeze(-1)

# Data: [angle, function] -> value
def gen_trig(n):
    data=[]
    for _ in range(n):
        deg=random.randint(0,359); fn=random.randint(0,2)
        rad=deg*pi/180
        if fn==0:    val=math.sin(rad)
        elif fn==1:  val=math.cos(rad)
        else:        val=math.tan(rad) if abs(math.cos(rad))>1e-6 else 99
        if abs(val)<10: data.append(([deg,fn],val))
    return data


if __name__ == "__main__":

    data=gen_trig(10000)
    random.shuffle(data); n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]

    print("="*60)
    print("SECTION 9: TRIGONOMETRY — sin/cos/tan evaluation")
    print("="*60)

    for d,H,L in [(32,4,3),(48,6,4)]:
        m=TrigModel(d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                deg=torch.tensor([x[0][0] for x in b]); fn=torch.tensor([x[0][1] for x in b])
                tgt=torch.tensor([(x[1]+1)/2 for x in b],dtype=torch.float32)  # [-1,1]->[0,1]
                loss=F.mse_loss(m(deg,fn),tgt); opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            deg=torch.tensor([x[0][0] for x in te]); fn=torch.tensor([x[0][1] for x in te])
            tgt=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=m(deg,fn)*2-1  # denorm
            acc=((pred-tgt).abs()<0.1).float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.90 else ''}")
