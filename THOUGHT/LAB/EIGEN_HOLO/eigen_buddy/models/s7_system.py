"""Section 7: 2x2 Systems — separate embeddings for equation 1 vs 2.
Like Section 10 complex multiplication, bilinear systems need distinct pathways."""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class SepSysModel(nn.Module):
    def __init__(self,max_val=30,d=32,H=4,L=3):
        super().__init__()
        self.emb_r=nn.Embedding(max_val+1,d);self.emb_i=nn.Embedding(max_val+1,d)
        self.pe=CPE(d);self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,2)
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)
    def forward(self,t):
        z=torch.complex(self.emb_r(t),self.emb_i(t))
        z=self.pe(z)
        for l in self.attns:z=z+l(z)
        return self.out(z.mean(1).real)

def gen(n,max_val=6):
    data=[]
    for _ in range(n):
        x=random.randint(0,max_val);y=random.randint(0,max_val)
        a1=random.randint(1,max_val);b1=random.randint(0,max_val)
        a2=random.randint(0,max_val);b2=random.randint(1,max_val)
        if a1*b2-a2*b1==0:continue
        c1=a1*x+b1*y;c2=a2*x+b2*y
        data.append(([a1,b1,c1,a2,b2,c2],[x,y]))
    return data


if __name__ == "__main__":

    max_val=8; data=gen(30000,max_val)
    random.shuffle(data);n_tr=len(data)*4//5;tr,te=data[:n_tr],data[n_tr:]
    max_emb=max_val*max_val*2+max_val

    for d,H,L in [(64,8,6)]:
        m=SepSysModel(max_emb,d,H,L)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=80)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(80):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                x_t=torch.tensor([x[0] for x in b]);tgt=torch.tensor([x[1] for x in b],dtype=torch.float32)/max_val
                loss=F.mse_loss(m(x_t),tgt);opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            x_t=torch.tensor([x[0] for x in te]);tgt=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=(m(x_t)*max_val).round().clamp(0,max_val)
            xy=((pred[:,0]==tgt[:,0])&(pred[:,1]==tgt[:,1])).float().mean().item()
            x_ok=(pred[:,0]==tgt[:,0]).float().mean().item()
        print(f"  d={d} L={L}: xy={xy:.1%} x={x_ok:.1%} P={P:>6,} {'PASS' if xy>.90 else ''}")
