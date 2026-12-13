"""Section 4: Polynomial Evaluation — composition, operator precedence.

Evaluate a_n*x^n + ... + a_1*x + a_0 given x and coefficients.
Model must learn: multiplication before addition, higher powers before lower.
This is syntactic structure — operations have precedence.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class IterPolyModel(nn.Module):
    """Iterative polynomial evaluation. Each cycle builds one term of the polynomial.
    Cycle 1: x^3*a3, Cycle 2: +x^2*a2, Cycle 3: +x*a1, Cycle 4: +a0.
    The spiral trajectory accumulates the result across iterations."""
    def __init__(self,max_val=30,d=32,H=4,L=2,cycles=4):
        super().__init__()
        self.cycles=cycles
        self.emb_r=nn.Embedding(max_val+1,d); self.emb_i=nn.Embedding(max_val+1,d)
        self.pe=CPE(d)
        self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out=nn.Linear(d,1)
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out.weight,std=0.02)

    def forward(self,tokens):
        z_init=torch.complex(self.emb_r(tokens),self.emb_i(tokens))
        z_init=self.pe(z_init)
        z=z_init
        result=0
        for cycle in range(self.cycles):
            # Process through attention with residual from initial state
            z_cycle=z_init+z  # spiral: each cycle adds to previous
            for l in self.attns: z_cycle=z_cycle+l(z_cycle)
            z=z_cycle
            # Accumulate: each cycle contributes one term
            result=result+self.out(z.mean(1).real).squeeze(-1)
        return result

# Data: [x, a_4, a_3, a_2, a_1, a_0] -> polynomial value
def gen_poly(n,max_val=6,deg=3):
    data=[]
    for _ in range(n):
        x=random.randint(0,max_val)
        coeffs=[random.randint(0,max_val) for _ in range(deg+1)]
        y=sum(coeffs[i]*x**(deg-i) for i in range(deg+1))
        toks=[x]+coeffs  # only positive
        data.append((toks,y))
    return data


if __name__ == "__main__":

    max_val=6; deg=3
    data=gen_poly(12000,max_val,deg)
    random.shuffle(data)
    n_tr=len(data)*4//5; tr,te=data[:n_tr],data[n_tr:]
    max_emb=max_val; max_y=max_val*(max_val**deg)*(deg+1)

    print("="*60)
    print(f"SECTION 4: POLYNOMIAL EVALUATION — degree {deg}")
    print(f"  Train: {len(tr)}  Test: {len(te)}  max_y: {max_y}")
    print("="*60)

    # Use per-sample normalization instead of global max_y
    for d,H,L,cyc in [(48,6,3,4)]:
        m=IterPolyModel(max_emb,d,H,L,cyc)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        P=sum(p.numel() for p in m.parameters())
        for ep in range(60):
            for i in range(0,len(tr),128):
                b=tr[i:i+128]
                if not b: continue
                x_t=torch.tensor([x[0] for x in b])
                y_t=torch.tensor([x[1] for x in b],dtype=torch.float32)
                # Per-sample normalize by max_y
                tgt=y_t/max_y
                pred=m(x_t)
                loss=F.mse_loss(pred,tgt)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            sched.step()
        with torch.no_grad():
            x_t=torch.tensor([x[0] for x in te])
            y_t=torch.tensor([x[1] for x in te],dtype=torch.float32)
            pred=m(x_t)*max_y
            th=torch.maximum(y_t.abs()*0.05,torch.tensor(5.0))
            acc=((pred-y_t).abs()<th).float().mean().item()
        print(f"  d={d} L={L}: acc={acc:.1%} P={P:>6,} {'PASS' if acc>.85 else ''}")
