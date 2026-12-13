"""Multi-step math via catalytic iteration: borrow input as scratchpad.

Pattern from CAT_CAS: Feistel loop — modify half the state, swap, repeat.
Model feeds output back as input until termination condition.
No autoregressive generation — reversible state transformation.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
if __name__ == "__main__":
    torch.manual_seed(42); random.seed(42)

if __package__:
    from ._curriculum import BA, CPE
else:
    from _curriculum import BA, CPE


class CatalyticMath(nn.Module):
    """Feistel-style iterative computation. Output feeds back as modified input.
    Each pass: process[a,b] -> [new_a, new_b]. Repeat max_steps times."""
    def __init__(self,max_v=50,d=32,H=4,L=3,max_steps=8):
        super().__init__()
        self.max_steps=max_steps
        self.emb_r=nn.Embedding(max_v+1,d);self.emb_i=nn.Embedding(max_v+1,d)
        self.pe=CPE(d);self.attns=nn.ModuleList([BA(d,H) for _ in range(L)])
        self.out_r=nn.Linear(d,max_v+1);self.out_i=nn.Linear(d,max_v+1)  # predict next tokens
        for w in [self.emb_r,self.emb_i]: nn.init.normal_(w.weight,std=0.02)
        nn.init.normal_(self.out_r.weight,std=0.02);nn.init.normal_(self.out_i.weight,std=0.02)

    def forward(self,tokens,steps=None):
        """tokens: (B, S) token IDs. Process iteratively, output final state."""
        if steps is None: steps=self.max_steps
        z=torch.complex(self.emb_r(tokens),self.emb_i(tokens))
        for step in range(steps):
            z_pe=self.pe(z)
            for l in self.attns:z_pe=z_pe+l(z_pe)
            # Predict next tokens (logits for each position)
            lr=self.out_r(z_pe.real)+self.out_i(z_pe.imag)  # (B,S,V)
            next_tokens=lr.argmax(-1)  # (B,S) — discrete next state
            # Feed back: embed next tokens as new input
            z=torch.complex(self.emb_r(next_tokens),self.emb_i(next_tokens))
        return lr  # final logits

# Data: GCD via Euclidean algorithm steps
# Input: [a, b, 0, 0] — two operands + two scratch positions
# Target: next state [a%b, b, a//b, b] (catalytic: overwrite a with remainder)
def gen_gcd_steps(n,max_val=30):
    data=[]
    for _ in range(n):
        a=random.randint(1,max_val);b=random.randint(1,max_val)
        orig_a,orig_b=a,b
        steps=[]
        while b>0:
            q=a//b;r=a%b
            steps.append(([r,b,q,b],[r,b]))  # state -> next tokens
            a,b=b,r
        data.extend(steps)
    return data

# Simpler: just predict final GCD from input
def gen_gcd_final(n,max_val=30):
    data=[]
    for _ in range(n):
        a=random.randint(1,max_val);b=random.randint(1,max_val)
        data.append(([a,b],math.gcd(a,b)))
    return data


if __name__ == "__main__":

    print("="*60)
    print("CATALYTIC MULTI-STEP: GCD iteration")
    print("="*60)

    # Test 1: direct GCD prediction (single step)
    data=gen_gcd_final(8000,30)
    random.shuffle(data);tr,te=data[:6400],data[6400:]
    m=CatalyticMath(50,48,6,4,1)  # max_steps=1 = single pass
    opt=torch.optim.AdamW(m.parameters(),lr=5e-3)
    for ep in range(60):
        for i in range(0,len(tr),128):
            b=tr[i:i+128]
            if not b: continue
            x_t=torch.tensor([x[0] for x in b])
            # Target: predict GCD token (classification over 0-50)
            y_t=torch.tensor([x[1] for x in b])
            lr=m(x_t)  # (B,S,V) — take first position prediction
            loss=F.cross_entropy(lr[:,0,:],y_t)
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    with torch.no_grad():
        x_t=torch.tensor([x[0] for x in te]);y_t=torch.tensor([x[1] for x in te])
        lr=m(x_t).argmax(-1)
        acc=(lr[:,0]==y_t).float().mean().item()
    P=sum(p.numel() for p in m.parameters())
    print(f"  GCD direct: acc={acc:.1%} P={P:>6,}")

    # Test 2: iterative GCD (multi-step)
    data=gen_gcd_steps(5000,20)
    random.shuffle(data);tr,te=data[:4000],data[4000:]
    m2=CatalyticMath(30,48,6,4,3)
    opt2=torch.optim.AdamW(m2.parameters(),lr=5e-3)
    for ep in range(40):
        for i in range(0,len(tr),128):
            b=tr[i:i+128]
            if not b: continue
            x_t=torch.tensor([x[0] for x in b])
            y_t=torch.tensor([x[1] for x in b])  # next state tokens
            lr=m2(x_t,2)  # 2 catalytic steps
            loss=F.cross_entropy(lr[:,:2,:].reshape(-1,lr.shape[-1]),y_t[:,:2].reshape(-1))
            opt2.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(),1.0);opt2.step()
    with torch.no_grad():
        x_t=torch.tensor([x[0] for x in te]);y_t=torch.tensor([x[1] for x in te])
        lr=m2(x_t,2).argmax(-1)
        acc=((lr[:,:2]==y_t[:,:2]).all(dim=-1)).float().mean().item()
    P2=sum(p.numel() for p in m2.parameters())
    print(f"  GCD iterative: acc={acc:.1%} P={P2:>6,}")
