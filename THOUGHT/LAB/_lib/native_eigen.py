"""Native Eigen model and WikiText loader for new Lab experiments.

The frozen FORMULA Q12 model is a reference for equivalence tests.
Importing this module does not seed the caller or require datasets.
"""
import math
from collections import Counter

import torch
from torch import nn
import torch.nn.functional as F


class ComplexEmbed(nn.Module):
    def __init__(self, V, d=2):
        super().__init__()
        self.re = nn.Embedding(V, d)
        self.im = nn.Embedding(V, d)
        nn.init.normal_(self.re.weight, std=0.02)
        nn.init.normal_(self.im.weight, std=0.02)
    def forward(self, x): return torch.complex(self.re(x), self.im(x))


class NativeAttention(nn.Module):
    def __init__(self, d=2):
        super().__init__()
        self.qr = nn.Linear(d, d, bias=False); self.qi = nn.Linear(d, d, bias=False)
        self.kr = nn.Linear(d, d, bias=False); self.ki = nn.Linear(d, d, bias=False)
        self.vr = nn.Linear(d, d, bias=False); self.vi = nn.Linear(d, d, bias=False)
        self.sc = 1.0 / math.sqrt(d)
        for w in [self.qr,self.qi,self.kr,self.ki,self.vr,self.vi]:
            nn.init.normal_(w.weight, std=0.02)

    def forward(self, x):
        B, S, D = x.shape
        qr = self.qr(x.real) - self.qi(x.imag); qi = self.qr(x.imag) + self.qi(x.real)
        kr = self.kr(x.real) - self.ki(x.imag); ki = self.kr(x.imag) + self.ki(x.real)
        vr = self.vr(x.real) - self.vi(x.imag); vi = self.vr(x.imag) + self.vi(x.real)
        qr, kr, vr = qr.transpose(1,2), kr.transpose(1,2), vr.transpose(1,2)
        qi, ki, vi = qi.transpose(1,2), ki.transpose(1,2), vi.transpose(1,2)
        sr = (qr.transpose(-2,-1) @ kr + qi.transpose(-2,-1) @ ki) * self.sc
        si = (qi.transpose(-2,-1) @ kr - qr.transpose(-2,-1) @ ki) * self.sc
        dtheta = si.diagonal(offset=1, dim1=-2, dim2=-1)
        curv = (dtheta[:, 1:] - dtheta[:, :-1]).abs()
        curv_pad = F.pad(curv, (1, 1)).unsqueeze(1)
        # Curvature amplifies both real (attention weight) and imaginary (phase rotation) channels
        sr = sr + 1.0 * curv_pad
        si = si + 0.5 * curv_pad * torch.sign(si)
        mask = torch.triu(torch.ones(S, S, device=x.device), diagonal=1).bool()
        sr = sr.masked_fill(mask, float('-inf')); si = si.masked_fill(mask, 0.0)
        attn = F.softmax(sr, dim=-1)
        cp, sp = torch.cos(si), torch.sin(si)
        out_r = (attn*cp)@vr.transpose(-2,-1) - (attn*sp)@vi.transpose(-2,-1)
        out_i = (attn*cp)@vi.transpose(-2,-1) + (attn*sp)@vr.transpose(-2,-1)
        return torch.complex(out_r, out_i)


class PhaseRot(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ang = nn.Parameter(torch.ones(d)*0.1)
    def forward(self, z):
        c, s = torch.cos(self.ang), torch.sin(self.ang)
        return torch.complex(z.real*c - z.imag*s, z.real*s + z.imag*c)


class NativeEigen(nn.Module):
    def __init__(self, V=2000, d=2, L=2):
        super().__init__()
        self.emb = ComplexEmbed(V, d)
        self.layers = nn.ModuleList([nn.ModuleDict({'a': NativeAttention(d), 'p': PhaseRot(d)}) for _ in range(L)])
        self.out = nn.Linear(d, V); nn.init.normal_(self.out.weight, std=0.02)
    def forward(self, x):
        z = self.emb(x)
        for l in self.layers: z = l['p'](l['a'](z))
        return self.out(torch.abs(z))

    def get_embedding_weights(self):
        """Return the two detached CPU tables used by Q12 diagnostics."""
        return self.emb.re.weight.detach().cpu(), self.emb.im.weight.detach().cpu()


def load(V=2000, seq=32, N=2000):
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    c = Counter()
    for ex in ds:
        for w in str(ex["text"]).split(): c[w] += 1
    voc = ["<pad>","<unk>","<eos>"] + [w for w,_ in c.most_common(V-3)]
    w2i = {w:i for i,w in enumerate(voc)}
    toks = []
    for ex in ds:
        for w in str(ex["text"]).split(): toks.append(w2i.get(w,1))
        toks.append(2)
    data = []
    for i in range(0, min(len(toks)-seq, N*seq), seq//2):
        s = toks[i:i+seq+1]
        if len(s)==seq+1: data.append((s[:-1], s[1:]))
    return data[:N], len(voc)
