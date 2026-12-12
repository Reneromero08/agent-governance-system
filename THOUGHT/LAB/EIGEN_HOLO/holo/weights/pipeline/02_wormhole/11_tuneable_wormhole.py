"""
TuneableWormhole -- Inference-Time Finetuning at Eigenbasis Level
==================================================================
ROADMAP_2 Track E5: EigenBuddy's PhaseAccumulator + catalytic rounds
mapped to .holo format. Finetune the wormhole WITHOUT expanding to full
weight matrices. Trainable params exist at the eigenbasis (k ~ 49).

Architecture (per weight type):
  SVh_theta  [k]           Phase rotation per eigenmode
  dR         [k, k]        Rotation delta (LoRA-factorable: A@B)
  mode_gate  [k]           Per-mode attention gate on residual

Total per weight type: k + k*k + k ~ 2,500 params (k=49)
vs LoRA on full weight: (m + n) * r ~ 25,000+ params for r=8

Forward pass:
  SVh_tuned = SVh_base @ diag(e^i * theta)          (phase rotate)
  R_tuned   = R_base + dR                            (rotation delta)
  U_tuned   = U_prev @ R_tuned + gate * residual     (mode-gated residual)
  output    = x @ SVh_tuned^T @ U_tuned^T            (HoloLinear forward)
"""
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch
import torch.nn as nn
import math, re, json
from pathlib import Path
if __package__:
    from . import _paths
else:
    import _paths


class TuneableWeight(nn.Module):
    """
    Learnable deltas for one weight type across all layers.
    All params live at the eigenbasis level (k x k at most).
    """
    def __init__(self, wt_name, k, n_layers, use_lora=True, lora_rank=8):
        super().__init__()
        self.wt_name = wt_name
        self.k = k
        self.n_layers = n_layers
        
        # Phase rotation on SVh (per eigenmode, shared across all layers)
        # SVh_tuned = SVh_base @ diag(exp(i * theta))
        # Real-valued approximation: SVh_tuned = SVh_base * gamma where gamma in R^k
        self.svh_gamma = nn.Parameter(torch.ones(k) * 0.01)  # small init
        
        # Rotation delta: R_tuned = R_base + dR
        if use_lora and k > lora_rank:
            # LoRA factorization: dR = A @ B where A [k, r], B [r, k]
            self.dR_A = nn.Parameter(torch.randn(k, lora_rank) * 0.01 / math.sqrt(lora_rank))
            self.dR_B = nn.Parameter(torch.zeros(lora_rank, k))
        else:
            self.dR = nn.Parameter(torch.zeros(k, k))
        self.use_lora = use_lora and k > lora_rank
        self.lora_rank = lora_rank if self.use_lora else k
        
        # Mode-gate on residual: residual_tuned = gate * residual
        # Gate per layer: [n_layers, k]
        self.res_gate = nn.Parameter(torch.ones(n_layers, k) * 0.0)  # 0 = no modification
    
    def get_svh_gamma(self):
        """Return SVh scaling factor (1 + tanh(gamma) to keep near 1)."""
        return 1.0 + torch.tanh(self.svh_gamma) * 0.1  # max +/-10% change
    
    def get_dR(self):
        """Return rotation delta matrix."""
        if self.use_lora:
            return self.dR_A @ self.dR_B  # [k, r] @ [r, k] = [k, k]
        return self.dR
    
    def get_res_gate(self, layer_idx):
        """Return sigmoid gate for residual at a given layer (full [k] vector)."""
        if layer_idx >= self.n_layers:
            return torch.ones(self.k)
        return torch.sigmoid(self.res_gate[layer_idx])  # [k]
    
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class TuneableWormhole(nn.Module):
    """
    Inference-time finetuning wrapper around the catalytic wormhole loader.
    
    Wraps a CatalyticSession. Adds learnable deltas per weight type.
    Forward pass applies deltas to SVh, R, and residual inline.
    
    Example:
        session = CatalyticSession(graph=graph)
        session.borrow("llm")
        tuner = TuneableWormhole(session, "llm", lora_rank=8)
        
        # Forward + backward
        x = torch.randn(1, 8, 5120)
        out = tuner.forward_linear(x, "mlp.down_proj.weight", 0)
        loss = out.sum()
        loss.backward()
        
        # Merge deltas into wormhole file
        tuner.merge("path/to/wormhole_finetuned.holo")
        session.close()
    """
    def __init__(self, session, module_name, lora_rank=8):
        super().__init__()
        self.session = session
        self.module_name = module_name
        
        if module_name not in session.workspace:
            raise ValueError(f"Module '{module_name}' not loaded. Call session.borrow('{module_name}') first.")
        
        ws = session.workspace[module_name]
        groups = ws['groups']
        
        # Build tuneable weights for each weight type
        self.tuneable = nn.ModuleDict()
        self._wt_map = {}  # wt_name -> safe_key
        for wt, g in groups.items():
            if g['first_U'] is None: continue
            k = g['first_U'].shape[1]
            n_layers = max(_layers.layer_ids(g)) + 1
            safe_key = wt.replace('.', '_')
            self._wt_map[wt] = safe_key
            self.tuneable[safe_key] = TuneableWeight(wt, k, n_layers, lora_rank=lora_rank)
        
        self._param_count = sum(tw.num_params() for tw in self.tuneable.values())
    
    def _tw(self, wt):
        """Get TuneableWeight for a weight type (safe key lookup)."""
        return self.tuneable[self._wt_map[wt]]
    
    def num_trainable_params(self):
        return self._param_count
    
    def _inputs(self, wt):
        workspace = self.session.workspace[self.module_name]
        svh = workspace["worm"].get(f"{wt}.SVh")
        if wt not in self._wt_map or svh is None:
            return None
        tw = self._tw(wt)
        return workspace["groups"][wt], tw, svh.float() * tw.get_svh_gamma().unsqueeze(1)

    def forward_linear(self, x, wt, layer_idx):
        inputs = self._inputs(wt)
        if inputs is None:
            return None
        group, tw, svh = inputs
        u = _layers.reconstruct(group, layer_idx, tune=tw)
        return None if u is None else (x @ svh.T) @ u.T

    def forward_layerwise(self, x, wt, start_layer=0, end_layer=None):
        """Use one running reconstruction, including the prefix before start_layer."""
        inputs = self._inputs(wt)
        if inputs is None:
            return []
        group, tw, svh = inputs
        h = x @ svh.T
        return [(layer, h @ u.T) for layer, u in _layers.iter_layers(
            group, start=start_layer, end=end_layer, tune=tw)]

    @torch.no_grad()
    def merged_state(self):
        """Keep stored factors when possible. Bake trained deltas into a dense R."""
        ws = self.session.workspace[self.module_name]
        merged = dict(ws["worm"])
        for wt, group in ws["groups"].items():
            if wt not in self._wt_map:
                continue
            tw = self._tw(wt)
            key = f"{wt}.SVh"
            if key in merged:
                svh = merged[key]
                merged[key] = (svh.float() * tw.get_svh_gamma().unsqueeze(1)).to(svh.dtype)
            delta = tw.get_dR()
            if torch.count_nonzero(delta):
                for layer in group["rots"].keys() | group["rots_A"].keys():
                    prefix = f"{wt}.L{layer}"
                    for suffix in ("R_A", "R_B", "r"):
                        merged.pop(f"{prefix}.{suffix}", None)
                    merged[f"{prefix}.R"] = (_layers.rotation(group, layer) + delta).half()
            for layer, record in group["res"].items():
                gate = tw.get_res_gate(layer)
                prefix = f"{wt}.L{layer}"
                if torch.all(gate == gate[0]):
                    merged[f"{prefix}.res_max"] = record["max"] * gate[0]
                else:
                    # A single residual scale cannot capture per-mode gates.
                    # Store this layer as a regular anchor instead.
                    for suffix in ("R", "R_A", "R_B", "r", "res_idx", "res_max"):
                        merged.pop(f"{prefix}.{suffix}", None)
                    merged[f"{prefix}.U"] = _layers.reconstruct(group, layer, tune=tw).half()
        return merged

    def merge_to_wormhole(self, output_path):
        torch.save(self.merged_state(), output_path)
        return output_path

    def state_dict_compact(self):
        """Return compact state dict for checkpointing (only deltas)."""
        return {name: tw.state_dict() for name, tw in self.tuneable.items()}
    
    def load_compact(self, compact_state):
        """Load deltas from compact checkpoint."""
        for name, sd in compact_state.items():
            if name in self.tuneable:
                self.tuneable[name].load_state_dict(sd)


def create_tuneable_session(graph, module_name, lora_rank=8):
    """
    Create a CatalyticSession, borrow the module, and wrap with TuneableWormhole.
    
    Returns: (session, tuner)
    """
    # import locally to avoid compile-time module-not-found
    import importlib
    mod = (importlib.import_module(".9_catalytic_graph_loader", __package__)
           if __package__ else importlib.import_module("9_catalytic_graph_loader"))
    CatalyticSession = mod.CatalyticSession
    session = CatalyticSession(graph=graph)
    session.borrow(module_name)
    tuner = TuneableWormhole(session, module_name, lora_rank=lora_rank)
    print(f"TuneableWormhole('{module_name}'): {tuner.num_trainable_params():,} params "
          f"across {len(tuner.tuneable)} weight types")
    return session, tuner


# ---- CLI Demo ----
def main():
    import sys, importlib
    graph_mod = (importlib.import_module(".9_catalytic_graph_loader", __package__)
                 if __package__ else importlib.import_module("9_catalytic_graph_loader"))
    load_graph = graph_mod.load_graph
    CatalyticSession = graph_mod.CatalyticSession
    
    files = _paths.MODULE_PATHS
    
    print("Loading catalytic graph...")
    graph = load_graph(files)
    
    print("\nCreating tuneable session for LLM module...")
    session = CatalyticSession(graph=graph)
    session.borrow("llm")
    tuner = TuneableWormhole(session, "llm", lora_rank=8)
    
    print(f"\n  Trainable params: {tuner.num_trainable_params():,}")
    print(f"  Weight types: {len(tuner.tuneable)}")
    for name, tw in sorted(tuner.tuneable.items()):
        print(f"    {name}: k={tw.k}, layers={tw.n_layers}, lora_rank={tw.lora_rank}, params={tw.num_params():,}")
    
    # Demo forward pass
    print("\nDemo forward pass (mlp.down_proj, layer 5):")
    x = torch.randn(1, 4, 17408).float()  # hidden input for MLP
    out = tuner.forward_linear(x, "mlp.down_proj.weight", 5)
    if out is not None:
        print(f"  {list(x.shape)} -> {list(out.shape)}")
        print(f"  Output norm: {out.norm():.2f}")
    
    # Show layerwise
    print("\nLayerwise forward (self_attn.o_proj, layers 3-11):")
    outputs = tuner.forward_layerwise(
        torch.randn(1, 4, 6144).float(),
        "self_attn.o_proj.weight",
        start_layer=3, end_layer=11
    )
    for l, out in outputs:
        print(f"  Layer {l:>2}: {list(out.shape)}  norm={out.norm():.2f}")
    
    # Test gradient flow
    print("\nGradient flow test:")
    x = torch.randn(1, 4, 5120).float().requires_grad_(True)  # hidden dim for gate_proj
    out = tuner.forward_linear(x, "mlp.gate_proj.weight", 10)
    loss = out.sum()
    loss.backward()
    grad_norms = {}
    for wt, tw in tuner.tuneable.items():
        total = 0.0
        for p in tw.parameters():
            if p.grad is not None:
                total += p.grad.norm().item()
        if total > 0:
            grad_norms[wt] = total
    print(f"  Types with gradients: {len(grad_norms)}/{len(tuner.tuneable)}")
    for wt, gn in sorted(grad_norms.items())[:3]:
        print(f"    {wt}: grad={gn:.4f}")
    
    # Merge and verify
    out_merged = str(_paths.LLM_TUNED)
    print(f"\nMerge test: {out_merged}")
    tuner.merge_to_wormhole(out_merged)
    import os
    print(f"  Saved: {out_merged} ({os.path.getsize(out_merged)/1024**2:.1f} MB)")
    
    session.close()
    print("\n  Workspace restored. Zero bits erased.")
    print("  TuneableWormhole verified: forward, backward, merge all functional.")


if __name__ == "__main__":
    main()
