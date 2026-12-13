"""Oracle-Integrated Cybernetic Engine — 4.8 implementation.

Replaces R = Tr(rho*C) (NaN-sensitive) with torus_circular_variance from
CAT_CAS 20.10.5's unified holo oracle. Measures phase coherence on the
unit circle S^1 — NaN-immune because all operations are bounded.

Maintains rolling buffer of L hidden states, maps them to complex torus,
computes circular variance as the resonance measure. Low variance = truth
state (deterministic), high variance = exploration. Rewired temperature
modulation via oracle instead of density matrix trace.
"""
from pathlib import Path
import sys
import math
import numpy as np
import torch

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.eigen_buddy.cybernetic_truth._cassette import (
        HoloLinear,
        load_cassette_model,
        patch_model_with_holo as patch_holo,
    )
    from EIGEN_HOLO.eigen_buddy.cybernetic_truth._components import (
        experiment_inputs,
        load_tokenizer,
    )
finally:
    sys.path.remove(_lab)


class TorusOracle:
    """Measures topological stability of hidden state trajectory.
    NaN-immune: operates on S^1 phase angles, not raw magnitudes."""

    def __init__(self, buffer_size=16):
        self.L = buffer_size
        self.buffer = []
        self.step = 0

    def push(self, hidden_state):
        """Add hidden state to rolling buffer. Returns torus metrics."""
        # Clean NaN, cast to float32 (torch.polar doesn't support bf16)
        h = torch.nan_to_num(hidden_state.float(), nan=0., posinf=0., neginf=0.)
        self.buffer.append(h)
        if len(self.buffer) > self.L:
            self.buffer.pop(0)
        self.step += 1

        if len(self.buffer) < 3:
            return {'circ_var': 0.5, 'winding_stability': 0.5, 'phase_coh': 0.5}

        # Build complex observation matrix on S^1
        obs = torch.stack(self.buffer)  # (n, D)
        D = obs.shape[-1]

        # Map to unit circle: normalize magnitude, use as phase
        norms = obs.norm(dim=-1, keepdim=True).float()
        max_norm = norms.max()
        if max_norm > 1e-9:
            phases = (norms / max_norm) * math.pi
        else:
            phases = torch.zeros_like(norms)
        phases = phases.squeeze(-1)  # (n,)

        # Complex torus embedding: z = exp(i * phase) — per-token scalar phase
        z = torch.polar(torch.ones_like(phases), phases)  # (n,) complex

        # Circular variance: 0 = perfectly aligned, 1 = uniform random
        mean_z = z.mean()  # scalar complex
        R_val = mean_z.abs().item()
        circ_var = 1.0 - R_val
        circ_var = max(0.0, min(1.0, circ_var))

        # Winding stability: std of cosine similarity between consecutive states
        if len(self.buffer) >= 2:
            diffs = []
            for i in range(1, len(self.buffer)):
                a = self.buffer[i]; b = self.buffer[i-1]
                an = a / (a.norm() + 1e-9); bn = b / (b.norm() + 1e-9)
                cos_sim = (an * bn).sum().item()
                diffs.append(1.0 - max(-1.0, min(1.0, cos_sim)))
            winding_stability = 1.0 - min(1.0, np.std(diffs) * 5)
        else:
            winding_stability = 0.5

        # Phase coherence: mean of |z| across the buffer
        phase_coh = R_val

        # NaN guard
        if math.isnan(circ_var): circ_var = 0.5
        if math.isnan(winding_stability): winding_stability = 0.5
        if math.isnan(phase_coh): phase_coh = 0.5

        return {
            'circ_var': circ_var,
            'winding_stability': winding_stability,
            'phase_coh': phase_coh,
        }


# =====================================================================
# Oracle-integrated inference
# =====================================================================
def oracle_inference(model, tokenizer, prompt, oracle, max_tokens=30):
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").to(device)['input_ids']
    output_tokens = []
    past_key_values = None

    print(f"Prompt: '{prompt}'")
    print("-" * 60)

    for step in range(max_tokens):
        with torch.no_grad():
            out = model(input_ids, past_key_values=past_key_values,
                       output_hidden_states=True, use_cache=True)

        logits = out.logits[:, -1, :]
        h_t = out.hidden_states[-1][:, -1, :].squeeze()

        # Oracle: torus metrics from rolling buffer
        metrics = oracle.push(h_t)
        circ_var = metrics['circ_var']
        winding = metrics['winding_stability']
        phase_coh = metrics['phase_coh']

        # Control law: circular variance drives temperature
        # Low variance (stable/truth) -> T ~ 0.3 (deterministic)
        # High variance (chaotic/exploring) -> T ~ 2.0 (exploratory)
        T = circ_var * 1.7 + 0.3

        # Sample
        safe = torch.nan_to_num(logits / T, nan=0., posinf=10., neginf=-10.)
        probs = torch.softmax(safe.float(), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        next_tok = torch.multinomial(probs, 1)
        output_tokens.append(next_tok.item())

        try:
            word = tokenizer.decode([next_tok.item()]).encode('ascii', errors='replace').decode('ascii')
        except:
            word = '?'

        rho = (circ_var < 0.3 and '~' or circ_var < 0.6 and '-' or '*')
        print(f"  {step+1:>2} {rho} var={circ_var:.3f} wind={winding:.3f} coh={phase_coh:.3f} T={T:.3f} | {word}")

        input_ids = next_tok
        past_key_values = out.past_key_values

    print("-" * 60)
    print(tokenizer.decode(output_tokens))


def main(argv=None):
    args = experiment_inputs(__doc__, argv, holo=True)

    print("=" * 78)
    print("ORACLE-INTEGRATED CYBERNETIC ENGINE (4.8)")
    print("  Replacing R=Tr(rho*C) with Torus Circular Variance")
    print("=" * 78)

    print("\nLoading model...", flush=True)
    tokenizer = load_tokenizer(args)
    model = load_cassette_model(args)
    print("Model ready.", flush=True)

    # Run oracle inference
    oracle = TorusOracle(buffer_size=16)
    prompt = "The most interesting thing about artificial intelligence is"
    oracle_inference(model, tokenizer, prompt, oracle, max_tokens=25)


if __name__ == "__main__":
    main()
