# CAT_CAS -> Holographic Brain: Integration Dossier

> This proposal first appeared in Git on 2026-05-22 (`f01e0768`).
> The snippets illustrate ideas for transferring periodic-signal methods
> to neural weights. See the [cavity experiments](../pipeline/02_cavity/)
> and [later model tests](../HOLO_HISTORY.md#dated-evidence) for evidence.

## What transfers from Subphases 20-21

### 1. Phase Cavity (The Core Transfer)
The [source experiment](../../../CAT_CAS/3_physics_complexity/21_holographic_elliptic_sieve/3_recursive_rho.py)
defines `phase_cavity_recursive(a, p)`. The signal interface below is pseudocode.

**What it does**: Takes a signal and its maximum possible period (ring size), sieves out harmonics that aren't physically required to produce the observed periodicity. Only keeps the irreducible fundamental gears.

**How to use it in the brain**: 
```python
def phase_cavity_recursive(signal, ring_size):
    """
    signal: any periodic structure (attention weights, hidden states, etc.)
    ring_size: maximum possible period (e.g., model dimension, head count)
    Returns: list of irreducible frequency components that ARE required
    """
    gears = factorize(ring_size)  # prime factors of the ring
    required = []
    for k in gears:
        harmonic = ring_size // k
        response = probe_signal(signal, harmonic)  # test at this harmonic
        if response != identity:  # harmonic is physically necessary
            required.append(k)
    return required
```

The original proposal would apply a one-pass harmonic sieve after SVD
and compare the resulting projections to the trained adapters from 4.5.
Whether the retained modes preserve attention routing remains open.

### 2. Moiré Decomposition (The Theory)
See the [Moiré experiment](../../../CAT_CAS/3_physics_complexity/20_catalytic_eigen_shor/20_10_tiny_compress_phase/9_moire_decompose.py).

**What it proved**: Complex periodic signals are Moiré patterns — the superposition of simpler, independent periodic modes. By Chinese Remainder Theorem, a signal on `Z_N` decomposes into independent signals on `Z_p` and `Z_q`.

**Why it matters**: Attention weight matrices are Moiré patterns of independent frequency components. The `.holo` SVD extracts principal components, but the Moiré insight tells you WHY: the attention mechanism routes information through independent frequency channels. Understanding this means you can decompose attention into its fundamental modes rather than treating it as a black box.

### 3. D_pr Measurement (.holo Spectral Analysis)
See the [projection module](../compression/image/holo_core.py).

**What it does**: `analyze_spectrum(X)` measures the participation dimension `D_pr` — the effective number of independent dimensions in any observation matrix.

The threshold below was an experimental heuristic. Measure reconstruction
error and held-out predictions before adopting a specific width.

**Usage**:
```python
from holo_core import analyze_spectrum, choose_k
# X = flattened attention weight matrix
spectrum = analyze_spectrum(X)
if spectrum.participation_dimension < ambient_dim * 0.5:
    k = choose_k(spectrum, policy="participation")
    # Candidate rank for evaluation
else:
    k = ambient_dim
```

### 4. Complex-Native Representation
**Finding from 20.10.2**: Working in the complex plane (`S^1`) preserves phase topology. Flattening to real+imag (`R^2`) doubles apparent dimension and destroys phase structure.

The proposal explored complex-valued weights. The current `holo_core.py`
casts observations to real float64, so passing complex arrays discards the
imaginary component. See the [topology codec](../compression/image/catcas_holo_image.py)
for a separate complex-valued image implementation.

### 5. Catalytic Principle (Borrow, Compute, Restore)
**From Subphase 20**: All computation should borrow the original data structure without destroying it. The weight matrix is the catalytic tape.

**Why it matters**: The compressed representation should be DERIVED from the original weights (read-only), not REPLACE them. The `.holo` engine already does this — `analyze_spectrum` and `project` are read-only operations. The original weights remain intact for verification.

## What does NOT transfer

- **Pollard's rho / gcd scan**: Factoring algorithms. Irrelevant to neural computation.
- **Autocorrelation period detection**: Designed for 1D periodic signals. Not applicable to weight matrices.
- **Torus winding analysis**: Specific to phase grating trajectories on modular arithmetic sequences.
- **Cepstrum recursion**: Amplifies weak periodic signals in time series. Not relevant to static weight matrices.

## Integration Architecture

```
Layer weights (read-only, catalytic tape)
    |
    v
analyze_spectrum() -> D_pr measurement
    |
    +-- D_pr < 0.5 * ambient? -- NO -> Keep layer intact
    |
    YES
    v
project() -> .holo compressed eigenbasis
    |
    v
Phase Cavity -> identify required eigenmodes, discard dispersion
    |
    v
render() -> reconstructed attention with only essential frequencies
    |
    v
Inference with phase-coherent, dispersion-free attention routing
```

## Open question

Can a single pass through the phase cavity replace the adapters in
[subphase 4.5](REPORT_4_5.md)? A direct comparison would need the same
checkpoint, storage budget and held-out prompts for both techniques.
