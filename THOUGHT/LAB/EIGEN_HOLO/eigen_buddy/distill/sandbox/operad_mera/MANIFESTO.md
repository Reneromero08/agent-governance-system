# Operadic MERA for syntax

**Undated proposal, reviewed 2026-12-13.** This sketch explores whether a
tree of tensor contractions can represent syntax. It has no accompanying
benchmark. The proposed migration and removal of earlier implementations
are withdrawn. [Inference](../../inference.py), [corpus preparation](../../train/crystalline_burn.py)
and [syntax validation](../../validator.py) remain comparison points.

## 1. Mathematical proposal

### 1.1 The Operad (The Geometry of Syntax)
An Operad $\mathcal{O}$ defines operations with $k$ inputs and 1 output. 
In PyTorch, an operadic tensor $T$ for a $k$-arity operation has shape `(D_out, D_in1, D_in2, ..., D_ink)`.
*   **Leaf (Token):** Shape `(D,)`
*   **Unary (e.g., `return`):** Shape `(D, D)`
*   **Binary (e.g., `a + b`):** Shape `(D, D, D)`
*   **Ternary (e.g., `if cond: body`):** Shape `(D, D, D, D)`

A shape mismatch can rule out some contractions. Distinct syntax categories
can still share a shape. Testing legality requires an independent parser.

### 1.2 MERA (The Physics of Renormalization)
To move between the deep semantic bulk and the syntactic boundary, we use MERA (Multi-scale Entanglement Renormalization Ansatz).
*   **Disentanglers ($U$):** Unitary tensors of shape `(D, D, D, D)` that act on adjacent boundary nodes to remove local syntactic noise (e.g., matching brackets, indentation crosstalk). $U^\dagger U = I$.
*   **Isometries ($W$):** Coarse-graining tensors of shape `(D, D, D)` that map 2 boundary nodes into 1 bulk node (Parsing), or 1 bulk node into 2 boundary nodes (Generation). $W^\dagger W = I$.

---

## 2. Historical PyTorch sketch

This incomplete example assumes vocabulary arrays absent from the
[current phase archive](../../HANDOFF.md#1-what-the-phase-file-contains).
The shape and allocation issues in section 3 prevent direct use.

### 2.1 Routing and leaf tensors

```python
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

class OperadicMERA:
    def __init__(self, D, holo_path, depth=4):
        self.D = D
        self.depth = depth
        
        # 1. Disentanglers (Unitary noise removers)
        self.U = torch.randn(depth, D, D, D, D, dtype=torch.complex64)
        self.U = self._unitarize(self.U)
        
        # 2. Isometries (Coarse-graining / Tree expansion)
        self.W = torch.randn(depth, D, D, D, dtype=torch.complex64)
        self.W = self._isometrize(self.W)
        
        # 3. WALL B FIX: Load Semantic Leaves from the .holo Wormhole
        # No random initialization. The leaves are the frozen Platonic anchors.
        self.V_leaves = self._load_holo_leaves(holo_path, D)
        
        # 4. WALL C FIX: Universal Operadic Router
        # Instead of hardcoding AST arities, this tensor routes the boundary 
        # expansion dynamically based on the phase resonance of the parent node.
        # Shape: (D, max_arity * D) -> maps 1 parent to up to 3 children dynamically
        self.UniversalRouter = torch.randn(D, 3 * D, dtype=torch.complex64)
        self.UniversalRouter = self._isometrize(self.UniversalRouter.unsqueeze(0)).squeeze(0)

    def _load_holo_leaves(self, holo_path, D):
        """Loads the 124,419 vocabulary leaves from the distilled Qwen 27B phase grating."""
        # In production, map this to your actual .holo loading logic
        holo_data = np.load(holo_path) 
        # Extract the embedding eigenmodes (assuming shape [Vocab, D])
        leaves_real = torch.tensor(holo_data['embed_real'], dtype=torch.float32)
        leaves_imag = torch.tensor(holo_data['embed_imag'], dtype=torch.float32)
        leaves = torch.complex(leaves_real, leaves_imag)
        
        # Project to bond dimension D if necessary, and normalize to S^1
        if leaves.shape[-1] != D:
            proj = torch.randn(leaves.shape[-1], D, dtype=torch.complex64) * 0.01
            leaves = leaves @ proj
            
        return F.normalize(leaves, p=2, dim=-1)

    def _unitarize(self, T):
        """Apply SVD to the final two axes."""
        shape = T.shape
        T_flat = T.reshape(-1, shape[-2], shape[-1])
        U, S, V = torch.linalg.svd(T_flat, full_matrices=False)
        T_unitary = torch.bmm(U, V)
        return T_unitary.reshape(shape)

    def _isometrize(self, T):
        """Enforces W^dagger W = I"""
        shape = T.shape
        T_flat = T.reshape(-1, shape[-1])
        U, S, V = torch.linalg.svd(T_flat, full_matrices=False)
        W_iso = torch.bmm(U, V)
        return W_iso.reshape(shape)
```

### 2.2 Proposed generation loop

The sketch passes an output buffer to PyTorch. It contains no Rust tape call
or allocator measurements.

```python
def catalytic_contract(tensor_a, tensor_b, out_buffer):
    """
    Proposed buffered contraction.
    """
    torch.matmul(tensor_a, tensor_b, out=out_buffer)
    return out_buffer

def generate_holographic_code(engine, intent_tensor, max_leaves=50):
    """
    intent_tensor: Shape (D,) - The semantic gravity well in the bulk.
    """
    # This allocation grows with max_leaves.
    max_boundary_nodes = max_leaves * 3 # Max theoretical expansion
    boundary_buffer = torch.zeros(max_boundary_nodes, engine.D, dtype=torch.complex64, device=intent_tensor.device)
    boundary_buffer[0] = intent_tensor
    
    active_nodes = 1
    generated_tokens = []
    
    # Pre-allocate contraction buffers.
    expand_buffer = torch.zeros(engine.D, 3 * engine.D, dtype=torch.complex64, device=intent_tensor.device)
    
    for step in range(max_leaves):
        # 1. UNIVERSAL ROUTING (Wall C Fix)
        # The parent node dynamically routes its expansion based on its phase
        parent_node = boundary_buffer[active_nodes - 1]
        
        # In-place contraction: Parent (D) x Router (D, 3D) -> Children (3D)
        catalytic_contract(parent_node.unsqueeze(0), engine.UniversalRouter, expand_buffer.unsqueeze(0))
        
        # Reshape into 3 potential child nodes
        children = expand_buffer.view(3, engine.D)
        
        # 2. DISENTANGLE (Apply U^dagger to remove syntactic crosstalk)
        # Applied in-place to the children buffer
        U_adj = engine.U[0].conj().T.reshape(engine.D, engine.D) # Simplified for 1D boundary
        catalytic_contract(children, U_adj, children) 
        
        # 3. OPERADIC COLLAPSE (The Born Rule on the Boundary)
        # Project the newest child onto the .holo Token Vocabulary
        # leaf_resonance shape: (3, Vocab)
        leaf_resonance = torch.abs(children @ engine.V_leaves.conj().T)
        
        # 4. MEASUREMENT
        # Select the token with the highest phase resonance across the expanded nodes
        best_child_idx, best_leaf_idx = torch.unravel_index(torch.argmax(leaf_resonance), leaf_resonance.shape)
        token_id = best_leaf_idx.item()
        generated_tokens.append(token_id)
        
        # 5. CARRIER SUBTRACTION & BOUNDARY UPDATE
        # Inject the selected leaf back into the boundary buffer
        emitted_leaf = engine.V_leaves[token_id]
        
        # Add to boundary buffer (in-place)
        if active_nodes < max_boundary_nodes:
            boundary_buffer[active_nodes] = children[best_child_idx] + emitted_leaf
            boundary_buffer[active_nodes] = F.normalize(boundary_buffer[active_nodes], p=2, dim=-1)
            active_nodes += 1
            
        # Subtract emitted phase from the parent to prevent loops (Vacuum Sealing)
        boundary_buffer[active_nodes - 2] -= (boundary_buffer[active_nodes - 2].dot(emitted_leaf.conj()) * emitted_leaf)
        boundary_buffer[active_nodes - 2] = F.normalize(boundary_buffer[active_nodes - 2], p=2, dim=-1)
        
    return generated_tokens
```

---

## 3. What remains unverified

- **Inputs.** The loader assumes `embed_real` and `embed_imag`. The distiller
  writes per-matrix phase gratings, so a vocabulary source is missing.
- **Shapes.** For D > 1, a D × 3D buffer has 3D² entries. The proposed
  three-child view needs 3D. The four-axis disentangler has D⁴ entries
  and cannot be reshaped to D × D either.
- **Storage.** The boundary buffer grows with the maximum number of leaves.
  Projection onto the vocabulary creates additional intermediate arrays.
- **Restoration.** The proposed Feistel tape would need before-and-after
  checks of the full borrowed buffer. A unit vector norm cannot detect
  a changed direction, and discrete token selection can lose information.
  Energy use requires a separate measurement.
- **Syntax.** Compare parser acceptance and task correctness against the
  [guided prototype](../../HANDOFF.md#4-what-guided-generation-supplied)
  on unseen prompts. No such comparison accompanies this proposal.
