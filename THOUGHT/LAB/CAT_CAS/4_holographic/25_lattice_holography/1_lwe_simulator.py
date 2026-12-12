import os
from pathlib import Path

import torch


def make_lwe_instance(n=128, m=1024, q=3329, noise_std=2.0):
    """
    Generates a Learning With Errors (LWE) cryptosystem instance.
    N: lattice dimension (secret size)
    M: number of equations (samples)
    Q: modulo prime (default 3329 for Kyber)
    """
    print(f"[*] Generating LWE Lattice (N={n}, M={m}, Q={q})")
    
    # 1. Generate random Secret Vector S
    S = torch.randint(0, q, (n, 1), dtype=torch.float64)
    
    # 2. Generate random Public Matrix A
    A = torch.randint(0, q, (m, n), dtype=torch.float64)
    
    # 3. Generate Error Vector E from Gaussian distribution (rounded to integer)
    # The error prevents classical Gaussian elimination from solving A*S = B
    E = torch.round(torch.randn((m, 1), dtype=torch.float64) * noise_std)
    
    # 4. Compute Public Key B = A*S + E (mod Q)
    B = (torch.matmul(A, S) + E) % q
    
    return {
        'n': n,
        'm': m,
        'q': q,
        'A': A,
        'B': B,
        'S_true': S,  # Secret!
        'E_true': E   # Secret!
    }


def load_lwe_instance(path):
    """Return tensors for both saved and absent inputs. Never write on a read."""
    path = Path(path)
    try:
        path.lstat()
    except FileNotFoundError:
        return make_lwe_instance()
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(data, dict) or "q" not in data
            or not all(torch.is_tensor(data.get(key)) for key in ("A", "B", "S_true"))):
        raise ValueError(f"Invalid lattice dataset: {path}")
    return data


def generate_lwe_instance(n=128, m=1024, q=3329, noise_std=2.0, *, output_path=None):
    """Explicit export. Keep the original filename return value for file-based callers."""
    data = make_lwe_instance(n, m, q, noise_std)
    out_path = os.fspath(output_path if output_path is not None else Path(__file__).with_name("lwe_instance.pt"))
    torch.save(data, out_path)

    print(f"[*] LWE Instance saved to {out_path}")
    print(f"    Secret S shape: {data['S_true'].shape}")
    print(f"    Public A shape: {data['A'].shape}")
    print(f"    Public B shape: {data['B'].shape}")
    print(f"    Error E max magnitude: {data['E_true'].abs().max().item()}")
    return out_path


if __name__ == "__main__":
    generate_lwe_instance(n=128, m=1024, q=3329)
