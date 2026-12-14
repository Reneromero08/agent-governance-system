"""Read-only CPU replay of the Compass divisor-pair to EIGEN_BUDDY handoff."""

import itertools, math, sys
from fractions import Fraction
from unittest.mock import patch
import torch

sys.path.insert(0, "EIGEN_HOLO/eigen_buddy")
from core.attention import MultiHeadComplexAttention

P, N = (2, 3, 5, 7), 210
divisors = [d for d in range(1, N + 1) if N % d == 0]
starts = [d for d in divisors if d < N // d]

def toggle(d, p):
    return d // p if d % p == 0 else d * p

# Scorer-only identity and complement checks. Engine sees only a probe response.
unsigned_ties = 0
for d in starts:
    for count in range(1, 5):
        for subset in itertools.combinations(P, count):
            pair = (d, N // d)
            ratios = []
            for start in pair:
                x = start
                for p in subset:
                    x = toggle(x, p)
                ratios.append(Fraction(x, start))
            assert ratios[0] * ratios[1] == 1
            assert max(ratios[0], 1 / ratios[0]) == max(ratios[1], 1 / ratios[1])
            unsigned_ties += 1

def signed_probe(start, p):
    x = toggle(start, p)
    response = Fraction(x, start)
    before_inverse = x
    x = toggle(x, p)
    assert x == start and before_inverse != start
    return (1 if response > 1 else -1) * math.log(max(response, 1 / response))

signals = [(signed_probe(d, p), signed_probe(N // d, p))
           for d in starts for p in P]
assert len(signals) == 32
scores = torch.tensor(signals, dtype=torch.float64).flatten()

b = MultiHeadComplexAttention(d_model=4, n_heads=1, geo_init=False).double().eval()
with torch.no_grad():
    for w in b.parameters():
        w.zero_()
    b.qr.weight[0, 0] = b.kr.weight[0, 1] = b.vr.weight[0, 2] = b.or_.weight[0, 0] = 1
    def embeddings(t, v=1):
        x = torch.zeros(t.numel(), 2, 4, dtype=torch.complex128)
        x[:, 0, 1], x[:, 0, 2], x[:, 1, 0] = -2j * t, v, 1
        return x
    x = embeddings(scores)
    y, si = b(x)
    assert torch.allclose(si[:, 0, 1, 0], scores)
    y = y[:, 1, 0].reshape(-1, 2)
    assert torch.equal(y[:, 0].real, y[:, 1].real)
    assert torch.equal(y[:, 0].abs(), y[:, 1].abs())
    assert torch.equal(torch.sign(y.imag), torch.sign(scores.reshape(-1, 2)))
    y_unsigned, _ = b(embeddings(scores.abs()))
    assert torch.equal(y_unsigned[::2], y_unsigned[1::2])
    with patch.object(torch, 'sin', side_effect=torch.zeros_like), patch.object(torch, 'cos', side_effect=torch.ones_like):
        zero, _ = b(x)
    assert torch.equal(zero[::2], zero[1::2])
    y_rotated, _ = b(embeddings(scores, 1j))
    assert torch.equal(torch.sign(y_rotated[:, 1, 0].real), -torch.sign(scores))

print(f"{unsigned_ties}/120 unsigned subset-probe ties")
print(f"{len(signals)}/32 signed pair splits through the native phase path")
print("32/32 tied under real-only, magnitude-only, unsigned-input, and zero-phase controls")
print("32/32 split under real-only readout after the fixed imaginary-value rotation")
print("64/64 toy probe states restored by the inverse; 64/64 fail if it is omitted")
