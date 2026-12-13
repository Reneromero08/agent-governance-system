# Phase multiplexing and reversible memory

**May 2026 proposal. Deployment advice withdrawn on 2026-12-13.** The original
Windows and PyTorch sketches proposed a fourfold reduction in key/value (KV)
cache storage and allocation-free use of idle memory. Neither sketch
establishes the promised behavior. The two checks below explain why.

## 1. Phase multiplexing mixes the heads

The proposed encoder assigns head h a phase θₕ = 2πh/13. For one element of
each real key, the stored complex value and the readout for head j are

```text
z = sum_h x_h exp(i θ_h)
Re(z exp(-i θ_j)) = x_j + sum_{h ≠ j} x_h cos(θ_h - θ_j)
```

The second term is interference. With only head 1 active and its key equal
to one, head 0 reads cos(2π/13), about 0.885, even though its own key is zero.
This counterexample rules out exact recovery for arbitrary keys. One complex
number provides only two real coordinates.

Replacing eight float32 keys with one complex64 entry changes the stored
payload from 32 bytes to 8. That calculation excludes intermediate tensors,
values and application memory. The sketch only handled keys. The claims of
−45 dB interference and 75% lower VRAM use have no matching measurements here.

For a different approach with explicit reconstruction and cost accounting,
see [the spectral codec tests](alignment/tests/test_eigen_compress.py) and
[the GPT-2 compression barrier](../holo/weights/pipeline/05_validate/results/REPORT_COMPRESSION_BARRIER.md).
The latter reported much higher effective ranks for keys and values than
for hidden states.

## 2. Applying XOR twice has a precondition

The proposed Windows sketch created a page-file-backed mapping and allocated
an equally long random key. It also copied the buffer to compute a hash.
These operations already require storage. The sketch supplied no mechanism
for obtaining an idle application's memory or coordinating concurrent access.

For original bytes x and key k, XOR cancels if the intermediate bytes remain
unchanged. A computation f between the two passes yields
`f(x XOR k) XOR k`. If f flips one bit, the restored value differs from x
by that same bit. A check after the write can detect a discrepancy but
cannot recover the missing state. The deployment and crash-recovery claims
are withdrawn.

A meaningful test would use a buffer owned by the experiment, compare every
byte before and after a computation that changes the buffer, and count
the key, copies and temporary storage. The [evidence timeline](KNOWN_LIMITATIONS.md#evidence-timeline)
distinguishes restoration from energy measurements.
