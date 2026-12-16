# When all the distinct-prime predictions pass

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observer_closure.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether shared prime products force the same observable algebra
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact adversarial finite model with no new spectral bands
OFF-FRAME: signed linear response and a positive inner product are extra access

**Decision. Keep the composite prediction as a test of branch matching. Test closure separately.** Two observers can agree perfectly on products of distinct primes while both miss the same part of the underlying dynamics. A stronger test asks which facts become knowable only when the observers combine their evidence.

This is a review of the proposed experiment after [Study 276](STUDY276.md). [The exact controls](observer_closure.py) are synthetic. No new spectral bands were opened. No measurement on the Picard windows or demonstration of independent wave-to-gas transfer is claimed.

## What the first proposal assumes

Let $B$ prepare input columns and $C$ read linear responses. Write $Y_g=CT_gB$ and require only the reference $Y_0=CB$ to be invertible. For coprime indices use $T_{pq}=T_pT_q$. With $P=B(CB)^{-1}C$,

$$Y_{pq}-Y_pY_0^{-1}Y_q=CT_p(I-P)T_qB.$$

A zero residual means any missed part of $T_qB$ is invisible after applying $CT_p$. It need not be zero. An unknown common change $Y'_g=L Y_g R$ multiplies this residual on the left by $L$ and right by $R$. Vanishing survives that change. A different frame for every prime destroys this argument. So can gain changes inside a sum before the response matrix exists.

[Study 273, section 4](STUDY273.md#4-from-local-prime-operators-to-an-infinite-wave) already predicts closure on the odd wave and its even partner under its simple odd eigenline and anchor assumptions. One physical eigenlevel can have two Hecke branches. Counting matrix dimensions alone cannot establish physical multiplicity. Building the responses by multiplying those same two fitted branch matrices would assume the answer.

## Control 1. Any number of distinct prime tests can miss an entire family of hidden states

Consider two visible branches $k$. In each, take one independent fair sign $s_i$ per prime. Let $T_i$ act diagonally by $a_{ik}+s_i/4$. All these real operators commute and are self-adjoint. Prepare the constant unit vector over the signs in each branch, and read inner products against those same vectors. Compare with a world that has only the two visible weights $a_{ik}$.

Every squarefree product agrees exactly between the two worlds because

$$\mathbb E\prod_{i\in F}(a_{ik}+s_i/4)=\prod_{i\in F}a_{ik}.$$

The repeated index instead gives $\mathbb E(a_{ik}+s_i/4)^2-a_{ik}^2=1/16$. This construction works for any finite number of generators. The replay uses eight labels in four conjugate pairs, 256 sign patterns per branch and a fixed nonorthogonal change on both sides. **All 247 products of two or more distinct labels pass. All eight square checks detect hidden variation.** These are formal local operators. No global automorphic realization of this countermodel is asserted.

Repeated eigenvalues do not explain the failure. A second two-prime control takes the weights in Control 2 and perturbs each branch by $((s+2t)/16,(2s-t)/16)$ for independent fair signs $s,t$. Each operator has eight distinct eigenvalues. The covariance vanishes, so the entire two-by-two product prediction still passes. Each variance is $5/256$.

## What a repeated prime can certify

In the full-level normalization of [De Clerck, Hartnoll and Yang, equations 83–84 and Appendix B](https://arxiv.org/pdf/2507.08788#page=19), $T_{p^2}=T_p^2-I$. The subtraction matters. For a positive Gram measurement $C=B^*$, self-adjoint $T_p$ and $G=B^*B$ invertible, $P$ is the orthogonal projector and

$$E_p=Y_{p^2}+G-Y_pG^{-1}Y_p
      =[(I-P)T_pB]^*[(I-P)T_pB].$$

Thus $E_p=0$ if and only if the observed span is invariant under that generator. Testing each generator gives closure under its products and prime-power recurrences. In this model the largest eigenvalue of $G^{-1}E_p$ is the squared maximum leakage on unit vectors in the span. Fixed two-sided frame changes preserve those eigenvalues by similarity. Orthogonality must hold in the underlying experiment. The recorded matrices may use different input and output coordinates provided these stay fixed across all settings.

**The caveat has its own control.** Read the diagonal operator with nodes $(-1,0,1)$ using a constant input and signed output weights $(3,6,-1)/8$. It gives the first two moments of a single node at $-1/2$ perfectly. The cubic moment is $-1/2$ instead of $-1/8$. This oblique readout passes the square while missing part of the action. A finite set of point evaluations or magnitude-only readings has no automatic right to the Gram argument. If the required inner products cannot be certified, use independent sites as attempts to falsify closure and leave the positive claim open.

## Control 2. Which pieces belong to the same branch?

For $p$ take the unordered weights $(1/2,3/2)$ and for $q$ take $(3/4,-1/2)$. The two possible relative pairings have identical individual spectra and prime-power traces. Their mixed traces are **$-3/8$ and $7/8$**. A simultaneous branch exchange preserves the trace. An exchange at just one prime changes it.

### The invariant to measure

On the two-branch model write $S_p=t_p^++t_p^-$, $d_p=t_p^+-t_p^-$, and $\Delta_p=|d_p|$. Let $\tau_{pq}$ be the trace of $T_pT_q$ restricted to this plane. Expanding the two products gives

$$K_{pq}=2\tau_{pq}-S_pS_q=d_pd_q.$$

This is a rank-one matrix for a nonzero split vector. Its off-diagonal entries say which weights travel together. Its diagonal tests a separate prediction about the spread in each prime. For $p=q$ use $\tau_{pp}=\operatorname{tr}(T_{p^2}|_{\rm plane})+2$ in this normalization. In a compressed experiment use the trace of the **independently observed** product response normalized by the reference, including that same correction. Rank one by itself cannot establish invariance of the span.

With $m$ nonzero splits of known size and no other constraints on pairing, there are $2^{m-1}$ distinct joint patterns. A global branch swap changes nothing. Fix one anchor. One relative sign per remaining prime suffices and $m-1$ bits are necessary in the worst case if every pattern is allowed and the task is to recover them all. Predict every link away from the anchor before measuring it. A negative product of three resolved edge signs around a triangle rules out a common pairing. A consistent set of signs alone cannot establish the predicted magnitudes.

**Exact stress test.** On four pairs the replay separates all eight possible patterns. Three anchor signs predict the three reserved mixed traces correctly, even in the hidden world. There the independently measured matrix is $dd^\top+I/4$, full rank despite perfect agreement off the diagonal. Each branch adds $1/16$ to the second moment, and the trace sums two branches before the factor of two. This is why we need both kinds of measurement.

## An experiment where the observers actually need each other

Use $p=2+i$, $q=3+2i$, hence $pq=4+7i$. Work under the simple odd eigenline and nonzero anchor assumptions of [Study 273](STUDY273.md#why-this-reaches-the-primon-coefficients). Its common even partner $g$ gives $D_\nu\psi=d_\nu g$ for $D_\nu=T_\nu-T_{\bar\nu}$.

1. **Gas observer.** Supply only the unordered real pairs, giving $S_p,S_q,\Delta_p,\Delta_q$. Audit the entire input for invariance under reversing just one pair. [Study 252](TRANSFER252.md) already contains a line $F=h(u-v)/X$ sensitive to the relative sign. Replaying that full tape would give away the answer whenever the sign is resolved. Distinguish a deliberately restricted channel from a natural limit on gas measurements.
2. **Wave observer.** Send a single bit $\sigma=\operatorname{sgn}(d_pd_q)$. At a common site compare $|D_p\psi+D_q\psi|^2$ with $|D_p\psi-D_q\psi|^2$. The difference is $4d_pd_q|g|^2$. The readout requires coherent mixing and a common gain. Refuse if zero remains possible. This uses the sign operation already derived in Study 273.
3. **Joint prediction.** Seal $\tau_{pq}=(S_pS_q+\sigma\Delta_p\Delta_q)/2$. The rival predictions differ by $\Delta_p\Delta_q$. Reserve a separate site and measure $(T_{pq}+T_{\overline{pq}})\psi=\tau_{pq}\psi$ directly with a usable signed reference. This follows because reflection exchanges the two joint branches. Multiplying the submitted factors to generate the answer would make the test circular. Check independently measured prime squares as a separate test of what escaped.

Compare both observers together against each alone, wrong references, a one-prime swap and a simultaneous swap. Balance the two possible assignments and vary the magnitudes. A global swap must preserve the target. Exclude lookup through IDs, shared fitted coefficients or the stored answer. On the archive first ask whether competing pairings are **actually admissible** given each observer's whole input. Without competing explanations there is no demonstrated need for the second observer.

[Study 276](STUDY276.md) supplies a gain control. It does not supply arbitrary signed matrices or positive inner products. Propagate the joint error set through the reference inverse, with one bad raw reading per proposed history shared across all its products. A singular reference prevents that inference. On the eight existing windows ask which predictions agree across a nonempty set of admissible continuations, including the unknown tail. These are proposed checks. The exact replay tests the algebra and the countermodels only.

[Eight independent OpenCode Go DeepSeek Flash review digests](observer_reviews.json) record the challenges and how they affected the design. The finite controls and the derivations here were checked separately from those reviews.

Carrier: catalytic_tape
Geometry: branch orientation across primes and leakage out of an observed span
Tape-native loop: read immutable sign rows and compare exact moments without changing them
Repro: bash ../compass_cpu.sh observer_closure.py
Hardware dependency: none
