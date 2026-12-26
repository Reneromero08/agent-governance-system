# E23 · Read the occupied face before naming its vertices

Research-Gate: diagnostic theory and one frozen arithmetic falsification. No optimization, promotion or reopening a stopped mechanism.

* carrier: software_orbit
* geometry: a simplex of class modes projected into two disjoint prime sets and their mixed products
* tape-native loop: acquire a mixed response, withhold the dictionary, certify rank, expose calibration, test consistency and entropy
* hardware dependency: none
* repro: bash replay.sh

## Prediction before acquisition

For mode weights $w$, use two normalized prime response matrices $U,V$, each with a constant first row, and direct measurements of the normalized coefficients at $pq$. Distinct primes ensure the pure multiplicative law. The augmented matrix $M$ should equal $U\operatorname{diag}(w)V^\top$. Removing its first row and column by the Schur complement leaves the covariance in [the synthesis](../BIG_PICTURE.md). Its rank is the occupied face dimension $k-1$ when both restricted matrices have full column rank. The matrix with the ones has rank $k$. Guessing that all tiny singular values represent additional modes is unsafe.

If both full banks have certified least singular value bounds $s_U,s_V$ and every present weight is at least $\tau=1/512$, the nonzero singular values of $M$ are at least $\tau s_U s_V$. Withhold the dictionary from the rank reader. Give it the entry error ceiling, panel size and scalar gap only. Show a separate rank lower bound without the weight promise. Without the promise predict that a single strictly interior observation can be compatible with every larger support through $n$, leaving $\log_2(n-k+1)$ bits of Hartley uncertainty about dimension even when a smaller face is excluded.

After the order calls, supply calibrated left inverses $L,R$. Check the additional prediction that $\mathrm{tr}(L(M-\mu\nu^\top)R^\top)=1-\sum_i w_i^2$, where the two marginals include the constant. This measures concentration on a face. Bound the collision entropy $-\log_2\sum_i w_i^2$ and compare the trace with a direct inverse of one marginal. Reject inconsistent pairings by a two-sided bound on the recovered joint matrix. The reader without the dictionary may be fooled. Keep both verdicts.

## Single release

Use E22's two class-mode populations of 105 and 147, with fresh coefficients. Take the first 448 primes above 8192, 224 in each successive bank. Use coefficients divided by 2 at primes and 4 at products. Compute mixed products by reducing the forms at norm $pq$ before taking character sums, independently of the fitted mixture and the product formula. Check the integer shells by direct enumeration on fixed corner/interior pairs, cross-check principal counts with CatOS, and check the pure product law throughout. No reselecting primes if a bank fails.

In each panel, fixed seed 230023 plus panel index, use supports of sizes 1, 2, 3, 6, 16, 32, 64, $n-1$ and $n$ with integer weights from 1 to 3, plus two packets sharing eight modes in one field, uniform and 21 to 1 on a distinguished vertex. Add independent-product and row-mismatched controls for size 3, uniform 8 and size 32. Include two faint-mode twins per panel, sharing the exact same observations as the pure and uniform-eight sources, with total new mass $2^{-41}$. Hide the recipes, identities, control labels and all packet ordering. Commit the capture digests and public calibration contract before predicting, and seal predictions before grading. Use deterministic regenerators to avoid large signal fixtures.

Store measurements on a $2^{-36}$ grid with signed perturbation of five grid units, common error cap $2^{-32}$ including rounding, exact constant. Check the actual intervals independently. Use integer bounds on calibration and rank. Release calibrated entropy only with an error certificate. Compare the full read with direct single-bank inversion at its own lower cost. Preserve ambiguous and rejected cases. A full pass needs every standard packet correct at the stated promise, a real unresolved twin without the promise and successful paired controls under calibrated access. Distinguish any failure of rank alone from the calibrated test. Log actual costs and one-sided failures. Stop after this release. One CPU worker, 1,200 seconds per script, target under 1.6 GiB. No physical advantage, proof of wave existence or dictionary discovery is implied.
