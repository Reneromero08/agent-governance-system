# 3-body coupling results: two budgets, two files

The paper's figures and the one-invocation reproduction use different budgets, so they
are kept in separate files rather than overwriting each other.

```text
E_3BODY_coupling_full.json
  budget  20 seeds x 50 chains x 5000 sweeps per arm, run as two invocations
  k=1     266/1000 = 0.266
  k=48    121/1000 = 0.121
  Fisher  1.861e-16
  note    the figures reported in RESULTS_BATCH4.md, DELIVERABLE_2_NEGATIVE.md section 9a and the batch-3 commit message

E_3BODY_coupling_default.json
  budget  10 seeds x 50 chains x 3000 sweeps per arm, one invocation, default flags
  k=1     78/500 = 0.156
  k=48    32/500 = 0.064
  Fisher  4.117e-06
  note    goal item 4a: demonstrates both arms complete in one invocation. Lower rates are expected from the shorter budget; the ordering and significance are unchanged
```

Both show the same ordering with the same significance. The default invocation is the
one that satisfies goal item 4a; `--seeds 20 --sweeps 5000` reproduces the paper exactly.
