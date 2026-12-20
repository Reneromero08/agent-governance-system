# Study 247 · reader variants

The reader used by the recorded trials limits representatives to 12.
The four input manifests in learned247, pool247, rewire247 and review247
pin the same reader. The [64-candidate edit](blind247-cap64.patch) was
found locally without matching results. Keep it separate from the baseline.

| File state | SHA-256 |
|---|---|
| Recorded reader | `dd17167e893c24091bcb798a82582c18f321c3cc08cbb6e9192f99a103008730` |
| Local variant | `42a3e1c34c60284487648c34bfcb9ff94b6997563f87f3da83d8a1a1c191f73d` |

The patch is relative to the AGS root. It changes just the candidate cap.
Verify the resulting file hash before using the variant for a new study.
