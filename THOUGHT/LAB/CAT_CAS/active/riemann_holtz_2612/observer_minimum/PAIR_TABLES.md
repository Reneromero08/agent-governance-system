# Paired handoff timing ledger

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair_audit.py
Research-Gate: diagnostic ledger for trial 012

Median guest ticks per job from six boots of 1,024 jobs each.
Audited cost uses the median of sums. Late loads count access to
the first input after the cut, reconstructed from branch order.
See [the protocol and findings](PAIR.md).

## uniform

| Method | Task | Check | Audited | Mean late loads | Max late loads |
|---|---:|---:|---:|---:|---:|
| demand | 1,230.59 | 13,601.78 | 14,812.41 | 32.646 | 65 |
| ends | 1,214.35 | 13,554.25 | 14,763.43 | 32.900 | 65 |
| probe | 649.16 | 13,745.23 | 14,377.99 | 1.000 | 1 |
| selective | 1,197.19 | 13,556.56 | 14,750.43 | 30.657 | 62 |
| cache | 1,349.67 | 13,551.16 | 14,894.63 | 0.494 | 1 |
| member | 2,599.54 | 13,622.94 | 16,184.10 | 0.000 | 0 |

| Seed | Fastest direct | Member / direct | Including checks |
|---|---|---:|---:|
| 12121 | probe | 3.8566 | 1.1279 |
| 12122 | probe | 3.9291 | 1.1069 |
| 12123 | probe | 3.8981 | 1.1392 |
| 12124 | probe | 4.0808 | 1.1281 |
| 12125 | probe | 5.3214 | 1.1892 |
| 12126 | probe | 4.0412 | 1.1318 |

## prefix

| Method | Task | Check | Audited | Mean late loads | Max late loads |
|---|---:|---:|---:|---:|---:|
| demand | 1,788.70 | 13,525.56 | 15,314.26 | 64.511 | 65 |
| ends | 1,233.01 | 13,473.47 | 14,706.49 | 33.969 | 65 |
| probe | 1,837.64 | 13,473.49 | 15,300.80 | 1.000 | 1 |
| selective | 1,234.82 | 13,456.00 | 14,689.98 | 31.696 | 62 |
| cache | 1,620.81 | 13,494.94 | 15,130.54 | 0.511 | 1 |
| member | 2,125.77 | 13,467.80 | 15,578.08 | 0.000 | 0 |

| Seed | Fastest direct | Member / direct | Including checks |
|---|---|---:|---:|
| 12121 | selective | 1.7091 | 1.0613 |
| 12122 | ends | 1.7208 | 1.0610 |
| 12123 | selective | 1.8207 | 1.0720 |
| 12124 | ends | 1.7499 | 1.0636 |
| 12125 | selective | 1.7036 | 1.0634 |
| 12126 | ends | 1.7532 | 1.0624 |

## twins

| Method | Task | Check | Audited | Mean late loads | Max late loads |
|---|---:|---:|---:|---:|---:|
| demand | 1,844.91 | 13,520.65 | 15,372.25 | 65.000 | 65 |
| ends | 1,209.47 | 13,489.52 | 14,692.27 | 32.823 | 65 |
| probe | 1,887.36 | 13,511.50 | 15,414.17 | 1.000 | 1 |
| selective | 1,219.18 | 13,444.26 | 14,685.59 | 30.828 | 62 |
| cache | 1,683.16 | 13,590.17 | 15,276.74 | 1.000 | 1 |
| member | 1,728.74 | 13,564.42 | 15,283.87 | 0.000 | 0 |

| Seed | Fastest direct | Member / direct | Including checks |
|---|---|---:|---:|
| 12121 | selective | 1.4688 | 1.0423 |
| 12122 | ends | 1.4353 | 1.0341 |
| 12123 | ends | 1.4222 | 1.0382 |
| 12124 | ends | 1.4351 | 1.0482 |
| 12125 | selective | 1.4514 | 1.0413 |
| 12126 | ends | 1.3935 | 1.0347 |
