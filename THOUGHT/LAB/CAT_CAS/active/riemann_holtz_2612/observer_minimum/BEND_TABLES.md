# Nonlinear decoder timing ledger

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend_audit.py
Research-Gate: diagnostic ledger for trial 014

Median guest ticks per job from six boots of 512 jobs each.
Audited cost uses the median of paired sums. The fastest method
on each side is selected separately before and after adding checks.
See [the model and results](BEND.md).

## 32 sites, uniform

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 2,706.17 | 9,666.29 | 12,378.99 |
| reduced | 1,298.87 | 9,772.19 | 11,023.98 |
| fixed | 1,747.17 | 9,689.01 | 11,427.91 |
| cycling | 6,097.16 | 9,624.34 | 15,797.59 |
| moving | 4,947.49 | 9,631.24 | 14,641.05 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 4.8038 | 1.3385 |
| 14252 | reduced | moving | 3.6545 | 1.3523 |
| 14253 | fixed | moving | 4.7387 | 1.3388 |
| 14254 | reduced | moving | 3.9369 | 1.4408 |
| 14255 | fixed | moving | 4.7603 | 1.3406 |
| 14256 | reduced | moving | 2.9769 | 1.2519 |

## 32 sites, single

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 2,093.57 | 9,841.57 | 11,958.70 |
| reduced | 1,084.85 | 9,866.25 | 10,965.98 |
| fixed | 932.23 | 9,807.38 | 10,777.95 |
| cycling | 5,529.58 | 9,863.07 | 15,419.24 |
| moving | 4,411.71 | 9,893.24 | 14,316.07 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 4.7238 | 1.3340 |
| 14252 | fixed | moving | 4.7496 | 1.3040 |
| 14253 | fixed | moving | 4.6797 | 1.3356 |
| 14254 | fixed | moving | 4.4391 | 1.3210 |
| 14255 | fixed | moving | 4.7593 | 1.3244 |
| 14256 | fixed | moving | 4.6930 | 1.3070 |

## 32 sites, burst

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 2,097.98 | 9,786.07 | 11,883.36 |
| reduced | 1,092.40 | 9,772.88 | 10,864.99 |
| fixed | 928.58 | 9,754.96 | 10,697.99 |
| cycling | 5,508.56 | 9,786.79 | 15,299.28 |
| moving | 4,420.27 | 9,771.07 | 14,207.46 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 4.5874 | 1.3276 |
| 14252 | fixed | moving | 4.8061 | 1.3166 |
| 14253 | fixed | moving | 4.7912 | 1.3326 |
| 14254 | fixed | moving | 4.6349 | 1.3191 |
| 14255 | fixed | moving | 4.7037 | 1.3334 |
| 14256 | fixed | moving | 4.6938 | 1.3237 |

## 64 sites, uniform

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 4,581.50 | 9,839.33 | 14,422.45 |
| reduced | 1,476.24 | 9,807.38 | 11,271.38 |
| fixed | 1,489.79 | 9,864.76 | 11,419.20 |
| cycling | 12,300.77 | 9,793.94 | 22,040.91 |
| moving | 9,195.80 | 9,774.94 | 18,958.20 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 8.2830 | 1.7294 |
| 14252 | reduced | moving | 6.3103 | 1.6739 |
| 14253 | fixed | moving | 8.2995 | 1.7617 |
| 14254 | reduced | moving | 6.3303 | 1.6892 |
| 14255 | fixed | moving | 8.3867 | 1.7533 |
| 14256 | reduced | moving | 6.1950 | 1.6720 |

## 64 sites, single

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 4,584.96 | 9,800.95 | 14,387.47 |
| reduced | 1,475.56 | 9,786.86 | 11,253.56 |
| fixed | 1,106.60 | 9,782.96 | 10,921.18 |
| cycling | 12,279.66 | 9,852.48 | 22,132.14 |
| moving | 9,165.27 | 9,794.41 | 18,983.93 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 8.4160 | 1.7461 |
| 14252 | fixed | moving | 8.3099 | 1.7465 |
| 14253 | fixed | moving | 8.3053 | 1.7272 |
| 14254 | fixed | moving | 8.2507 | 1.7575 |
| 14255 | fixed | moving | 8.5269 | 1.7448 |
| 14256 | fixed | moving | 7.8995 | 1.7456 |

## 64 sites, burst

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| tiled | 4,564.19 | 9,851.61 | 14,403.30 |
| reduced | 1,456.80 | 9,805.07 | 11,253.31 |
| fixed | 1,120.41 | 9,816.67 | 10,945.35 |
| cycling | 12,254.59 | 9,844.46 | 22,104.39 |
| moving | 9,217.34 | 9,815.59 | 19,028.59 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 14251 | fixed | moving | 8.4525 | 1.7508 |
| 14252 | fixed | moving | 8.0469 | 1.7427 |
| 14253 | fixed | moving | 8.0791 | 1.7496 |
| 14254 | fixed | moving | 8.0463 | 1.7301 |
| 14255 | fixed | moving | 8.4424 | 1.7274 |
| 14256 | fixed | moving | 8.3596 | 1.7411 |
