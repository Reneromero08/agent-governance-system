# Deferred readout timing ledger

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer_audit.py
Research-Gate: diagnostic ledger for trial 016

Median guest counter ticks per job across six boots of 128 jobs per cell.
Common checks cover output, guards and input. Internal checks inspect
the restored state or the terminal field when applicable. Totals are
medians of sums. Ratios divide by the fastest direct method per boot,
except for passive / direct which compares matched loops. The last
column uses all checks on both sides. See [report](DEFER.md).

## 32 sites, 2 stages, uniform

Of 768 cases, 768 changed answers, 721 changed messages and 2 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 11,080.49 | 10,911.82 | 21,883.62 | 135.71 | 22,015.14 |
| direct | 3,416.86 | 10,738.38 | 14,391.27 | 133.84 | 14,524.96 |
| fixed_direct | 5,383.21 | 10,891.30 | 16,243.58 | 139.04 | 16,382.62 |
| passive | 5,966.39 | 10,851.26 | 16,895.41 | 148.43 | 17,178.26 |
| field | 5,769.54 | 10,896.36 | 16,717.21 | 259.87 | 16,977.07 |
| roundtrip | 8,725.50 | 10,790.99 | 19,516.49 | 611.08 | 20,194.92 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 1.8613 | 2.1158 | 2.7900 | 1.2008 | 1.2066 |
| 16512 | direct | 1.7060 | 1.5951 | 4.1718 | 1.1740 | 1.1798 |
| 16513 | fixed_direct | 1.8605 | 1.9909 | 2.6476 | 1.1942 | 1.2006 |
| 16514 | direct | 1.7229 | 1.5297 | 4.0933 | 1.1420 | 1.1482 |
| 16515 | fixed_direct | 1.8345 | 2.0639 | 2.7346 | 1.1927 | 1.1991 |
| 16516 | direct | 1.6040 | 3.2488 | 2.4968 | 1.4330 | 1.4954 |

## 32 sites, 2 stages, planted

Of 768 cases, 768 changed answers, 756 changed messages and 3 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 7,285.39 | 10,993.91 | 18,222.50 | 135.28 | 18,357.78 |
| direct | 2,916.06 | 10,857.48 | 13,732.35 | 138.03 | 13,863.00 |
| fixed_direct | 2,563.41 | 11,010.97 | 13,594.32 | 142.80 | 13,737.12 |
| passive | 5,961.62 | 11,010.25 | 16,873.59 | 137.74 | 17,019.28 |
| field | 5,149.07 | 10,994.49 | 16,214.67 | 246.14 | 16,468.32 |
| roundtrip | 7,023.06 | 10,810.50 | 17,799.31 | 240.21 | 18,041.11 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 2.8610 | 2.0770 | 2.7311 | 1.2120 | 1.2171 |
| 16512 | fixed_direct | 1.9879 | 1.8456 | 2.6477 | 1.1540 | 1.1603 |
| 16513 | fixed_direct | 1.9720 | 2.1383 | 2.7421 | 1.2187 | 1.2237 |
| 16514 | fixed_direct | 2.0366 | 2.0253 | 2.7988 | 1.2075 | 1.2139 |
| 16515 | fixed_direct | 1.8409 | 2.0523 | 2.7388 | 1.1688 | 1.1747 |
| 16516 | fixed_direct | 2.1458 | 1.9844 | 2.7373 | 1.1841 | 1.1897 |

## 32 sites, 8 stages, uniform

Of 768 cases, 768 changed answers, 716 changed messages and 5 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 26,107.98 | 10,789.84 | 36,852.43 | 139.33 | 36,995.81 |
| direct | 8,668.26 | 10,749.37 | 19,362.42 | 138.17 | 19,515.91 |
| fixed_direct | 8,410.71 | 10,906.33 | 19,337.12 | 141.06 | 19,477.46 |
| passive | 18,995.16 | 10,967.18 | 29,843.25 | 141.21 | 29,990.52 |
| field | 10,983.80 | 10,825.97 | 21,809.77 | 246.28 | 22,062.41 |
| roundtrip | 18,459.82 | 10,730.72 | 29,200.80 | 243.25 | 29,444.05 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | direct | 2.2475 | 1.2809 | 2.1479 | 1.1336 | 1.1378 |
| 16512 | direct | 2.1754 | 1.2567 | 2.1246 | 1.1348 | 1.1386 |
| 16513 | fixed_direct | 2.1553 | 1.2888 | 2.1765 | 1.1175 | 1.1213 |
| 16514 | fixed_direct | 2.1477 | 1.2450 | 2.0811 | 1.1064 | 1.1118 |
| 16515 | direct | 2.2728 | 1.3176 | 2.2140 | 1.1505 | 1.1551 |
| 16516 | fixed_direct | 2.1934 | 1.3184 | 2.2278 | 1.1476 | 1.1524 |

## 32 sites, 8 stages, planted

Of 768 cases, 768 changed answers, 721 changed messages and 39 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 26,325.79 | 11,001.86 | 37,534.77 | 142.22 | 37,675.83 |
| direct | 8,771.02 | 10,978.59 | 19,749.62 | 140.92 | 19,895.74 |
| fixed_direct | 8,566.66 | 10,997.38 | 19,564.04 | 145.83 | 19,721.00 |
| passive | 18,887.78 | 10,883.49 | 29,815.35 | 149.88 | 29,964.80 |
| field | 10,998.54 | 11,142.64 | 22,141.18 | 256.25 | 22,399.31 |
| roundtrip | 18,685.87 | 10,795.47 | 29,553.03 | 244.26 | 29,802.78 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 2.2245 | 1.3090 | 2.2533 | 1.1336 | 1.1380 |
| 16512 | fixed_direct | 2.2073 | 1.3086 | 2.1910 | 1.1468 | 1.1508 |
| 16513 | fixed_direct | 2.1975 | 1.3456 | 2.1702 | 1.1511 | 1.1557 |
| 16514 | fixed_direct | 2.1701 | 1.2796 | 2.2580 | 1.1277 | 1.1328 |
| 16515 | fixed_direct | 2.1735 | 1.3387 | 2.2702 | 1.1505 | 1.1544 |
| 16516 | fixed_direct | 2.0869 | 1.2842 | 2.1822 | 1.1288 | 1.1333 |

## 64 sites, 2 stages, uniform

Of 768 cases, 768 changed answers, 752 changed messages and 0 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 15,635.25 | 10,981.20 | 26,659.80 | 142.94 | 26,800.00 |
| direct | 4,143.42 | 11,001.72 | 15,117.54 | 141.35 | 15,252.67 |
| fixed_direct | 6,804.10 | 10,958.79 | 17,672.85 | 151.18 | 17,824.03 |
| passive | 7,130.16 | 10,869.04 | 18,086.35 | 136.58 | 18,226.84 |
| field | 8,641.96 | 10,957.35 | 19,757.57 | 254.81 | 20,017.14 |
| roundtrip | 12,396.73 | 10,870.34 | 23,285.00 | 240.21 | 23,527.66 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 1.9140 | 2.2709 | 3.0330 | 1.3283 | 1.3315 |
| 16512 | direct | 1.7664 | 2.0250 | 3.4334 | 1.2859 | 1.2907 |
| 16513 | fixed_direct | 1.7597 | 2.2846 | 3.0680 | 1.3440 | 1.3469 |
| 16514 | direct | 1.7003 | 1.9986 | 3.4909 | 1.2697 | 1.2756 |
| 16515 | fixed_direct | 1.7232 | 2.3314 | 3.2093 | 1.3233 | 1.3279 |
| 16516 | direct | 1.6767 | 2.4570 | 3.0511 | 1.4104 | 1.4138 |

## 64 sites, 2 stages, planted

Of 768 cases, 768 changed answers, 765 changed messages and 0 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 15,692.05 | 10,974.55 | 26,666.59 | 151.90 | 26,818.50 |
| direct | 4,182.16 | 10,878.29 | 15,073.16 | 145.25 | 15,218.42 |
| fixed_direct | 3,831.81 | 11,011.55 | 14,860.70 | 156.53 | 15,032.41 |
| passive | 7,222.80 | 10,828.14 | 18,035.62 | 147.28 | 18,194.17 |
| field | 8,490.92 | 11,022.68 | 19,527.04 | 264.20 | 19,802.37 |
| roundtrip | 11,869.48 | 10,809.78 | 22,703.26 | 248.74 | 22,952.00 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | direct | 1.8042 | 2.1557 | 2.8318 | 1.3279 | 1.3326 |
| 16512 | fixed_direct | 1.6703 | 2.2415 | 3.1637 | 1.3189 | 1.3221 |
| 16513 | fixed_direct | 1.7189 | 2.3008 | 3.1819 | 1.3271 | 1.3305 |
| 16514 | fixed_direct | 1.6680 | 2.1369 | 3.0560 | 1.3092 | 1.3125 |
| 16515 | fixed_direct | 1.6651 | 2.3374 | 3.1740 | 1.3389 | 1.3428 |
| 16516 | fixed_direct | 1.7998 | 2.2647 | 3.2775 | 1.3348 | 1.3401 |

## 64 sites, 8 stages, uniform

Of 768 cases, 768 changed answers, 753 changed messages and 0 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 58,568.69 | 11,098.12 | 70,121.79 | 151.90 | 70,287.86 |
| direct | 13,746.37 | 11,091.47 | 24,837.84 | 147.28 | 24,985.41 |
| fixed_direct | 13,523.36 | 10,891.44 | 24,392.11 | 158.70 | 24,550.51 |
| passive | 27,758.09 | 10,861.09 | 38,620.77 | 141.79 | 38,772.96 |
| field | 18,439.44 | 10,790.12 | 29,235.64 | 256.11 | 29,491.75 |
| roundtrip | 30,849.47 | 10,822.36 | 41,671.83 | 256.25 | 41,937.19 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 2.0286 | 1.3483 | 2.2757 | 1.1887 | 1.1914 |
| 16512 | direct | 2.0102 | 1.3494 | 2.2358 | 1.1841 | 1.1875 |
| 16513 | fixed_direct | 1.9732 | 1.3686 | 2.2941 | 1.2012 | 1.2041 |
| 16514 | fixed_direct | 1.9857 | 1.3866 | 2.3254 | 1.2298 | 1.2328 |
| 16515 | fixed_direct | 1.9928 | 1.3236 | 2.2041 | 1.1759 | 1.1790 |
| 16516 | fixed_direct | 1.9605 | 1.3505 | 2.3004 | 1.2010 | 1.2048 |

## 64 sites, 8 stages, planted

Of 768 cases, 768 changed answers, 746 changed messages and 0 repeated phase vectors within the original trajectory.

| Method | Job | Check | Job + check | Internal | All |
|---|---:|---:|---:|---:|---:|
| explicit_pairs | 57,292.48 | 10,770.61 | 68,063.09 | 140.48 | 68,202.13 |
| direct | 13,532.03 | 10,702.68 | 24,234.71 | 142.80 | 24,377.51 |
| fixed_direct | 13,343.41 | 10,847.50 | 24,158.98 | 146.27 | 24,305.24 |
| passive | 27,147.59 | 10,782.75 | 37,916.04 | 133.11 | 38,049.15 |
| field | 17,938.06 | 10,751.82 | 28,677.31 | 247.29 | 28,910.30 |
| roundtrip | 30,389.72 | 10,737.95 | 41,127.81 | 239.63 | 41,365.71 |

| Seed | Best direct | Passive / direct | Field | Round trip | Best with checks | Best with all |
|---|---|---:|---:|---:|---:|---:|
| 16511 | fixed_direct | 2.0360 | 1.3604 | 2.2929 | 1.2038 | 1.2069 |
| 16512 | fixed_direct | 1.9690 | 1.3689 | 2.2777 | 1.1901 | 1.1938 |
| 16513 | fixed_direct | 1.9598 | 1.3789 | 2.2822 | 1.2104 | 1.2136 |
| 16514 | fixed_direct | 1.9690 | 1.3223 | 2.2381 | 1.1692 | 1.1723 |
| 16515 | fixed_direct | 1.9996 | 1.3288 | 2.2422 | 1.1797 | 1.1826 |
| 16516 | fixed_direct | 1.9830 | 1.3549 | 2.3252 | 1.1863 | 1.1905 |
