# Hypercube decoder timing ledger

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B wave_audit.py
Research-Gate: diagnostic ledger for trial 013

Median guest ticks per job from six boots of 512 jobs each.
Audited cost uses the median of paired sums. The fastest method
on each side is selected separately before and after adding checks.
See [the model and results](WAVE.md).

## 32 sites, uniform

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 1,760.97 | 10,165.28 | 11,780.63 |
| arithmetic | 1,412.29 | 9,958.53 | 11,375.98 |
| walsh | 3,283.14 | 10,080.84 | 13,300.09 |
| table | 1,936.36 | 9,984.22 | 11,927.84 |
| orbit | 3,242.41 | 10,011.97 | 13,367.70 |
| unrolled | 2,910.57 | 9,931.25 | 12,905.16 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | arithmetic | unrolled | 1.9521 | 1.0925 |
| 13142 | arithmetic | unrolled | 2.1245 | 1.1636 |
| 13143 | arithmetic | unrolled | 2.0142 | 1.1025 |
| 13144 | arithmetic | unrolled | 2.1228 | 1.1645 |
| 13145 | arithmetic | unrolled | 1.9874 | 1.1052 |
| 13146 | arithmetic | unrolled | 2.1213 | 1.1544 |

## 32 sites, light

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 1,555.23 | 9,887.35 | 11,442.58 |
| arithmetic | 1,168.21 | 9,913.51 | 11,087.14 |
| walsh | 2,227.44 | 9,963.12 | 12,219.29 |
| table | 1,300.78 | 9,874.48 | 11,173.86 |
| orbit | 2,866.20 | 9,890.42 | 12,762.22 |
| unrolled | 2,316.08 | 9,932.87 | 12,254.88 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | arithmetic | unrolled | 1.9899 | 1.1126 |
| 13142 | arithmetic | unrolled | 1.8984 | 1.1130 |
| 13143 | arithmetic | unrolled | 1.9613 | 1.1027 |
| 13144 | arithmetic | unrolled | 1.9805 | 1.1076 |
| 13145 | arithmetic | unrolled | 1.9678 | 1.1081 |
| 13146 | arithmetic | unrolled | 1.9895 | 1.1026 |

## 32 sites, boundary

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 1,559.38 | 9,781.95 | 11,341.58 |
| arithmetic | 1,196.83 | 9,730.35 | 10,953.70 |
| walsh | 2,208.91 | 9,793.44 | 12,002.60 |
| table | 1,290.99 | 9,787.40 | 11,081.68 |
| orbit | 2,867.57 | 9,821.95 | 12,664.26 |
| unrolled | 2,318.46 | 9,774.87 | 12,081.19 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | arithmetic | unrolled | 1.8028 | 1.0956 |
| 13142 | arithmetic | unrolled | 1.9252 | 1.1069 |
| 13143 | arithmetic | unrolled | 1.9795 | 1.1037 |
| 13144 | arithmetic | unrolled | 1.9731 | 1.0968 |
| 13145 | arithmetic | unrolled | 1.8902 | 1.1104 |
| 13146 | arithmetic | unrolled | 1.9886 | 1.1080 |

## 64 sites, uniform

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 3,561.58 | 9,810.35 | 13,405.67 |
| arithmetic | 2,436.04 | 9,802.43 | 12,321.87 |
| walsh | 4,227.86 | 9,831.63 | 14,155.35 |
| table | 2,525.86 | 9,860.36 | 12,402.66 |
| orbit | 5,645.28 | 9,825.02 | 15,493.93 |
| unrolled | 4,342.12 | 9,846.66 | 14,187.80 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | table | unrolled | 2.0362 | 1.1834 |
| 13142 | arithmetic | unrolled | 1.5708 | 1.1263 |
| 13143 | table | unrolled | 2.0466 | 1.1896 |
| 13144 | arithmetic | unrolled | 1.6078 | 1.1376 |
| 13145 | table | unrolled | 2.0565 | 1.1900 |
| 13146 | arithmetic | unrolled | 1.6166 | 1.1297 |

## 64 sites, light

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 3,358.69 | 9,827.26 | 13,179.30 |
| arithmetic | 2,144.41 | 9,836.29 | 11,981.71 |
| walsh | 3,862.60 | 9,891.68 | 13,754.28 |
| table | 2,124.28 | 9,817.32 | 11,946.84 |
| orbit | 5,714.08 | 9,857.79 | 15,578.34 |
| unrolled | 4,347.17 | 9,809.08 | 14,152.75 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | arithmetic | unrolled | 2.0485 | 1.1890 |
| 13142 | table | unrolled | 2.0438 | 1.1853 |
| 13143 | table | unrolled | 2.0376 | 1.1858 |
| 13144 | arithmetic | unrolled | 2.0345 | 1.1789 |
| 13145 | table | unrolled | 2.0526 | 1.1898 |
| 13146 | table | unrolled | 2.0892 | 1.1956 |

## 64 sites, boundary

| Method | Job | Check | Audited |
|---|---:|---:|---:|
| lookup | 3,323.93 | 9,775.59 | 13,092.11 |
| arithmetic | 2,146.43 | 9,713.48 | 11,843.29 |
| walsh | 3,830.69 | 9,854.03 | 13,678.11 |
| table | 2,124.10 | 9,746.28 | 11,862.26 |
| orbit | 5,684.45 | 9,745.16 | 15,429.61 |
| unrolled | 4,355.23 | 9,716.08 | 14,060.14 |

| Seed | Direct | Motion | Motion / direct | Including checks |
|---|---|---|---:|---:|
| 13141 | table | unrolled | 2.0599 | 1.1841 |
| 13142 | table | unrolled | 2.0597 | 1.1878 |
| 13143 | table | unrolled | 2.0120 | 1.1798 |
| 13144 | arithmetic | unrolled | 2.0612 | 1.1804 |
| 13145 | table | unrolled | 2.0544 | 1.1904 |
| 13146 | table | unrolled | 2.0725 | 1.1931 |
