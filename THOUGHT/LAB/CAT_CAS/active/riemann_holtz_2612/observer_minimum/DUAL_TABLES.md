# Joint peak budgets and full costs

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual_audit.py
Research-Gate: diagnostic observation budgets 022

See [report](DUAL.md) and [interactive map](dual.html). Every row uses one
policy. Peaks cover primary and changed futures and all five laws.
Timing columns are median guest ticks per stream over six boot means.
Task adds setup, clock, delivery, service and finish. Total adds checks
and scan. Return includes inverse. Rounding is independent.

## 32 sites

### Four equally weighted laws

| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 5,951.8 | 38,614.8 | 13,315.6 | 16,859.7 | 584.7 | 279.9 | 11,116.0 | 11,586.1 | 74,957.5 | 86,951.4 | 98,752.3 |
| mask | 3,838.3 | 38,683.7 | 13,315.6 | 16,457.6 | 584.7 | 286.0 | 10,868.7 | 11,446.2 | 73,308.7 | 84,821.4 | 96,041.5 |
| lazy | 4,502.6 | 8,366.3 | 13,399.9 | 44,662.1 | 594.3 | 4,598.5 | 11,109.0 | 11,633.5 | 75,903.2 | 87,627.0 | 99,260.5 |
| checkpoint | 1,764.8 | 18,552.8 | 13,099.5 | 57,368.0 | 587.3 | 974.9 | 10,905.6 | 8,874.0 | 91,318.6 | 102,833.1 | 111,903.7 |
| sticky | 1,681.8 | 12,309.9 | 13,475.5 | 37,539.3 | 582.1 | 3,292.3 | 10,877.7 | 11,006.2 | 68,339.3 | 79,883.3 | 90,765.9 |
| local | 1,663.7 | 19,123.8 | 13,019.8 | 37,767.5 | 593.3 | 900.7 | 10,923.4 | 8,739.0 | 72,687.7 | 84,213.5 | 92,697.5 |
| gap | 1,916.8 | 17,011.2 | 13,216.7 | 36,547.0 | 581.3 | 1,219.6 | 11,093.9 | 10,330.5 | 70,444.6 | 82,119.9 | 92,181.3 |
| lag2 | 4,242.2 | 23,963.1 | 13,203.8 | 34,080.1 | 578.6 | 1,414.1 | 10,886.6 | 11,622.7 | 77,438.8 | 88,921.1 | 100,253.5 |
| bytes | 7,423.1 | 80,479.1 | 13,537.4 | 16,484.1 | 586.9 | 298.8 | 10,902.9 | 12,548.5 | 117,882.0 | 129,438.4 | 142,066.7 |
| fused | 4,420.8 | 36,927.2 | 13,221.6 | 17,264.4 | 585.1 | 269.8 | 10,897.6 | 11,666.6 | 72,064.6 | 83,661.8 | 95,471.0 |
| anchor | 4,410.6 | 35,360.9 | 13,247.3 | 17,951.1 | 587.7 | 267.1 | 11,013.7 | 11,597.8 | 71,819.8 | 83,440.9 | 94,847.8 |

### Stress only

| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 5,005.1 | 37,213.2 | 6,531.3 | 5,386.0 | 92.5 | 256.7 | 10,959.9 | 11,059.7 | 54,346.9 | 65,327.7 | 76,287.2 |
| mask | 3,667.3 | 37,498.7 | 6,626.6 | 5,172.6 | 90.0 | 243.1 | 10,686.1 | 11,167.4 | 53,277.7 | 64,019.7 | 75,122.8 |
| lazy | 3,926.5 | 7,892.8 | 6,579.1 | 33,753.9 | 89.5 | 244.0 | 10,764.2 | 11,109.2 | 52,673.8 | 63,530.6 | 74,639.9 |
| checkpoint | 1,646.2 | 17,024.7 | 6,490.1 | 11,703.2 | 92.0 | 817.5 | 10,756.8 | 8,482.2 | 37,549.2 | 48,226.6 | 57,024.5 |
| sticky | 1,611.2 | 15,868.3 | 6,525.2 | 11,618.7 | 92.8 | 243.1 | 10,827.3 | 11,391.2 | 35,751.9 | 46,474.8 | 57,675.2 |
| local | 1,621.9 | 17,349.3 | 6,527.0 | 11,041.0 | 92.5 | 876.3 | 10,656.5 | 8,600.2 | 37,368.6 | 48,065.8 | 56,464.3 |
| gap | 1,679.0 | 16,123.7 | 6,542.5 | 12,251.1 | 92.3 | 237.9 | 10,648.7 | 11,349.1 | 37,540.4 | 48,306.3 | 59,268.3 |
| lag2 | 3,902.3 | 37,754.1 | 6,494.5 | 8,549.0 | 92.0 | 241.0 | 10,764.5 | 11,217.9 | 57,007.1 | 67,925.5 | 79,029.0 |
| bytes | 5,973.5 | 75,841.2 | 6,739.2 | 5,390.3 | 93.2 | 259.2 | 10,770.5 | 11,583.6 | 94,550.1 | 105,489.7 | 117,095.8 |
| fused | 4,289.9 | 33,264.2 | 6,512.2 | 5,447.4 | 94.0 | 245.5 | 10,704.4 | 11,216.1 | 49,517.7 | 60,446.7 | 71,828.1 |
| anchor | 4,243.8 | 32,763.4 | 6,548.0 | 5,631.8 | 93.2 | 244.3 | 10,773.4 | 11,208.4 | 49,301.5 | 60,134.4 | 71,176.4 |

### Elapsed ticks

| Policy | Step | Interval | Reply | Step witness | Interval witness | Reply witness |
|---|---:|---:|---:|---|---|---|
| eager | 115,070 | 130,573 | 291,449 | 23315 sparse P 0/1 | 23313 sparse P 0/9 | 23311 sparse P 0/0 |
| mask | 128,871 | 136,641 | 63,085 | 23316 dense C 93/8 | 23316 dense C 93/15 | 23313 burst P 65/5 |
| lazy | 189,033 | 189,033 | 821,955 | 23311 sparse P 0/0 | 23311 sparse P 0/0 | 23311 sparse P 0/10 |
| checkpoint | 82,658 | 103,933 | 1,004,106 | 23315 sparse P 0/36 | 23311 sparse P 0/10 | 23311 sparse P 0/0 |
| sticky | 190,291 | 321,826 | 1,859,657 | 23313 sparse P 0/0 | 23313 sparse P 0/9 | 23313 sparse P 0/9 |
| local | 321,863 | 347,430 | 490,176 | 23313 sparse P 0/36 | 23313 sparse P 0/36 | 23313 sparse C 0/20 |
| gap | 432,715 | 506,900 | 1,964,848 | 23315 sparse P 0/10 | 23315 sparse P 0/24 | 23315 sparse P 0/2 |
| lag2 | 61,346 | 80,882 | 97,902 | 23311 boundary P 55/24 | 23313 stress P 49/34 | 23316 burst C 101/5 |
| bytes | 429,126 | 1,129,166 | 867,650 | 23315 sparse P 0/3 | 23313 sparse P 0/9 | 23315 sparse P 0/2 |
| fused | 468,272 | 847,855 | 29,045 | 23315 sparse P 0/1 | 23313 sparse P 0/9 | 23314 dense P 86/19 |
| anchor | 50,616 | 93,573 | 62,086 | 23313 sparse P 0/1 | 23313 sparse P 0/9 | 23315 stress P 81/35 |

Witness gives seed, law, primary (P) or changed suffix (C), job/tick.
The last tick number (36 or 43) denotes final catch-up.

#### Single advance and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| sticky | 190,291 | 1,859,657 | 79,883.3 |
| anchor | 50,616 | 62,086 | 83,440.9 |
| fused | 468,272 | 29,045 | 83,661.8 |

#### Cumulative interval and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| sticky | 321,826 | 1,859,657 | 79,883.3 |
| anchor | 93,573 | 62,086 | 83,440.9 |
| fused | 847,855 | 29,045 | 83,661.8 |
| lag2 | 80,882 | 97,902 | 88,921.1 |

### Guest instructions

| Policy | Step | Interval | Reply | Step witness | Interval witness | Reply witness |
|---|---:|---:|---:|---|---|---|
| eager | 747 | 19,516 | 2,243 | 23311 sparse P 0/5 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| mask | 798 | 19,649 | 2,212 | 23311 sparse P 0/5 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| lazy | 18,089 | 19,667 | 19,538 | 23311 sparse P 2/36 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| checkpoint | 692 | 6,414 | 5,480 | 23311 sparse P 0/5 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| sticky | 17,644 | 19,359 | 16,465 | 23313 sparse P 24/36 | 23313 sparse P 24/36 | 23314 sparse P 107/33 |
| local | 729 | 6,414 | 5,446 | 23311 sparse P 0/20 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| gap | 3,728 | 8,731 | 5,446 | 23311 sparse P 1/25 | 23313 sparse P 24/36 | 23311 stress P 0/34 |
| lag2 | 1,309 | 19,832 | 3,182 | 23311 sparse P 0/36 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| bytes | 1,438 | 36,351 | 1,674 | 23311 sparse P 0/3 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| fused | 556 | 17,287 | 2,212 | 23311 sparse P 0/4 | 23311 sparse P 4/36 | 23311 stress P 0/34 |
| anchor | 550 | 17,045 | 2,212 | 23311 sparse P 0/4 | 23311 sparse P 4/36 | 23311 stress P 0/34 |

Witness gives seed, law, primary (P) or changed suffix (C), job/tick.
The last tick number (36 or 43) denotes final catch-up.

#### Single advance and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| sticky | 17,644 | 16,465 | 79,883.3 |
| gap | 3,728 | 5,446 | 82,119.9 |
| anchor | 550 | 2,212 | 83,440.9 |
| bytes | 1,438 | 1,674 | 129,438.4 |

#### Cumulative interval and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| sticky | 19,359 | 16,465 | 79,883.3 |
| gap | 8,731 | 5,446 | 82,119.9 |
| anchor | 17,045 | 2,212 | 83,440.9 |
| local | 6,414 | 5,446 | 84,213.5 |
| bytes | 36,351 | 1,674 | 129,438.4 |

## 64 sites

### Four equally weighted laws

| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 7,251.9 | 68,579.0 | 15,537.6 | 29,746.5 | 681.1 | 282.2 | 10,796.2 | 18,678.4 | 121,445.3 | 133,069.0 | 152,129.3 |
| mask | 5,326.8 | 69,722.6 | 15,494.2 | 28,768.1 | 678.5 | 286.0 | 10,822.0 | 18,820.6 | 119,942.1 | 131,591.1 | 150,895.3 |
| lazy | 6,289.0 | 9,661.3 | 15,493.2 | 81,821.4 | 670.2 | 7,935.8 | 10,804.4 | 19,421.2 | 121,486.9 | 133,094.8 | 152,516.0 |
| checkpoint | 2,434.1 | 25,020.4 | 15,580.9 | 108,563.9 | 672.1 | 1,005.1 | 10,955.5 | 14,209.6 | 152,762.8 | 164,389.1 | 178,598.7 |
| sticky | 2,369.1 | 14,959.4 | 15,369.1 | 70,369.4 | 676.2 | 6,554.9 | 10,792.7 | 18,308.7 | 109,585.3 | 121,225.2 | 139,947.6 |
| local | 2,473.9 | 25,939.2 | 15,467.8 | 66,199.7 | 683.0 | 1,059.0 | 10,852.5 | 14,190.6 | 111,441.6 | 122,959.5 | 136,718.9 |
| gap | 2,759.8 | 22,620.3 | 15,447.4 | 64,999.6 | 676.2 | 1,648.1 | 10,826.6 | 16,847.3 | 108,226.7 | 119,800.9 | 136,753.0 |
| lag2 | 6,139.3 | 41,288.4 | 15,750.7 | 61,109.4 | 694.5 | 2,216.1 | 10,919.7 | 19,460.4 | 128,119.1 | 139,742.3 | 158,657.0 |
| bytes | 11,353.5 | 118,880.6 | 15,982.3 | 29,118.0 | 669.6 | 307.2 | 10,837.7 | 20,491.6 | 176,192.8 | 187,881.6 | 208,292.4 |
| fused | 6,064.4 | 64,818.1 | 15,671.7 | 30,092.2 | 671.9 | 276.2 | 10,898.7 | 18,789.6 | 117,163.4 | 128,845.8 | 148,172.0 |
| anchor | 6,279.3 | 64,463.1 | 15,600.7 | 29,915.5 | 673.6 | 272.2 | 10,868.2 | 18,954.2 | 117,305.0 | 128,962.4 | 147,654.8 |

### Stress only

| Policy | Setup | Clock | Delivery | Service | Check | Finish | Scan | Inverse | Task | Total | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 6,254.8 | 68,563.3 | 7,823.1 | 9,492.3 | 95.0 | 268.4 | 10,712.3 | 18,347.2 | 92,870.6 | 103,641.4 | 122,433.1 |
| mask | 5,478.5 | 68,724.0 | 7,855.4 | 9,024.5 | 96.0 | 261.5 | 10,725.2 | 18,508.1 | 91,531.4 | 102,662.9 | 121,739.4 |
| lazy | 5,983.6 | 9,410.7 | 7,682.2 | 67,430.0 | 93.0 | 266.9 | 10,765.0 | 18,806.1 | 90,593.1 | 101,383.3 | 120,516.7 |
| checkpoint | 2,328.4 | 23,484.3 | 7,988.8 | 19,335.3 | 96.5 | 947.6 | 10,859.0 | 13,502.2 | 55,095.0 | 66,147.5 | 80,251.8 |
| sticky | 2,356.4 | 21,706.5 | 7,656.5 | 20,845.9 | 95.5 | 268.6 | 10,793.4 | 18,812.7 | 52,635.8 | 63,390.4 | 82,525.9 |
| local | 2,341.6 | 23,796.4 | 7,727.8 | 19,307.4 | 96.0 | 1,014.9 | 10,796.7 | 13,949.5 | 54,187.5 | 64,996.9 | 78,670.7 |
| gap | 2,514.5 | 21,933.1 | 7,666.7 | 21,553.2 | 93.0 | 246.6 | 10,812.9 | 19,041.8 | 54,189.3 | 64,906.5 | 83,376.0 |
| lag2 | 5,839.1 | 67,413.1 | 7,876.2 | 14,755.6 | 97.3 | 250.9 | 10,769.3 | 19,013.4 | 96,775.2 | 107,695.8 | 127,044.2 |
| bytes | 9,691.9 | 117,567.3 | 7,925.5 | 9,545.5 | 97.3 | 290.5 | 10,796.4 | 19,464.1 | 145,539.3 | 156,739.1 | 176,576.2 |
| fused | 6,169.8 | 62,634.7 | 7,750.5 | 9,333.1 | 96.6 | 271.1 | 10,862.3 | 18,990.7 | 86,699.1 | 97,820.1 | 117,261.4 |
| anchor | 6,133.1 | 61,949.5 | 7,763.3 | 9,387.6 | 94.3 | 264.1 | 10,817.7 | 18,657.6 | 85,778.9 | 96,918.8 | 116,000.5 |

### Elapsed ticks

| Policy | Step | Interval | Reply | Step witness | Interval witness | Reply witness |
|---|---:|---:|---:|---|---|---|
| eager | 85,322 | 250,416 | 295,260 | 23313 burst C 19/4 | 23313 stress P 39/41 | 23314 sparse P 0/17 |
| mask | 666,999 | 691,863 | 41,995 | 23314 sparse P 0/1 | 23314 sparse P 0/17 | 23313 burst C 36/4 |
| lazy | 207,459 | 214,896 | 1,183,889 | 23313 sparse P 77/43 | 23313 sparse P 77/43 | 23312 sparse P 0/36 |
| checkpoint | 196,137 | 345,358 | 1,068,042 | 23312 sparse P 0/0 | 23312 sparse P 0/36 | 23312 sparse P 0/36 |
| sticky | 169,793 | 177,822 | 276,871 | 23313 sparse P 4/43 | 23313 sparse P 4/43 | 23312 sparse C 0/37 |
| local | 379,546 | 392,607 | 2,042,141 | 23314 sparse P 0/43 | 23314 sparse P 0/43 | 23314 sparse P 0/17 |
| gap | 331,520 | 395,826 | 193,399 | 23316 sparse P 0/43 | 23316 sparse P 0/43 | 23314 sparse P 1/36 |
| lag2 | 512,857 | 897,250 | 596,181 | 23316 sparse P 0/3 | 23316 sparse P 0/23 | 23316 sparse P 0/23 |
| bytes | 410,589 | 1,172,419 | 341,584 | 23316 sparse P 0/3 | 23312 sparse P 0/36 | 23314 sparse P 0/17 |
| fused | 266,659 | 408,295 | 109,002 | 23316 sparse P 0/6 | 23312 sparse P 0/36 | 23311 sparse C 76/18 |
| anchor | 495,430 | 650,682 | 100,122 | 23316 sparse P 0/1 | 23316 sparse P 0/23 | 23311 dense P 24/16 |

Witness gives seed, law, primary (P) or changed suffix (C), job/tick.
The last tick number (36 or 43) denotes final catch-up.

#### Single advance and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| gap | 331,520 | 193,399 | 119,800.9 |
| sticky | 169,793 | 276,871 | 121,225.2 |
| fused | 266,659 | 109,002 | 128,845.8 |
| anchor | 495,430 | 100,122 | 128,962.4 |
| mask | 666,999 | 41,995 | 131,591.1 |
| eager | 85,322 | 295,260 | 133,069.0 |

#### Cumulative interval and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| gap | 395,826 | 193,399 | 119,800.9 |
| sticky | 177,822 | 276,871 | 121,225.2 |
| fused | 408,295 | 109,002 | 128,845.8 |
| anchor | 650,682 | 100,122 | 128,962.4 |
| mask | 691,863 | 41,995 | 131,591.1 |

### Guest instructions

| Policy | Step | Interval | Reply | Step witness | Interval witness | Reply witness |
|---|---:|---:|---:|---|---|---|
| eager | 1,371 | 40,964 | 4,291 | 23311 sparse P 0/6 | 23311 sparse P 6/43 | 23311 stress P 0/42 |
| mask | 1,422 | 41,111 | 4,260 | 23311 sparse P 0/6 | 23311 sparse P 6/43 | 23311 stress P 0/42 |
| lazy | 39,243 | 41,129 | 42,116 | 23311 sparse P 6/43 | 23311 sparse P 6/43 | 23311 stress P 1/41 |
| checkpoint | 1,112 | 9,741 | 10,954 | 23311 sparse P 0/6 | 23311 sparse P 6/43 | 23311 stress P 1/41 |
| sticky | 38,446 | 40,504 | 37,179 | 23311 sparse P 52/43 | 23311 sparse P 52/43 | 23315 sparse P 18/39 |
| local | 1,149 | 9,741 | 10,920 | 23311 sparse P 0/18 | 23311 sparse P 6/43 | 23311 stress P 1/41 |
| gap | 7,838 | 15,328 | 11,517 | 23311 sparse P 7/42 | 23311 sparse P 52/43 | 23314 sparse P 32/17 |
| lag2 | 2,285 | 41,336 | 6,148 | 23311 sparse P 0/43 | 23311 sparse P 6/43 | 23311 stress P 1/41 |
| bytes | 2,488 | 64,358 | 3,210 | 23311 sparse P 0/3 | 23311 sparse P 6/43 | 23311 stress P 0/42 |
| fused | 1,036 | 37,531 | 4,260 | 23311 sparse P 0/4 | 23311 sparse P 6/43 | 23311 stress P 0/42 |
| anchor | 1,030 | 37,135 | 4,260 | 23311 sparse P 0/4 | 23311 sparse P 6/43 | 23311 stress P 0/42 |

Witness gives seed, law, primary (P) or changed suffix (C), job/tick.
The last tick number (36 or 43) denotes final catch-up.

#### Single advance and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| gap | 7,838 | 11,517 | 119,800.9 |
| local | 1,149 | 10,920 | 122,959.5 |
| fused | 1,036 | 4,260 | 128,845.8 |
| anchor | 1,030 | 4,260 | 128,962.4 |
| bytes | 2,488 | 3,210 | 187,881.6 |

#### Cumulative interval and reply

Read from the top. Pick the first row meeting both ceilings.
If none qualify the pair is infeasible for these methods.

| Method | Required advance budget | Required reply budget | Total |
|---|---:|---:|---:|
| gap | 15,328 | 11,517 | 119,800.9 |
| local | 9,741 | 10,920 | 122,959.5 |
| fused | 37,531 | 4,260 | 128,845.8 |
| anchor | 37,135 | 4,260 | 128,962.4 |
| bytes | 64,358 | 3,210 | 187,881.6 |
