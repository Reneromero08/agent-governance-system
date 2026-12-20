# Paired QEMU conversion and access costs

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_audit.py
Research-Gate: diagnostic replay of trial 007

Each job covers one histogram. Batch and heavy jobs run 16 walks. Times are
medians of six boot means, in guest ticks. Setup ends at the initial
scan for direct methods or at completed encoding for the two codecs.
Online time includes decoding. Separate medians need not add. Reads and
16-word grants are means. Ratios use matched boot totals. Spread is
maximum absolute deviation from the median against the faster control.

## rank-line-batch at 0 ticks per word

Codec / packed 334.544. Codec / fastest control 387.731 +/- 18.528.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 309,653.00 | 81,067.00 | 228,586.00 | 572.42 | 38.08 | 0.00 |
| full | 263,421.50 | 76,164.50 | 187,266.25 | 572.42 | 38.08 | 6.00 |
| rank | 105,094,013.75 | 87,412,111.50 | 17,486,579.25 | 952.00 | 60.00 | 0.00 |

## rank-line-batch at 4096 ticks per word

Codec / packed 41.790. Codec / fastest control 42.199 +/- 4.059.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 2,598,833.75 | 2,102,682.25 | 491,683.75 | 572.42 | 38.08 | 0.00 |
| full | 2,570,963.50 | 2,100,804.50 | 466,024.25 | 572.42 | 38.08 | 6.00 |
| rank | 108,259,576.50 | 90,206,518.00 | 17,549,747.50 | 952.00 | 60.00 | 0.00 |

## rank-line-heavy at 0 ticks per word

Codec / packed 152.931. Codec / fastest control 431.952 +/- 9.660.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 761,830.00 | 82,251.00 | 676,619.00 | 4,470.42 | 218.58 | 0.00 |
| full | 268,916.00 | 76,395.75 | 193,251.00 | 586.08 | 39.33 | 6.00 |
| rank | 116,574,660.50 | 99,070,515.50 | 17,474,073.25 | 952.00 | 60.00 | 0.00 |

## rank-line-heavy at 4096 ticks per word

Codec / packed 7.893. Codec / fastest control 44.402 +/- 3.456.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 14,914,061.75 | 2,101,202.25 | 12,810,417.50 | 4,470.42 | 218.58 | 0.00 |
| full | 2,667,783.25 | 2,109,397.75 | 561,567.50 | 586.08 | 39.33 | 6.00 |
| rank | 119,836,950.50 | 102,454,535.50 | 17,382,415.00 | 952.00 | 60.00 | 0.00 |

## rank-line-random at 0 ticks per word

Codec / packed 1040.068. Codec / fastest control 1111.237 +/- 228.243.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 99,844.50 | 81,002.25 | 18,657.25 | 533.42 | 34.25 | 1.00 |
| full | 92,777.50 | 75,739.00 | 16,909.00 | 533.42 | 34.25 | 5.00 |
| rank | 102,885,946.25 | 85,553,157.50 | 17,032,228.50 | 952.00 | 60.00 | 0.00 |

## rank-line-random at 4096 ticks per word

Codec / packed 46.435. Codec / fastest control 47.052 +/- 3.596.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 2,278,191.75 | 2,104,782.00 | 170,847.50 | 533.42 | 34.25 | 1.00 |
| full | 2,261,162.50 | 2,100,305.00 | 161,005.50 | 533.42 | 34.25 | 5.00 |
| rank | 105,790,215.00 | 88,749,078.75 | 17,098,976.50 | 952.00 | 60.00 | 0.00 |

## rank-line-sweep at 0 ticks per word

Codec / packed 857.321. Codec / fastest control 908.885 +/- 203.518.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 121,147.25 | 80,983.75 | 40,524.25 | 732.00 | 46.00 | 2.00 |
| full | 114,505.75 | 75,110.00 | 38,850.00 | 732.00 | 46.00 | 4.00 |
| rank | 104,311,232.50 | 86,932,314.00 | 16,898,880.50 | 952.00 | 60.00 | 0.00 |

## rank-line-sweep at 4096 ticks per word

Codec / packed 35.469. Codec / fastest control 35.469 +/- 1.920.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 3,018,561.75 | 2,100,110.75 | 918,451.00 | 732.00 | 46.00 | 5.00 |
| full | 3,019,773.50 | 2,100,092.25 | 919,144.75 | 732.00 | 46.00 | 1.00 |
| rank | 107,068,102.50 | 90,486,645.00 | 16,810,071.25 | 952.00 | 60.00 | 0.00 |

## rank-pool-batch at 0 ticks per word

Codec / packed 344.356. Codec / fastest control 403.559 +/- 38.301.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 302,872.75 | 72,344.25 | 230,112.25 | 572.42 | 36.33 | 0.00 |
| full | 253,265.00 | 68,394.50 | 184,870.50 | 572.42 | 36.33 | 6.00 |
| rank | 103,345,070.00 | 85,794,517.75 | 17,502,748.25 | 952.00 | 60.00 | 0.00 |

## rank-pool-batch at 4096 ticks per word

Codec / packed 43.148. Codec / fastest control 43.764 +/- 2.509.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 2,499,322.25 | 2,101,674.00 | 396,057.25 | 572.42 | 36.33 | 1.00 |
| full | 2,481,062.75 | 2,102,451.00 | 369,001.00 | 572.42 | 36.33 | 5.00 |
| rank | 108,720,633.50 | 90,050,350.25 | 17,722,213.75 | 952.00 | 60.00 | 0.00 |

## rank-pool-heavy at 0 ticks per word

Codec / packed 171.060. Codec / fastest control 445.255 +/- 9.563.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 678,728.00 | 73,463.50 | 600,778.25 | 4,470.42 | 279.83 | 0.00 |
| full | 260,905.50 | 69,421.25 | 191,354.75 | 586.08 | 37.08 | 6.00 |
| rank | 116,297,391.75 | 98,858,598.00 | 17,373,803.25 | 952.00 | 60.00 | 0.00 |

## rank-pool-heavy at 4096 ticks per word

Codec / packed 6.736. Codec / fastest control 47.294 +/- 3.653.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 18,346,709.00 | 2,100,129.25 | 16,246,838.75 | 4,470.42 | 279.83 | 0.00 |
| full | 2,526,776.25 | 2,099,750.00 | 427,054.00 | 586.08 | 37.08 | 6.00 |
| rank | 119,817,553.25 | 102,272,819.25 | 17,544,734.00 | 952.00 | 60.00 | 0.00 |

## rank-pool-random at 0 ticks per word

Codec / packed 1120.914. Codec / fastest control 1128.301 +/- 120.732.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 93,073.50 | 73,852.00 | 18,278.00 | 533.42 | 33.83 | 3.00 |
| full | 99,215.50 | 73,093.50 | 22,542.25 | 533.42 | 33.83 | 3.00 |
| rank | 101,748,705.00 | 85,108,806.00 | 16,917,251.00 | 952.00 | 60.00 | 0.00 |

## rank-pool-random at 4096 ticks per word

Codec / packed 47.411. Codec / fastest control 47.431 +/- 2.164.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 2,236,224.50 | 2,100,166.25 | 136,067.50 | 533.42 | 33.83 | 2.00 |
| full | 2,236,446.50 | 2,099,972.00 | 134,994.50 | 533.42 | 33.83 | 4.00 |
| rank | 106,760,651.00 | 90,004,368.50 | 16,945,102.75 | 952.00 | 60.00 | 0.00 |

## rank-pool-sweep at 0 ticks per word

Codec / packed 912.782. Codec / fastest control 964.748 +/- 117.281.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 115,634.25 | 75,248.75 | 40,385.50 | 732.00 | 46.00 | 1.00 |
| full | 110,482.00 | 71,530.25 | 38,951.75 | 732.00 | 46.00 | 5.00 |
| rank | 104,189,696.75 | 87,208,213.75 | 17,090,716.25 | 952.00 | 60.00 | 0.00 |

## rank-pool-sweep at 4096 ticks per word

Codec / packed 35.280. Codec / fastest control 35.360 +/- 2.756.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| large_packed | 3,027,081.00 | 2,104,088.25 | 918,941.25 | 732.00 | 46.00 | 1.00 |
| full | 3,021,216.50 | 2,100,184.75 | 918,913.50 | 732.00 | 46.00 | 5.00 |
| rank | 106,954,494.00 | 90,281,970.25 | 16,882,045.50 | 952.00 | 60.00 | 0.00 |

## stream-line-batch at 0 ticks per word

Codec / packed 38.592. Codec / fastest control 38.592 +/- 9.576.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 308,321.00 | 62,779.75 | 237,604.75 | 572.42 | 38.08 | 4.00 |
| mixed | 335,701.00 | 80,715.50 | 254,985.50 | 572.42 | 38.08 | 2.00 |
| stream | 11,998,387.75 | 800,208.25 | 11,198,179.50 | 1,832.00 | 940.00 | 0.00 |

## stream-line-batch at 4096 ticks per word

Codec / packed 27.964. Codec / fastest control 27.964 +/- 0.616.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 2,619,442.75 | 2,100,314.25 | 516,150.00 | 572.42 | 38.08 | 6.00 |
| mixed | 2,633,308.50 | 2,100,471.50 | 532,578.00 | 572.42 | 38.08 | 0.00 |
| stream | 72,972,130.75 | 61,682,302.25 | 11,289,828.50 | 1,832.00 | 940.00 | 0.00 |

## stream-line-heavy at 0 ticks per word

Codec / packed 109.118. Codec / fastest control 257.264 +/- 22.389.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 767,602.00 | 66,526.00 | 697,265.00 | 4,470.42 | 218.58 | 0.00 |
| mixed | 331,473.75 | 74,684.50 | 256,789.25 | 586.08 | 39.33 | 6.00 |
| stream | 83,118,899.75 | 940,715.75 | 82,030,563.25 | 1,832.00 | 940.00 | 0.00 |

## stream-line-heavy at 4096 ticks per word

Codec / packed 9.466. Codec / fastest control 53.222 +/- 1.792.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 14,898,864.00 | 2,101,248.50 | 12,795,377.00 | 4,470.42 | 218.58 | 0.00 |
| mixed | 2,703,442.00 | 2,103,551.75 | 598,419.50 | 586.08 | 39.33 | 6.00 |
| stream | 144,229,330.00 | 61,697,953.25 | 82,544,123.25 | 1,832.00 | 940.00 | 0.00 |

## stream-line-random at 0 ticks per word

Codec / packed 16.626. Codec / fastest control 17.401 +/- 3.328.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 81,215.00 | 62,113.75 | 19,110.50 | 533.42 | 34.25 | 5.00 |
| mixed | 93,360.25 | 71,891.00 | 21,469.25 | 533.42 | 34.25 | 1.00 |
| stream | 1,520,302.25 | 815,600.25 | 705,654.75 | 1,832.00 | 940.00 | 0.00 |

## stream-line-random at 4096 ticks per word

Codec / packed 27.547. Codec / fastest control 27.564 +/- 0.650.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 2,262,402.00 | 2,100,628.75 | 161,588.25 | 533.42 | 34.25 | 5.00 |
| mixed | 2,274,491.75 | 2,105,078.00 | 165,186.50 | 533.42 | 34.25 | 1.00 |
| stream | 62,375,969.00 | 61,702,458.00 | 687,802.25 | 1,832.00 | 940.00 | 0.00 |

## stream-line-sweep at 0 ticks per word

Codec / packed 11.879. Codec / fastest control 11.879 +/- 0.835.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 104,710.00 | 63,584.50 | 41,125.50 | 732.00 | 46.00 | 6.00 |
| mixed | 126,262.50 | 74,749.25 | 51,966.50 | 732.00 | 46.00 | 0.00 |
| stream | 1,265,242.75 | 829,799.00 | 435,443.75 | 1,832.00 | 940.00 | 0.00 |

## stream-line-sweep at 4096 ticks per word

Codec / packed 20.582. Codec / fastest control 20.594 +/- 0.094.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 3,019,274.00 | 2,100,647.25 | 918,654.50 | 732.00 | 46.00 | 3.00 |
| mixed | 3,019,819.75 | 2,100,582.50 | 918,922.75 | 732.00 | 46.00 | 3.00 |
| stream | 62,186,492.00 | 61,709,599.00 | 444,962.00 | 1,832.00 | 940.00 | 0.00 |

## stream-pool-batch at 0 ticks per word

Codec / packed 40.386. Codec / fastest control 40.386 +/- 6.937.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 286,435.50 | 59,829.00 | 228,687.75 | 572.42 | 36.33 | 6.00 |
| mixed | 315,064.25 | 64,694.50 | 250,943.25 | 572.42 | 36.33 | 0.00 |
| stream | 11,829,917.50 | 675,231.50 | 11,181,400.00 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-batch at 4096 ticks per word

Codec / packed 7.443. Codec / fastest control 7.451 +/- 1.323.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 2,495,742.50 | 2,104,162.25 | 395,974.00 | 572.42 | 36.33 | 5.00 |
| mixed | 2,523,381.50 | 2,100,943.25 | 415,787.50 | 572.42 | 36.33 | 1.00 |
| stream | 18,522,782.75 | 7,553,568.50 | 10,964,136.00 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-heavy at 0 ticks per word

Codec / packed 122.033. Codec / fastest control 257.507 +/- 17.570.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 656,010.00 | 54,057.00 | 602,656.00 | 4,470.42 | 279.83 | 0.00 |
| mixed | 313,001.50 | 65,619.50 | 247,863.00 | 586.08 | 37.08 | 6.00 |
| stream | 81,387,975.00 | 751,035.25 | 80,656,096.50 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-heavy at 4096 ticks per word

Codec / packed 5.069. Codec / fastest control 34.547 +/- 3.343.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 18,354,386.50 | 2,101,720.25 | 16,249,188.25 | 4,470.42 | 279.83 | 0.00 |
| mixed | 2,576,578.25 | 2,103,635.00 | 472,323.50 | 586.08 | 37.08 | 6.00 |
| stream | 89,964,269.75 | 7,581,475.75 | 82,393,172.50 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-random at 0 ticks per word

Codec / packed 14.061. Codec / fastest control 14.251 +/- 6.340.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 90,696.25 | 54,057.00 | 24,827.00 | 533.42 | 33.83 | 3.00 |
| mixed | 100,695.50 | 66,368.75 | 32,754.25 | 533.42 | 33.83 | 3.00 |
| stream | 1,356,318.25 | 660,912.50 | 702,435.75 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-random at 4096 ticks per word

Codec / packed 3.650. Codec / fastest control 3.652 +/- 0.093.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 2,239,323.25 | 2,102,090.25 | 135,827.00 | 533.42 | 33.83 | 4.00 |
| mixed | 2,239,101.25 | 2,100,647.25 | 137,889.75 | 533.42 | 33.83 | 2.00 |
| stream | 8,226,718.75 | 7,546,945.50 | 680,800.00 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-sweep at 0 ticks per word

Codec / packed 11.566. Codec / fastest control 11.566 +/- 1.923.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 92,453.75 | 53,502.00 | 39,016.50 | 732.00 | 46.00 | 6.00 |
| mixed | 113,987.75 | 64,528.00 | 49,034.25 | 732.00 | 46.00 | 0.00 |
| stream | 1,063,444.75 | 637,343.50 | 424,787.75 | 1,832.00 | 115.00 | 0.00 |

## stream-pool-sweep at 4096 ticks per word

Codec / packed 2.659. Codec / fastest control 2.659 +/- 0.026.

| Method | Total | Setup | Online | Reads | Grants | Wins |
|---|---:|---:|---:|---:|---:|---:|
| packed | 3,022,687.25 | 2,101,526.00 | 918,756.25 | 732.00 | 46.00 | 3.00 |
| mixed | 3,019,838.25 | 2,100,508.50 | 918,802.50 | 732.00 | 46.00 | 3.00 |
| stream | 8,029,268.25 | 7,558,258.25 | 457,421.75 | 1,832.00 | 115.00 | 0.00 |
