# Read-only tradeoff by stream

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly_audit.py
Research-Gate: diagnostic full table for stopped trial 003

[Interpretation and method names](READONLY.md). Each row reports median guest ticks per job, mean logical 16-bit source reads per job and maximum measured stack frame. Array bytes count slots used by that arm. Wins count boots out of six. The last column marks methods undominated on ticks, reads and array plus frame bytes together. It describes these measurements only.

## hist-32-16-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 32,105.21 | 544.00 | 0 | 32 | 1 |   |
| hroll | 28,173.96 | 64.00 | 0 | 32 | 1 | yes |
| hfull | 27,864.08 | 94.00 | 128 | 40 | 2 |   |
| hhalf | 27,279.79 | 94.00 | 64 | 32 | 2 | yes |
| last_edge | 35,002.00 | 49.39 | 0 | 44 | 0 | yes |
| h8 | 44,255.08 | 42.42 | 16 | 48 | 0 | yes |
| hwide | 46,444.25 | 42.42 | 32 | 60 | 0 |   |

## list-32-16-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 49,809.71 | 2,176.00 | 0 | 36 | 0 | yes |
| lroll | 32,140.67 | 128.00 | 128 | 28 | 6 | yes |
| lfull | 37,323.75 | 128.00 | 128 | 28 | 0 |   |
| lhalf | 44,490.96 | 128.00 | 64 | 32 | 0 |   |
| ldiff | 40,411.71 | 128.00 | 64 | 32 | 0 | yes |
| l8 | 54,584.25 | 794.67 | 16 | 56 | 0 | yes |
| lwide | 51,388.38 | 794.67 | 32 | 64 | 0 |   |

## hist-32-16-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 5,640.96 | 544.00 | 0 | 32 | 0 |   |
| hroll | 1,293.46 | 64.00 | 0 | 32 | 6 | yes |
| hfull | 1,507.75 | 94.00 | 128 | 40 | 0 |   |
| hhalf | 1,603.33 | 94.00 | 64 | 32 | 0 |   |
| last_edge | 1,709.71 | 64.00 | 0 | 44 | 0 |   |
| h8 | 1,957.92 | 64.00 | 16 | 48 | 0 |   |
| hwide | 1,977.96 | 64.00 | 32 | 60 | 0 |   |

## list-32-16-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 20,527.29 | 2,176.00 | 0 | 36 | 0 | yes |
| lroll | 2,869.04 | 128.00 | 128 | 28 | 5 | yes |
| lfull | 3,189.71 | 128.00 | 128 | 28 | 1 |   |
| lhalf | 3,917.38 | 128.00 | 64 | 32 | 0 |   |
| ldiff | 3,516.54 | 128.00 | 64 | 32 | 0 | yes |
| l8 | 24,379.92 | 2,176.00 | 16 | 56 | 0 |   |
| lwide | 22,537.62 | 2,176.00 | 32 | 64 | 0 |   |

## hist-32-512-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 161,213.62 | 16,416.00 | 0 | 32 | 0 |   |
| hroll | 19,075.04 | 1,056.00 | 0 | 32 | 0 | yes |
| hfull | 8,025.92 | 94.00 | 128 | 40 | 6 | yes |
| hhalf | 11,699.71 | 94.00 | 64 | 32 | 0 | yes |
| last_edge | 32,342.62 | 540.28 | 0 | 44 | 0 | yes |
| h8 | 21,756.00 | 167.44 | 16 | 48 | 0 | yes |
| hwide | 21,648.08 | 114.17 | 32 | 60 | 0 | yes |

## list-32-512-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 611,223.04 | 65,664.00 | 0 | 36 | 0 | yes |
| lroll | 16,147.42 | 128.00 | 128 | 28 | 0 |   |
| lfull | 9,845.08 | 128.00 | 128 | 28 | 6 | yes |
| lhalf | 13,821.04 | 128.00 | 64 | 32 | 0 | yes |
| ldiff | 17,055.46 | 128.00 | 64 | 32 | 0 |   |
| l8 | 115,584.92 | 8,796.44 | 16 | 56 | 0 | yes |
| lwide | 75,059.12 | 5,386.67 | 32 | 64 | 0 |   |

## hist-32-512-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 162,357.54 | 16,416.00 | 0 | 32 | 0 |   |
| hroll | 19,404.96 | 1,056.00 | 0 | 32 | 0 | yes |
| hfull | 8,193.96 | 94.00 | 128 | 40 | 6 | yes |
| hhalf | 11,914.00 | 94.00 | 64 | 32 | 0 | yes |
| last_edge | 29,800.42 | 1,056.00 | 0 | 44 | 0 |   |
| h8 | 39,323.29 | 1,056.00 | 16 | 48 | 0 |   |
| hwide | 40,353.12 | 1,056.00 | 32 | 60 | 0 |   |

## list-32-512-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 617,662.58 | 65,664.00 | 0 | 36 | 0 | yes |
| lroll | 16,406.42 | 128.00 | 128 | 28 | 0 |   |
| lfull | 9,664.71 | 128.00 | 128 | 28 | 6 | yes |
| lhalf | 14,027.62 | 128.00 | 64 | 32 | 0 | yes |
| ldiff | 17,183.42 | 128.00 | 64 | 32 | 0 |   |
| l8 | 747,190.33 | 65,664.00 | 16 | 56 | 0 |   |
| lwide | 681,954.71 | 65,664.00 | 32 | 64 | 0 |   |

## hist-512-256-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 1,173,089.62 | 131,584.00 | 0 | 32 | 0 |   |
| hroll | 14,349.83 | 1,024.00 | 0 | 32 | 6 | yes |
| hfull | 19,867.46 | 1,534.00 | 2048 | 40 | 0 |   |
| hhalf | 18,065.25 | 1,534.00 | 1024 | 32 | 0 |   |
| last_edge | 23,419.46 | 767.67 | 0 | 44 | 0 | yes |
| h8 | 16,648.46 | 584.56 | 16 | 48 | 0 | yes |
| hwide | 16,344.75 | 559.86 | 512 | 60 | 0 | yes |

## list-512-256-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 4,883,973.79 | 526,336.00 | 0 | 36 | 0 | yes |
| lroll | 39,939.96 | 2,048.00 | 2048 | 28 | 6 | yes |
| lfull | 45,234.04 | 2,048.00 | 2048 | 28 | 0 |   |
| lhalf | 57,206.62 | 2,048.00 | 1024 | 32 | 0 |   |
| ldiff | 49,845.17 | 2,048.00 | 1024 | 32 | 0 | yes |
| l8 | 767,463.25 | 76,344.89 | 16 | 56 | 0 | yes |
| lwide | 479,947.04 | 51,057.78 | 512 | 64 | 0 | yes |

## hist-512-256-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 1,175,332.75 | 131,584.00 | 0 | 32 | 0 |   |
| hroll | 15,153.04 | 1,024.00 | 0 | 32 | 5 | yes |
| hfull | 21,136.25 | 1,534.00 | 2048 | 40 | 0 |   |
| hhalf | 18,327.33 | 1,534.00 | 1024 | 32 | 1 |   |
| last_edge | 21,794.54 | 1,024.00 | 0 | 44 | 0 |   |
| h8 | 25,858.38 | 1,024.00 | 16 | 48 | 0 |   |
| hwide | 27,016.17 | 1,024.00 | 512 | 60 | 0 |   |

## list-512-256-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 4,984,860.46 | 526,336.00 | 0 | 36 | 0 | yes |
| lroll | 40,629.08 | 2,048.00 | 2048 | 28 | 6 | yes |
| lfull | 44,680.58 | 2,048.00 | 2048 | 28 | 0 |   |
| lhalf | 57,172.71 | 2,048.00 | 1024 | 32 | 0 |   |
| ldiff | 50,700.79 | 2,048.00 | 1024 | 32 | 0 | yes |
| l8 | 5,369,273.50 | 526,336.00 | 16 | 56 | 0 |   |
| lwide | 5,391,658.50 | 526,336.00 | 512 | 64 | 0 |   |

## hist-512-8192-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 36,027,377.92 | 4,194,816.00 | 0 | 32 | 0 |   |
| hroll | 304,997.17 | 16,896.00 | 0 | 32 | 0 | yes |
| hfull | 127,696.25 | 1,534.00 | 2048 | 40 | 6 | yes |
| hhalf | 186,782.17 | 1,534.00 | 1024 | 32 | 0 | yes |
| last_edge | 517,969.17 | 8,704.11 | 0 | 44 | 0 | yes |
| h8 | 345,546.08 | 2,578.28 | 16 | 48 | 0 | yes |
| hwide | 311,967.04 | 791.56 | 512 | 60 | 0 | yes |

## list-512-8192-random

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 154,662,690.21 | 16,779,264.00 | 0 | 36 | 0 | yes |
| lroll | 256,106.29 | 2,048.00 | 2048 | 28 | 0 |   |
| lfull | 150,290.92 | 2,048.00 | 2048 | 28 | 6 | yes |
| lhalf | 219,576.50 | 2,048.00 | 1024 | 32 | 0 | yes |
| ldiff | 272,719.29 | 2,048.00 | 1024 | 32 | 0 |   |
| l8 | 21,424,708.17 | 2,117,916.44 | 16 | 56 | 0 | yes |
| lwide | 3,068,601.17 | 288,312.89 | 512 | 64 | 0 | yes |

## hist-512-8192-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| hscan | 35,960,586.75 | 4,194,816.00 | 0 | 32 | 0 |   |
| hroll | 302,922.08 | 16,896.00 | 0 | 32 | 0 | yes |
| hfull | 125,932.58 | 1,534.00 | 2048 | 40 | 6 | yes |
| hhalf | 182,827.79 | 1,534.00 | 1024 | 32 | 0 | yes |
| last_edge | 466,819.75 | 16,896.00 | 0 | 44 | 0 |   |
| h8 | 614,605.46 | 16,896.00 | 16 | 48 | 0 |   |
| hwide | 639,329.17 | 16,896.00 | 512 | 60 | 0 |   |

## list-512-8192-sweep

| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |
|:---|---:|---:|---:|---:|---:|:---:|
| lscan | 153,386,264.21 | 16,779,264.00 | 0 | 36 | 0 | yes |
| lroll | 251,307.08 | 2,048.00 | 2048 | 28 | 0 |   |
| lfull | 151,083.33 | 2,048.00 | 2048 | 28 | 6 | yes |
| lhalf | 220,015.88 | 2,048.00 | 1024 | 32 | 0 | yes |
| ldiff | 274,071.33 | 2,048.00 | 1024 | 32 | 0 |   |
| l8 | 166,302,594.21 | 16,779,264.00 | 16 | 56 | 0 |   |
| lwide | 164,567,036.75 | 16,779,264.00 | 512 | 64 | 0 |   |
