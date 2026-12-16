| variant | test_acc | size_KB | latency_b1_ms | latency_b128_ms | acc_change_pp | size_vs_baseline | speedup_b1_vs_baseline |
|---|---|---|---|---|---|---|---|
| baseline fp32 | 0.9254 | 3899.2 | 1.663 | 104.4146 | 0.0 | 1.0 | 1.0 |
| pruned fp32 | 0.9233 | 1864.2 | 0.7774 | 42.7103 | -0.21 | 0.478 | 2.14 |
| distilled fp32 | 0.9124 | 391.5 | 0.3499 | 16.5441 | -1.3 | 0.1 | 4.75 |
| baseline + dynamic int8 | 0.9252 | 1250.5 | 1.7937 | 91.7041 | -0.02 | 0.321 | 0.93 |
| baseline + static int8 | 0.9239 | 990.4 | 0.9047 | 26.0776 | -0.15 | 0.254 | 1.84 |
| pruned + static int8 | 0.9232 | 479.6 | 0.7511 | 16.8544 | -0.22 | 0.123 | 2.21 |
| distilled + static int8 | 0.9108 | 106.9 | 0.4473 | 7.4016 | -1.46 | 0.027 | 3.72 |
| pruned + dynamic int8 | 0.9232 | 538.5 | 1.0108 | 36.4705 | -0.22 | 0.138 | 1.65 |
| distilled + dynamic int8 | 0.9122 | 115.5 | 0.5396 | 15.7233 | -1.32 | 0.03 | 3.08 |
