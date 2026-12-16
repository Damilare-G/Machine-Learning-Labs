# Deployment decision (from results/variant_table.csv)

A variant is feasible if its size and single-sample latency fit the tier budget. Tier policies: Cloud = highest accuracy; Edge = fastest within 1.0 pp of the best accuracy; Mobile and TinyML = smallest within 1.0 pp.
Memory is not measured in this lab, so size on disk is the memory proxy. Latency was measured on this laptop CPU, not on the target device.

- **Cloud** (<= 512000 KB, <= 100 ms; policy: highest accuracy): **baseline fp32**, acc 0.9254, 3899.2 KB, 1.663 ms. Feasible: 9 of 9 variants.
- **Edge** (<= 51200 KB, <= 50 ms; policy: lowest latency within 1.0 pp of the best feasible accuracy): **pruned + static int8**, acc 0.9232, 479.6 KB, 0.7511 ms. Feasible: 9 of 9 variants.
- **Mobile** (<= 10240 KB, <= 20 ms; policy: smallest size within 1.0 pp of the best feasible accuracy): **pruned + static int8**, acc 0.9232, 479.6 KB, 0.7511 ms. Feasible: 9 of 9 variants.
- **TinyML** (<= 100 KB, <= 10 ms): **no variant fits.** Closest is distilled + static int8 at 106.9 KB (budget 100 KB), 0.4473 ms, acc 0.9108.
