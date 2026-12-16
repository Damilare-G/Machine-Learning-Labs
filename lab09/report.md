# Lab 9 Report: Benchmarking and acceleration concepts

**Student:** Damilare Oyefara
**Commit hash (results and code):** `<paste output of git rev-parse --short HEAD>`
**Protocol committed before measuring:** `<hash of the commit "Lab 9: benchmark protocol (before measurements)">`

**Machine:** Intel Core i5-1135G7 (4 cores / 8 threads, Tiger Lake), 15.8 GB DDR4-3200 (2 of 2 slots used), Windows, laptop plugged in, power mode "Best performance".
**Software:** Python 3.11.8, torch 2.3.1+cpu, onnxruntime 1.18.0 (full list in `lab09/results/versions.txt`; machine details in `results/system_info.json`).
**Workload:** BigCNN (Lab 7 baseline checkpoint, 997,434 parameters, float32, test accuracy 0.9254); its ONNX export from Lab 8 for Task 7.

## 1. Benchmark protocol (Task 1)

The full protocol is `lab09/benchmark_protocol.md`; it was committed before any measurement (commit hash above), so the git history shows it was written first.

- **Workload and metrics:** single-sample inference of one 1x1x28x28 float32 input (seeded random tensor, seed 42); metrics are latency percentiles (p50/p95/p99) and throughput. Pre- and post-processing are excluded.
- **Procedure:** warm-up 10 (discarded), 100 repetitions, seed 42. Because p99 from 100 samples is essentially the second-largest value, a supplementary 1,000-call run is reported as well.
- **Controlled conditions:** charger plugged in, power mode "Best performance", other apps closed, scripts run one at a time from PyCharm, versions and machine recorded automatically.
- **Decision rule for the runtime comparison, fixed in advance:** the difference "exceeds run-to-run variation" only if it is larger than 2x the larger trial-to-trial standard deviation AND the 95% bootstrap confidence interval of the difference excludes zero.

## 2. Single-sample latency and cold start (Task 2)

| Run | n | p50 | p95 | p99 | mean | std | min | max |
|---|---|---|---|---|---|---|---|---|
| Protocol (warm-up 10, 100 reps) | 100 | 1.223 ms | 1.587 ms | 2.280 ms | 1.253 | 0.236 | 0.981 | 2.318 |
| Supplementary (1,000 reps, warm) | 1000 | 1.342 ms | 2.206 ms | **6.340 ms** | 1.508 | 0.986 | 0.753 | 13.26 |

Histogram and per-repetition trace: `results/latency_histogram.png`. Raw samples: `results/latency_samples.csv`.

**Cold start** (`results/cold_start.csv`, `results/cold_start.png`):

| Measurement | First call | Next calls |
|---|---|---|
| Same process, fresh model, no warm-up | **79.4 ms** (about 65x the warm p50) | 1.74 ms on call 2; close to the warm level from about call 7 |
| 5 fresh Python processes | **4.9 to 5.5 ms** (about 4 to 4.5x p50) | about 1.0 to 1.2 ms on call 2 |
| Model load time (fresh processes) | 12.5 to 13.9 ms | |

- The first call is slow because of one-time setup (kernel initialization, memory allocation, library loading). The cost is paid once per process.
- The 79 ms first call in the main script was much larger than the 5 ms seen in fresh processes. A possible reason is that the first run had to read PyTorch's libraries from disk, which later runs found cached. I did not test this, so it is a hypothesis.
- Calls 16 to 20 of the same-process run were 1.4 to 2.6 ms; that is noise, not cold start.

**Observations.** The latency distribution is right-skewed, with isolated spikes (repetitions 6, 34, 47, 95) and slower stretches (about repetitions 47 to 70 and 88 to 96). I cannot say from this data whether the cause is CPU frequency changes or background activity. The 100-rep p99 (2.28 ms) understates the tail: the 1,000-rep run shows a p99 of 6.34 ms (5x the median) and a worst call of 13.3 ms. The median itself differed by about 10% between the two runs (1.22 vs 1.34 ms).

## 3. Throughput vs batch size (Task 3)

| Batch | p50 batch latency | Throughput | Latency per image | % of best |
|---|---|---|---|---|
| 1 | 0.986 ms | 1,014 img/s | 0.986 ms | 57.6% |
| 2 | 1.413 ms | 1,415 | 0.707 ms | 80.3% |
| 4 | 2.306 ms | 1,735 | 0.577 ms | 98.5% |
| 8 | 4.592 ms | 1,742 | 0.574 ms | 98.9% |
| 16 | 9.091 ms | 1,760 | 0.568 ms | 99.9% |
| 32 | 18.16 ms | **1,762** | 0.568 ms | 100% |
| 64 | 36.40 ms | 1,758 | 0.569 ms | 99.8% |
| 128 | 73.10 ms | 1,751 | 0.571 ms | 99.4% |

Plot: `results/throughput_vs_batch.png`.

- **Throughput stops improving at about batch 4**, where it reaches 98.5% of the best value (1.7x the batch-1 throughput). From batch 4 to 128 it is flat within about 1%, which is below the noise level.
- **Why:** every call has fixed overhead (Python dispatch, thread synchronization, kernel setup) that batching amortizes. Once the 4 cores are saturated, each image costs about 0.57 ms, so batch latency grows linearly (batch 128 takes 73 ms, 74x a single sample) without more throughput.
- **Rough compute check:** counting the multiply-accumulates of the layers gives about 30.0M per image (about 60 MFLOP). At 0.568 ms per image that is about 106 GFLOP/s, roughly 22% of the 486 GFLOP/s all-core turbo peak used in Section 5. This is an approximation.
- **Operating point:** batches of 4 to 8 capture the full throughput at 2.3 to 4.6 ms; larger batches only add latency.
- Batch-1 p50 here (0.986 ms) differs from Task 2 (1.223 ms) by about 19%, again showing run-to-run variation between scripts.

## 4. Thread scaling (Task 4)

Thread counts tested: 1, 2, 4, 8 (8 = all logical CPUs). Plot: `results/thread_speedup.png`.

| Threads | Batch 1 p50 | Speedup | Efficiency | Batch 128 p50 | Speedup | Efficiency |
|---|---|---|---|---|---|---|
| 1 | 1.376 ms | 1.00x | 100% | 131.2 ms | 1.00x | 100% |
| 2 | 1.105 ms | 1.25x | 62% | 83.8 ms | 1.57x | 78% |
| 4 | 0.952 ms | 1.45x | 36% | 74.2 ms | 1.77x | 44% |
| 8 | 0.954 ms | 1.44x | 18% | 51.7 ms | 2.54x | 32% |

- **Batch 1 stalls at about 1.45x.** There is no gain from 4 to 8 threads (4 physical cores). The speedups at 2 and 4 threads are consistent with Amdahl's law if about 40% of the work runs in parallel, which would cap the speedup near 1.67x. This is a fit to the measurements, not a direct measurement.
- **Batch 128 scales better but is far from linear.** 8 threads (using hyperthreads) was fastest at 2.54x, 43% faster than 4 threads. A plausible explanation is that 4 threads left the cores partly idle (waiting at synchronization points or competing with background work), and hyperthreads filled the gaps. I did not test this.
- **Reasons the speedup is below ideal** (not separable with this data): serial per-call overhead, thread synchronization, turbo frequency dropping with more active cores, thermal and power limits, and memory bandwidth.
- **Caveats:** thread counts ran in ascending order, so later runs may have been hotter (an order effect I cannot rule out). The 1-thread batch-128 run had an outlier (p99 200 ms, max 218 ms vs p50 131 ms). The 4-thread results agree with Task 3 (0.95 vs 0.99 ms and 74.2 vs 73.1 ms).
- **Recommendation:** for single requests use 4 threads (0.95 ms; 2 threads if the CPU is shared); for large batches use all 8 threads.

## 5. Roofline-style experiment (Task 5)

**Published peaks (sources below).**
- Compute: 4 cores x 3.8 GHz (all-core turbo) x 32 FP32 FLOPs per cycle per core = **486.4 GFLOP/s**. The 32 FLOPs per cycle per core is an architecture assumption (2 FMA units x 8 float lanes x 2 operations), not a number from the spec page. For reference, at the 2.4 GHz base the peak is 307.2 GFLOP/s, and at the 4.2 GHz single-core max turbo the absolute upper bound is 537.6.
- Memory: DDR4-3200 x 2 channels x 8 bytes = **51.2 GB/s**. The dual-channel configuration is an assumption (Task Manager shows 2 of 2 slots used but cannot confirm channel mode).
- Ridge point = 486.4 / 51.2 = **9.5 FLOP/byte**.
- Sources: Intel ARK page for the i5-1135G7 (4 cores, 8 threads, 4.20 GHz max turbo, 2.40 GHz base at 28 W cTDP-up, AVX2 and AVX-512); CPU-Monkey (3.80 GHz 4-core turbo, third-party); Task Manager (memory type and speed).

**Why there are two roofline runs.** Run 1 used the 2.4 GHz base-clock peak (307.2 GFLOP/s). The n=512 matmul reached 429 GFLOP/s, which is 140% of that peak, showing the base-clock peak was too low for a CPU that turbos under load. I replaced it with the all-core turbo peak (486.4) and reran. This changed the peak definition, not the data. Both runs are kept (`roofline_classification_run1_base_clock.csv` and `roofline_classification.csv`).

**Run 2 (peak 486.4 GFLOP/s, 51.2 GB/s), `results/roofline_classification.csv`:**

| Workload | AI (FLOP/B) | Achieved, median (best) | % of compute peak | Implied memory traffic | Class |
|---|---|---|---|---|---|
| matmul 128 | 21.3 | 175 (315) GFLOP/s | 36% | 8.2 GB/s (16% of 51.2) | compute-bound |
| matmul 256 | 42.7 | 221 (428) | 45% | 5.2 GB/s (10%) | compute-bound |
| matmul 512 | 85.3 | **445 (449)** | **91.5%** | 5.2 GB/s (10%) | compute-bound |
| matmul 1024 | 170.7 | 225 (424) | 46% | 1.3 GB/s (2.6%) | compute-bound |
| matmul 2048 | 341.3 | 249 (319) | 51% | 0.7 GB/s (1.4%) | compute-bound |
| add, N = 2^25 | 0.083 | 1.52 GFLOP/s, **18.25 GB/s (35.6% of 51.2)** | 0.3% | | memory-bound |

**Run 1 (peak 307.2 GFLOP/s, same 51.2 GB/s):** matmul medians 287, 220, 429, 212, 254 GFLOP/s for n = 128 to 2048 (93.5%, 71.7%, 139.5%, 69.2%, 82.6% of 307.2); add 18.19 GB/s (35.5%). Classification identical.

**Bandwidth vs working-set size** (`results/bandwidth_sweep.png`, element-wise add, GB/s median):

| Size of each array | Run 1 | Run 2 |
|---|---|---|
| 0.06 MB | 56.2 | 57.0 |
| 0.25 MB | 81.1 | 113.2 |
| 1 MB | 104.2 | 78.6 |
| 4 MB | 44.7 | 18.2 |
| 16 MB | 20.8 | 19.1 |
| 64 MB | 17.2 | 15.8 |
| 128 MB | 15.5 | 16.0 |
| 256 MB | 16.2 | 18.1 |

**Classification and evidence.**
- **All matmuls are compute-bound.** Their arithmetic intensity (21 to 341 FLOP/B) is above the ridge point (9.5), and the implied memory traffic is only 1 to 16% of the available bandwidth, so memory is not their bottleneck. The matmuls use 36 to 51% of the compute peak at most sizes, and 91.5% at n=512. The best runs are much higher than the medians (for example 424 vs 225 GFLOP/s at n=1024), so the hardware can do it briefly. I cannot separate the causes of the slower typical runs (clock dropping under sustained load, thread synchronization, background activity), so I report the spread as run-to-run variation. The arithmetic intensity assumes each matrix moves through memory once; small matrices stay in cache.
- **The element-wise add is memory-bound.** It reaches 0.3% of the compute peak and about 36% of the published memory bandwidth (about 18 GB/s). Large-array bandwidth was reproducible at 15.5 to 19 GB/s across runs.
- **Cache vs RAM:** bandwidth is far higher when the data fits in cache (56 to 113 GB/s, above the 51.2 GB/s RAM peak because that peak only applies to RAM) and drops to 16 to 19 GB/s once the arrays no longer fit (the drop between 1 MB and 4 MB arrays is consistent with leaving the 8 MB L3 cache). The cache-resident values vary a lot between runs (for example 81 vs 113 GB/s, and 45 vs 18 GB/s), so I do not read much into their exact values.
- **Open point:** 36% of the published bandwidth is low. If the memory is actually single-channel (peak 25.6 GB/s), the add would be at about 71%. Dual-channel was assumed and not verified. The classification does not depend on it.
- Roofline runs used PyTorch's default thread count (4 on this machine).

## 6. Energy and carbon (Task 6)

CodeCarbon (offline mode, country Poland), `results/energy_carbon.csv`:

| | Training (1 epoch, BigCNN from scratch) | Inference (10,000 single-sample calls) |
|---|---|---|
| Wall time | 84.7 s | 12.9 s |
| Energy | 0.4685 Wh | 0.0714 Wh |
| CO2e | 0.297 g | 0.0452 g |
| Per inference | | 25.7 mJ; 4.52 g CO2e per million inferences |
| Test accuracy after the run | 0.884 | |

- One training epoch uses as much energy as about **65,600 inferences**. This is the training vs inference comparison relevant to §18.3.4: for a model that serves many requests, cumulative inference energy can exceed the training energy.
- The implied carbon intensity is about 633 g CO2e per kWh (0.2967 g / 0.4685 Wh).

**Why these are estimates.**
- The power values are constant: CPU 14.0 W and RAM 5.92 W in both runs, and the energy equals power x time (for example (14.0 + 5.92) W x 84.7 s = 0.4685 Wh). This is consistent with CodeCarbon estimating power from the CPU and RAM size rather than reading real power. Real draw under a 4-thread load could be higher or lower.
- Carbon is energy x the country's average grid intensity, not the real-time or marginal mix.
- It excludes the display, SSD, fans, charger and battery losses, other programs, and the laptop's embodied emissions.
- One run each, so no variation is measured (energy here varies with run time, which varied 10 to 20% between runs elsewhere in this lab). One epoch is not the full training that produced the Lab 7 baseline.

## 7. PyTorch vs ONNX Runtime (Task 7)

Same protocol for both: same input, 4 threads each (`intra_op_num_threads = 4`, `torch.set_num_threads(4)`), CPUExecutionProvider, fp32, warm-up 10, 10 independent trials per runtime with alternating order, statistic = per-trial median. `results/runtime_comparison.csv`, `runtime_comparison_trials.csv`, `runtime_comparison.png`.

| | Batch 1 (100 reps per trial) | Batch 128 (30 reps per trial) |
|---|---|---|
| PyTorch, mean of trial medians | 1.104 ms (std 0.109, CV 9.9%) | 81.98 ms (std 2.84, CV 3.5%) |
| ONNX Runtime | 0.331 ms (std 0.045, CV 13.7%) | 31.15 ms (std 1.13, CV 3.6%) |
| Difference (PyTorch - ORT) | 0.774 ms, 95% CI [0.709, 0.847] | 50.84 ms, 95% CI [49.01, 52.65] |
| ORT speedup | 3.34x, CI [3.06, 3.74] | 2.63x, CI [2.56, 2.71] |
| Difference / larger std | about 7x | about 18x |
| Exceeds run-to-run variation (rule from protocol)? | **Yes** | **Yes** |
| Max absolute output difference | 1.9e-6 | 7.6e-6 |

- The difference exceeds the run-to-run variation by a wide margin at both batch sizes: it is far larger than 2x the standard deviation and the bootstrap CI is far from zero.
- ORT's first batch-1 trial was an outlier (0.205 ms vs 0.328 to 0.358 ms for the other nine), which inflates its standard deviation. It is kept in the results. Without it, ORT averages about 0.345 ms and the conclusion is unchanged.
- PyTorch is less consistent as well as slower (for example a 5.3 ms spike in batch-1 trial 1, and p99 of 109 ms in batch-128 trial 10). ORT's tails are tight in most trials.
- A likely reason for the speedup is that ONNX Runtime optimizes the graph ahead of time (operator fusion) while PyTorch eager mode dispatches each operation from Python; this overhead is a larger share at batch 1, matching the larger speedup there. I did not test this.
- It agrees with Lab 8, where ORT was about 3.0x faster at batch 1 and 2.5x at batch 128, even though absolute latencies differ between sessions.

## 8. Conclusions

1. **Latency is a distribution and has to be reported as one.** A single "latency" number hides important information. Under the same protocol, single-sample p50 was 1.22 ms, p95 1.59 ms and p99 2.28 ms from 100 repetitions, but a 1,000-repetition run showed p99 = 6.3 ms and a worst call of 13.3 ms, so the 100-call p99 understates the tail. The first call after start-up cost 5 ms in fresh processes (and 79 ms in one case), which is 4 to 65 times the warm median. Even identical measurements moved by 10 to 20% between scripts, so I report percentiles, tail samples and variation, and compare numbers only within one script.
2. **Speed is limited by overhead first and by hardware next, and extra parallelism gives much less than ideal.** Throughput saturates at batch 4 (about 1,760 img/s), and larger batches add only latency. Threads gave at best 1.45x at batch 1 and 2.54x at batch 128 on 4 cores (8 threads), far below linear. The roofline experiment shows why the right question is "what is the bottleneck?": large matmuls are compute-bound (up to 91.5% of the 486 GFLOP/s turbo peak, with only 1 to 16% of the memory bandwidth in use), while the element-wise add is memory-bound at about 18 GB/s, 36% of the published 51.2 GB/s. This helps explain why the CNN, which is dominated by convolutions, benefits from batching and cores only up to a point.
3. **The runtime choice matters more than the noise, and the energy cost is small but only estimated.** ONNX Runtime was 3.3x faster at batch 1 and 2.6x faster at batch 128 than PyTorch, with identical outputs to within 8e-6, and the difference is 7 to 18 times the trial-to-trial variation, so it is a real effect (on this machine and model). One training epoch cost about 0.47 Wh and 0.30 g CO2e, equal to about 65,600 single-sample inferences (25.7 mJ each), so a heavily used model's inference energy eventually exceeds the training energy. These energy figures are estimates from fixed power values and an average grid intensity, not measurements.

## 9. Limitations

- One machine, one model, CPU only, fp32, laptop conditions with thermal and power limits; results are not guaranteed to transfer to other hardware.
- Variation was measured within one session (10 trials in Task 7, two runs for the roofline); I did not measure variation across days or reboots. One seed (42).
- The 32 FLOPs per cycle per core, the 3.8 GHz all-core turbo (third-party source) and the dual-channel memory are assumptions; the compute peak was changed between roofline runs after run 1 exceeded the first peak.
- Thread counts ran in ascending order, so a thermal order effect is possible. Several explanations (cold-start library loading, hyperthreads filling idle gaps, clock throttling) are hypotheses I did not test.
- The ORT batch-1 trial-1 outlier and the 1-thread batch-128 spike are kept in the data.
- CodeCarbon values are model-based estimates, as explained in Section 6.

## Sources

- Intel Core i5-1135G7 specifications (Intel ARK): https://www.intel.com/content/www/us/en/products/sku/208922/intel-core-i51135g7-processor-8m-cache-up-to-4-20-ghz-with-ipu/specifications.html
- Intel Core i5-1135G7 (CPU-Monkey): https://www.cpu-monkey.com/en/cpu-intel_core_i5_1135g7
- Reddi, *Introduction to Machine Learning Systems*, Chapters 11, 12 and 18 (prescribed reading).
