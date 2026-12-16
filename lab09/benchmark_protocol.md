# Lab 9 benchmark protocol (written BEFORE any measurement)

**Author:** Damilare Oyefara  **Written on:** 2026-12-16 (commit this file before running the experiments; the git history is the proof)

## 1. Question and workload
- **Question:** how fast and how efficient is single-sample inference of my Fashion-MNIST CNN (BigCNN, Lab 7 baseline checkpoint, 997,434 parameters, float32) on this laptop CPU, and how do batch size, thread count and runtime (PyTorch vs ONNX Runtime) change that?
- **Workload:** one forward pass of a 1x1x28x28 float32 input (seeded random tensor, seed 42; latency does not depend on pixel values). Pre-processing and post-processing (argmax) are excluded; only the model call is timed.
- **Models:** `data/lab07/baseline.pt` in PyTorch (eval mode, `torch.inference_mode()`); its ONNX export `data/lab08/baseline.onnx` (opset 17) in ONNX Runtime, `CPUExecutionProvider`.

## 2. Metrics
- **Latency:** p50, p95, p99 (and mean, std, min, max) in ms, per single-sample call, timed with `time.perf_counter()`.
- **Throughput:** images/s = batch size / median batch latency, for batch sizes 1, 2, 4, 8, 16, 32, 64, 128.
- **Scaling:** speedup = latency(1 thread) / latency(n threads) for 1, 2, 4, 8 and max (logical CPUs) threads, compared with ideal linear speedup n.
- **Roofline:** achieved FLOP/s = 2n^3 / t for square float32 matmuls n in {128, 256, 512, 1024, 2048}; achieved bandwidth = 3 x 4 x N / t for an element-wise add; compared with the CPU's published peak FLOP/s and memory bandwidth.
- **Energy/carbon:** CodeCarbon (offline mode, country Poland) for one training run (1 epoch) and one inference run (10,000 single-sample calls).

## 3. Procedure and sample sizes
- **Warm-up:** 10 calls, discarded. **Repetitions:** 100 timed calls per measurement point (fewer for the largest matmuls and for batch-128 runtime comparison; the exact number is in `config.yaml` and in each results CSV). **Seed:** 42 (Python, NumPy, PyTorch).
- A supplementary 1,000-call run is reported next to the 100-call run, because p99 from 100 samples is essentially the second-largest value and therefore noisy.
- **Cold start:** the first 20 calls of a freshly loaded model are timed individually without warm-up; 5 fresh Python processes time their first inference.
- **Run-to-run variation (runtime comparison):** 10 independent trials per runtime, each with its own warm-up; the order of the two runtimes alternates between trials. The statistic per trial is the median latency; variation = standard deviation of the trial medians.
- **Decision rule, fixed in advance:** the difference between runtimes "exceeds run-to-run variation" only if (a) the absolute difference of mean trial medians is larger than 2x the larger trial-to-trial standard deviation AND (b) the 95% bootstrap confidence interval of the difference (10,000 resamples of trials) excludes zero.
- **Fair-comparison rules:** same input, same number of threads in both runtimes, same warm-up and repetitions, both models in eval/inference mode, session/model created once outside the timed region, no other measurements running at the same time.

## 4. Controlled conditions
- Laptop **plugged in** (charger connected), power mode "Best performance".
- Close browsers, chat and mail apps, cloud sync, and anything else not needed. No videos or calls. Do not use the laptop while a script runs.
- Run scripts one at a time, from PyCharm's Run (not the debugger), in the project `.venv`.
- Environment recorded automatically: `results/system_info.json` (CPU, cores, AC power) and `results/versions.txt` (Python and library versions).
- Known uncontrollable factors: thermal throttling and turbo-boost behaviour, Windows background services, antivirus scans. Mitigation: repeated measurements, percentiles and medians instead of single runs; trial order alternation; reporting of variation.

## 5. Reporting
- Report percentiles and variation, not a single number. Show distributions (histogram) and scaling (plots), not only tables.
- Report when something does not behave as expected instead of re-running until it does. Raw samples are saved in `results/`.
- State limitations: one machine, one model, CPU only, laptop conditions, energy numbers are estimates.

## 6. Checklist (map onto the checklist in Reddi §12.4 of your copy of the book)
- [ ] Workload and model version defined
- [ ] Metric and unit defined
- [ ] Warm-up, repetitions and seed fixed
- [ ] Hardware and software versions recorded
- [ ] Controlled conditions listed (power, background load)
- [ ] Decision rule for comparing runtimes fixed before measuring
- [ ] Raw data saved, outliers kept and discussed
- [ ] Limitations stated
