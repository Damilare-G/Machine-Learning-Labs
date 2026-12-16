# Lab 9 Report: Benchmarking and acceleration concepts

**Student:** Damilare Oyefara
**Commit hash:** `<fill in>`
**Protocol committed before measuring:** `<hash of the commit that added lab09/benchmark_protocol.md>`
**Machine:** `<cpu_model, physical/logical cores, RAM, plugged in: yes>`  |  Python/torch/onnxruntime versions: see `results/versions.txt`

## 1. Protocol (Task 1)
Summary of `benchmark_protocol.md` (workload, metrics, warm-up 10, 100 reps, seed 42, conditions, decision rule).

## 2. Latency percentiles and cold start (Task 2)
<table from results/latency_percentiles.csv; histogram latency_histogram.png; cold_start.png and cold_start.csv>

## 3. Throughput vs batch size (Task 3)
<table + throughput_vs_batch.png; where it stops improving and why>

## 4. Thread scaling (Task 4)
<table + thread_speedup.png; speedup vs ideal; physical vs logical cores>

## 5. Roofline-style experiment (Task 5)
<tables from roofline_classification.csv, roofline.png, bandwidth_sweep.png; published peaks and where they came from; classification of each workload>

## 6. Energy and carbon (Task 6)
<table from energy_carbon.csv; why these are estimates>

## 7. PyTorch vs ONNX Runtime (Task 7)
<table from runtime_comparison.csv; runtime_comparison.png; does the difference exceed run-to-run variation?>

## 8. Conclusions (3)
1.
2.
3.

## 9. Limitations
