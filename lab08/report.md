# Lab 8 Report: Quantization and Export

**Student:** Damilare Oyefara
**Commit hash:** `<paste output of git rev-parse --short HEAD>`
**Environment:** Python 3.11.8, torch 2.3.1+cpu, onnx 1.16.1, onnxruntime 1.18.0 (full list in `lab08/results/versions.txt`). Windows, Intel/AMD CPU, quantization backend **fbgemm**, 4 threads.

## 1. Goal

Reduce the size and latency of the Lab 7 models (BigCNN baseline, 997,434 parameters; structured-pruned 0.5; distilled student) using post-training quantization and ONNX export, and decide which variant suits Cloud, Edge, Mobile and TinyML deployment.

## 2. Method

- **Manual quantization (Task 1):** symmetric, zero-point 0, `scale = max(abs(W)) / qmax`, with qmax = 127 / 7 / 1 for 8 / 4 / 2 bits. Quantize to integers, dequantize, measure MSE, per-tensor and per-channel (one scale per output channel). Also fake-quantized all weights and measured test accuracy.
- **Dynamic PTQ (Task 2):** `torch.ao.quantization.quantize_dynamic` on Linear layers.
- **Static PTQ (Task 3):** fused conv+ReLU, QuantStub/DeQuantStub, fbgemm qconfig, calibration on 500 random training images, then convert. Also calibrated on 500 Gaussian-noise images and on 500 images of a single class for comparison.
- **ONNX (Task 4):** `torch.onnx.export` (opset 17, dynamic batch axis), `onnx.checker`, ONNX Runtime CPU, tolerance 1e-4 on 256 test images.
- **Variants (Task 5):** nine variants measured in one run. Latency is the median of 100 runs (batch 1) and 20 runs (batch 128) after 5 warm-up runs; size is the saved state_dict size. Test accuracy on the 10,000-image test set.
- Seed 42. Latency was measured on this laptop CPU, not on the target devices. Memory was not measured; file size is the proxy.

## 3. Results

### 3.1 Manual quantization (Task 1)

Example tensor, `fc1.weight` (MSE of the dequantized weights):

| Bits | Per-tensor MSE | Per-channel MSE | Ratio |
|---|---|---|---|
| 8 | 7.889e-7 | 2.210e-7 | 3.6x |
| 4 | 1.896e-4 | 7.161e-5 | 2.6x |
| 2 | relative MSE 0.987 | relative MSE 0.887 | - |

At 8 bits the per-tensor MSE matches the theoretical `scale^2 / 12`. At 2 bits only the levels -1, 0, +1 exist, and 99.9% of `fc1` weights quantize to zero per-tensor (87.4% per-channel). Across layers, the gap between per-tensor and per-channel error was largest for `conv3` and `fc1`. Full table: `results/manual_quant_error.csv`, plot: `results/manual_quant_mse.png`.

Test accuracy with all weights fake-quantized (float32: 0.9254):

| Bits | Per-tensor | Per-channel |
|---|---|---|
| 8 | 0.9255 | 0.9250 |
| 4 | 0.9225 | 0.9250 |
| 2 | 0.1197 | 0.3727 |

### 3.2 Dynamic and static quantization (Tasks 2 and 3)

Accuracy and size (these do not vary between runs):

| Variant | Test acc | Size | vs fp32 |
|---|---|---|---|
| baseline fp32 | 0.9254 | 3899 KB | 1.0x |
| dynamic int8 (only fc1, fc2 quantized) | 0.9252 | 1250 KB | 0.321x |
| static int8 (500 random train images) | 0.9239 | 990 KB | 0.254x |

Latency from the single run used for the variant table (Section 3.4): fp32 1.66 ms, dynamic 1.79 ms (0.93x), static 0.90 ms (1.84x) at batch 1; fp32 104.4 ms, dynamic 91.7 ms, static 26.1 ms at batch 128 (4.0x for static). Separate earlier runs gave static speedups of 1.61x (batch 1) and 3.13x (batch 128), and dynamic speedups of 0.94x and 1.24x, so absolute latencies vary from run to run on this laptop. The ordering is the same in every run: static is clearly faster than dynamic, and dynamic gives little or no speedup.

Calibration experiment (static quantization, `results/calibration_experiment.csv`):

| Calibration data | Test acc |
|---|---|
| 500 random training images | 0.9239 |
| 500 Gaussian-noise images | 0.9235 |
| 500 images of one class | 0.9239 |

The differences are at most 4 test images, which is within noise. Poor calibration data did **not** measurably hurt accuracy for this model.

### 3.3 ONNX export (Task 4)

| Model | Max abs diff vs PyTorch | Within 1e-4 | Argmax agreement | ORT test acc | PyTorch b1 -> ORT b1 | PyTorch b128 -> ORT b128 |
|---|---|---|---|---|---|---|
| baseline | 7.6e-6 | yes | 100% | 0.9254 | 1.78 -> 0.60 ms | 104.5 -> 41.7 ms |
| pruned | 5.7e-6 | yes | 100% | 0.9233 | 1.09 -> 0.22 ms | 47.1 -> 13.1 ms |
| distilled | 7.6e-6 | yes | 100% | 0.9124 | 0.38 -> 0.08 ms | 17.3 -> 2.8 ms |

Extra (not required): ONNX Runtime dynamic int8 of the baseline gives 1250 KB, accuracy 0.925, 0.43 ms at batch 1 but 47.1 ms at batch 128 (slower than ORT fp32 at 41.7 ms).

### 3.4 Variant comparison (Task 5)

| Variant | Test acc | Size (KB) | Size vs baseline | Latency b1 (ms) | Speedup b1 | Latency b128 (ms) |
|---|---|---|---|---|---|---|
| baseline fp32 | 0.9254 | 3899.2 | 1.0x | 1.663 | 1.00x | 104.4 |
| pruned fp32 | 0.9233 | 1864.2 | 0.478x | 0.777 | 2.14x | 42.7 |
| distilled fp32 | 0.9124 | 391.5 | 0.100x | 0.350 | 4.75x | 16.5 |
| baseline + dynamic int8 | 0.9252 | 1250.5 | 0.321x | 1.794 | 0.93x | 91.7 |
| baseline + static int8 | 0.9239 | 990.4 | 0.254x | 0.905 | 1.84x | 26.1 |
| pruned + static int8 | 0.9232 | 479.6 | 0.123x | 0.751 | 2.21x | 16.9 |
| distilled + static int8 | 0.9108 | 106.9 | 0.027x | 0.447 | 3.72x | 7.4 |
| pruned + dynamic int8 | 0.9232 | 538.5 | 0.138x | 1.011 | 1.65x | 36.5 |
| distilled + dynamic int8 | 0.9122 | 115.5 | 0.030x | 0.540 | 3.08x | 15.7 |

Plot: `results/variants_accuracy_latency_size.png`. Full data: `results/variant_table.csv`.

### 3.5 Deployment decision

Feasibility uses the Lab 1 budgets (size and batch-1 latency). Policy: Cloud = highest accuracy; Edge = lowest latency within 1.0 pp of the best accuracy; Mobile and TinyML = smallest size within 1.0 pp of the best accuracy. The 1.0 pp tolerance is my own choice (`decision.tolerance_pp` in `config.yaml`).

| Tier | Budget | Chosen variant | Acc | Size | Latency b1 |
|---|---|---|---|---|---|
| Cloud | 500 MB, 100 ms | baseline fp32 | 0.9254 | 3899 KB | 1.66 ms |
| Edge | 50 MB, 50 ms | pruned + static int8 | 0.9232 | 480 KB | 0.75 ms |
| Mobile | 10 MB, 20 ms | pruned + static int8 | 0.9232 | 480 KB | 0.75 ms |
| TinyML | 100 KB, 10 ms | none fits | closest: distilled + static int8 | 106.9 KB (7% over) | 0.45 ms |

Edge and Mobile get the same pick because both budgets are loose compared to the size of these models. If a 1.5 pp accuracy loss were acceptable, Mobile would instead pick distilled + static int8 (107 KB).

### 3.6 Project milestone (Task 6)

Committed: `project/src/data_pipeline.py`, `project/results/data_manifest.json` (split 55,000 / 5,000 / 10,000; normalization fitted on the train split only; SHA256 of each split), `project/models/baseline.pt`, `project/metrics.json` (test accuracy 0.9254, 997,434 parameters, 3899.2 KB, 1.67 ms at batch 1). The weakest class is Shirt (class 6) at 0.741 accuracy.

## 4. Conclusions

1. **Quantization is nearly free at 8 bits and still cheap at 4 bits, and per-channel scales matter most at low bit widths.** Fake-quantizing all weights to 8 bits left accuracy unchanged (0.9255 vs 0.9254). At 4 bits per-channel kept 0.9250 while per-tensor fell to 0.9225. At 2 bits, with only three levels, accuracy collapsed (0.1197 per-tensor, 0.3727 per-channel). Per-channel MSE was 2.6 to 3.6 times lower on `fc1` because one scale per output channel adapts to each row's range instead of the largest weight in the whole tensor.

2. **Static quantization is the right choice for this conv-heavy CNN; dynamic quantization is not.** Dynamic quantization only converts Linear layers, so just `fc1` and `fc2` became int8. The file shrank to 0.321x, but the FC layers are only about 3% of the compute, so latency barely changed (0.93x at batch 1, 1.24x at batch 128 in an earlier run), as Amdahl's law predicts. Static quantization also converts the convolutions, giving 0.254x size and 1.84x (batch 1) to 4.0x (batch 128) speedup for a 0.15 pp accuracy drop. The calibration experiment did not show that bad calibration data hurts: noise and single-class calibration were within 4 test images of the correct one. The calibration set still matters in principle because it fixes the activation scales, but this robust 8-bit model did not expose that dependence, and I would expect it to show up with lower bit widths or a shifted deployment distribution.

3. **Pruning and quantization compose, and the best deployable variant is pruned + static int8, while TinyML is not reached.** The size reductions multiply (0.478 x 0.254 = 0.121, measured 0.123): 480 KB, 8x smaller than the baseline, 2.2x faster at batch 1, and only 0.22 pp less accurate. That is the pick for Edge and Mobile; Cloud can simply use the fp32 baseline, since it fits easily and is the most accurate. Distillation shrinks the model most but costs about 1.3 pp accuracy, and the best distilled variant (107 KB) still misses the 100 KB TinyML budget by 7%, so no variant satisfies TinyML. ONNX export itself is lossless (max difference 7.6e-6, all outputs within 1e-4, identical predictions), and ONNX Runtime was 2.5x to 6x faster than eager PyTorch at fp32, which is a runtime effect separate from compression.

## 5. Limitations

- Latency was measured on a laptop CPU with 4 threads, and it varies between runs (the same static model measured 1.73 ms and 0.90 ms at batch 1 in two runs). Conclusions rely on ratios within a single run, not on absolute values. Results are not guaranteed to transfer to phone or microcontroller hardware.
- One seed (42), one run per configuration, no confidence intervals. Accuracy differences below about 0.1 pp (10 images) are within noise.
- Memory was not measured; file size is a proxy.
- The 1.0 pp accuracy tolerance in the deployment policy is a judgement call and decides the Mobile pick.
- No variant was measured against the TinyML budget; ideas such as a smaller student, pruning the student or 4-bit weights are untested.
