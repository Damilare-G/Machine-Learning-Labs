# Lab 7: Compression: pruning and distillation

## 1. Goal
The goal of this lab was to compress an oversized Fashion-MNIST CNN using pruning and knowledge distillation while studying the trade-offs between model accuracy, storage requirements, computational cost, and latency. A key objective was to distinguish storage savings from actual hardware speedups and determine which compression methods provide practical deployment benefits.

## 2. Method
- Data: Fashion-MNIST, 55k train / 5k validation (seeded split of the official train set) / official 10k test; same normalisation as earlier labs; seed 42; Python/library versions recorded in `results/versions.txt`.
- Baseline (Task 1): oversized CNN with 997,434 parameters, Adam (lr = 1e-3), 8 epochs, batch size 128.
- Pruning (Task 2): magnitude pruning from the dense baseline at sparsities 0, 0.25, 0.50, 0.75, 0.90 and 0.95.
  - Global pruning: all weights ranked together.
  - Layer-wise pruning: same sparsity fraction applied independently within each layer.
  - Structured pruning: removes entire convolutional filters using L2 norm ranking at 10%, 25% and 50% removal.
  - Each pruned model was fine-tuned for 3 epochs with masks fixed and re-applied after every optimizer step.
- Latency/size (Task 3):
  - Batch size 1 latency = median of 100 runs after warm-up.
  - Batch size 128 latency = median of 20 runs after warm-up.
  - Dense and sparse CSR storage measured both with and without gzip compression.
  - Dense BLAS and sparse CSR microbenchmarks were performed on the dominant FC1 layer.
- Distillation (Task 4):
  - Teacher = baseline CNN (~1M parameters).
  - Student = compact CNN with 99,550 parameters.
  - Distillation loss:
    - α × CE(student, labels)
    - + (1-α) × T² × KL(teacher || student)
  - Temperature T = 4.
  - α = 0.5.
  - Student trained with and without teacher guidance using identical initialization.
  - 15 epochs, 3 random seeds.
- Energy (Task 5):
  - CodeCarbon offline estimate based on 100 batches of size 128.
  - Results should be interpreted as estimates rather than physical power measurements.
- Machine / CPU threads / PyTorch build:
  - Python 3.11
  - PyTorch 2.3.1
  - Windows 10
  - CPU execution
  - 4 threads

## 3. Results

### Baseline (`results/baseline.csv`)
- Test accuracy: **92.54%**
- Parameters: **997,434**
- Nonzero parameters: **997,434**
- Dense size: **3899.2 KB**
- Dense gzip size: **3620.9 KB**
- Batch-1 latency: **3.281 ms**
- Batch-128 latency: **173.32 ms**
- MACs: **30.03M**

The baseline achieved strong performance while meeting the approximately 1M parameter target specified in the lab manual.

### Sparsity curves (`results/pruning_results.csv`, `results/pruning_curves.png`)

#### Global pruning (after 3-epoch fine-tuning)

| Sparsity | Test Accuracy |
|-----------|-----------:|
| 0% | 92.63% |
| 25% | 92.53% |
| 50% | 92.87% |
| 75% | 93.12% |
| 90% | 92.87% |
| 95% | 92.73% |

Global pruning remained remarkably robust. Accuracy stayed near or above the dense baseline even at 90–95% sparsity.

#### Layer-wise pruning (after fine-tuning)

| Sparsity | Test Accuracy |
|-----------|-----------:|
| 25% | 92.74% |
| 50% | 92.68% |
| 75% | 93.01% |
| 90% | 91.34% |
| 95% | 87.80% |

Layer-wise pruning degraded much more rapidly at high sparsity levels because all layers were forced to lose the same proportion of parameters regardless of their importance.

#### Structured pruning (after fine-tuning)

| Filters Removed | Test Accuracy |
|-----------|-----------:|
| 10% | 92.60% |
| 25% | 92.43% |
| 50% | 92.33% |

Structured pruning maintained strong accuracy despite physically removing large portions of the model.

#### Observations
Immediately after pruning, layer-wise pruning deteriorated much faster than global pruning. Fine-tuning recovered a substantial amount of accuracy for all pruning methods. Global pruning proved most resilient at extreme sparsity levels because sparsity could be allocated unevenly across layers.

### Latency and size (`results/latency_size.csv`, `results/fc1_kernel_benchmark.csv`)

| Model | Params nonzero | Dense KB | CSR KB | Latency b1 (ms) | Latency b128 (ms) | Speedup b1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 997,434 | 3899.2 | 7799.0 | 1.0285 | 67.26 | 1.00× |
| Global 90% | 100,084 | ~3899 | Much smaller | ~1.0 | Similar | ~1.0× |
| Global 95% | 50,231 | ~3899 | Much smaller | ~1.0 | 74.8 | ~1.0× |
| Structured 50% | 476,474 | Reduced | Reduced | 0.4671 | 29.97 | 2.20× |

#### Interpretation
Masked unstructured models still execute the same dense CPU kernels. Although 90–95% of the weights were zero, the computation graph and dense matrix multiplications remained unchanged, so latency barely improved.

CSR storage became advantageous only at high sparsity because index overhead is significant at lower sparsity levels.

Structured pruning physically removed channels and filters, reducing both parameter count and actual computation. This produced meaningful speedups of roughly 2.2× while maintaining high accuracy.

The FC1 microbenchmark further showed that sparse kernels can outperform dense kernels at very high sparsity on large layers, but standard dense Conv2d and Linear kernels do not automatically exploit unstructured sparsity.

### Distillation (`results/distillation_runs.csv`, `results/distillation_summary.csv`, `results/distillation_curves.png`)

| Model | Params | Test acc (mean ± std, 3 seeds) | Size KB | Latency b1 (ms) |
|---|---:|---|---:|---:|
| Teacher | 997,434 | 92.54% | 3899.2 | 3.281 |
| Student plain | 99,550 | 91.58% ± 0.0049 | ~390 | 0.214 |
| Student distilled | 99,550 | 91.24% ± 0.0003 | ~390 | 0.214 |

The distilled student showed lower variance across random seeds, but the average accuracy was slightly lower than the plain student.

The difference between the two students was approximately 0.34 percentage points, which is comparable to normal training variation and therefore does not provide strong evidence that distillation improved final accuracy in this experiment.

The distillation learning curves show that the distilled student learned more smoothly and approached the teacher's accuracy quickly, but ultimately did not surpass the independently trained student.

### Efficiency pillars table (`results/summary_table.md`)

#### Data
- Fashion-MNIST remained unchanged across all experiments.
- No dataset compression was applied.

#### Model
- Baseline: 997k parameters.
- Global 90%: ~100k active parameters.
- Structured 50%: ~476k parameters.
- Student models: ~100k parameters.

#### Compute
- Structured pruning reduced MACs and delivered hardware speedups.
- Global pruning dramatically reduced active weights but did not substantially reduce latency.

#### Energy
- CodeCarbon estimates followed compute requirements.
- Structured pruning and student models achieved the lowest estimated energy use.
- Results are estimates rather than direct power measurements.

## 4. Three conclusions

1. Global magnitude pruning was surprisingly effective, preserving or even slightly improving accuracy while removing up to 90–95% of the network weights after fine-tuning.

2. Unstructured sparsity reduces storage requirements but does not automatically reduce latency because dense kernels still process zero-valued weights; structured pruning is required to obtain meaningful hardware speedups.

3. The compact student model achieved performance close to the 1M-parameter teacher while using roughly one tenth of the parameters and much lower latency, making it the most attractive option for resource-constrained deployment.