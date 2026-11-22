| model | DATA: training | MODEL: params (total / nonzero) | MODEL: size dense KB | MODEL: size CSR KB | COMPUTE: MACs executed (dense kernels) | COMPUTE: MACs nonzero (ideal sparse) | COMPUTE: latency b1 ms | COMPUTE: latency b128 ms | ENERGY: mJ per inference (codecarbon est.) | energy status | QUALITY: test acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline BigCNN | 8 epochs x 55000 samples, hard labels | 997,434 / 997,434 | 3899.2 | 7799.0 | 30031776 | 30031776 | 1.0285 | 68.0504 | 10.6971 | ok (loop 6.9s) | 0.9254 |
| Global pruned 90% (masked, dense kernels) | 8+3 epochs, hard labels | 997,434 / 100,084 | 3899.2 | 788.5 | 30031776 | 9394072 | 1.0948 | 72.1003 | 11.0627 | ok (loop 7.1s) | 0.9287 |
| Structured pruned 50% (physically smaller) | 8+3 epochs, hard labels | 476,474 / 476,474 | 1864.2 | 3729.0 | 7791264 | 7791264 | 0.4671 | 29.5412 | 4.8012 | ok (loop 3.1s) | 0.9233 |
| Student, plain | 15 epochs, hard labels | 99,550 / 99,550 | 391.5 | 783.0 | 1110744 | 1110744 | 0.214 | 11.3469 | 1.703 | ok (loop 1.1s) | 0.9158 |
| Student, distilled | 15 epochs, hard + teacher soft labels (needs teacher pass) | 99,550 / 99,550 | 391.5 | 783.0 | 1110744 | 1110744 | 0.208 | 11.631 | 1.9605 | ok (loop 1.3s) | 0.9124 |

## Conclusion

The experiments demonstrate that different compression methods optimize different efficiency pillars.

Global pruning achieved the highest accuracy (92.87%) while removing approximately 90% of the weights, making it the best model-focused compression result. However, because dense kernels still execute multiplications involving zero-valued weights, latency and energy consumption remained close to the baseline.

Structured pruning provided the best compute efficiency. By physically removing channels, it reduced parameter count, MACs, latency, and estimated energy consumption while retaining 92.33% test accuracy. Batch-1 latency improved by roughly 2.2× relative to the baseline.

The student models achieved the smallest model size and lowest latency. The plain student retained 91.58% accuracy using only about 10% of the baseline parameters and approximately one-fifth of the latency. Distillation reduced variability across seeds but did not improve mean accuracy in this experiment.

Overall, the best deployment choice depends on the target constraint:
- Highest accuracy: Global Pruning 90%
- Best compute/latency trade-off: Structured Pruning 50%
- Smallest and fastest deployment model: Student Plain