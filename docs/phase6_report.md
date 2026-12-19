# FedEdge-PR Phase 6 research report

## Main finding

Over 16 Fashion-MNIST attempts, reducing the shared support from 9,098 to 910 coordinates cut mean modeled model-upload traffic from 5.386 MB to 0.539 MB. Mean IID test accuracy fell from 44.84% to 13.86%. The dense control also scored higher under Dirichlet label skew. The short runs do not establish whether the sparse model could catch up with more rounds or under a matched byte budget.

## Experimental record

We ran 66 CPU simulations with 894 attempted rounds, 508 applied updates and 386 aborts. Every run had at least one applied update. The host was an AMD Ryzen 5 5600H on Windows AMD64 with CPython 3.11.16, PyTorch 2.9.1, one PyTorch intra-op thread and the [Windows dependency constraints](../constraints-windows-py311.txt). Source was the working tree based on Git `3d077a8c3d74bbb955ca3ae9bd7435469920d288` with uncommitted project changes. The base commit alone cannot reproduce this version. Preserve the working tree alongside the manifests.

The [README commands](../README.md#phase-6-paired-studies) rerun the studies under fresh names. Local outputs under `runs/` use the names below. Each contains `ablation.csv`, `ablation.json` and individual run folders. The first Fashion study called the same Python ablate function before CLI wiring. The other four ran through the CLI. [Evaluation notes](evaluation.md) describe data sources, checksums, writer splits and statistics.

| Output folder | Study YAML under configs | Runs | Attempts | Aborts |
|---|---|---:|---:|---:|
| phase6-fashion | ablations.yaml | 30 | 480 | 215 |
| phase6-skew | skew_study.yaml | 9 | 144 | 54 |
| phase6-femnist | femnist_study.yaml | 9 | 90 | 39 |
| phase6-cifar10 | cifar10_study.yaml | 9 | 90 | 39 |
| phase6-noise | noise_ablations.yaml | 9 | 90 | 39 |

The comparison unit is the seed, with 42, 43 and 44 shared across arms. Data, initial model, local SGD settings and client failure draws are paired within each study. Each image reference uses fair scheduling, approximately 10% support, feedback coefficient 0.9, residual bound 1 and clipping radius 1. Dense uses full support with the same clipping and fixed invited-cohort denominator. Setting gamma to zero removes residual influence. All image experiments use plain aggregation without noise.

- Fashion-MNIST uses 100 clients, 10 invitations, minimum 8 uploads and 6 recovery responses, 6,000 training and 1,000 validation images, one local epoch and all 10,000 official test images. The skew study changes IID allocation to Dirichlet α = 0.5.
- FEMNIST and CIFAR-10 each use 12 clients, 6 invitations, minimum 5 uploads and 4 recovery responses, 1,200 training and 400 validation images, two local epochs and ten attempts. FEMNIST uses disjoint writer pools with 400 test examples. CIFAR-10 uses IID clients and the official 10,000-image test split.

## Image results

Test accuracy is mean ± sample SD in percent. Δ is the mean ± sample SD of paired differences in percentage points against the reference from the same study. Upload is mean modeled model traffic in decimal MB, including aborted attempts. Each row has three observations and three pairs.

| Dataset and arm | Test % | Δ points | Upload MB | Mean aborts |
|---|---:|---:|---:|---:|
| Fashion IID reference | 13.86 ± 9.92 | — | 0.539 | 6.00 |
| Dense | 44.84 ± 9.74 | +30.98 ± 18.96 | 5.386 | 6.00 |
| Half support | 35.24 ± 0.40 | +21.38 ± 10.30 | 2.693 | 6.00 |
| One percent support | 10.64 ± 9.62 | −3.22 ± 1.93 | 0.054 | 6.00 |
| No feedback | 13.10 ± 9.78 | −0.76 ± 0.77 | 0.539 | 6.00 |
| Cost-only selection | 13.69 ± 6.61 | −0.17 ± 4.69 | 0.531 | 5.33 |
| Uniform selection | 12.67 ± 9.66 | −1.19 ± 0.34 | 0.528 | 9.33 |
| Minimum 9 uploads | 12.87 ± 10.44 | −0.99 ± 0.90 | 0.539 | 9.67 |
| Minimum 8 recovery responses | 12.80 ± 9.90 | −1.05 ± 0.59 | 0.539 | 8.33 |
| Swap early and recovery dropout probabilities | 13.66 ± 10.00 | −0.19 ± 1.26 | 0.490 | 9.00 |
| Fashion skew reference | 15.54 ± 9.06 | — | 0.539 | 6.00 |
| Dense | 48.70 ± 6.69 | +33.15 ± 13.45 | 5.386 | 6.00 |
| No feedback | 15.56 ± 9.10 | +0.01 ± 0.04 | 0.539 | 6.00 |
| FEMNIST reference | 4.92 ± 0.80 | — | 1.085 | 4.33 |
| Dense | 5.25 ± 1.30 | +0.33 ± 1.76 | 10.849 | 4.33 |
| No feedback | 3.67 ± 0.58 | −1.25 ± 1.25 | 1.085 | 4.33 |
| CIFAR-10 reference | 12.88 ± 3.57 | — | 0.571 | 4.33 |
| Dense | 20.30 ± 2.34 | +7.43 ± 2.27 | 5.708 | 4.33 |
| No feedback | 10.77 ± 1.25 | −2.11 ± 2.54 | 0.571 | 4.33 |

On Fashion IID, cost-only admission reduced mean modeled latency from 11.40 to 5.26 seconds and modeled energy from 173.32 to 120.32 J. Distinct inclusion coverage dropped from 62.67% to 31.33%. Tighter upload and recovery requirements each increased average aborts. Swapping dropout probabilities changes which clients upload, so the timing comparison does not hold realized survivor counts fixed.

Only two of 57 image runs reached their validation targets. Both were dense Fashion runs with seed 42. The IID run reached 50% at attempt 13 after 9,250,352 modeled bytes and 146.50 J. The skew run reached 50% at attempt 15 after 10,707,184 bytes and 171.06 J. These totals include both directions and control traffic. The other 55 runs were censored, including every FEMNIST run at a 10% target and every CIFAR-10 run at a 50% target.

## Synthetic noise diagnostic

The simulated threshold oracle with adaptive clipping and four assumed hidden shares averaged 61.67 ± 5.80% public accuracy. With two assumed shares it reached 57.83 ± 3.01%. Fixed clipping reached 61.33 ± 4.16%. These are public synthetic scores. Noise draws are fresh, so repeating a public seed does not reproduce them. Neither the budget nor the hidden-share assumption is validated. These runs cannot establish private utility, encryption overhead or performance at matched privacy.

## Limits and next experiment

Three seeds yield descriptive variability with no significance claim. The small writer sample, seed-dependent writer holdouts and few successful rounds limit generalization. Resource profiles assume fixed per-epoch duration and memory within a device class, even as model and shard size change. The simulator measures host time separately. Physical energy, radio behavior, actual cryptographic overhead and real-device latency remain unmeasured.

Freeze a longer protocol before examining new test results. Increase the writer sample and seed count, compare equal attempt and equal communication budgets, and log censored outcomes at each budget. Calibrate the device profiles with authorized hardware before making deployment claims. A reviewed secure backend and valid finite-precision accounting remain separate prerequisites for private comparisons.
