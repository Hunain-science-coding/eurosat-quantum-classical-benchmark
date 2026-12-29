# EuroSAT 3-Class Quantum vs. Classical Benchmark

A portfolio benchmark comparing classical machine learning baselines (**Logistic Regression**, **RBF-SVM**, **Random Forest**, and a **Matched Neural Network**) against a variational quantum classifier (**Circuit-1 QNN**) on a 3-class subset of **EuroSAT** RGB satellite tiles (`AnnualCrop`, `Forest`, `River`).

## Overview

- **Dataset:** EuroSAT RGB (64×64 tiles, normalized, split 70% train / 15% validation / 15% test; test set = 1,275 tiles)
- **Feature Representation:** Global mean RGB extracted and projected with PCA into `N ∈ {4, 6, 8}` components (scaled to `[-π/2, π/2]` for `Ry(x)` angle encoding)
- **Quantum Model (`Circuit-1`):** Differentiable PyTorch statevector classifier using `Ry(x)` encoding, `L = 2` variational `Ry(θ)` + nearest-neighbor CNOT layers, and `⟨Z⟩` expectations on the first 3 qubits mapped to logits
- **Metrics:** Test Accuracy, Macro-F1, and Expected Calibration Error (**ECE**, 10 bins, lower is better)

## Results Summary

### Test Accuracy

| Model | N = 4 | N = 6 | N = 8 |
| :--- | :---: | :---: | :---: |
| Circuit-1 (QNN) | 0.8416 | 0.8369 | 0.8353 |
| LogReg | 0.8518 | 0.8518 | 0.8518 |
| RBF-SVM | 0.8761 | 0.8761 | 0.8761 |
| Matched-NN | 0.8808 | 0.8839 | 0.8816 |
| Random Forest (RF) | 0.8831 | 0.8847 | 0.8878 |

### Expected Calibration Error (ECE — lower is better)

| Model | N = 4 | N = 6 | N = 8 |
| :--- | :---: | :---: | :---: |
| Random Forest (RF) | 0.0111 | 0.0117 | 0.0188 |
| RBF-SVM | 0.0223 | 0.0223 | 0.0223 |
| Matched-NN | 0.0258 | 0.0140 | 0.0232 |
| LogReg | 0.0535 | 0.0535 | 0.0535 |
| Circuit-1 (QNN) | 0.0553 | 0.0613 | 0.0508 |

## Best Quantum Run (`Circuit-1`, N = 4)

- **Overall Test Accuracy:** 0.8416 (1,275 tiles)
- **Macro-F1:** 0.8299 | **ECE:** 0.0553
- **Per-class breakdown:**
  - `AnnualCrop`: Precision `0.8731`, Recall `0.8867`, F1 `0.8798`
  - `Forest`: Precision `0.8324`, Recall `0.9600`, F1 `0.8916`
  - `River`: Precision `0.8094`, Recall `0.6453`, F1 `0.7181`

## Key Takeaways & Caveats

- **Classical models lead on both accuracy and calibration:** Random Forest achieves the highest accuracy (up to `0.8878` at `N=8`) and lowest ECE at `N=4` and `N=6`.
- **Main error mode is `River` confusion:** Mixed tiles containing adjacent fields, tree lines, roads, or urban edges frequently get misclassified as `Forest` or `AnnualCrop`.
- **PCA dimension caveat:** In this run, `LogReg` and `RBF-SVM` remained flat across `N = 4, 6, 8`, indicating padding/feature-rank saturation from global mean RGB features.

## Repository Structure

```text
eurosat-quantum-classical-benchmark/
├── README.md
├── eurosat_3class_benchmark.ipynb
├── results_eurosat_3class.json
└── assets/   # Optional: saved plots & error-analysis images
