# Reliable Prediction Sets for Image Classification under Distribution Shift

> **CAP6617 Advanced Machine Learning** | University of Florida  
> **Author:** Durga Mahesh Boppani

A comprehensive framework for constructing **conformal prediction sets** with finite-sample coverage guarantees for image classification. This project evaluates and extends state-of-the-art conformal prediction methods on CIFAR-10 and CIFAR-10-C, with a focus on robustness to distribution shift.

---

## Overview

Deep neural networks achieve high accuracy but often produce **poorly calibrated** uncertainty estimates, especially under distribution shift. This project applies **Conformal Prediction (CP)** -- a distribution-free, model-agnostic framework -- to construct prediction sets that are *guaranteed* to contain the true label with high probability.

### Key Contributions

- **Comprehensive Evaluation** of four CP methods (SCP, APS, RAPS, Hybrid Mondrian-RAPS) on CIFAR-10
- **Novel Hybrid Mondrian-RAPS** method combining RAPS efficiency with class-conditional (Mondrian) coverage guarantees
- **Large-scale Robustness Analysis** on CIFAR-10-C (15 corruptions x 5 severity levels = 75 conditions)
- **Practical Solutions** for restoring coverage under shift using temperature scaling, re-calibration with as few as 50 target samples, and test-time augmentation (TTA)

---

## Methods Implemented

| Method | Score Function | Coverage Type | Key Property |
|--------|---------------|---------------|-------------|
| **SCP-MSP** | 1 - softmax(y_true) | Marginal | Simplest baseline |
| **APS** | Cumulative sorted softmax | Marginal | Adapts to local difficulty |
| **RAPS** | APS + regularization penalty | Marginal | Penalizes large set sizes |
| **Hybrid Mondrian-RAPS** | RAPS with per-class quantiles | Class-conditional | Fairness across all classes |

Additional techniques:
- **Temperature Scaling** for post-hoc calibration (reduces ECE by 54%)
- **Test-Time Augmentation (TTA)** for inference-time robustness (+7.4% coverage under shift)
- **Shifted Re-calibration** with limited target domain samples

---

## Results

### CIFAR-10 Baselines (alpha = 0.1)

| Method | Coverage | Mean Set Size |
|--------|----------|---------------|
| SCP-MSP | 89.6% | 0.97 |
| APS | 92.7% | 1.10 |
| RAPS | 92.7% | 1.09 |
| **Hybrid (ours)** | **92.8%** | **1.10** |

### Distribution Shift (CIFAR-10-C)
- Coverage degrades from 90% to ~67% under severe corruption (Gaussian Noise, Severity 5)
- **Re-calibration with 50 labeled samples** restores coverage to 95.2%
- **TTA** improves coverage by +7.4 percentage points without any labeled target data

### Fairness
- Hybrid Mondrian-RAPS achieves per-class coverage between 88.9%-91.8%, preventing any single class from being disproportionately penalized

---

## Project Structure

```
.
├── src/
│   ├── conformal.py         # CP methods: SCP, APS, RAPS, Mondrian, Hybrid, TTA
│   ├── calibration.py       # Temperature scaling and ECE computation
│   ├── model.py             # ResNet architectures (18/50/101) for CIFAR-10
│   ├── dataset.py           # CIFAR-10 and CIFAR-10-C data loaders
│   ├── train.py             # Model training with cosine annealing
│   ├── evaluate.py          # Core evaluation script (E1-E5)
│   ├── evaluate_full.py     # Extended evaluation (E1-E7 + diagnostics)
│   ├── download_data.py     # CIFAR-10-C dataset downloader
│   └── utils.py             # Seeds, device selection, constants
├── notebooks/
│   ├── analysis.ipynb                # Basic result visualization
│   └── analysis_comprehensive.ipynb  # Full analysis with all plots
├── report/
│   ├── final_report.tex     # LaTeX source for the paper
│   ├── final_report.md      # Markdown version
│   └── references.bib       # Bibliography
├── plots/                   # Generated figures (PNG + PDF)
│   ├── plot1_coverage_calibration.*
│   ├── plot2_efficiency.*
│   ├── plot3_distribution_shift.*
│   ├── plot4_mondrian.*
│   ├── plot5_recalibration.*
│   ├── plot_bonus_temp_ablation.*
│   └── table1_cifar10.tex
├── Report.pdf               # Final compiled report
├── requirements.txt         # Python dependencies
├── COLAB_SETUP.md           # Google Colab setup guide
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended) or MPS (Apple Silicon)

### Installation

```bash
# Clone the repository
git clone https://github.com/RedShawn258/CAP6617.git
cd CAP6617

# Install dependencies
pip install -r requirements.txt
```

### Download CIFAR-10-C Dataset

```bash
python src/download_data.py
```

> CIFAR-10 is auto-downloaded during training. CIFAR-10-C (~2.9 GB) is downloaded from Zenodo.

### Train Model

```bash
# Fine-tune pre-trained ResNet-50 (recommended, ~2-3 hours on GPU)
python -m src.train --arch resnet50 --pretrained --epochs 50 --lr 0.1

# Quick demo with ResNet-18 (5 epochs)
python -m src.train --arch resnet18 --epochs 5
```

### Run Evaluation

```bash
# Full evaluation with all experiments (E1-E7)
python src/evaluate_full.py --arch resnet50 --temp_ablation

# Core evaluation (E1-E5)
python -m src.evaluate
```

### Generate Plots

```bash
jupyter notebook notebooks/analysis_comprehensive.ipynb
```

---

## Experiments

| ID | Experiment | Description |
|----|-----------|-------------|
| E1 | CIFAR-10 Baselines | Compare SCP, APS, RAPS, Hybrid at alpha = 0.05, 0.10 |
| E2 | Efficiency Analysis | Coverage-efficiency tradeoff curves |
| E2b | Temperature Ablation | Impact of temperature scaling on set size (86% reduction) |
| E3 | Distribution Shift | All 15 CIFAR-10-C corruptions x 5 severity levels |
| E4 | Re-calibration | Restore coverage with m = {50, 100, 500} target samples |
| E5 | Mondrian CP | Per-class coverage fairness analysis |
| E6 | TTA Robustness | Test-time augmentation under severe shift |
| E7 | Diagnostics | Conditional coverage by confidence, correctness, and class |

---

## Sample Plots

<p align="center">
  <img src="plots/plot1_coverage_calibration.png" width="45%" alt="Coverage Calibration" />
  <img src="plots/plot2_efficiency.png" width="45%" alt="Efficiency Tradeoff" />
</p>
<p align="center">
  <img src="plots/plot3_distribution_shift.png" width="45%" alt="Distribution Shift" />
  <img src="plots/plot4_mondrian.png" width="45%" alt="Mondrian CP" />
</p>

---

## Google Colab

For running on Colab with free GPU access, see the [Colab Setup Guide](COLAB_SETUP.md).

---

## Citation

```bibtex
@misc{boppani2025conformal,
  title   = {Reliable Prediction Sets for Image Classification under Distribution Shift},
  author  = {Boppani, Durga Mahesh},
  year    = {2025},
  school  = {University of Florida},
  note    = {CAP6617 Advanced Machine Learning Course Project}
}
```

## References

- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Angelopoulos, A. N. & Bates, S. (2021). A Gentle Introduction to Conformal Prediction. *arXiv:2107.07511*.
- Angelopoulos, A., Bates, S., Malik, J., & Jordan, M. I. (2021). Uncertainty Sets for Image Classifiers Using Conformal Prediction. *ICLR 2021*.
- Romano, Y., Sesia, M., & Candes, E. (2020). Classification with Valid Prediction Sets. *NeurIPS 2020*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*.
- Hendrycks, D. & Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions. *arXiv:1903.12261*.

---

## License

This project was developed as part of the CAP6617 Advanced Machine Learning course at the University of Florida.
