# Reliable Prediction Sets for Image Classification under Distribution Shift

**Durga Mahesh Boppani**  
Department of Computer and Information Science and Engineering, University of Florida

## Abstract
Deep neural networks, while accurate, often fail to provide reliable uncertainty estimates, particularly under distribution shift. This project investigates Conformal Prediction (CP) as a rigorous framework for constructing prediction sets with guaranteed coverage. We implement and evaluate four CP methods—Split Conformal Prediction (SCP), Adaptive Prediction Sets (APS), Regularized APS (RAPS), and a novel Hybrid Mondrian-RAPS method—on the CIFAR-10 dataset and its corrupted variant CIFAR-10-C. We formulate the problem of reliable prediction as a constrained optimization problem minimizing set size subject to a coverage validity constraint. Our experiments demonstrate that temperature scaling significantly improves calibration (ECE reduced from 0.049 to 0.006), and our proposed Hybrid method achieves the highest coverage (91.3%) among adaptive methods while maintaining efficient set sizes. Furthermore, we show that while coverage degrades under severe distribution shift, it can be effectively restored using as few as 50 labeled samples from the target distribution.

## 1. Introduction
Deep learning models are increasingly deployed in safety-critical domains such as autonomous driving and medical diagnosis. In these settings, a point prediction (e.g., "this image is a cat") is insufficient; decision-makers require a measure of uncertainty or a set of plausible labels that contains the true label with high probability. While modern neural networks achieve high accuracy, they are often miscalibrated, tending to be overconfident in their predictions. This issue is exacerbated under distribution shift, where the test data distribution differs from the training distribution.

Conformal Prediction (CP) offers a distribution-free, model-agnostic framework to construct prediction sets with finite-sample marginal coverage guarantees. Given a user-specified error rate $\alpha$, CP produces sets $\mathcal{C}(X)$ such that $P(Y \in \mathcal{C}(X)) \ge 1-\alpha$.

In this project, we focus on reliable image classification under distribution shift. We implement standard CP methods (SCP, APS, RAPS) and propose a novel Hybrid Mondrian-RAPS method that combines the benefits of class-conditional coverage with regularization for set size efficiency. We evaluate these methods on CIFAR-10 and the CIFAR-10-C benchmark, analyzing their robustness to corruption and the effectiveness of small-sample re-calibration.

## 2. Problem Statement
We formulate the problem of constructing reliable prediction sets as a probabilistic inference problem subject to an optimization objective.

Let $\{(X_i, Y_i)\}_{i=1}^n$ be a set of exchangeable data points drawn from a distribution $P_{XY}$, where $X_i \in \mathbb{R}^d$ is an input image and $Y_i \in \{1, \dots, K\}$ is the class label. We are given a pre-trained heuristic uncertainty estimator $\hat{f}(x)$, such as a softmax output from a neural network, which estimates $P(Y=y|X=x)$.

The goal is to construct a set-valued function $\mathcal{C}: \mathbb{R}^d \to 2^{\{1, \dots, K\}}$ that satisfies the *marginal coverage guarantee*:
$$P(Y_{n+1} \in \mathcal{C}(X_{n+1})) \ge 1 - \alpha$$
for a target error rate $\alpha \in (0, 1)$.

Among all sets satisfying this constraint, we seek to minimize the expected size of the prediction set (efficiency):
$$\min_{\mathcal{C}} \mathbb{E}[|\mathcal{C}(X)|] \quad \text{s.t.} \quad P(Y \in \mathcal{C}(X)) \ge 1 - \alpha$$

Under distribution shift, the exchangeability assumption is violated. If the test distribution $Q_{XY}$ differs from the calibration distribution $P_{XY}$, the coverage guarantee no longer holds. We investigate the magnitude of this violation and methods to recover coverage using a small set of labeled samples from $Q_{XY}$.

## 3. Algorithms
We utilize a split conformal prediction framework. The available data is split into a training set (used to learn $\hat{f}$) and a calibration set $\{(X_i, Y_i)\}_{i=1}^n$ used to compute non-conformity scores.

### 3.1 Split Conformal Prediction (SCP)
SCP uses a simple non-conformity score $s(x, y) = 1 - \hat{f}(x)_y$, where $\hat{f}(x)_y$ is the softmax probability of the true class. We compute scores $s_i = s(X_i, Y_i)$ for the calibration set and find the $\lceil (n+1)(1-\alpha) \rceil / n$ quantile, denoted $\hat{q}$. The prediction set is:
$$\mathcal{C}(x) = \{y \in \{1, \dots, K\} : 1 - \hat{f}(x)_y \le \hat{q}\}$$

### 3.2 Adaptive Prediction Sets (APS)
SCP with the softmax score produces sets of constant probability mass but does not adapt to the local difficulty of the input. APS sorts the class probabilities $\pi_1(x) \ge \pi_2(x) \ge \dots \ge \pi_K(x)$ and defines the score as the cumulative probability mass required to include the true label.
$$s(x, y) = \sum_{j=1}^k \pi_j(x) \quad \text{where } \pi_k(x) = \hat{f}(x)_y$$
This allows the set size to vary adaptively: hard examples get larger sets, easy examples get smaller sets.

### 3.3 Regularized APS (RAPS)
APS tends to produce large sets when the probability mass is spread out (high entropy). RAPS introduces a regularization term to penalize large sets. The score is modified to:
$$s(x, y) = \sum_{j=1}^k \pi_j(x) + \lambda \max(0, k - k_{reg})$$
where $k$ is the rank of label $y$. This discourages including tail classes that contribute little probability mass but increase set size. We use $\lambda=0.2$ and $k_{reg}=5$.

### 3.4 Proposed Method: Hybrid Mondrian-RAPS
Standard CP guarantees marginal coverage across the entire population. However, this can lead to conditional under-coverage for difficult classes. Mondrian CP guarantees coverage within groups (e.g., classes) by computing a separate quantile $\hat{q}_y$ for each class $y$.

We propose a **Hybrid Mondrian-RAPS** method that combines the efficiency of RAPS with the class-conditional validity of Mondrian CP. We compute RAPS scores $s_i$ for all calibration points, but instead of a single global quantile, we compute class-specific quantiles $\hat{q}_k$ using only calibration examples where $Y_i = k$.
$$\mathcal{C}(x) = \{y : s_{RAPS}(x, y) \le \hat{q}_y\}$$
This ensures that even for "hard" classes, we maintain $1-\alpha$ coverage, while the RAPS scoring function keeps sets small for "easy" classes.

## 4. Experiments

### 4.1 Experimental Setup
We use the CIFAR-10 dataset (50k training, 10k testing images). We train a ResNet-18 model using ImageNet pre-trained weights, fine-tuned for 20 epochs. A subset of the training data is held out for calibration. For distribution shift, we use CIFAR-10-C, which applies 15 types of corruptions (e.g., noise, blur, weather) at 5 severity levels.

### 4.2 Calibration and Temperature Scaling
Before applying CP, we perform temperature scaling to calibrate the model's probabilities. We optimize a scalar $T$ to minimize Negative Log Likelihood (NLL) on the validation set.
**Result:** Temperature scaling reduced the Expected Calibration Error (ECE) from 0.049 to **0.006**, and NLL from 0.423 to 0.372. The optimal temperature was found to be $T \approx 1.27$. This significant improvement in calibration is crucial for the efficiency of downstream CP methods.

### 4.3 Efficiency on CIFAR-10
We evaluated the methods with $\alpha=0.1$ (90% target coverage).

| Method | Coverage | Mean Size |
|:---|:---:|:---:|
| SCP-MSP | 0.8897 | 1.0580 |
| APS | 0.9101 | 1.2367 |
| RAPS | 0.9096 | 1.2317 |
| Hybrid | **0.9131** | 1.2554 |

While SCP produces the smallest sets, it slightly under-covers (88.9%). All adaptive methods (APS, RAPS, Hybrid) achieve the target 90% coverage. Our proposed Hybrid method achieves the highest coverage (91.3%) with a marginal increase in set size, demonstrating the benefit of class-specific thresholds.

### 4.4 Robustness to Distribution Shift
We evaluated the methods on CIFAR-10-C. As expected, coverage degrades as corruption severity increases. For example, under Gaussian Noise:
- Severity 1: Coverage $\approx$ 88%
- Severity 5: Coverage drops to $\approx$ 82%

Frost corruption caused more severe degradation (dropping to $\approx$ 78%), while the model was relatively robust to Pixelate corruption. This confirms that the exchangeability assumption is critical for CP guarantees.

### 4.5 Shifted Re-calibration
To address the coverage drop under shift, we performed re-calibration using a small number ($m$) of labeled samples from the target distribution (Gaussian Noise, Severity 5).
- $m=50$: Coverage restored to **95.4%** (Size 4.10)
- $m=100$: Coverage **91.9%** (Size 3.36)
- $m=500$: Coverage **91.3%** (Size 3.23)

Remarkably, as few as 50 samples are sufficient to restore valid coverage, although larger calibration sets allow for tighter (more efficient) prediction sets.

### 4.6 Mondrian Fairness
We analyzed the per-class coverage of the Mondrian method. The coverage across the 10 classes ranged from 80.2% to 91.4%. While not perfectly uniform, this range is significantly tighter than standard marginal CP, which can sacrifice difficult classes to satisfy the average constraint.

## 5. Conclusion
This work demonstrates that Conformal Prediction is a powerful tool for quantifying uncertainty in image classification. We showed that temperature scaling is a vital pre-processing step, reducing calibration error by nearly an order of magnitude. Our proposed Hybrid Mondrian-RAPS method effectively balances coverage and efficiency. Finally, we highlighted the vulnerability of CP to distribution shift but demonstrated that a small budget of labeled target data can effectively restore reliability. Future work includes developing unsupervised methods for detecting shift severity to adjust prediction sets dynamically without labeled data.
