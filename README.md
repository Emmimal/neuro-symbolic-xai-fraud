# neuro-symbolic-xai-fraud
Reproducible benchmark comparing SHAP (post-hoc) vs neuro-symbolic (inline) explanation latency for real-time fraud detection. 33x faster. Deterministic. Zero extra inference cost. Kaggle creditcard dataset.
# neuro-symbolic-xai-fraud

**When SHAP Becomes a Bottleneck: A Neuro-Symbolic XAI Model for Real-Time Fraud Detection**

A reproducible benchmark showing a 33x latency reduction by integrating explanations directly into the model architecture, evaluated on the Kaggle Credit Card Fraud Detection dataset.

Companion code for the article published on Towards Data Science.

---

## The Problem

SHAP's KernelExplainer takes 30.0 ms per sample to explain a fraud prediction. For a payment pipeline processing thousands of transactions per second, that is not a real-time system.

This repository implements a neuro-symbolic model that produces a human-readable, deterministic explanation in 0.898 ms — as a by-product of the forward pass itself, with zero additional computation.

```
SHAP latency   : 30.0 ms per sample
NS latency     : 0.898 ms per sample
Speedup        : 33x faster
Consistency    : Deterministic (SHAP varies with nsamples)
```

---

## Results

Both models evaluated on the Kaggle creditcard dataset test set (real-world 0.17% fraud distribution):

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|---|---|---|---|---|
| Baseline NN | 0.5685 | 0.8469 | 0.6803 | 0.9737 |
| Neuro-Symbolic | 0.5425 | 0.8469 | 0.6614 | 0.9688 |

Recall is identical. The neuro-symbolic model matches the baseline's fraud detection rate while producing real-time, deterministic explanations.

---

## Example Explanation

Output from `predict_with_explanation()` on test set transaction 840 (confirmed fraud):

```
Prediction  : FRAUD
Confidence  : 100.0%

Rules fired (4) -- produced INSIDE the forward pass:

Rule                      Value   Op     Threshold    Weight
------------------------------------------------------------
LOW_V17                  -0.553    <        -0.135     0.081
LOW_V14                  -0.582    <        -0.440     0.071
LOW_V12                  -0.350    <        -0.300     0.078
HIGH_V10_NEG             -0.446    <        -0.320     0.078
```

This output is not reconstructed after the prediction. It is produced at the same moment as the prediction, as part of the same computation.

---

## Repository Structure

```
neuro-symbolic-xai-fraud/
│
├── data/
│   └── creditcard.csv          # Not included — download from Kaggle (see below)
│
├── src/
│   ├── config.py               # All hyperparameters and paths
│   ├── data.py                 # Dataset loading and SMOTE preprocessing
│   ├── training.py             # Generic training loop
│   ├── benchmark.py            # SHAP and NS latency benchmarks
│   ├── plots.py                # Seven individual plot functions
│   ├── train_and_evaluate.py   # Main entry point
│   └── models/
│       ├── __init__.py
│       ├── baseline.py         # Standard MLP (FraudNN)
│       └── neuro_symbolic.py   # NeuroSymbolicFraudDetector + SymbolicRuleLayer
│
├── outputs/                    # Generated plots saved here at runtime
│
├── notebooks/
│   └── exploration.ipynb       # Dataset EDA and feature analysis
│
├── tests/
│   └── test_models.py          # Shape and output sanity checks
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Emmimal/neuro-symbolic-xai-fraud.git
cd neuro-symbolic-xai-fraud
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file at:
```
data/creditcard.csv
```

The dataset is released under the Open Database License (ODbL).
It is not included in this repository.

---

## Running the Experiment

```bash
python src/train_and_evaluate.py
```

This will:
1. Load and preprocess the dataset (SMOTE on training set only)
2. Train the baseline neural network for 40 epochs
3. Train the neuro-symbolic detector for 40 epochs
4. Print classification reports and ROC-AUC for both models
5. Print the learned symbolic rule thresholds and weights
6. Run the SHAP and NS latency benchmarks on 100 test samples
7. Print a complete rule-level explanation for a confirmed fraud transaction
8. Save all 7 plots to `outputs/`

### Optional configuration

Edit `src/config.py` or set environment variables before running:

```bash
EPOCHS=60 BENCH_N=200 python src/train_and_evaluate.py
```

---

## Architecture

The neuro-symbolic model has three components:

**Neural Backbone** — learns latent fraud representations from all 29 features using a compact MLP with batch normalisation and dropout.

**Symbolic Rule Layer** — evaluates six differentiable rules in parallel. Each rule fires a soft 0-to-1 activation via sigmoid. Thresholds are initialised with domain priors and updated during training via gradient descent.

```
Rules and initial thresholds:
    HIGH_AMOUNT   : Amount > 1.50 (scaled)
    LOW_V17       : V17 < -1.00
    LOW_V14       : V14 < -2.00   (strongest signal per published EDA)
    LOW_V12       : V12 < -1.50
    HIGH_V10_NEG  : V10 < -2.00
    LOW_V4        : V4 < 0.00
```

**Fusion Layer** — combines the 32-dimensional backbone output with the single symbolic score into a final fraud probability.

The explanation is a by-product of the forward pass. `predict_with_explanation()` returns the prediction, confidence, which rules fired, observed values, learned thresholds, and per-rule weights in a single call at zero extra cost.

---

## Output Plots

| File | Description |
|---|---|
| `plot_1_latency.png` | SHAP vs NS explanation latency per sample |
| `plot_2_shap_importance.png` | SHAP mean absolute feature importance (top 20) |
| `plot_3_ns_rule_firerate.png` | Rule fire-rate across fraud transactions |
| `plot_4_training_curves.png` | Training and validation loss for both models |
| `plot_5_example_transaction.png` | Rule activations for confirmed fraud transaction 840 |
| `plot_6_explanation_variance.png` | SHAP variance vs NS determinism (top 10 features) |
| `plot_7_comparison_table.png` | Seven-dimension comparison table |

---

## Known Limitations

**V4 weight collapse.** The softmax over rule_weights failed to prevent LOW_V4 from accumulating 57% of the symbolic weight during training. An entropy penalty on the softmax output would address this in future work.

**HIGH_AMOUNT threshold.** The learned threshold converged to -0.011 (scaled), effectively zero. Amount is less discriminative than the V features in this dataset. A bounded initialisation or a learned rule gate would handle this more cleanly.

**Decision threshold.** Both models were evaluated at 0.5. Tuning toward 0.6-0.65 would improve precision on the neuro-symbolic model at some cost to recall.

---

## Related Articles

This is the fifth article in a series on neuro-symbolic approaches to fraud detection:

1. [Hybrid Neuro-Symbolic Fraud Detection: Guiding Neural Networks with Domain Rules](https://towardsdatascience.com/hybrid-neuro-symbolic-fraud-detection-guiding-neural-networks-with-domain-rules/)
2. [How a Neural Network Learned Its Own Fraud Rules](https://towardsdatascience.com/how-a-neural-network-learned-its-own-fraud-rules-a-neuro-symbolic-ai-experiment/)
3. [Neuro-Symbolic Fraud Detection: Catching Concept Drift Before F1 Drops (Label-Free)](https://towardsdatascience.com/neuro-symbolic-fraud-detection-catching-concept-drift-before-f1-drops-label-free/)
4. Self-Healing Neural Networks in PyTorch: Fix Model Drift in Real Time Without Retraining (under editorial review)
5. When SHAP Becomes a Bottleneck: A Neuro-Symbolic XAI Model for Real-Time Fraud Detection — this repository

---

## References

- Dal Pozzolo et al. (2014). Learned lessons in credit card fraud detection from a practitioner perspective. *Expert Systems with Applications*, 41(10), 4915-4928.
- Lundberg & Lee (2017). A unified approach to interpreting model predictions. *NeurIPS 30*. https://arxiv.org/abs/1705.07874
- Chawla et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321-357.
- ULB Machine Learning Group. Credit Card Fraud Detection. Kaggle, 2018. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

## License

MIT License. See LICENSE for details.

The creditcard.csv dataset is separately licensed under the Open Database License (ODbL) by its original authors and is not covered by this repository's license.

---

## Disclosure

This project uses publicly available data and open-source tools. No proprietary datasets or confidential information were used. Results are fully reproducible as described. Views expressed are those of the author and do not represent any employer or organisation.
