# neuro-symbolic-xai-fraud

**When SHAP Becomes a Bottleneck: A Neuro-Symbolic XAI Model for Real-Time Fraud Detection**

Companion code for the article published on Towards Data Science.

A reproducible benchmark showing a 33x latency reduction by embedding
explanations directly into the model's forward pass, evaluated on the
Kaggle Credit Card Fraud Detection dataset.

---

## Results

```
SHAP latency   : 30.0 ms per sample
NS latency     : 0.898 ms per sample
Speedup        : 33x faster
NS consistency : Deterministic (SHAP varies with nsamples)
```

Both models evaluated on the held-out test set at the real-world
0.17% fraud distribution:

| Model           | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|-----------------|-------------------|----------------|------------|---------|
| Baseline NN     | 0.5685            | 0.8469         | 0.6803     | 0.9737  |
| Neuro-Symbolic  | 0.5425            | 0.8469         | 0.6614     | 0.9688  |

Recall is identical. The neuro-symbolic model matches the baseline's
fraud detection rate while producing real-time deterministic explanations.

---

## Example Explanation

Output from `predict_with_explanation()` on test set transaction 840
(confirmed fraud), produced in a single forward pass:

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

No background dataset. No separate explainer. No post-hoc step.

---

## Repository Structure

```
neuro-symbolic-xai-fraud/
│
├── app.py                  # Complete experiment — run this
│
├── data/
│   └── README.md           # Download instructions for creditcard.csv
│
├── outputs/                # 7 plots saved here when app.py runs
│   └── README.md
│
├── notebooks/
│   └── exploration.ipynb   # EDA justifying symbolic rule design
│
├── requirements.txt
├── LICENSE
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

Place it at:
```
data/creditcard.csv
```

The dataset is released under the Open Database License (ODbL).
It is not included in this repository.

---

## Run

```bash
python app.py
```

This will:
1. Load `data/creditcard.csv` and apply SMOTE to the training set
2. Train the baseline neural network for 40 epochs
3. Train the neuro-symbolic detector for 40 epochs
4. Print classification reports and ROC-AUC for both models
5. Print the learned symbolic rule thresholds and weights
6. Run SHAP and NS latency benchmarks on 100 test samples
7. Print a complete rule-level explanation for a confirmed fraud transaction
8. Save all 7 plots to `outputs/`

Expected runtime: approximately 5 to 10 minutes depending on hardware.
No GPU required.

---

## Architecture

The neuro-symbolic model combines a neural backbone with a symbolic
rule layer that runs six differentiable fraud rules in parallel:

```
Input
  |--- Neural Backbone  (learns latent fraud representations)
  |--- Symbolic Rule Layer  (6 differentiable rules with learnable thresholds)
              |
          Fusion Layer  -->  P(fraud)  +  rule_activations
                                              ^
                              Explanation lives here.
                              No separate explainer required.
```

Rules anchored to the features with the strongest fraud signal in
this dataset (V14, V17, V12, V10, V4, Amount):

```
HIGH_AMOUNT   : Amount exceeds threshold (scaled)
LOW_V17       : V17 falls below threshold
LOW_V14       : V14 falls below threshold  (strongest published signal)
LOW_V12       : V12 falls below threshold
HIGH_V10_NEG  : V10 heavily negative
LOW_V4        : V4 falls below threshold
```

Thresholds are initialised with domain priors and learned during
training via gradient descent. The explanation is produced as a
by-product of the forward pass at zero extra cost.

---

## Output Plots

| File | Description |
|------|-------------|
| `plot_1_latency.png` | SHAP vs NS explanation latency per sample |
| `plot_2_shap_importance.png` | SHAP mean absolute feature importance (top 20) |
| `plot_3_ns_rule_firerate.png` | Rule fire-rate across fraud transactions |
| `plot_4_training_curves.png` | Training and validation loss for both models |
| `plot_5_example_transaction.png` | Rule activations for fraud transaction 840 |
| `plot_6_explanation_variance.png` | SHAP variance vs NS determinism |
| `plot_7_comparison_table.png` | Seven-dimension comparison table |

---

## Known Limitations

**V4 weight collapse.** LOW_V4 accumulated 57% of the symbolic weight
during training. An entropy penalty on the softmax output would
distribute weight more evenly across rules.

**HIGH_AMOUNT threshold.** Converged to -0.011 (scaled), effectively
zero. Amount is less discriminative than the V features in this dataset.

**Decision threshold.** Both models evaluated at 0.5. Tuning toward
0.6 or 0.65 would improve precision at some cost to recall.

---

## Related Articles

This is the fifth article in a series on neuro-symbolic fraud detection:

1. [Hybrid Neuro-Symbolic Fraud Detection: Guiding Neural Networks with Domain Rules](https://towardsdatascience.com/hybrid-neuro-symbolic-fraud-detection-guiding-neural-networks-with-domain-rules/)
2. [How a Neural Network Learned Its Own Fraud Rules](https://towardsdatascience.com/how-a-neural-network-learned-its-own-fraud-rules-a-neuro-symbolic-ai-experiment/)
3. [Neuro-Symbolic Fraud Detection: Catching Concept Drift Before F1 Drops (Label-Free)](https://towardsdatascience.com/neuro-symbolic-fraud-detection-catching-concept-drift-before-f1-drops-label-free/)
4. Self-Healing Neural Networks in PyTorch: Fix Model Drift in Real Time Without Retraining (under editorial review)
5. When SHAP Becomes a Bottleneck: A Neuro-Symbolic XAI Model for Real-Time Fraud Detection — this repository

---

## References

- Dal Pozzolo et al. (2014). Learned lessons in credit card fraud detection
  from a practitioner perspective. Expert Systems with Applications, 41(10).
  https://doi.org/10.1016/j.eswa.2014.02.026
- Lundberg and Lee (2017). A unified approach to interpreting model predictions.
  NeurIPS 30. https://arxiv.org/abs/1705.07874
- Chawla et al. (2002). SMOTE: Synthetic minority over-sampling technique.
  JAIR, 16, 321-357. https://arxiv.org/abs/1106.1813
- ULB Machine Learning Group. Credit Card Fraud Detection. Kaggle, 2018.
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

## License

MIT License. See LICENSE for details.

The creditcard.csv dataset is separately licensed under the Open Database
License (ODbL) and is not covered by this repository's license.

---

## Disclosure

This project uses publicly available data and open-source tools only.
No proprietary datasets or confidential information were used.
Results are fully reproducible as described.
Views expressed are those of the author and do not represent any
employer or organisation.
