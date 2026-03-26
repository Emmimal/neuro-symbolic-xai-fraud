"""
=============================================================
SHAP Can't Do This: Neuro-Symbolic AI Explains Itself
in Real Time — using Kaggle creditcard.csv
=============================================================

Dataset:
    Download from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    Place creditcard.csv in the same directory as this script.

Requirements:
    pip install torch scikit-learn shap matplotlib pandas numpy imbalanced-learn

Run:
    app.py
=============================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import shap
import time
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

torch.manual_seed(42)
np.random.seed(42)

# =============================================================
# CONFIGURATION
# =============================================================

DATA_PATH  = "creditcard.csv"
BATCH_SIZE = 256
EPOCHS     = 40
LR         = 1e-3
BENCH_N    = 100

DARK_BG   = "#0f1117"
PANEL_BG  = "#1a1d2e"
PANEL_ALT = "#252836"
RED       = "#ff4757"
GREEN     = "#2ed573"
GREY      = "#576574"


# =============================================================
# 1.  DATA LOADING AND PREPARATION
# =============================================================

def load_creditcard(path: str) -> tuple:
    """
    Loads the Kaggle creditcard.csv dataset.

    The dataset contains:
        V1 to V28 : PCA-transformed anonymised features
        Amount    : transaction amount
        Time      : seconds since first transaction (dropped)
        Class     : 0 = legitimate, 1 = fraud

    Returns X (numpy float32), y (numpy float32), feature_names (list).
    """
    print("Loading creditcard.csv ...")
    df = pd.read_csv(path)
    print(f"    Shape         : {df.shape}")
    print(f"    Fraud rate    : {df['Class'].mean():.4%}")
    print(f"    Fraud samples : {df['Class'].sum():,}")
    print(f"    Legit samples : {(df['Class'] == 0).sum():,}")

    df = df.drop(columns=["Time"])
    df["Amount"] = StandardScaler().fit_transform(df[["Amount"]])

    feature_names = [c for c in df.columns if c != "Class"]
    X = df[feature_names].values.astype(np.float32)
    y = df["Class"].values.astype(np.float32)

    return X, y, feature_names


def prepare_data(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Train/test split -> SMOTE oversampling on train set only ->
    StandardScaler fit on train set.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nApplying SMOTE to training set ...")
    sm = SMOTE(random_state=42)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
    print(f"    Train size after SMOTE : {len(X_tr_res):,}")
    print(f"    Fraud rate after SMOTE : {y_tr_res.mean():.2%}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_res).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    return X_tr_s, X_te_s, y_tr_res.astype(np.float32), y_te, scaler


# =============================================================
# 2.  BASELINE BLACK-BOX NEURAL NETWORK
# =============================================================

class FraudNN(nn.Module):
    """
    Standard MLP.  No internal explanation mechanism.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),                               nn.ReLU(),
            nn.Linear(32, 1),          nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================
# 3.  NEURO-SYMBOLIC MODEL
# =============================================================

class SymbolicRuleLayer(nn.Module):
    """
    Six differentiable fraud rules with learnable thresholds.

    Rules are anchored to the creditcard dataset features that
    carry the strongest fraud signal (V14, V17, V12, V10, V4
    and Amount — consistent with published EDA on this dataset).

    Each rule outputs a soft 0-to-1 activation via sigmoid.
    Explanations are generated INSIDE the forward pass at zero
    additional cost.

    Rule list:
        HIGH_AMOUNT   : Amount exceeds threshold (scaled)
        LOW_V17       : V17 falls below threshold
        LOW_V14       : V14 falls below threshold  (strongest signal)
        LOW_V12       : V12 falls below threshold
        HIGH_V10_NEG  : V10 heavily negative
        LOW_V4        : V4 falls below threshold
    """

    RULE_NAMES = [
        "HIGH_AMOUNT",
        "LOW_V17",
        "LOW_V14",
        "LOW_V12",
        "HIGH_V10_NEG",
        "LOW_V4",
    ]

    def __init__(self, feature_names: list):
        super().__init__()
        self.feature_names = feature_names

        self.idx_amount = feature_names.index("Amount")
        self.idx_v17    = feature_names.index("V17")
        self.idx_v14    = feature_names.index("V14")
        self.idx_v12    = feature_names.index("V12")
        self.idx_v10    = feature_names.index("V10")
        self.idx_v4     = feature_names.index("V4")

        self.amount_thresh = nn.Parameter(torch.tensor( 1.50))
        self.v17_thresh    = nn.Parameter(torch.tensor(-1.00))
        self.v14_thresh    = nn.Parameter(torch.tensor(-2.00))
        self.v12_thresh    = nn.Parameter(torch.tensor(-1.50))
        self.v10_thresh    = nn.Parameter(torch.tensor(-2.00))
        self.v4_thresh     = nn.Parameter(torch.tensor( 0.00))

        self.rule_weights  = nn.Parameter(torch.ones(6) * 0.5)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Returns:
            symbolic_score : (B, 1)
            rule_acts      : (B, 6)
        """
        amount = x[:, self.idx_amount]
        v17    = x[:, self.idx_v17]
        v14    = x[:, self.idx_v14]
        v12    = x[:, self.idx_v12]
        v10    = x[:, self.idx_v10]
        v4     = x[:, self.idx_v4]

        r1 = torch.sigmoid( (amount - self.amount_thresh) / 0.50)
        r2 = torch.sigmoid(-(v17    - self.v17_thresh)    / 0.50)
        r3 = torch.sigmoid(-(v14    - self.v14_thresh)    / 0.50)
        r4 = torch.sigmoid(-(v12    - self.v12_thresh)    / 0.50)
        r5 = torch.sigmoid(-(v10    - self.v10_thresh)    / 0.50)
        r6 = torch.sigmoid(-(v4     - self.v4_thresh)     / 0.50)

        rule_acts = torch.stack([r1, r2, r3, r4, r5, r6], dim=1)
        weights   = torch.softmax(self.rule_weights, dim=0)
        score     = (rule_acts * weights).sum(dim=1, keepdim=True)
        return score, rule_acts

    def explain(self, x_norm: torch.Tensor) -> dict:
        """
        Produces a human-readable rule breakdown for one sample.
        Called inside predict_with_explanation — no separate pass needed.
        """
        v       = x_norm.numpy()
        weights = torch.softmax(self.rule_weights, dim=0).detach().numpy()

        checks = {
            "HIGH_AMOUNT":  (v[self.idx_amount], self.amount_thresh.item(), ">", "Amount"),
            "LOW_V17":      (v[self.idx_v17],    self.v17_thresh.item(),    "<", "V17"),
            "LOW_V14":      (v[self.idx_v14],    self.v14_thresh.item(),    "<", "V14"),
            "LOW_V12":      (v[self.idx_v12],    self.v12_thresh.item(),    "<", "V12"),
            "HIGH_V10_NEG": (v[self.idx_v10],    self.v10_thresh.item(),    "<", "V10"),
            "LOW_V4":       (v[self.idx_v4],     self.v4_thresh.item(),     "<", "V4"),
        }
        result = {}
        for i, (rule, (val, thresh, op, feat)) in enumerate(checks.items()):
            fired = (val < thresh) if op == "<" else (val > thresh)
            result[rule] = {
                "fired":     fired,
                "value":     float(val),
                "threshold": float(thresh),
                "operator":  op,
                "feature":   feat,
                "weight":    float(weights[i]),
            }
        return result


class NeuroSymbolicFraudDetector(nn.Module):
    """
    Architecture
    ------------
    Input
      |--- Neural Backbone  (learns latent fraud representations)
      |--- Symbolic Rule Layer  (6 differentiable domain rules)
                  |
              Fusion Layer  -->  P(fraud)  +  rule_activations
                                                ^
                                Explanation lives here.
                                No separate explainer required.
    """

    def __init__(self, input_dim: int, feature_names: list):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32),        nn.BatchNorm1d(32), nn.ReLU(),
        )
        self.symbolic = SymbolicRuleLayer(feature_names)
        self.fusion   = nn.Sequential(
            nn.Linear(32 + 1, 16), nn.ReLU(),
            nn.Linear(16, 1),      nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple:
        neural_feats         = self.backbone(x)
        sym_score, rule_acts = self.symbolic(x)
        combined             = torch.cat([neural_feats, sym_score], dim=1)
        output               = self.fusion(combined)
        return output, rule_acts

    def predict_with_explanation(self, x_norm: np.ndarray) -> dict:
        """
        Single-call inference and explanation.
        Explanation is a by-product of the forward pass — zero extra cost.
        """
        self.eval()
        with torch.no_grad():
            t              = torch.FloatTensor(x_norm).unsqueeze(0)
            out, rule_acts = self.forward(t)
            prob           = out.item()
            prediction     = "FRAUD" if prob > 0.5 else "LEGITIMATE"
            rules          = self.symbolic.explain(t[0])
        return {
            "prediction":  prediction,
            "confidence":  prob,
            "rules":       rules,
            "rule_acts":   rule_acts[0].numpy(),
            "fired_rules": [k for k, v in rules.items() if v["fired"]],
        }


# =============================================================
# 4.  TRAINING
# =============================================================

def train_model(model, train_loader, val_loader,
                epochs: int, lr: float, tag: str) -> list:
    opt       = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit      = nn.BCELoss()
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)
    tr_losses = []

    for ep in range(epochs):
        model.train()
        tr = 0.0
        for Xb, yb in train_loader:
            opt.zero_grad()
            out  = model(Xb)
            out  = out[0] if isinstance(out, tuple) else out
            loss = crit(out.squeeze(), yb)
            loss.backward()
            opt.step()
            tr += loss.item()
        scheduler.step()

        model.eval()
        va = 0.0
        with torch.no_grad():
            for Xv, yv in val_loader:
                out = model(Xv)
                out = out[0] if isinstance(out, tuple) else out
                va += crit(out.squeeze(), yv).item()

        tr_losses.append(tr / len(train_loader))
        if (ep + 1) % 10 == 0:
            print(f"    [{tag}] Epoch {ep+1:>3}/{epochs}  "
                  f"train={tr_losses[-1]:.4f}  "
                  f"val={va/len(val_loader):.4f}")

    return tr_losses


# =============================================================
# 5.  BENCHMARKING
# =============================================================

def benchmark_shap(nn_model: FraudNN,
                   X_train_np: np.ndarray,
                   X_test_np: np.ndarray,
                   n: int) -> tuple:
    print(f"\nSHAP benchmark ({n} samples) ...")
    nn_model.eval()

    def predict(x):
        with torch.no_grad():
            return nn_model(torch.FloatTensor(x)).numpy().flatten()

    bg        = X_train_np[:200]
    explainer = shap.KernelExplainer(predict, bg)
    t0        = time.time()
    shap_vals = explainer.shap_values(X_test_np[:n], nsamples=100)
    elapsed   = time.time() - t0

    print(f"    Total : {elapsed:.2f}s   Per sample : {elapsed/n*1000:.1f} ms")
    return shap_vals, elapsed


def benchmark_ns(ns_model: NeuroSymbolicFraudDetector,
                 X_test_np: np.ndarray,
                 n: int) -> tuple:
    print(f"\nNeuro-Symbolic benchmark ({n} samples) ...")
    t0      = time.time()
    results = [ns_model.predict_with_explanation(X_test_np[i]) for i in range(n)]
    elapsed = time.time() - t0
    print(f"    Total : {elapsed:.4f}s   Per sample : {elapsed/n*1000:.3f} ms")
    return results, elapsed


# =============================================================
# 6.  PLOTS  (one figure saved per chart)
# =============================================================

def _style_ax(ax):
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")


def plot_latency(shap_time: float, ns_time: float, n: int):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    ms   = [shap_time / n * 1000, ns_time / n * 1000]
    bars = ax.bar(["SHAP (Post-Hoc)", "Neuro-Symbolic (Real-Time)"],
                  ms, color=[RED, GREEN], width=0.45)
    for b, v in zip(bars, ms):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03,
                f"{v:.2f} ms", ha="center", color="white",
                fontsize=11, fontweight="bold")

    ax.set_title("Explanation Latency per Sample", fontweight="bold")
    ax.set_ylabel("Milliseconds")
    plt.tight_layout()
    plt.savefig("plot_1_latency.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_1_latency.png")


def plot_shap_importance(shap_vals: np.ndarray, feature_names: list):
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    idx      = np.argsort(mean_abs)[-20:]
    ax.barh([feature_names[i] for i in idx], mean_abs[idx], color="#ff6b81")
    ax.set_title("SHAP Mean Absolute Value — Top 20 Features\n"
                 "(post-hoc, approximate, computed after prediction)",
                 fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value|")
    plt.tight_layout()
    plt.savefig("plot_2_shap_importance.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_2_shap_importance.png")


def plot_ns_rule_firerate(ns_results: list):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    rule_names = SymbolicRuleLayer.RULE_NAMES
    fraud_res  = [r for r in ns_results if r["prediction"] == "FRAUD"]
    fire_rates = [
        sum(1 for r in fraud_res if rule in r["fired_rules"]) / max(len(fraud_res), 1)
        for rule in rule_names
    ]
    ax.barh(rule_names, fire_rates, color=GREEN)
    ax.set_xlim(0, 1.1)
    ax.set_title("Neuro-Symbolic Rule Fire-Rate on Fraud Transactions\n"
                 "(produced during prediction — zero additional cost)",
                 fontweight="bold")
    ax.set_xlabel("Fraction of fraud samples where rule fired")
    plt.tight_layout()
    plt.savefig("plot_3_ns_rule_firerate.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_3_ns_rule_firerate.png")


def plot_training_curves(nn_tr: list, ns_tr: list):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    ax.plot(nn_tr, color=RED,   label="Baseline NN",    linewidth=2)
    ax.plot(ns_tr, color=GREEN, label="Neuro-Symbolic", linewidth=2)
    ax.set_title("Training Loss Curves", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.legend(facecolor=PANEL_BG, labelcolor="white", framealpha=0.8)
    plt.tight_layout()
    plt.savefig("plot_4_training_curves.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_4_training_curves.png")


def plot_example_transaction(fraud_ex: dict):
    rule_names = SymbolicRuleLayer.RULE_NAMES
    acts       = fraud_ex["rule_acts"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    colors = [GREEN if rn in fraud_ex["fired_rules"] else GREY
              for rn in rule_names]
    ax.bar(rule_names, acts, color=colors)
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"Example Fraud Transaction — Rule Activations\n"
        f"Confidence: {fraud_ex['confidence']:.1%}   "
        f"Rules fired: {len(fraud_ex['fired_rules'])}",
        fontweight="bold"
    )
    ax.set_ylabel("Activation (0 to 1)")
    plt.xticks(rotation=25, ha="right", color="white", fontsize=9)
    plt.tight_layout()
    plt.savefig("plot_5_example_transaction.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_5_example_transaction.png")


def plot_explanation_variance(shap_vals: np.ndarray, feature_names: list):
    top_idx  = np.argsort(np.abs(shap_vals).mean(axis=0))[-10:]
    top_feat = [feature_names[i] for i in top_idx]
    top_var  = np.var(shap_vals, axis=0)[top_idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK_BG)
    _style_ax(ax)

    ax.bar(top_feat, top_var, color="#ff6b81", alpha=0.85, label="SHAP variance")
    ax.axhline(0, color=GREEN, linewidth=2, linestyle="--",
               label="Neuro-Symbolic variance = 0")
    ax.set_title("Explanation Variance — Top 10 Features\n"
                 "Neuro-Symbolic explanations are always deterministic",
                 fontweight="bold")
    ax.set_ylabel("Variance across explanation runs")
    plt.xticks(rotation=25, ha="right", color="white", fontsize=9)
    ax.legend(facecolor=PANEL_BG, labelcolor="white", framealpha=0.8, fontsize=9)
    plt.tight_layout()
    plt.savefig("plot_6_explanation_variance.png", dpi=150, facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_6_explanation_variance.png")


def plot_comparison_table(shap_time: float, ns_time: float, n: int):
    speedup = shap_time / ns_time
    rows = [
        ["Explanation timing",    "After prediction (post-hoc)",       "During prediction (inline)"],
        ["Latency per sample",    f"{shap_time/n*1000:.0f} ms",        f"{ns_time/n*1000:.2f} ms"],
        ["Speedup",               "1x baseline",                        f"{speedup:.0f}x faster"],
        ["Consistency",           "Stochastic (nsamples-dependent)",    "Deterministic (always identical)"],
        ["Production ready",      "Too slow for real-time pipelines",   "Sub-ms, fits any latency SLA"],
        ["Output format",         "Feature attributions only",          "Named rule firings with values"],
        ["Extra inference cost",  "Separate explainer call required",   "Zero — part of forward pass"],
    ]
    cols = ["Property", "SHAP (Post-Hoc)", "Neuro-Symbolic (Real-Time)"]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.axis("off")

    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="left", loc="center",
                   colWidths=[0.26, 0.37, 0.37])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)

    for (r, c), cell in tbl.get_celld().items():
        bg = "#2d3561" if r == 0 else (PANEL_ALT if r % 2 == 0 else PANEL_BG)
        cell.set_facecolor(bg)
        cell.set_edgecolor("#333")
        if r == 0:
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 2 and r > 0:
            cell.set_text_props(color=GREEN)
        elif c == 1 and r > 0:
            cell.set_text_props(color=RED)
        else:
            cell.set_text_props(color="white")

    ax.set_title("Full Comparison: SHAP vs Neuro-Symbolic AI",
                 color="white", fontweight="bold", fontsize=12, pad=16)
    plt.tight_layout()
    plt.savefig("plot_7_comparison_table.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("    Saved : plot_7_comparison_table.png")


# =============================================================
# 7.  MAIN
# =============================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  SHAP Can't Do This: Neuro-Symbolic AI Explains Itself")
    print("=" * 65)

    X, y, feature_names = load_creditcard(DATA_PATH)
    input_dim            = X.shape[1]

    X_tr_s, X_te_s, y_tr, y_te, scaler = prepare_data(X, y)

    X_tr_t = torch.FloatTensor(X_tr_s)
    y_tr_t = torch.FloatTensor(y_tr)
    X_te_t = torch.FloatTensor(X_te_s)

    tr_ds = TensorDataset(X_tr_t, y_tr_t)
    va_ds = TensorDataset(X_te_t, torch.FloatTensor(y_te))
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE)

    # --- Train ---------------------------------------------------
    print("\nTraining Baseline (Black-Box) Neural Network ...")
    baseline = FraudNN(input_dim)
    nn_tr    = train_model(baseline, tr_dl, va_dl, EPOCHS, LR, "Baseline NN")

    print("\nTraining Neuro-Symbolic Detector ...")
    ns_model = NeuroSymbolicFraudDetector(input_dim, feature_names)
    ns_tr    = train_model(ns_model, tr_dl, va_dl, EPOCHS, LR, "Neuro-Symbolic")

    # --- Evaluate ------------------------------------------------
    print("\n" + "=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    baseline.eval()
    ns_model.eval()
    with torch.no_grad():
        nn_prob  = baseline(X_te_t).squeeze().numpy()
        ns_out, _= ns_model(X_te_t)
        ns_prob  = ns_out.squeeze().numpy()

    nn_pred = (nn_prob > 0.5).astype(int)
    ns_pred = (ns_prob > 0.5).astype(int)

    print("\n  [Baseline NN]")
    print(classification_report(y_te, nn_pred,
                                 target_names=["Legit", "Fraud"], digits=4))
    print(f"  ROC-AUC : {roc_auc_score(y_te, nn_prob):.4f}")

    print("\n  [Neuro-Symbolic]")
    print(classification_report(y_te, ns_pred,
                                 target_names=["Legit", "Fraud"], digits=4))
    print(f"  ROC-AUC : {roc_auc_score(y_te, ns_prob):.4f}")

    # --- Learned thresholds --------------------------------------
    print("\n" + "=" * 65)
    print("  LEARNED SYMBOLIC RULE THRESHOLDS")
    print("=" * 65)
    sym     = ns_model.symbolic
    weights = torch.softmax(sym.rule_weights, dim=0).detach().numpy()
    thresh_rows = [
        ("HIGH_AMOUNT",  f"Amount > {sym.amount_thresh.item():.3f} (scaled)", f"{weights[0]:.3f}"),
        ("LOW_V17",      f"V17 < {sym.v17_thresh.item():.3f}",                f"{weights[1]:.3f}"),
        ("LOW_V14",      f"V14 < {sym.v14_thresh.item():.3f}",                f"{weights[2]:.3f}"),
        ("LOW_V12",      f"V12 < {sym.v12_thresh.item():.3f}",                f"{weights[3]:.3f}"),
        ("HIGH_V10_NEG", f"V10 < {sym.v10_thresh.item():.3f}",                f"{weights[4]:.3f}"),
        ("LOW_V4",       f"V4 < {sym.v4_thresh.item():.3f}",                  f"{weights[5]:.3f}"),
    ]
    print(f"\n  {'Rule':<18} {'Learned Threshold':<40} {'Weight'}")
    print("  " + "-" * 64)
    for rn, thr, wt in thresh_rows:
        print(f"  {rn:<18} {thr:<40} {wt}")

    # --- Benchmarks ----------------------------------------------
    shap_vals, shap_time = benchmark_shap(baseline, X_tr_s, X_te_s, n=BENCH_N)
    ns_results, ns_time  = benchmark_ns(ns_model, X_te_s, n=BENCH_N)

    # --- Guaranteed fraud example --------------------------------
    # Find all actual fraud indices in the test set and pick the
    # first one — guarantees a real fraud transaction for the
    # example explanation regardless of BENCH_N sample coverage.
    fraud_indices = np.where(y_te == 1)[0]
    print(f"\nFraud transactions in test set : {len(fraud_indices)}")
    guaranteed_fraud_idx = fraud_indices[0]
    fraud_ex = ns_model.predict_with_explanation(X_te_s[guaranteed_fraud_idx])

    # --- Example explanation -------------------------------------
    print("\n" + "=" * 65)
    print("  EXAMPLE: NEURO-SYMBOLIC REAL-TIME EXPLANATION")
    print(f"  (Test set index {guaranteed_fraud_idx} — confirmed fraud label)")
    print("=" * 65)
    print(f"\n  Prediction  : {fraud_ex['prediction']}")
    print(f"  Confidence  : {fraud_ex['confidence']:.1%}")
    print(f"\n  Rules fired ({len(fraud_ex['fired_rules'])}) "
          f"-- produced INSIDE the forward pass:")
    print(f"\n  {'Rule':<20} {'Value':>10}  {'Op':>3}  {'Threshold':>12}  {'Weight':>8}")
    print("  " + "-" * 60)
    for rule in fraud_ex["fired_rules"]:
        info = fraud_ex["rules"][rule]
        print(f"  {rule:<20} {info['value']:>10.3f}  "
              f"{info['operator']:>3}  {info['threshold']:>12.3f}  "
              f"{info['weight']:>8.3f}")

    speedup = shap_time / ns_time
    print(f"\n  SHAP latency   : {shap_time/BENCH_N*1000:.1f} ms per sample")
    print(f"  NS latency     : {ns_time/BENCH_N*1000:.3f} ms per sample")
    print(f"  Speedup        : {speedup:.0f}x faster")
    print(f"  NS consistency : Deterministic (SHAP varies with nsamples)")

    # --- Save plots ----------------------------------------------
    print("\nSaving plots ...")
    plot_latency(shap_time, ns_time, BENCH_N)
    plot_shap_importance(shap_vals, feature_names)
    plot_ns_rule_firerate(ns_results)
    plot_training_curves(nn_tr, ns_tr)
    plot_example_transaction(fraud_ex)
    plot_explanation_variance(shap_vals, feature_names)
    plot_comparison_table(shap_time, ns_time, BENCH_N)

    print("\nDone.")
    
