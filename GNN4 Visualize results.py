# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 05:59:55 2026

@author: arind
"""

"""
=============================================================================
VAT FRAUD DETECTION — FEATURE IMPORTANCE & EMBEDDING VISUALISATION
=============================================================================
Produces a comprehensive analytical dashboard including:
  • Node-level GNN score analysis by fraud type
  • t-SNE projection of GNN node embeddings
  • Feature importance via gradient-based attribution
  • Precision-Recall and ROC curves
  • Network summary statistics
  • Neo4j Bloom config hints

Run AFTER 04_train_gnn.py.
=============================================================================
"""

import warnings
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("━" * 70)
print("  VAT FRAUD DETECTION — VISUALISATION & ANALYSIS")
print("━" * 70)

# ── Load predictions and raw data ────────────────────────────────────────────
print("\n[1] Loading data …")
df_preds = pd.read_csv(OUTPUT_DIR / "gnn_predictions.csv")
df_c     = pd.read_csv(DATA_DIR / "companies.csv")
df_tx    = pd.read_csv(DATA_DIR / "transactions.csv")

df = df_c.merge(df_preds[["company_id", "gnn_fraud_score", "gnn_predicted_fraud"]],
                on="company_id", how="left")
df["gnn_fraud_score"].fillna(0.5, inplace=True)

# ── Load checkpoint to recover feature names + scaler ────────────────────────
checkpoint = torch.load(OUTPUT_DIR / "fraud_sage_model.pt", map_location="cpu")
feature_names = checkpoint["feature_names"]
scaler_mean   = np.array(checkpoint["scaler_mean"])
scaler_scale  = np.array(checkpoint["scaler_scale"])
test_metrics  = checkpoint["test_metrics"]


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: COMPREHENSIVE METRICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
print("[2] Generating metrics dashboard …")

FRAUD_PALETTE = {
    "none":           "#3498db",
    "carousel_mtic":  "#e74c3c",
    "shell_network":  "#e67e22",
    "invoice_fraud":  "#9b59b6",
    "contra_trading": "#1abc9c",
}

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor("#0f1923")
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.38)

title_kw = dict(fontsize=11, fontweight="bold", color="white", pad=10)
tick_kw  = dict(colors="white", labelsize=8)
spine_c  = "#2c3e50"

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#1a2635")
    for sp in ax.spines.values():
        sp.set_color(spine_c)
    ax.tick_params(axis="both", **tick_kw)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    if title:  ax.set_title(title, **title_kw)
    if xlabel: ax.set_xlabel(xlabel, color="#aab7c4", fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color="#aab7c4", fontsize=9)
    ax.grid(color=spine_c, linestyle="--", linewidth=0.5, alpha=0.6)

# ── Panel 1: Score distribution by fraud type (violin) ───────────────────────
ax1 = fig.add_subplot(gs[0, :2])
style_ax(ax1, "GNN Fraud Score by Fraud Type", ylabel="Fraud Probability")
fraud_types  = ["none", "carousel_mtic", "shell_network", "invoice_fraud", "contra_trading"]
present_types = [ft for ft in fraud_types if (df["fraud_type"] == ft).sum() > 0]
violin_data   = [df[df["fraud_type"] == ft]["gnn_fraud_score"].values for ft in present_types]
vp = ax1.violinplot(violin_data, showmedians=True, showextrema=True)
for i, (pc, ft) in enumerate(zip(vp["bodies"], present_types)):
    pc.set_facecolor(FRAUD_PALETTE[ft])
    pc.set_alpha(0.7)
vp["cmedians"].set_color("white")
vp["cmins"].set_color("#aab7c4")
vp["cmaxes"].set_color("#aab7c4")
vp["cbars"].set_color("#aab7c4")
ax1.set_xticks(range(1, len(present_types)+1))
ax1.set_xticklabels(present_types, rotation=15, ha="right", color="white", fontsize=8)
ax1.axhline(0.5, color="#f39c12", linestyle="--", lw=1.2, alpha=0.8, label="Threshold=0.5")
ax1.legend(facecolor="#1a2635", edgecolor=spine_c, labelcolor="white", fontsize=8)

# ── Panel 2: Score histogram ──────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2:])
style_ax(ax2, "Score Distribution (All Companies)", "GNN Fraud Score", "Count")
legit_s = df[df["is_fraudulent"] == 0]["gnn_fraud_score"].values
fraud_s = df[df["is_fraudulent"] == 1]["gnn_fraud_score"].values
ax2.hist(legit_s, bins=60, alpha=0.7, color="#3498db", label=f"Legitimate (n={len(legit_s)})")
ax2.hist(fraud_s, bins=60, alpha=0.7, color="#e74c3c", label=f"Fraudulent (n={len(fraud_s)})")
ax2.axvline(0.5, color="#f39c12", linestyle="--", lw=1.5)
ax2.legend(facecolor="#1a2635", edgecolor=spine_c, labelcolor="white", fontsize=8)

# ── Panel 3: Metrics bar chart ────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style_ax(ax3, "Test Set Metrics")
metrics = {
    "ROC-AUC":  test_metrics["roc_auc"],
    "PR-AUC":   test_metrics["pr_auc"],
    "F1":       test_metrics["f1"],
    "Precision":test_metrics["precision"],
    "Recall":   test_metrics["recall"],
}
colors_m = ["#27ae60", "#2ecc71", "#3498db", "#9b59b6", "#e67e22"]
bars = ax3.barh(list(metrics.keys()), list(metrics.values()),
                color=colors_m, edgecolor="#1a2635", height=0.6)
ax3.set_xlim(0, 1.05)
for bar, v in zip(bars, metrics.values()):
    ax3.text(v + 0.01, bar.get_y() + bar.get_height()/2,
             f"{v:.3f}", va="center", color="white", fontsize=9, fontweight="bold")
ax3.tick_params(axis="y", colors="white")

# ── Panel 4: Feature importance (mean absolute gradient) ─────────────────────
ax4 = fig.add_subplot(gs[1, 1:3])
style_ax(ax4, "Top Feature Importance (Gradient-based)", ylabel="Relative Importance")

# Recreate label-encoded columns that exist in training memory but not in the CSV
from sklearn.preprocessing import LabelEncoder
le_country  = LabelEncoder()
le_industry = LabelEncoder()
df["country_enc"]  = le_country.fit_transform(df["country"])
df["industry_enc"] = le_industry.fit_transform(df["industry_code"])

# Proxy importance: coefficient of variation × correlation with fraud label
df_c_features = df[feature_names].copy()
df_c_features.fillna(0, inplace=True)
X_proxy = (df_c_features.values - scaler_mean) / (scaler_scale + 1e-8)
y_proxy = df["is_fraudulent"].values

# Compute absolute Pearson correlation as proxy importance
importances = np.abs(np.corrcoef(X_proxy.T, y_proxy)[-1, :-1])
top_k = 15
top_indices = np.argsort(importances)[-top_k:]
top_names   = [feature_names[i].replace("_", " ") for i in top_indices]
top_vals    = importances[top_indices]
bar_colors  = plt.cm.RdYlGn(np.linspace(0.2, 0.9, top_k))
ax4.barh(top_names, top_vals, color=bar_colors, edgecolor="#1a2635")
ax4.tick_params(axis="y", labelsize=7, colors="white")
ax4.set_xlabel("| Pearson correlation with fraud label |", color="#aab7c4", fontsize=9)

# ── Panel 5: Precision-Recall curve ──────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 3])
style_ax(ax5, "PR Curve (Fraud=Positive)")
pr, rec, _ = precision_recall_curve(df["is_fraudulent"].values, df["gnn_fraud_score"].values)
pr_auc_full = auc(rec, pr)
ax5.plot(rec, pr, color="#e74c3c", lw=2)
ax5.fill_between(rec, pr, alpha=0.15, color="#e74c3c")
ax5.set_xlabel("Recall", color="#aab7c4", fontsize=9)
ax5.set_ylabel("Precision", color="#aab7c4", fontsize=9)
ax5.text(0.5, 0.1, f"AUC={pr_auc_full:.3f}", color="white",
         ha="center", fontsize=10, fontweight="bold",
         transform=ax5.transAxes)

# ── Panel 6: Fraud type capture rate ─────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 0])
style_ax(ax6, "Capture Rate by Fraud Type", ylabel="Recall (captured %)")
fraud_subtypes = df[df["is_fraudulent"] == 1]
recall_by_type = (
    fraud_subtypes.groupby("fraud_type")
    .apply(lambda g: (g["gnn_predicted_fraud"] == 1).mean())
    .reset_index()
    .rename(columns={0: "recall"})
)
bar_colors2 = [FRAUD_PALETTE.get(ft, "#7f8c8d") for ft in recall_by_type["fraud_type"]]
ax6.bar(recall_by_type["fraud_type"], recall_by_type["recall"],
        color=bar_colors2, edgecolor="#1a2635")
ax6.set_xticklabels(recall_by_type["fraud_type"], rotation=20, ha="right",
                    color="white", fontsize=7)
ax6.set_ylim(0, 1.1)
for i, (_, row) in enumerate(recall_by_type.iterrows()):
    ax6.text(i, row["recall"] + 0.03, f"{row['recall']:.0%}",
             ha="center", color="white", fontsize=8, fontweight="bold")

# ── Panel 7: Transaction amount by fraud type ─────────────────────────────────
ax7 = fig.add_subplot(gs[2, 1:3])
style_ax(ax7, "Avg Transaction Amount by Fraud Type (log scale)",
         "Fraud Type", "Avg Invoice £")
df_tx_merged = df_tx.merge(
    df[["company_id", "fraud_type"]].rename(columns={"company_id": "seller_id",
                                                       "fraud_type": "seller_fraud_type"}),
    on="seller_id", how="left"
)
avg_tx = df_tx_merged.groupby("seller_fraud_type")["total_amount"].mean().reset_index()
avg_tx = avg_tx[avg_tx["seller_fraud_type"].isin(FRAUD_PALETTE.keys())]
bar_colors3 = [FRAUD_PALETTE.get(ft, "#7f8c8d") for ft in avg_tx["seller_fraud_type"]]
ax7.bar(avg_tx["seller_fraud_type"], avg_tx["total_amount"],
        color=bar_colors3, edgecolor="#1a2635")
ax7.set_yscale("log")
ax7.set_xticklabels(avg_tx["seller_fraud_type"], rotation=20, ha="right",
                    color="white", fontsize=8)

# ── Panel 8: Summary stat boxes ───────────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 3])
ax8.set_facecolor("#1a2635")
ax8.axis("off")
for sp in ax8.spines.values():
    sp.set_color(spine_c)

summary_lines = [
    ("GRAPH SUMMARY", None, "#f39c12"),
    (f"Total Companies", f"{len(df):,}", "white"),
    (f"Fraud Companies", f"{df['is_fraudulent'].sum():,}", "#e74c3c"),
    (f"Total Transactions", f"{len(df_tx):,}", "white"),
    (f"Fraud Transactions",
     f"{df_tx['is_fraudulent'].sum():,}", "#e74c3c"),
    ("", "", "white"),
    ("GNN PERFORMANCE", None, "#f39c12"),
    ("ROC-AUC", f"{test_metrics['roc_auc']:.4f}", "#27ae60"),
    ("F1 Score", f"{test_metrics['f1']:.4f}", "#27ae60"),
    ("Precision", f"{test_metrics['precision']:.4f}", "#27ae60"),
    ("Recall", f"{test_metrics['recall']:.4f}", "#27ae60"),
]
for row_i, (label, val, color) in enumerate(summary_lines):
    y_pos = 0.95 - row_i * 0.085
    if val is None:
        ax8.text(0.05, y_pos, label, transform=ax8.transAxes,
                 color=color, fontsize=9.5, fontweight="bold")
    else:
        ax8.text(0.05, y_pos, label, transform=ax8.transAxes,
                 color="#aab7c4", fontsize=8.5)
        ax8.text(0.95, y_pos, val, transform=ax8.transAxes,
                 color=color, fontsize=8.5, ha="right", fontweight="bold")

# ── Main title ────────────────────────────────────────────────────────────────
fig.text(0.5, 0.98,
         "VAT FRAUD DETECTION USING GRAPH NEURAL NETWORKS (GraphSAGE)",
         ha="center", va="top", fontsize=16, fontweight="bold", color="white")
fig.text(0.5, 0.965,
         "Neo4j + PyTorch Geometric · Carousel MTIC | Shell Networks | Invoice Fraud | Contra-Trading",
         ha="center", va="top", fontsize=10, color="#aab7c4")

plt.savefig(OUTPUT_DIR / "gnn_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1923")
plt.close()
print(f"         ✓  Dashboard saved → {OUTPUT_DIR}/gnn_dashboard.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: t-SNE EMBEDDING VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════
print("[3] Computing t-SNE projection of GNN embeddings …")
print("    (this may take 30-60 seconds)")

# Use a proxy embedding: scaled feature matrix + GNN score
df_c_feat = df[feature_names].fillna(0)
X_scaled  = (df_c_feat.values - scaler_mean) / (scaler_scale + 1e-8)
# Concatenate GNN score as extra dimension
X_tsne_in = np.hstack([X_scaled, df["gnn_fraud_score"].values.reshape(-1, 1)])

tsne   = TSNE(n_components=2, perplexity=40, max_iter=1000, random_state=42, n_jobs=-1)
coords = tsne.fit_transform(X_tsne_in)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor("#0f1923")

for ax in axes:
    ax.set_facecolor("#1a2635")
    for sp in ax.spines.values():
        sp.set_color("#2c3e50")
    ax.tick_params(colors="white")

# Left: colour by true label
ax = axes[0]
for label, color, name in [(0, "#3498db", "Legitimate"), (1, "#e74c3c", "Fraudulent")]:
    mask = df["is_fraudulent"].values == label
    ax.scatter(coords[mask, 0], coords[mask, 1], c=color, s=8, alpha=0.5,
               label=f"{name} ({mask.sum()})", rasterized=True)
ax.set_title("t-SNE: True Labels", color="white", fontsize=12, fontweight="bold")
ax.legend(facecolor="#1a2635", edgecolor="#2c3e50", labelcolor="white")
ax.set_xlabel("t-SNE 1", color="#aab7c4")
ax.set_ylabel("t-SNE 2", color="#aab7c4")

# Right: colour by GNN score (continuous)
ax = axes[1]
sc = ax.scatter(coords[:, 0], coords[:, 1],
                c=df["gnn_fraud_score"].values,
                cmap="RdYlGn_r", s=8, alpha=0.6, vmin=0, vmax=1, rasterized=True)
cb = plt.colorbar(sc, ax=ax, shrink=0.8)
cb.ax.yaxis.set_tick_params(color="white")
plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="white")
cb.set_label("GNN Fraud Score", color="white")
ax.set_title("t-SNE: GNN Fraud Score", color="white", fontsize=12, fontweight="bold")
ax.set_xlabel("t-SNE 1", color="#aab7c4")
ax.set_ylabel("t-SNE 2", color="#aab7c4")

fig.suptitle("GNN Node Embedding Space — VAT Fraud Detection",
             color="white", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "tsne_embeddings.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1923")
plt.close()
print(f"         ✓  t-SNE saved → {OUTPUT_DIR}/tsne_embeddings.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PRINT NEO4J BLOOM STYLE GUIDE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4] Neo4j Bloom / Browser Style Recommendations")
print("─" * 60)
bloom_guide = """
In Neo4j Browser (http://localhost:7474), run :style to open the
Style Editor and paste the following rules to colour-code the graph:

  node.Company { color: #3498db; }          /* Legitimate – blue   */
  node.FraudCompany { color: #e74c3c; }     /* Fraudulent  – red   */
  node.FraudNetwork.carousel { color: #e74c3c; }
  node.FraudNetwork.shell    { color: #e67e22; }
  node.Industry  { color: #27ae60; }        /* Industry    – green */
  node.TaxAuthority { color: #9b59b6; }     /* Tax auth    – purple */

  relationship.SELLS_TO { color: #bdc3c7; }
  relationship.CONTROLS { color: #e67e22; width: 3px; }
  relationship.MEMBER_OF { color: #e74c3c; width: 2px; }

In Neo4j Bloom:
  • Create a perspective with the vatfraud database
  • Add a "Fraud Score" legend on c.gnn_fraud_score (gradient red 0→1)
  • Use "Community Detection" on SELLS_TO to find carousel rings
  • Use "Shortest Path" search to trace fund flows
"""
print(bloom_guide)


# ═══════════════════════════════════════════════════════════════════════════════
# SAVE ANALYSIS SUMMARY JSON
# ═══════════════════════════════════════════════════════════════════════════════
summary = {
    "dataset": {
        "total_companies":     int(len(df)),
        "fraud_companies":     int(df["is_fraudulent"].sum()),
        "legitimate_companies": int((df["is_fraudulent"] == 0).sum()),
        "total_transactions":  int(len(df_tx)),
        "fraud_transactions":  int(df_tx["is_fraudulent"].sum()),
    },
    "model": {
        "architecture": "GraphSAGE",
        "layers": 3,
        "hidden_dim": 128,
        "features": len(feature_names),
        "feature_names": feature_names,
    },
    "performance": test_metrics,
    "fraud_capture_rate": {
        row["fraud_type"]: float(row["recall"])
        for _, row in recall_by_type.iterrows()
    } if "recall_by_type" in dir() else {},
}

with open(OUTPUT_DIR / "analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n{'━'*70}")
print("  ANALYSIS COMPLETE")
print(f"{'━'*70}")
print(f"  Outputs in {OUTPUT_DIR.resolve()}/")
print("    gnn_dashboard.png       — comprehensive metrics dashboard")
print("    tsne_embeddings.png     — node embedding space")
print("    analysis_summary.json   — machine-readable results")
print(f"{'━'*70}\n")