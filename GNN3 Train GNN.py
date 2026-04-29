# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 05:46:11 2026

@author: arind
"""

"""
=============================================================================
VAT FRAUD DETECTION — GRAPH NEURAL NETWORK TRAINER
=============================================================================
Architecture: GraphSAGE (3 layers) with skip connections
Task:         Binary node classification — is this Company fraudulent?

Pipeline:
  1. Pull company + transaction data from Neo4j
  2. Build a PyTorch Geometric HeteroData graph
  3. Encode node features (normalise + embed categoricals)
  4. Train GraphSAGE with weighted cross-entropy (handle class imbalance)
  5. Evaluate on a held-out test split
  6. Write GNN scores back to Neo4j for Browser visualisation
  7. Save model + feature scaler for inference
=============================================================================
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, BatchNorm
from torch_geometric.transforms import NormalizeFeatures
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, average_precision_score,
)
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Using device: {DEVICE}")

# ── Hyperparameters ───────────────────────────────────────────────────────────
HIDDEN_DIM    = 128
NUM_LAYERS    = 3
DROPOUT       = 0.4
LR            = 3e-3
WEIGHT_DECAY  = 1e-4
EPOCHS        = 200
PATIENCE      = 25          # early stopping patience
BATCH_SIZE    = None        # full-graph (small enough to fit in memory)
THRESHOLD     = 0.5         # classification threshold

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Neo4j connection (for write-back) ─────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "qwertyui"       # ← update
NEO4J_DB       = "vatfraud"

print("━" * 70)
print("  VAT FRAUD DETECTION — GNN TRAINING PIPELINE")
print("━" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD & FEATURE-ENGINEER DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 1] Loading data …")

df_c  = pd.read_csv(DATA_DIR / "companies.csv")
df_tx = pd.read_csv(DATA_DIR / "transactions.csv")
df_own = pd.read_csv(DATA_DIR / "ownership.csv")

print(f"         Companies:    {len(df_c):,}")
print(f"         Transactions: {len(df_tx):,}")
print(f"         Ownership:    {len(df_own):,}")

# ── node ID mapping: company_id → contiguous integer index ───────────────────
all_cids = sorted(df_c["company_id"].unique())
cid2idx  = {cid: idx for idx, cid in enumerate(all_cids)}
df_c["node_idx"] = df_c["company_id"].map(cid2idx)
N_NODES = len(all_cids)
print(f"         Nodes (N):    {N_NODES}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: BUILD NODE FEATURE MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 2] Building node feature matrix …")

NUMERIC_FEATURES = [
    "company_age_days",       # how old the company is
    "employees",              # staff count
    "annual_turnover",        # declared annual revenue
    "num_directors",          # number of directors
    "credit_score",           # creditworthiness
    "vat_rate",               # applicable VAT rate
    "filed_vat_returns",      # number of submitted VAT returns
    "avg_monthly_transactions",
    "cross_border_ratio",     # proportion of cross-border trade
    "total_sales_amount",     # total outgoing invoice value
    "num_sales_tx",           # number of sales transactions
    "avg_sale_amount",        # average invoice size (seller side)
    "max_sale_amount",        # max single invoice (spike indicator)
    "unique_buyers",          # customer diversity
    "total_purchase_amount",  # total inbound invoice value
    "num_purchase_tx",        # number of purchase transactions
    "unique_sellers",         # supplier diversity
    "total_vat_charged",      # total VAT collected from customers
    "total_vat_paid",         # total VAT paid to suppliers
    "vat_net_position",       # net VAT liability (negative = reclaim)
    "vat_deregistered",       # binary: company deregistered for VAT
    "missing_trader",         # binary: identified as missing trader
    "rapid_growth_flag",      # binary: new company, very high turnover
]

# Categorical: country, industry_code
le_country  = LabelEncoder()
le_industry = LabelEncoder()
df_c["country_enc"]   = le_country.fit_transform(df_c["country"])
df_c["industry_enc"]  = le_industry.fit_transform(df_c["industry_code"])

ALL_FEATURES = NUMERIC_FEATURES + ["country_enc", "industry_enc"]

df_c.fillna(0, inplace=True)

X_raw = df_c.sort_values("node_idx")[ALL_FEATURES].values.astype(np.float32)
y_raw = df_c.sort_values("node_idx")["is_fraudulent"].values.astype(np.int64)

# Standardise numerics (keep binary 0/1 intact conceptually, scaler handles them)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

print(f"         Feature matrix: {X_scaled.shape}  ({len(ALL_FEATURES)} features per node)")
print(f"         Label distribution:  fraud={y_raw.sum()} ({100*y_raw.mean():.1f}%)  "
      f"legit={N_NODES - y_raw.sum()} ({100*(1-y_raw.mean()):.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: BUILD EDGE INDEX (SELLS_TO + CONTROLS)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 3] Building edge index …")

# Filter to edges where both endpoints exist in node set
valid_cids = set(all_cids)

# SELLS_TO edges (directed: seller → buyer)
tx_edges = df_tx[
    df_tx["seller_id"].isin(valid_cids) &
    df_tx["buyer_id"].isin(valid_cids)
][["seller_id", "buyer_id"]].copy()
tx_edges["src"] = tx_edges["seller_id"].map(cid2idx)
tx_edges["dst"] = tx_edges["buyer_id"].map(cid2idx)

# CONTROLS edges (directed: controller → controlled)
ctrl_edges = df_own[
    df_own["controller_id"].isin(valid_cids) &
    df_own["controlled_id"].isin(valid_cids)
][["controller_id", "controlled_id"]].copy()
ctrl_edges["src"] = ctrl_edges["controller_id"].map(cid2idx)
ctrl_edges["dst"] = ctrl_edges["controlled_id"].map(cid2idx)

src_all = np.concatenate([tx_edges["src"].values, ctrl_edges["src"].values])
dst_all = np.concatenate([tx_edges["dst"].values, ctrl_edges["dst"].values])

# Add reverse edges (undirected for neighbourhood aggregation)
src_bi  = np.concatenate([src_all, dst_all])
dst_bi  = np.concatenate([dst_all, src_all])

# Deduplicate
edge_pairs = np.unique(np.stack([src_bi, dst_bi], axis=1), axis=0)
edge_index  = torch.tensor(edge_pairs.T, dtype=torch.long)

# Edge weights: log-normalised transaction amounts
tx_amounts = df_tx[
    df_tx["seller_id"].isin(valid_cids) & df_tx["buyer_id"].isin(valid_cids)
]["total_amount"].values
log_amounts = np.log1p(tx_amounts)
# Extend with ctrl edges (weight = 1) then reverse, then dedup at unit weight
# For simplicity we use uniform edge weights in the GNN (amounts used as features)
edge_attr = torch.ones(edge_index.shape[1], 1)

print(f"         Edges (bidirectional, deduped): {edge_index.shape[1]:,}")
print(f"         Average degree: {edge_index.shape[1]/N_NODES:.1f}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: CREATE PYTORCH GEOMETRIC DATA OBJECT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 4] Creating PyG Data object …")

x = torch.tensor(X_scaled, dtype=torch.float)
y = torch.tensor(y_raw,    dtype=torch.long)

data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
data.num_nodes = N_NODES

# Train / Validation / Test split (stratified)
indices      = np.arange(N_NODES)
train_idx, test_idx = train_test_split(indices, test_size=0.2,
                                       stratify=y_raw, random_state=SEED)
train_idx, val_idx  = train_test_split(train_idx, test_size=0.15,
                                       stratify=y_raw[train_idx], random_state=SEED)

train_mask = torch.zeros(N_NODES, dtype=torch.bool)
val_mask   = torch.zeros(N_NODES, dtype=torch.bool)
test_mask  = torch.zeros(N_NODES, dtype=torch.bool)
train_mask[train_idx] = True
val_mask[val_idx]     = True
test_mask[test_idx]   = True

data.train_mask = train_mask
data.val_mask   = val_mask
data.test_mask  = test_mask

data = data.to(DEVICE)

print(f"         Train: {train_mask.sum():>4}  Val: {val_mask.sum():>3}  Test: {test_mask.sum():>3}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: DEFINE GRAPHSAGE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 5] Building GraphSAGE model …")

class FraudSAGE(nn.Module):
    """
    3-layer GraphSAGE with:
      • BatchNorm after each layer
      • Dropout for regularisation
      • Skip connection from input to final layer (residual)
      • MLP classifier head
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 2,
                 n_layers: int = 3, dropout: float = 0.4):
        super().__init__()
        self.dropout = dropout
        self.n_layers = n_layers

        # Graph convolutional layers
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        self.convs.append(SAGEConv(in_dim, hidden_dim, aggr="mean"))
        self.bns.append(BatchNorm(hidden_dim))

        for _ in range(n_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr="mean"))
            self.bns.append(BatchNorm(hidden_dim))

        self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr="mean"))
        self.bns.append(BatchNorm(hidden_dim))

        # Skip / residual projection
        self.skip_proj = nn.Linear(in_dim, hidden_dim)

        # MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # concat skip + sage output
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        skip = F.relu(self.skip_proj(x))           # residual branch

        h = x
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        # Concatenate GNN output with skip connection
        h = torch.cat([h, skip], dim=-1)
        return self.classifier(h)

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor):
        """Return the penultimate layer embeddings for visualisation."""
        skip = F.relu(self.skip_proj(x))
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
        return torch.cat([h, skip], dim=-1)


model = FraudSAGE(
    in_dim=data.num_node_features,
    hidden_dim=HIDDEN_DIM,
    n_layers=NUM_LAYERS,
    dropout=DROPOUT,
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"         Model parameters: {total_params:,}")
print(f"         Architecture:\n{model}")


# ── Class-weighted loss (fraud ~15-20% of nodes → up-weight) ─────────────────
n_neg = int((y_raw == 0).sum())
n_pos = int((y_raw == 1).sum())
pos_weight = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=pos_weight)

optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[STEP 6] Training for up to {EPOCHS} epochs (patience={PATIENCE}) …\n")

history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
best_val_auc   = 0.0
best_val_loss  = float("inf")
patience_count = 0
best_state     = None

def evaluate(mask):
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        loss   = criterion(logits[mask], data.y[mask]).item()
        probs  = F.softmax(logits[mask], dim=1)[:, 1].cpu().numpy()
        preds  = (probs >= THRESHOLD).astype(int)
        labels = data.y[mask].cpu().numpy()
        auc    = roc_auc_score(labels, probs)
        f1     = f1_score(labels, preds, zero_division=0)
    return loss, auc, f1, probs, preds, labels


t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    # ── train step ──────────────────────────────────────────────────────────
    model.train()
    optimiser.zero_grad()
    logits     = model(data.x, data.edge_index)
    train_loss = criterion(logits[data.train_mask], data.y[data.train_mask])
    train_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimiser.step()
    scheduler.step()

    # ── validation ──────────────────────────────────────────────────────────
    val_loss, val_auc, val_f1, *_ = evaluate(data.val_mask)

    history["train_loss"].append(train_loss.item())
    history["val_loss"].append(val_loss)
    history["val_auc"].append(val_auc)
    history["val_f1"].append(val_f1)

    # ── early stopping on val AUC ────────────────────────────────────────────
    if val_auc > best_val_auc + 1e-4:
        best_val_auc  = val_auc
        best_val_loss = val_loss
        patience_count = 0
        best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_count += 1

    if epoch % 10 == 0 or epoch == 1:
        elapsed = time.time() - t0
        print(f"  Epoch {epoch:>4}/{EPOCHS}  "
              f"train_loss={train_loss.item():.4f}  "
              f"val_loss={val_loss:.4f}  "
              f"val_auc={val_auc:.4f}  "
              f"val_f1={val_f1:.4f}  "
              f"[{elapsed:.0f}s]")

    if patience_count >= PATIENCE:
        print(f"\n  ⏹  Early stopping at epoch {epoch}  (best val_auc={best_val_auc:.4f})")
        break

# ── restore best model ───────────────────────────────────────────────────────
model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
print(f"\n  ✓  Best model restored  (val_auc={best_val_auc:.4f})")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: TEST SET EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[STEP 7] Evaluating on test set …\n")

test_loss, test_auc, test_f1, test_probs, test_preds, test_labels = evaluate(data.test_mask)
test_pr_auc = average_precision_score(test_labels, test_probs)
test_prec   = precision_score(test_labels, test_preds, zero_division=0)
test_rec    = recall_score(test_labels, test_preds, zero_division=0)
cm          = confusion_matrix(test_labels, test_preds)

print(f"  {'Metric':<25} {'Value':>10}")
print(f"  {'─'*37}")
print(f"  {'Test Loss':<25} {test_loss:>10.4f}")
print(f"  {'ROC-AUC':<25} {test_auc:>10.4f}")
print(f"  {'PR-AUC (avg precision)':<25} {test_pr_auc:>10.4f}")
print(f"  {'F1 Score':<25} {test_f1:>10.4f}")
print(f"  {'Precision':<25} {test_prec:>10.4f}")
print(f"  {'Recall':<25} {test_rec:>10.4f}")
print(f"\n  Confusion Matrix (test):")
print(f"  ┌─────────────────────────────┐")
print(f"  │           Pred Legit  Pred Fraud │")
print(f"  │ True Legit  {cm[0,0]:>5}       {cm[0,1]:>5}   │")
print(f"  │ True Fraud  {cm[1,0]:>5}       {cm[1,1]:>5}   │")
print(f"  └─────────────────────────────┘")
print(f"\n{classification_report(test_labels, test_preds, target_names=['Legitimate','Fraudulent'])}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: GET FULL-GRAPH PREDICTIONS + EMBEDDINGS
# ═══════════════════════════════════════════════════════════════════════════════
print("[STEP 8] Computing full-graph fraud scores …")

model.eval()
with torch.no_grad():
    logits_all  = model(data.x, data.edge_index)
    probs_all   = F.softmax(logits_all, dim=1)[:, 1].cpu().numpy()
    preds_all   = (probs_all >= THRESHOLD).astype(int)
    embeds_all  = model.get_embeddings(data.x, data.edge_index).cpu().numpy()

df_c_sorted = df_c.sort_values("node_idx").copy()
df_c_sorted["gnn_fraud_score"]    = probs_all
df_c_sorted["gnn_predicted_fraud"] = preds_all

# Save predictions
df_c_sorted[["company_id", "is_fraudulent", "fraud_type",
             "gnn_fraud_score", "gnn_predicted_fraud"]].to_csv(
    OUTPUT_DIR / "gnn_predictions.csv", index=False
)
print(f"         Predictions saved to {OUTPUT_DIR}/gnn_predictions.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: WRITE SCORES BACK TO NEO4J
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 9] Writing GNN scores back to Neo4j …")

try:
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()

    score_rows = df_c_sorted[["company_id", "gnn_fraud_score", "gnn_predicted_fraud"]].to_dict("records")
    batch_size = 500

    with driver.session(database=NEO4J_DB) as session:
        for i in range(0, len(score_rows), batch_size):
            chunk = score_rows[i: i + batch_size]
            session.run("""
                UNWIND $rows AS row
                MATCH (c:Company {company_id: row.company_id})
                SET c.gnn_fraud_score     = row.gnn_fraud_score,
                    c.gnn_predicted_fraud = row.gnn_predicted_fraud
            """, rows=chunk)

    driver.close()
    print("         ✓  Scores written. Run query #11 in 03_cypher_exploration.cypher.")
except Exception as e:
    print(f"         ⚠  Could not write to Neo4j: {e}")
    print("            (Run query #11 manually after loading gnn_predictions.csv)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: SAVE MODEL + GENERATE PLOTS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[STEP 10] Saving model and generating visualisations …")

# Save model checkpoint
torch.save({
    "model_state_dict": best_state,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "feature_names": ALL_FEATURES,
    "hyperparams": {
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "threshold": THRESHOLD,
    },
    "test_metrics": {
        "roc_auc": test_auc,
        "pr_auc": test_pr_auc,
        "f1": test_f1,
        "precision": test_prec,
        "recall": test_rec,
    }
}, OUTPUT_DIR / "fraud_sage_model.pt")
print(f"         Model saved → {OUTPUT_DIR}/fraud_sage_model.pt")

# ── Plot 1: Training history ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("GraphSAGE Training History — VAT Fraud Detection", fontsize=14, fontweight="bold")

epochs_range = range(1, len(history["train_loss"]) + 1)

axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", color="#e74c3c", lw=2)
axes[0].plot(epochs_range, history["val_loss"],   label="Val Loss",   color="#3498db", lw=2)
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs_range, history["val_auc"], color="#27ae60", lw=2)
axes[1].axhline(test_auc, color="#e67e22", linestyle="--", lw=1.5, label=f"Test AUC={test_auc:.3f}")
axes[1].set_title("Validation ROC-AUC")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(epochs_range, history["val_f1"], color="#9b59b6", lw=2)
axes[2].axhline(test_f1, color="#e67e22", linestyle="--", lw=1.5, label=f"Test F1={test_f1:.3f}")
axes[2].set_title("Validation F1 Score")
axes[2].set_xlabel("Epoch")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_history.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Plot 2: GNN score distribution ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("GNN Fraud Score Distributions", fontsize=14, fontweight="bold")

# Score histogram split by true label
legit_scores = probs_all[y_raw == 0]
fraud_scores = probs_all[y_raw == 1]

axes[0].hist(legit_scores, bins=50, alpha=0.6, color="#3498db", label="Legitimate", density=True)
axes[0].hist(fraud_scores, bins=50, alpha=0.6, color="#e74c3c", label="Fraudulent", density=True)
axes[0].axvline(THRESHOLD, color="black", linestyle="--", lw=1.5, label=f"Threshold={THRESHOLD}")
axes[0].set_title("Score Distribution by True Label")
axes[0].set_xlabel("GNN Fraud Probability")
axes[0].set_ylabel("Density")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Score by fraud type (box plot)
fraud_type_order = ["none", "carousel_mtic", "shell_network", "invoice_fraud", "contra_trading"]
score_by_type = {
    ft: probs_all[df_c_sorted["fraud_type"].values == ft]
    for ft in fraud_type_order
    if (df_c_sorted["fraud_type"].values == ft).sum() > 0
}
axes[1].boxplot(score_by_type.values(), labels=score_by_type.keys(), patch_artist=True,
                boxprops=dict(facecolor="#ecf0f1"),
                medianprops=dict(color="#e74c3c", lw=2))
axes[1].set_title("GNN Score by Fraud Type")
axes[1].set_xlabel("Fraud Type")
axes[1].set_ylabel("GNN Fraud Probability")
axes[1].axhline(THRESHOLD, color="#e74c3c", linestyle="--", lw=1, alpha=0.7)
axes[1].set_xticklabels(score_by_type.keys(), rotation=20, ha="right")
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "score_distributions.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Plot 3: Confusion matrix ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["True Legit", "True Fraud"],
            annot_kws={"size": 16})
ax.set_title(f"Confusion Matrix (Test Set)\nROC-AUC={test_auc:.3f}  F1={test_f1:.3f}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Plot 4: Top-25 highest GNN scores ─────────────────────────────────────────
top25 = df_c_sorted.nlargest(25, "gnn_fraud_score")[
    ["name", "fraud_type", "gnn_fraud_score", "is_fraudulent"]
].reset_index(drop=True)
top25["short_name"] = top25["name"].str[:28]
colors = ["#e74c3c" if f else "#3498db" for f in top25["is_fraudulent"]]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(top25["short_name"][::-1], top25["gnn_fraud_score"][::-1], color=colors[::-1])
ax.axvline(THRESHOLD, color="black", linestyle="--", lw=1.5, label="Threshold")
ax.set_xlabel("GNN Fraud Probability")
ax.set_title("Top 25 Companies by GNN Fraud Score\n(Red=Actually Fraudulent, Blue=Legitimate)",
             fontsize=12, fontweight="bold")
ax.legend()
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top25_scores.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"         Plots saved → {OUTPUT_DIR}/")

# ── Final summary ─────────────────────────────────────────────────────────────
print(f"\n{'━'*70}")
print("  TRAINING COMPLETE")
print(f"{'━'*70}")
print(f"  ROC-AUC  : {test_auc:.4f}")
print(f"  PR-AUC   : {test_pr_auc:.4f}")
print(f"  F1 Score : {test_f1:.4f}")
print(f"  Precision: {test_prec:.4f}")
print(f"  Recall   : {test_rec:.4f}")
print(f"\n  Outputs saved to: {OUTPUT_DIR.resolve()}/")
print(f"    fraud_sage_model.pt      — saved model weights")
print(f"    gnn_predictions.csv      — per-company fraud scores")
print(f"    training_history.png     — loss / AUC / F1 curves")
print(f"    score_distributions.png  — score histograms by class")
print(f"    confusion_matrix.png     — confusion matrix")
print(f"    top25_scores.png         — top-25 highest risk companies")
print(f"{'━'*70}\n")