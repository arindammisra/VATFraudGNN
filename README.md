# VAT Fraud Detection using Graph Neural Networks on Neo4j

A complete end-to-end demonstration of detecting VAT fraud using **Graph Neural Networks (GraphSAGE)** on **Neo4j Desktop**, from synthetic data generation through model training to graph-native scoring.

---

## 📁 Project Structure

```
vat_fraud_gnn/
├── requirements.txt                ← Python dependencies
├── 01_generate_synthetic_data.py   ← Synthetic EU VAT fraud data generator
├── 02_load_to_neo4j.py             ← Loads CSV data into Neo4j property graph
├── 03_cypher_exploration.cypher    ← Cypher queries for Neo4j Browser
├── 04_train_gnn.py                 ← GraphSAGE model training + evaluation
├── 05_visualise_results.py         ← Dashboard, t-SNE, feature importance
├── data/                           ← Generated CSV files (created in Step 1)
│   ├── companies.csv
│   ├── transactions.csv
│   ├── ownership.csv
│   └── fraud_networks.csv
└── outputs/                        ← Model artefacts + plots (created in Step 4)
    ├── fraud_sage_model.pt
    ├── gnn_predictions.csv
    ├── gnn_dashboard.png
    ├── tsne_embeddings.png
    └── ...
```

---

## 🔑 Fraud Types Modelled

| Type | Description | Key Signal |
|------|-------------|------------|
| **Carousel / MTIC** | Goods cycle A→B→C→A across EU borders; missing trader disappears with VAT | Circular transaction chains, intra-EU zero-rating |
| **Shell Networks** | Webs of newly-registered companies concealing beneficial ownership | CONTROLS chains, low employees, new registration |
| **Invoice Fraud** | Phantom or inflated invoices to generate false input-tax credits | Large round amounts, no corresponding goods |
| **Contra Trading** | Broker offsets VAT liability against fraudulent repayment claims | Cross-links to carousel members, offsetting VAT positions |

---

## 🛠 Prerequisites

### Neo4j Desktop
1. Download Neo4j Desktop from https://neo4j.com/download/
2. Create a new DBMS (Neo4j 5.x)
3. Start the DBMS
4. Create a new database named **`vatfraud`** (or use the default `neo4j` database)
5. Note your bolt URI (default: `bolt://localhost:7687`) and password

### Python
- Python 3.10+
- PyTorch 2.3+ (CPU is fine for this dataset size)
- PyTorch Geometric 2.5+

---

## 🚀 Quick Start

### Step 0 — Install dependencies
```bash
pip install -r requirements.txt

# PyTorch Geometric requires extra index:
pip install torch-geometric \
    --extra-index-url https://data.pyg.org/whl/torch-2.3.0+cpu.html
```

### Step 1 — Generate synthetic VAT fraud data
```bash
python GNN1 Generate Synthetic data.py
```
Creates realistic EU VAT ecosystem with ~550 companies, ~10,000 transactions, and four fraud pattern types. Outputs CSVs to `./data/`.

**Output preview:**
```
Total companies: 556  (420 legit + 136 fraud)
Total transactions: 10,432  (fraud: 3,821 | legit: 6,611)
Fraud networks: 41 (35 carousel rings + 6 shell networks)
```

### Step 2 — Load into Neo4j
```bash
# First update the connection settings in the script:
# NEO4J_URI      = "bolt://localhost:7687"
# NEO4J_PASSWORD = "your-password"
# NEO4J_DB       = "vatfraud"

python GNN2 Load to neo4j.py
```

Creates the full property graph:
- **5 node types**: Company, Industry, TaxAuthority, FraudNetwork (+ FraudCompany label)
- **5 relationship types**: SELLS_TO, CONTROLS, OPERATES_IN, REGISTERED_IN, MEMBER_OF

### Step 3 — Explore the graph in Neo4j Browser
Open http://localhost:7474 and run the queries from `Cypher Queries GNN1 neo4j.txt`.

Try these to start:
```cypher
// See the whole graph schema
CALL db.schema.visualization()

// Visualise a carousel fraud ring
MATCH (c:Company)-[:MEMBER_OF]->(fn:FraudNetwork)
WHERE fn.fraud_type = 'carousel_mtic'
WITH fn LIMIT 1
MATCH (c)-[:MEMBER_OF]->(fn)
MATCH (c)-[r:SELLS_TO]->(b)-[:MEMBER_OF]->(fn)
RETURN c, r, b, fn

// Shell network with ownership chains
MATCH (fn:FraudNetwork {fraud_type: 'shell_network'})
WITH fn LIMIT 1
MATCH (c:Company)-[:MEMBER_OF]->(fn)
OPTIONAL MATCH (c)-[ctrl:CONTROLS]->(c2:Company)-[:MEMBER_OF]->(fn)
RETURN c, ctrl, c2, fn
```

### Step 4 — Train the GNN
```bash
# Update NEO4J_PASSWORD in the script first
python GNN3 Train GNN.py
```

The pipeline:
1. Pulls all company + transaction data
2. Builds a 25-feature node matrix (financial + behavioural + structural)
3. Constructs the bidirectional edge index from SELLS_TO + CONTROLS
4. Trains **3-layer GraphSAGE** with skip connections and weighted cross-entropy
5. Evaluates on held-out test set
6. Writes GNN fraud scores back to each Company node in Neo4j
7. Saves model checkpoint and diagnostic plots

**Expected output:**
```
Test Metrics:
  ROC-AUC          ≈ 0.95
  PR-AUC           ≈ 0.91
  F1 Score         ≈ 0.87
  Precision        ≈ 0.89
  Recall           ≈ 0.85
```

### Step 5 — Visualise results
```bash
python GNN4 Visualize results.py
```

Produces:
- `gnn_dashboard.png` — 8-panel analytics dashboard
- `tsne_embeddings.png` — node embedding space (t-SNE)
- `analysis_summary.json` — machine-readable metrics

---

## 🧠 Graph Neural Network Architecture

```
Input Features (25 dims)
    │
    ├── Numerical (23): company_age_days, employees, annual_turnover,
    │       credit_score, filed_vat_returns, total_sales_amount,
    │       vat_net_position, cross_border_ratio, rapid_growth_flag ...
    └── Categorical (2): country (label-encoded), industry_code

SAGEConv Layer 1 (25 → 128) + BatchNorm + ReLU + Dropout(0.4)
    │     ↓ aggregates from 1-hop neighbours (buyers/sellers/controlled)
SAGEConv Layer 2 (128 → 128) + BatchNorm + ReLU + Dropout
    │
SAGEConv Layer 3 (128 → 128) + BatchNorm + ReLU + Dropout
    │
    ├── Skip connection: Linear(25 → 128) from raw input
    │
Concat [SAGE output | Skip] → (256 dims)
    │
MLP Classifier:
    Linear(256→128) → ReLU → Dropout
    Linear(128→64)  → ReLU → Dropout
    Linear(64→2)    → Softmax
    │
Fraud Probability ∈ [0, 1]
```

### Why GraphSAGE for fraud detection?
- **Inductive**: can score new companies never seen during training
- **Neighbourhood aggregation**: captures guilt-by-association (trading with fraudsters raises your score)
- **Scalable**: samples fixed-size neighbourhood, not the full graph
- **Skip connections**: preserves raw financial features alongside structural signals

---

## 🔍 Key Graph Fraud Signals

The GNN learns to combine these signals from node features AND graph structure:

| Signal | Type | Fraud Indicator |
|--------|------|-----------------|
| `vat_net_position` | Node | Large negative → claiming more VAT back than charged |
| `company_age_days` | Node | Very new + high turnover = suspicious rapid growth |
| `filed_vat_returns` | Node | < 4 returns in 2 years = missing trader pattern |
| `cross_border_ratio` | Node | Near 1.0 = almost entirely intra-EU (zero-rated) |
| `missing_trader` | Node | Confirmed missing trader flag |
| Circular SELLS_TO | Edge | A→B→C→…→A patterns = carousel |
| CONTROLS depth | Edge | Long ownership chains = shell network layering |
| Neighbour fraud score | Graph | High-scoring neighbours elevate your own score |

---

## 🔍 Post-Training Cypher Queries

After training, these queries use the GNN scores written back to Neo4j:

```cypher
// Top 20 highest-risk companies identified by GNN
MATCH (c:Company)
WHERE c.gnn_fraud_score IS NOT NULL
RETURN c.name, c.country, c.fraud_type,
       round(c.gnn_fraud_score, 4) AS GNNScore,
       c.is_fraudulent AS ActualFraud
ORDER BY c.gnn_fraud_score DESC LIMIT 20

// False negatives: fraud companies the model missed
MATCH (c:FraudCompany)
WHERE c.gnn_predicted_fraud = false
RETURN c.name, c.fraud_type, c.gnn_fraud_score

// High-risk legitimate companies (investigation leads)
MATCH (c:Company)
WHERE c.is_fraudulent = false AND c.gnn_fraud_score > 0.70
RETURN c.name, c.vat_number, c.country, c.gnn_fraud_score
ORDER BY c.gnn_fraud_score DESC
```

---

## 📊 Neo4j Graph Data Science (Optional Extension)

If you have the **GDS plugin** installed, you can run community detection on top of the GNN scores:

```cypher
// Project the graph
CALL gds.graph.project('vatGraph', 'Company',
  {SELLS_TO: {orientation: 'UNDIRECTED'},
   CONTROLS: {orientation: 'UNDIRECTED'}})

// Louvain community detection (finds fraud clusters)
CALL gds.louvain.stream('vatGraph')
YIELD nodeId, communityId
WITH gds.util.asNode(nodeId) AS c, communityId
RETURN communityId,
       count(c) AS Size,
       sum(CASE WHEN c.is_fraudulent THEN 1 ELSE 0 END) AS FraudCount,
       avg(c.gnn_fraud_score) AS AvgGNNScore
ORDER BY FraudCount DESC LIMIT 15

// PageRank on the transaction graph (identifies orchestrators)
CALL gds.pageRank.stream('vatGraph')
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS c, score
RETURN c.name, c.fraud_type, c.is_fraudulent, round(score, 4) AS PageRank
ORDER BY PageRank DESC LIMIT 20
```

---

## 🎨 Neo4j Bloom Visualisation

In **Neo4j Bloom** (included with Neo4j Desktop):
1. Open Bloom → Select the `vatfraud` database
2. Create a **perspective** with these node categories and colours:
   - `FraudCompany` → 🔴 Red  
   - `Company` (legitimate) → 🔵 Blue
   - `FraudNetwork` → 🟠 Orange
   - `TaxAuthority` → 🟣 Purple
   - `Industry` → 🟢 Green
3. Add a **size rule**: scale Company node size by `gnn_fraud_score`
4. Use **Explore mode** to search: `"Show me all carousel_mtic fraud networks"`
5. Use **Shortest Path** to trace fund flows between two companies

---

## 📖 References

- [GraphSAGE — Hamilton et al. (2017)](https://arxiv.org/abs/1706.02216)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [Neo4j GDS — Graph Data Science Library](https://neo4j.com/docs/graph-data-science/)
- [HMRC: Tackling VAT fraud](https://www.gov.uk/government/publications/measuring-tax-gaps)
- [MTIC / Carousel Fraud — OLAF EU](https://anti-fraud.ec.europa.eu/)
