# Bankruptcy Prediction with Graph Neural Networks

**Georgia Tech CS 7643: Deep Learning, Summer 2026 (team project)**

Can treating companies as nodes in a graph help predict corporate bankruptcy? This project tests that idea on a highly imbalanced financial dataset. It compares two graph neural networks (GCN and GAT) against two strong non-graph baselines (XGBoost and an MLP).

> Built and run in **Google Colab**. The notebook downloads the dataset automatically.

---

## The problem

Bankruptcy prediction is hard because the data is extremely imbalanced: most companies stay solvent, and only a few fail. Standard classifiers judge each company on its own. We asked whether linking financially similar companies in a graph, and letting a model pass information between them, could pick up the warning signs of failure more reliably.

## Data

- **Taiwanese Bankruptcy Prediction** dataset ([UC Irvine ML Repository](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction))
- 6,819 companies (1999–2009), 95 financial features
- Only 220 companies are labeled bankrupt (about 3%)
- Loaded in the notebook with `ucimlrepo` (`fetch_ucirepo(id=572)`); no data files are stored in this repo

## Approach

- **Baselines:** XGBoost (randomized search, 15 configurations) and an MLP (random search, 30 configurations), both tuned on validation Macro F1
- **Graph models:** GCN and GAT (two graph layers each, with batch normalization added after every layer to keep training stable), adapted from the PyTorch Geometric examples
- **Graph construction:** companies connected by similarity of their scaled financial features, using two methods:
  - **K-nearest neighbors (KNN)**
  - **Radius-based** (all companies within distance *r*)
- **Leakage controls:** the feature scaler is fit on training data only, and validation and test labels are never seen during training
- **Imbalance handling:** class-weighted binary cross-entropy, decision threshold chosen on validation F1
- **Metrics:** Macro F1, PR-AUC, True Positive Rate (recall on bankrupt companies), and True Negative Rate

## Results (test set)

| Model | Macro F1 | PR-AUC | TPR | TNR |
|---|---|---|---|---|
| **XGBoost** | **0.706** | **0.442** | 0.364 | 0.989 |
| MLP | 0.692 | 0.340 | **0.515** | 0.967 |
| GCN (KNN) | 0.502 | 0.037 | 0.061 | 0.948 |
| GAT (KNN) | 0.492 | 0.028 | 0.000 | 1.000 |
| GCN (Radius) | 0.492 | 0.035 | 0.000 | 1.000 |
| GAT (Radius) | 0.492 | 0.030 | 0.000 | 1.000 |

**Key finding:** the non-graph baselines clearly outperformed every GNN. Three of the four GNN variants predicted every company as solvent. Our analysis points to a *minority dilution* effect: when a rare bankrupt company is surrounded by solvent neighbors, neighborhood aggregation smooths away its warning signs. A negative result, but a useful one: artificially built graphs don't automatically help on small, imbalanced tabular data.

Training and validation loss curves for each model are in [`loss_curves/`](loss_curves/).

## Engineering problems we hit (and how we fixed them)

- **Broken training pipeline:** PyTorch Geometric's `NeighborLoader` kept failing because of a mismatch between compiled dependencies (`pyg-lib` / `torch-sparse`) and the PyTorch version Colab provided. Since the graph is small (6,819 nodes), we switched both GNNs to full-batch training, which fixed the problem and removed the fragile dependency.
- **Out-of-memory crash:** the first radius (*r* = 10) produced an almost fully connected graph (about 4,700 neighbors per node). We measured graph density across candidate radius values and chose *r* = 3. Measuring node degree directly later showed that about 48% of nodes had no neighbors at that radius, which helped explain the radius models' weak results.

## Team and my role

Team: Daniel Findley, Robert Hughes, Daniel Viteri, and Darius Richardson.

**My contributions (Darius Richardson):**
- Diagnosed and fixed the broken GCN training pipeline (dependency conflict) and moved GCN and GAT to full-batch training
- Fixed a variable-naming bug that caused GNN results to silently overwrite one another
- Added radius-based graph construction for GCN and GAT
- Diagnosed the radius-graph memory crash by measuring graph density, and the resulting performance gap by measuring node degree
- Added TPR/TNR reporting across all six models
- Wrote the Approach and Experiments & Results sections of the report

## How to run

1. Open `CS7643_FinalProject_ForeclosureForecasters.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run all cells. The notebook installs `ucimlrepo` and `torch_geometric` and downloads the dataset.

To run locally instead, install the packages in `requirements.txt` and skip the Colab-specific cells.

## Tech

Python · PyTorch · PyTorch Geometric · XGBoost · scikit-learn · pandas · NumPy · Matplotlib · Google Colab
