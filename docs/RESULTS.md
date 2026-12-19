# Experiment results

How the bundled GAT was trained and how it compares to two baselines. The
training code and outputs are in [notebooks/Final_Notebook.ipynb](notebooks/Final_Notebook.ipynb).

## Setup

| Item | Value |
|---|---|
| Dataset | IBM credit-card transactions (24,386,900 rows, 0.12% fraud, 29,757 fraud rows) |
| Sample | all fraud rows + 5x random non-fraud (148,785) = 178,542 rows, **16.67% fraud** |
| Split | 70 / 15 / 15 (train / validation / test), seed 42; test = 26,782 nodes |
| Features | 14 (see [MODEL_CARD.md](MODEL_CARD.md)); scaler fitted on the training split only |
| Graph | One node per transaction. Edges: 10 feature-space nearest neighbours (FAISS) plus the 10 previous transactions of the same user, both directions, deduplicated |
| Loss / optimiser | Focal loss (gamma 2) with class weights, AdamW, early stopping on validation F1 |
| Models | GCN, GAT (3 layers, heads 4 and 2), GraphSAGE |

## Test-set metrics

Figures from the final runs:

![Metrics comparison](assets/results/metrics_comparison.png)

![ROC curves](assets/results/roc_curves.png)

| Model | Precision | Recall | F1 | AUPRC | ROC-AUC |
|---|---|---|---|---|---|
| GCN | 0.641 | 0.780 | 0.704 | 0.785 | 0.941 |
| **GAT** | **0.953** | **0.914** | **0.933** | **0.977** | **0.992** |
| GraphSAGE | 0.910 | 0.896 | 0.903 | 0.960 | 0.986 |

The notebook committed here is an earlier run of the same pipeline. Its
outputs differ slightly (GAT: precision 0.9565, recall 0.9364, F1 0.9463,
AUPRC 0.9817, ROC-AUC 0.9939; GCN: F1 0.8222). The decision threshold
shipped in `config/thresholds.json` (0.7536) comes from that run. Treat the
table above as the reported result and re-run the notebook to reproduce.

## Read these numbers with care

- **The test set is balanced by construction (16.67% fraud), not the real
  0.12%.** At real prevalence, precision would be far lower than reported
  because false positives scale with the huge non-fraud class. Do not expect
  0.95 precision in production.
- The split is random over transactions, so a user's transactions can appear in
  both train and test, and neighbouring nodes share information. A time-based
  split would be a stricter test.
- Merchant fraud rate is computed from training labels only, but it is a strong
  feature; check that your own data can supply it before relying on the score.
- One run per model, no confidence intervals.
- `python -m scripts.evaluate` scores the shipped model on your own labelled
  history for a check closer to your real conditions.
