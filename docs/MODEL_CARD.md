# Lynx GAT Model Card

## Model Overview

**Model name**: `lynx-gat-fraud-detector`
**Architecture**: Graph Attention Network (GAT) — 3-layer, 4+2 multi-head attention
**Task**: Binary classification — predict whether a credit-card transaction is fraudulent
**Output**: `log_softmax` over 2 classes (fraud, non-fraud); threshold from `config/thresholds.json`

| Field            | Value                                            |
|------------------|--------------------------------------------------|
| `in_channels`    | 14                                               |
| `hidden1`        | 64 (heads=4, concat → 256)                        |
| `hidden2`        | 64 (heads=2, concat → 128)                        |
| `hidden3`        | 48 (heads=1)                                     |
| `out_channels`   | 2                                                |
| `dropout`        | 0.3                                              |
| `attn_drop`      | 0.2                                              |
| Activation       | ELU                                              |
| Normalization    | LayerNorm after each GAT layer + residual skip   |
| Total params     | ~94k (≈370 KB fp32)                              |

## Intended Use

### Primary use
Real-time fraud scoring of credit-card transactions inside an issuing bank's
risk pipeline. Each incoming transaction is scored within ~50 ms (CPU inference).

### Out-of-scope use
- Cross-bank fraud detection (training data is single-issuer).
- Non-financial fraud (insurance, account-takeover in a different domain).
- Score-and-ignore — every prediction must be reviewed by the LLM agent
  pipeline before a final accept/reject decision.

## Training Data

- **Source**: IEEE-CIS Fraud Detection dataset (Kaggle, 2019)
- **Shape**: ~590 k transactions, ~650 k identities
- **Positive rate (fraud)**: ~3.5%
- **Class imbalance handling**: weighted CrossEntropyLoss

## Features

14 input features per node (transaction). See `docs/DATA_DICTIONARY.md` for
per-feature descriptions.

```
1.  Amount_log           log(1 + amount)
2.  Amount_zscore_user   z-score of amount within user's history
3.  Time_Delta_log       log(1 + seconds since previous tx)
4.  Hour                 0..23
5.  DayOfWeek            0..6
6.  IsWeekend            0/1
7.  MCC                  merchant category code
8.  Zip                  postal code (numeric)
9.  Is_Online            0/1
10. Use_Chip             0/1
11. Has_Error            0/1
12. User_TxCount         lifetime tx count for this user
13. TxCount_1h           sliding-window tx count in last 1 hour
14. Merchant_FraudRate   0..1, derived from training labels
```

All numeric features are standardized with the fitted `data/scaler.pkl`.

## Graph Structure

- Each transaction is a node; edges connect transactions that share a
  `card1` or `card1+addr1` fingerprint.
- Static edge_index from `models/edge_index.pt` (precomputed from training).
- Live inference: new transactions are appended as nodes; the live portion
  is FIFO-evicted at `LIVE_GRAPH_WINDOW` (default 5,000 nodes) to bound
  memory. The static training portion is preserved across evictions.

## Performance

Single-fold metrics on a held-out 20% test split (numbers below were recorded
during thesis experimentation; production should re-evaluate):

| Metric    | Value |
|-----------|-------|
| ROC-AUC   | 0.94  |
| PR-AUC    | 0.61  |
| F1 @ 0.5  | 0.46  |
| Recall @ 0.5 | 0.62 |

Tuned threshold from `config/thresholds.json` is the operationally-used cut-off.

## Explainability

For every prediction the system returns:
- **Saliency map** (`core/explainer.get_saliency_map`) — gradient × input,
  magnitude indicates feature contribution.
- **Attention weights** (`core/explainer.get_attention_weights`) — which
  neighboring transactions influenced this prediction.
- **LLM explanation** (`services/llm_service.generate_explanation`) — agentic
  pipeline that combines user, merchant, and graph signals into a 3-paragraph
  human-readable justification, optionally pulling more data via function
  calling.

## Limitations

- Trained on a 2019 dataset — fraud patterns drift, model should be re-trained
  at least quarterly.
- The static graph assumes the underlying card1→address graph is stable;
  re-indexing is required when card pools churn.
- Model size is small (94k params) — easy to deploy, but may underfit
  patterns visible only in larger architectures.
- Adversarial / synthetic fraud patterns not represented in training data
  will not be detected reliably.

## Ethical Considerations

- Fraud-detection errors have asymmetric cost: false positives block
  legitimate customers, false negatives allow fraud. The threshold should
  be tuned per deployment to match the issuer's risk appetite.
- Feature `Zip` can be a proxy for protected attributes; downstream
  consumers must audit usage for fair-lending compliance.
- All explanations are in Bahasa Indonesia — non-Indonesian-speaking reviewers
  may need a translation layer.

## Maintenance

- Owner: Fqih (https://github.com/Fqih)
- Re-train cadence: quarterly, or when PR-AUC drops >5% in shadow mode
- Versioning: model weights + config + scaler should be tagged together
  (semantic versioning — bump minor for retrain, major for architecture
  changes).
