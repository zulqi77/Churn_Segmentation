# Customer Segmentation-Driven Churn Prediction

A two-phase machine learning pipeline that uses **unsupervised customer segmentation** to improve **supervised churn prediction** on the IBM Telco dataset.

> **Hypothesis:** Behavioural segmentation reveals latent customer structure that individual features cannot capture alone, and using cluster identity as an engineered feature improves churn prediction.

---

## Overview

The project answers one question: *does adding cluster-based customer segments — discovered without churn labels — improve a churn classifier?*

- **Phase 1 — Segmentation (unsupervised):** K-Means groups customers into behavioural segments.
- **Bridge:** the cluster label is injected as a new engineered feature.
- **Phase 2 — Prediction (supervised):** six classifiers are trained and compared with and without the segment feature.

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers × 21 features. Binary target (`Churn`), 26.5% positive class.

## Pipeline

**Phase 1 — K-Means clustering** on `tenure` and `MonthlyCharges` (the only two valid continuous features). Optimal `K = 4` chosen unanimously by Elbow, Silhouette (0.478), and Davies-Bouldin (0.69).

| Cluster | Profile | Avg Tenure | Avg Monthly | Churn Rate |
|:---:|---|:---:|:---:|:---:|
| 0 | New budget customers | 10.5 mo | \$32 | 24.5% |
| 1 | Loyal premium customers | 58.7 mo | \$93 | 15.6% |
| 2 | **High-risk new subscribers** | 14.8 mo | \$81 | **49.2%** |
| 3 | Long-tenure loyal customers | 54.1 mo | \$34 | **4.8%** |

A **10× churn spread** across segments — discovered with zero use of churn labels.

**Phase 2 — Supervised classification.** Six models (Decision Tree, KNN, SVM, Random Forest, Logistic Regression, AdaBoost) trained in three stages: Baseline → Enriched (with segment) → Tuned (GridSearchCV, 5-fold CV). Class imbalance handled with `class_weight='balanced'`.

## Results

| Model | F1 (Tuned) | ROC-AUC |
|---|:---:|:---:|
| Decision Tree | 0.621 | 0.814 |
| KNN | 0.577 | 0.815 |
| SVM | 0.615 | 0.815 |
| Random Forest | 0.628 | 0.839 |
| **Logistic Regression** | **0.618** | 0.841 |
| AdaBoost | 0.593 | **0.843** |

**Final model: Tuned Logistic Regression** — F1 = 0.618, ROC-AUC = 0.841, Accuracy = 74.2%.

The segment feature gave the biggest lift to models that can't learn interactions internally (KNN +0.011 F1, Logistic Regression +0.002 F1), confirming the hypothesis.

## Repository Structure

```
.
├── ML_Project_Churn_Segmentation.ipynb   # full analysis
├── figures/                              # generated plots
└── README.md
```
