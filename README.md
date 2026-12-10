# Supplier Selection: Hybrid MCDM (AHP–TOPSIS) & Machine Learning

Code for the final assignment of the course **"Modern Techniques in Forecasting and Modeling"**
(MSc in Statistics, Actuarial & Financial Mathematics, University of the Aegean, academic year 2024–2025).

The project combines multi-criteria decision making (MCDM) with supervised machine learning to
classify suppliers as **good** or **not good**, and compares how well **traditional** and
**green** criteria predict that label.

## Pipeline overview

```
Synthetic dataset (5,000 suppliers, 8 criteria)
        │
        ▼
AHP weights (PriEsT)  ──►  TOPSIS closeness score  ──►  binary label (top 20% = good)
        │
        ├── Traditional criteria ──► Logistic Regression (Undersampling / SMOTE) + MLPs
        └── Green criteria       ──► Logistic Regression (Undersampling / SMOTE) + MLPs
                                            │
                                            ▼
                         Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
```

## Dataset

The dataset is synthetic, generated with `sklearn.datasets.make_blobs` (5,000 samples, 8 features,
`random_state=42`). Continuous features are rescaled with min–max scaling to realistic ranges.
Categorical features are drawn with fixed probabilities.

| Group | Criterion | Range / values | Type |
|---|---|---|---|
| Traditional | `price_eur` | 5 – 200 € | continuous, cost |
| Traditional | `delivery_days` | 1 – 45 days | integer, cost |
| Traditional | `quality_score` | 50 – 99 | continuous, benefit |
| Traditional | `availability_rate` | 70 – 100 % | continuous, benefit |
| Traditional | `customer_service_level` | {1, 2, 3}, p = {0.20, 0.50, 0.30} | ordinal, benefit |
| Green | `iso_14001` | {0, 1}, p = {0.40, 0.60} | binary, benefit |
| Green | `recycling_rate_pct` | 10 – 95 % | continuous, benefit |
| Green | `energy_kwh_per_unit` | 0.2 – 8.0 kWh/unit | continuous, cost |

## Methodology

1. **AHP (PriEsT).** Criteria weights are derived from pairwise comparisons on Saaty's 1–9 scale.
   Weights used in TOPSIS:

   | price | delivery | quality | availability | customer service | ISO 14001 | recycling | energy |
   |---|---|---|---|---|---|---|---|
   | 0.263 | 0.263 | 0.158 | 0.148 | 0.064 | 0.050 | 0.031 | 0.023 |

2. **TOPSIS.** Vector normalisation, weighting, ideal and anti-ideal solutions, distances
   D⁺ / D⁻, and closeness coefficient C* ∈ [0, 1] for each supplier.
3. **EDA.** Descriptive statistics, distributions, boxplots, Pearson/Spearman correlations, pairplots.
4. **Labeling.** Suppliers with closeness at or above the 80th percentile are labeled good (1);
   the rest are labeled 0. Class ratio 80/20 (4,000 / 1,000).
   Features are split into a Traditional set (with one-hot encoded `customer_service_level`) and a Green set.
5. **Logistic Regression.** Stratified 70/30 split; balancing of the training set by random
   undersampling or SMOTE (k = 5); `StandardScaler → LogisticRegression(solver="liblinear")` pipeline;
   `GridSearchCV` over C ∈ {0.1, 0.6, …, 4.6} with `RepeatedStratifiedKFold` (5 splits × 3 repeats);
   scoring on Accuracy, ROC-AUC and log-loss, refit on Accuracy. The test set stays imbalanced.
6. **Neural networks (Keras MLPs).** Stratified 70/30 split, standardisation, 20% validation split.

   | Model | Layers | Activation | Optimizer | Loss | Epochs | Batch |
   |---|---|---|---|---|---|---|
   | Baseline | 12 → 8 → 1 | ReLU / sigmoid | Adam | binary cross-entropy | 100 | 10 |
   | v2 | 32 → 16 → 8 → 1 | tanh / sigmoid | SGD | binary cross-entropy | 150 | 20 |
   | v3 | 16 → 8 → 1, Dropout 0.2 | ReLU / sigmoid | Adam | binary cross-entropy | 200 | 5 |
   | v4 | 12 → 8 → 1 | ReLU / linear | Adam | MSE | 120 | 10 |

## Results (test set, n = 1,500)

**Logistic Regression**

| Criteria | Balancing | Best C | Accuracy | F1 (class 1) | ROC-AUC |
|---|---|---|---|---|---|
| Traditional | Undersampling | 3.1 | 0.985 | 0.96 | 1.000 |
| Traditional | SMOTE | 4.6 | 0.989 | 0.97 | 1.000 |
| Green | Undersampling | 0.1 | 0.708 | 0.52 | 0.693 |
| Green | SMOTE | 1.1 | 0.676 | 0.48 | 0.682 |

**MLPs**

| Criteria | Baseline | v2 | v3 | v4 (MSE) |
|---|---|---|---|---|
| Traditional – accuracy | 0.9947 | 0.9967 | 0.9933 | 0.9947 |
| Green – accuracy | 0.9940 | 0.9947 | 0.9960 | 0.9987 |

ROC-AUC ≈ 1.000 for all MLP variants.

## Limitations

- The data are synthetic; results on real supplier data may differ.
- The label is a deterministic function of the same criteria used as features, so high
  separability is expected, especially for the criteria with the largest AHP weights.
- The MLP notebooks read the `Traditional` and `Green` sheets and drop only `label`, so the
  TOPSIS `Closeness` column remains among the inputs. Since the label is a threshold on
  `Closeness`, the MLP scores are not comparable with the Logistic Regression scores, which
  exclude `Closeness`.
- SMOTE and undersampling are applied before cross-validation, so CV scores are computed on
  resampled folds. Applying resampling inside each fold (e.g. an `imblearn` pipeline) gives a
  more reliable estimate.
- `customer_service_level` and `iso_14001` are drawn with `np.random.choice` without a seed,
  so these two columns are not exactly reproducible.

## Repository structure

| Notebook | Content |
|---|---|
| `0.libraries.ipynb` | Package installation |
| `1.Making my Dataset - Synthetic datasets.ipynb` | Synthetic dataset → `suppliers_dataset.xlsx` |
| `2.TOPSIS for scoring with weights from PriEST (AHP).ipynb` | TOPSIS scoring → `suppliers_with_scores.xlsx` |
| `3.EDA on suppliers.ipynb` | Exploratory data analysis |
| `4.binary label target y & slpit dataset in traditional n green criteria.ipynb` | Labeling, Traditional / Green split |
| `5.LG Traditional Undersampling.ipynb` | Logistic Regression, Traditional, undersampling |
| `6. LG Gr Undersampling.ipynb` | Logistic Regression, Green, undersampling |
| `7.LG Tradional SMOTE.ipynb` | Logistic Regression, Traditional, SMOTE |
| `8.LG Green SMOTE.ipynb` | Logistic Regression, Green, SMOTE |
| `9.MLP Traditional.ipynb` | MLPs, Traditional criteria |
| `10.MLP Green.ipynb` | MLPs, Green criteria |

## How to run

Requirements: Python 3, `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `tensorflow`/`keras`,
`matplotlib`, `seaborn`, `openpyxl`.

```bash
pip install pandas numpy scikit-learn imbalanced-learn tensorflow matplotlib seaborn openpyxl
```

Run the notebooks in numerical order (0 → 10). Notebooks 1, 2 and 4 create the Excel files
that the later notebooks read.

## References

- Saaty, T. L. (1980). *The Analytic Hierarchy Process.* McGraw-Hill.
- Hwang, C. L., & Yoon, K. (1981). *Multiple Attribute Decision Making: Methods and Applications.* Springer.
- Hamdan, S., & Cheaitou, A. (2017). Supplier selection and order allocation with green criteria: An MCDM and multi-objective optimization approach. *Computers & Operations Research*, 81, 282–304.

## Author

Angeliki Moschopoulou
