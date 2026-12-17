# Titanic Survival Prediction — Logistic Regression

Predicting passenger survival on the Titanic with a plain logistic regression. The notebook goes step by step: look at the data, clean it, explore it, split it before touching any statistic, then compare a dummy baseline against the model, tune the decision threshold and read the coefficients.

## Dataset

`titanic.csv`, included in this repo so the notebook runs as is.

- 891 rows, 12 columns: `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`.
- Target `Survived`: 549 passengers died (61.62%) and 342 survived (38.38%).
- Missing values: `Cabin` 687 (77.10%), `Age` 177 (19.87%), `Embarked` 2 (0.22%).
- No duplicate rows.

## Pipeline

The notebook follows this order.

1. **Inspection** — shape, dtypes, missing values, unique values in the text columns, summary statistics, target balance, duplicate check.
2. **Basic cleaning** — `PassengerId` and `Name` dropped as unique identifiers with no predictive value, then whitespace stripped and text lowercased so values like `Male` and `male ` are not treated as separate categories. These are fixed rules with no statistics behind them, so they run before the split.
3. **EDA** — histograms and skewness for `Age`, `SibSp`, `Parch` and `Fare`, box plots for outliers, category counts for `Pclass`, `Sex` and `Embarked`, and the class balance.
4. **Stratified train/test split** — 80/20, giving 712 training rows and 179 test rows, with the class proportions preserved (61.7/38.3 in train, 61.5/38.5 in test). Every statistic-based step after this is fitted on the training set only.
5. **Missing values** — `Cabin` dropped (77.5% missing in the training set) and `Ticket` dropped (high cardinality, mixed formats), then `Age` imputed with the training median and `Embarked` with the most frequent training category.
6. **Outlier analysis** — for `Age`, `SibSp`, `Parch` and `Fare`: skewness, IQR outliers and Z-score outliers (`|Z| > 3`), reported as a table. The extreme tails are measured rather than removed, so the baseline model is judged on the data as it is.
7. **One-hot encoding** — `Sex`, `Embarked` and `Pclass` with `drop="first"` to avoid multicollinearity, fitted on the training set.
8. **Scaling** — `StandardScaler` on `Age`, `SibSp`, `Parch` and `Fare`, leaving the one-hot columns as 0/1.
9. **Dummy baseline** — `DummyClassifier(strategy="most_frequent")`, which always predicts the majority class.
10. **Logistic regression** — `max_iter=1000`, `random_state=42`.
11. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report and ROC curve on the test set.
12. **Threshold tuning** — precision, recall, F1 and accuracy across thresholds from 0.3 to 0.7.
13. **Coefficient interpretation** — coefficients and odds ratios per feature, plotted.

## Results

On the 179 held-out test passengers:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy baseline (majority class) | 0.6145 | — | — | — | — |
| Logistic regression (threshold 0.5) | **0.7989** | 0.7797 | 0.6667 | 0.7188 | 0.8436 |

The model beats the baseline by 18 points of accuracy, and ROC-AUC 0.84 says it separates the two classes well across thresholds.

Per class, from the classification report: 110 non-survivors with precision 0.81 and recall 0.88, and 69 survivors with precision 0.78 and recall 0.67. Recall is the weaker side, so about a third of the passengers who actually survived are missed at the default threshold.

## Threshold tuning

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.30 | 0.7709 | 0.6707 | 0.7971 | 0.7285 |
| 0.40 | 0.8101 | 0.7612 | 0.7391 | **0.7500** |
| 0.45 | 0.7877 | 0.7541 | 0.6667 | 0.7077 |
| 0.50 | 0.7989 | 0.7797 | 0.6667 | 0.7188 |
| 0.60 | 0.7989 | 0.8511 | 0.5797 | 0.6897 |
| 0.70 | 0.7877 | 0.8974 | 0.5072 | 0.6481 |

Lowering the threshold to 0.40 gives the best F1 (0.75) and the best accuracy (0.81) of the six, at the cost of precision. Raising it to 0.70 buys precision 0.90 while missing half the survivors. The default 0.5 is not the best operating point for this problem.

## What the coefficients say

Sorted by coefficient, with the odds ratio for each feature:

| Feature | Coefficient | Odds ratio |
|---|---|---|
| Embarked_q | 0.2287 | 1.2569 |
| Fare | 0.1747 | 1.1909 |
| Parch | -0.0699 | 0.9325 |
| SibSp | -0.2607 | 0.7705 |
| Embarked_s | -0.4385 | 0.6450 |
| Age | -0.4689 | 0.6257 |
| Pclass_2 | -0.7349 | 0.4796 |
| Pclass_3 | -1.9197 | 0.1467 |
| Sex_male | -2.5298 | 0.0797 |

`Sex_male` dominates everything else: being male multiplies the odds of survival by about 0.08. Ticket class follows, with third class at 0.15 against first class. Age and fare are smaller effects, and the family columns (`SibSp`, `Parch`) are close to neutral.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open the notebook and run all cells. Keep `titanic.csv` in the same folder as the notebook; the split uses `random_state=42`, so the numbers above reproduce.

## Files

```
.
├── LogisticRegression.ipynb   # the full analysis
├── titanic.csv                # the dataset
├── requirements.txt
└── README.md
```
