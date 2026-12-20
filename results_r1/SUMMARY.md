# Results of the revision

Values are percentages on the test split, mean ± standard deviation over the seeds (or folds). FAR = false alarms among normal flows; lower is better. MCC is raw.

How to read the comparisons:

- Differences are paired: same splits, and only the test flows that both methods were evaluated on. Intervals and p-values use the corrected resampled t test (Nadeau & Bengio, 2003), because the splits overlap; p-values are Holm-adjusted inside each table.
- The second interval is a bootstrap over whole host pairs of one split, because flows of one session are not independent.
- An interval that contains 0 means that no difference was detected. It does not show that two methods are equivalent.

## Duplicates and overlap between the splits

| Protocol | Records | Train | Validation | Test | Identical vectors train-test | Identical after encoding (any pair of splits) | Test flows with a training twin except duration | Test groups seen in training |
|---|---|---|---|---|---|---|---|---|
| exact | 93,720 | 67,478 | 7,446 | 18,599 | 0 | 0 | 16,264 | not grouped |
| strict | 14,496 | 10,436 | 1,155 | 2,884 | 0 | 0 | 0 | not grouped |
| session | 14,496 | 10,380 | 1,215 | 2,889 | 0 | 0 | 0 | 0 |
| host | 14,496 | 10,437 | 1,154 | 2,898 | 0 | 0 | 0 | 0 |

First version of the paper: 24,654 of 42,209 test flows (58.4 %) had an identical vector in training.

## Main comparison

### Protocol `exact`: one record per feature vector (duplicates removed before the split)

5 seeds, about 18,596 test flows each.

| Method | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|
| HistGB (tuned) | 99.75 ± 0.07 | 99.67 ± 0.09 | 99.77 ± 0.06 | 99.89 ± 0.03 | 0.67 ± 0.17 | 0.9934 ± 0.0017 | 99.990 ± 0.004 | 47.0 ± 12.2 |
| Random Forest (tuned) | 99.71 ± 0.04 | 99.62 ± 0.06 | 99.71 ± 0.03 | 99.90 ± 0.04 | 0.84 ± 0.10 | 0.9924 ± 0.0012 | 99.973 ± 0.019 | 53.6 ± 8.4 |
| Random Forest | 99.68 ± 0.04 | 99.59 ± 0.05 | 99.68 ± 0.04 | 99.90 ± 0.02 | 0.94 ± 0.11 | 0.9917 ± 0.0010 | 99.975 ± 0.018 | 58.6 ± 6.8 |
| HistGB | 99.68 ± 0.03 | 99.58 ± 0.04 | 99.72 ± 0.03 | 99.86 ± 0.01 | 0.81 ± 0.10 | 0.9917 ± 0.0008 | 99.984 ± 0.006 | 58.8 ± 5.7 |
| **Proposed (federated classifier)** | 99.68 ± 0.04 | 99.57 ± 0.05 | 99.75 ± 0.05 | 99.81 ± 0.03 | 0.72 ± 0.14 | 0.9915 ± 0.0011 | 99.984 ± 0.006 | 60.4 ± 7.6 |
| All stages federated, IID | 99.65 ± 0.03 | 99.54 ± 0.04 | 99.72 ± 0.06 | 99.81 ± 0.03 | 0.82 ± 0.16 | 0.9907 ± 0.0009 | 99.985 ± 0.006 | 65.4 ± 6.2 |
| MLP | 99.63 ± 0.05 | 99.52 ± 0.06 | 99.73 ± 0.03 | 99.78 ± 0.06 | 0.78 ± 0.09 | 0.9904 ± 0.0012 | 99.981 ± 0.007 | 68.2 ± 8.8 |
| Decision Tree | 99.52 ± 0.08 | 99.37 ± 0.10 | 99.65 ± 0.05 | 99.70 ± 0.07 | 1.01 ± 0.15 | 0.9874 ± 0.0020 | 99.346 ± 0.095 | 89.6 ± 14.4 |
| Logistic Regression | 99.49 ± 0.05 | 99.33 ± 0.06 | 99.59 ± 0.05 | 99.72 ± 0.04 | 1.18 ± 0.14 | 0.9866 ± 0.0012 | 99.935 ± 0.017 | 94.6 ± 8.7 |
| Gaussian NB | 96.90 ± 0.16 | 95.93 ± 0.21 | 97.73 ± 0.12 | 98.11 ± 0.13 | 6.61 ± 0.36 | 0.9185 ± 0.0043 | 95.925 ± 0.204 | 575.8 ± 30.3 |

Paired differences in macro F1, proposed minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | +0.24 | +0.20 to +0.29 | < 0.001 | +0.09 to +0.42 | 5 / 5 | -0.46 | < 0.001 |
| Decision Tree | +0.21 | +0.08 to +0.33 | 0.063 | +0.02 to +0.32 | 4 / 5 | -0.29 | < 0.001 |
| Random Forest | -0.01 | -0.06 to +0.04 | 1.000 | -0.11 to +0.16 | 0 / 5 | -0.22 | 0.784 |
| HistGB | -0.01 | -0.04 to +0.02 | 1.000 | -0.11 to +0.11 | 0 / 5 | -0.10 | 0.888 |
| Gaussian NB | +3.65 | +3.16 to +4.14 | < 0.001 | +1.80 to +6.76 | 5 / 5 | -5.89 | < 0.001 |
| MLP | +0.05 | -0.09 to +0.20 | 1.000 | +0.04 to +0.34 | 1 / 5 | -0.06 | 0.143 |
| Random Forest (tuned) | -0.05 | -0.09 to -0.00 | 0.188 | -0.15 to +0.11 | 0 / 5 | -0.12 | 0.418 |
| HistGB (tuned) | -0.09 | -0.18 to -0.01 | 0.188 | -0.24 to -0.03 | 2 / 5 | +0.05 | 0.117 |
| All stages federated, IID | +0.04 | -0.00 to +0.07 | 0.057 | -0.03 to +0.13 | 1 / 5 | -0.10 | 0.362 |

### Protocol `strict`: flows that differ only by their duration count once

5 seeds, about 2,884 test flows each.

| Method | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|
| HistGB (tuned) | 98.56 ± 0.24 | 97.83 ± 0.37 | 98.70 ± 0.21 | 99.49 ± 0.20 | 4.88 ± 0.81 | 0.9567 ± 0.0073 | 99.733 ± 0.133 | 41.4 ± 7.0 |
| Random Forest (tuned) | 98.47 ± 0.26 | 97.68 ± 0.39 | 98.54 ± 0.21 | 99.54 ± 0.13 | 5.50 ± 0.81 | 0.9539 ± 0.0078 | 99.787 ± 0.088 | 44.0 ± 7.4 |
| Random Forest | 98.32 ± 0.27 | 97.45 ± 0.41 | 98.45 ± 0.16 | 99.44 ± 0.23 | 5.83 ± 0.60 | 0.9493 ± 0.0082 | 99.691 ± 0.132 | 48.4 ± 7.8 |
| HistGB | 98.25 ± 0.33 | 97.35 ± 0.50 | 98.46 ± 0.21 | 99.34 ± 0.32 | 5.80 ± 0.82 | 0.9473 ± 0.0101 | 99.617 ± 0.163 | 50.4 ± 9.6 |
| **Proposed (federated classifier)** | 98.15 ± 0.30 | 97.20 ± 0.46 | 98.49 ± 0.25 | 99.17 ± 0.17 | 5.67 ± 0.96 | 0.9441 ± 0.0093 | 99.647 ± 0.144 | 53.4 ± 8.8 |
| MLP | 98.13 ± 0.25 | 97.17 ± 0.38 | 98.45 ± 0.19 | 99.19 ± 0.13 | 5.83 ± 0.72 | 0.9435 ± 0.0075 | 99.524 ± 0.210 | 54.0 ± 7.2 |
| Logistic Regression | 97.86 ± 0.21 | 96.74 ± 0.33 | 98.13 ± 0.18 | 99.17 ± 0.20 | 7.04 ± 0.72 | 0.9352 ± 0.0065 | 99.426 ± 0.215 | 61.8 ± 6.2 |
| Decision Tree | 97.42 ± 0.31 | 96.12 ± 0.47 | 98.25 ± 0.24 | 98.49 ± 0.28 | 6.55 ± 0.93 | 0.9225 ± 0.0093 | 95.968 ± 0.498 | 74.4 ± 8.9 |
| Gaussian NB | 94.95 ± 0.64 | 92.11 ± 0.85 | 95.40 ± 0.46 | 98.34 ± 1.14 | 17.65 ± 1.98 | 0.8455 ± 0.0187 | 90.739 ± 0.702 | 145.6 ± 18.7 |

Paired differences in macro F1, proposed minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | +0.46 | +0.06 to +0.85 | 0.168 | -0.03 to +1.13 | 1 / 5 | -1.38 | 0.136 |
| Decision Tree | +1.08 | -0.16 to +2.31 | 0.293 | -0.39 to +1.75 | 3 / 5 | -0.89 | 0.003 |
| Random Forest | -0.25 | -0.99 to +0.48 | 0.921 | -1.06 to +0.34 | 1 / 5 | -0.16 | 0.362 |
| HistGB | -0.15 | -0.51 to +0.21 | 0.921 | -0.99 to +0.43 | 0 / 5 | -0.13 | 0.522 |
| Gaussian NB | +5.09 | +3.46 to +6.71 | 0.008 | +2.84 to +11.31 | 5 / 5 | -11.98 | < 0.001 |
| MLP | +0.03 | -0.37 to +0.44 | 0.921 | -0.12 to +0.90 | 0 / 5 | -0.16 | 1.000 |
| Random Forest (tuned) | -0.48 | -0.81 to -0.16 | 0.100 | -1.26 to +0.25 | 1 / 5 | +0.16 | 0.150 |
| HistGB (tuned) | -0.63 | -1.11 to -0.14 | 0.136 | -1.47 to -0.04 | 3 / 5 | +0.79 | 0.036 |

### Protocol `session`: strict, and no host pair on both sides (5 folds)

5 folds, about 2,887 test flows each.

| Method | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 97.10 ± 0.36 | 95.60 ± 0.48 | 97.42 ± 0.80 | 98.93 ± 0.76 | 9.66 ± 3.21 | 0.9133 ± 0.0090 | 99.073 ± 0.462 | 83.2 ± 8.2 |
| HistGB | 96.95 ± 0.28 | 95.35 ± 0.51 | 97.35 ± 0.68 | 98.81 ± 0.66 | 10.01 ± 3.21 | 0.9081 ± 0.0094 | 98.591 ± 0.764 | 88.0 ± 9.4 |
| Random Forest (tuned) | 96.89 ± 0.49 | 95.22 ± 0.83 | 97.06 ± 0.93 | 99.04 ± 0.59 | 11.15 ± 4.03 | 0.9061 ± 0.0153 | 99.129 ± 0.143 | 89.6 ± 14.1 |
| HistGB (tuned) | 96.80 ± 0.92 | 95.10 ± 1.37 | 96.97 ± 1.28 | 99.03 ± 0.55 | 11.39 ± 4.77 | 0.9040 ± 0.0257 | 98.888 ± 0.549 | 91.4 ± 22.6 |
| **Proposed (federated classifier)** | 96.74 ± 0.54 | 95.04 ± 0.65 | 97.12 ± 0.67 | 98.77 ± 0.79 | 10.85 ± 2.95 | 0.9022 ± 0.0128 | 98.834 ± 0.347 | 93.4 ± 11.1 |
| Logistic Regression | 96.57 ± 0.51 | 94.75 ± 1.00 | 97.04 ± 0.82 | 98.65 ± 0.62 | 11.18 ± 3.82 | 0.8963 ± 0.0189 | 98.633 ± 0.331 | 99.2 ± 18.9 |
| All stages federated, IID | 96.46 ± 0.63 | 94.52 ± 0.57 | 97.09 ± 0.83 | 98.48 ± 1.30 | 11.40 ± 3.53 | 0.8921 ± 0.0119 | 98.953 ± 0.314 | 100.4 ± 13.1 |
| MLP | 96.07 ± 1.66 | 93.72 ± 3.47 | 96.54 ± 2.21 | 98.60 ± 1.05 | 13.77 ± 11.05 | 0.8791 ± 0.0601 | 98.772 ± 0.521 | 115.4 ± 57.4 |
| Decision Tree | 95.60 ± 0.64 | 93.42 ± 1.01 | 97.13 ± 0.90 | 97.27 ± 0.79 | 10.70 ± 4.03 | 0.8690 ± 0.0204 | 93.284 ± 1.767 | 126.6 ± 18.3 |
| Gaussian NB | 94.43 ± 3.55 | 91.77 ± 4.66 | 95.79 ± 1.75 | 97.21 ± 4.79 | 15.61 ± 6.76 | 0.8423 ± 0.0886 | 90.941 ± 3.425 | 160.0 ± 107.0 |

Paired differences in macro F1, proposed minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | +0.29 | -1.18 to +1.77 | 1.000 | -0.66 to +0.97 | 1 / 5 | -0.33 | 0.104 |
| Decision Tree | +1.62 | +0.09 to +3.15 | 0.338 | +0.75 to +4.69 | 2 / 5 | +0.15 | < 0.001 |
| Random Forest | -0.56 | -1.71 to +0.60 | 1.000 | -0.26 to +1.24 | 2 / 5 | +1.19 | 0.020 |
| HistGB | -0.31 | -1.37 to +0.75 | 1.000 | -0.38 to +1.22 | 0 / 5 | +0.84 | 0.150 |
| Gaussian NB | +3.28 | -6.22 to +12.77 | 1.000 | +1.51 to +9.05 | 2 / 5 | -4.76 | < 0.001 |
| MLP | +1.33 | -5.06 to +7.71 | 1.000 | -0.88 to +1.18 | 1 / 5 | -2.92 | 0.130 |
| Random Forest (tuned) | -0.17 | -1.32 to +0.97 | 1.000 | -0.26 to +1.43 | 1 / 5 | -0.30 | 0.108 |
| HistGB (tuned) | -0.06 | -1.67 to +1.56 | 1.000 | -0.57 to +0.60 | 1 / 5 | -0.53 | 0.302 |
| All stages federated, IID | +0.42 | -0.90 to +1.73 | 0.430 | -0.25 to +0.68 | 0 / 5 | -0.04 | 0.388 |

### Protocol `host`: strict, and no test source host in training (5 folds)

5 folds, about 2,896 test flows each.

| Method | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 94.19 ± 5.10 | 92.25 ± 4.60 | 91.28 ± 10.49 | 97.58 ± 2.24 | 10.73 ± 7.44 | 0.8501 ± 0.0875 | 97.289 ± 3.999 | 116.0 ± 64.8 |
| Random Forest (tuned) | 93.88 ± 6.17 | 92.08 ± 5.52 | 90.31 ± 11.89 | 98.24 ± 1.54 | 12.37 ± 9.54 | 0.8496 ± 0.1003 | 97.368 ± 3.956 | 112.8 ± 64.3 |
| HistGB | 93.86 ± 5.40 | 91.91 ± 4.69 | 90.74 ± 11.13 | 97.54 ± 2.27 | 11.42 ± 7.92 | 0.8439 ± 0.0884 | 96.808 ± 5.163 | 119.4 ± 59.2 |
| HistGB (tuned) | 92.97 ± 6.21 | 90.42 ± 5.53 | 89.35 ± 11.94 | 97.82 ± 2.27 | 16.18 ± 10.58 | 0.8169 ± 0.1029 | 96.875 ± 4.264 | 140.4 ± 74.9 |
| MLP | 92.57 ± 6.56 | 90.05 ± 5.40 | 89.16 ± 12.44 | 97.19 ± 3.09 | 15.85 ± 10.18 | 0.8094 ± 0.1009 | 96.264 ± 5.653 | 145.8 ± 60.9 |
| Logistic Regression | 92.34 ± 7.20 | 89.99 ± 6.27 | 88.99 ± 13.22 | 96.74 ± 3.54 | 14.38 ± 9.88 | 0.8076 ± 0.1177 | 96.181 ± 5.596 | 146.8 ± 75.0 |
| **Proposed (federated classifier)** | 92.66 ± 5.84 | 89.95 ± 4.67 | 89.34 ± 11.73 | 97.00 ± 3.48 | 16.11 ± 10.16 | 0.8070 ± 0.0893 | 96.347 ± 5.005 | 148.4 ± 56.1 |
| All stages federated, IID | 92.88 ± 5.77 | 89.88 ± 5.45 | 90.06 ± 10.48 | 96.58 ± 4.71 | 16.36 ± 11.98 | 0.8044 ± 0.1067 | 96.493 ± 4.311 | 149.6 ± 84.6 |
| Decision Tree | 92.13 ± 5.76 | 89.00 ± 5.52 | 90.06 ± 11.47 | 95.69 ± 3.40 | 13.95 ± 8.92 | 0.7863 ± 0.1078 | 90.866 ± 5.823 | 179.8 ± 106.9 |
| Gaussian NB | 90.76 ± 8.71 | 88.00 ± 8.14 | 87.57 ± 14.33 | 94.53 ± 8.44 | 16.42 ± 8.88 | 0.7693 ± 0.1612 | 89.138 ± 7.722 | 180.2 ± 124.8 |

Paired differences in macro F1, proposed minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | -0.03 | -5.66 to +5.60 | 1.000 | +0.44 to +3.45 | 2 / 5 | +1.73 | < 0.001 |
| Decision Tree | +0.96 | -4.62 to +6.53 | 1.000 | +2.36 to +7.74 | 1 / 5 | +2.16 | 0.063 |
| Random Forest | -2.29 | -6.00 to +1.41 | 1.000 | -1.54 to +1.56 | 2 / 5 | +5.38 | < 0.001 |
| HistGB | -1.95 | -6.01 to +2.11 | 1.000 | -1.11 to +1.11 | 1 / 5 | +4.70 | 0.012 |
| Gaussian NB | +1.95 | -9.28 to +13.18 | 1.000 | -6.14 to +22.27 | 2 / 5 | -0.31 | < 0.001 |
| MLP | -0.09 | -2.36 to +2.18 | 1.000 | -1.93 to +2.02 | 0 / 5 | +0.27 | 0.383 |
| Random Forest (tuned) | -2.13 | -6.71 to +2.45 | 1.000 | -2.03 to +0.65 | 1 / 5 | +3.74 | 0.053 |
| HistGB (tuned) | -0.46 | -2.95 to +2.02 | 1.000 | -1.89 to +1.19 | 1 / 5 | -0.07 | 0.267 |
| All stages federated, IID | +0.00 | -4.18 to +4.18 | 1.000 | -0.20 to +5.03 | 2 / 5 | +0.11 | 0.012 |

## Ablation (strict protocol)

Same architecture, seeds and training budget (25 rounds of 2 local epochs). One element is changed at a time.

| Configuration | Seeds | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|---|
| No training noise | 5 | 98.16 ± 0.32 | 97.23 ± 0.49 | 98.54 ± 0.23 | 99.14 ± 0.27 | 5.47 ± 0.87 | 0.9446 ± 0.0098 | 99.626 ± 0.166 | 53.0 ± 9.4 |
| **Proposed (federated classifier)** (reference) | 5 | 98.15 ± 0.30 | 97.20 ± 0.46 | 98.49 ± 0.25 | 99.17 ± 0.17 | 5.67 ± 0.96 | 0.9441 ± 0.0093 | 99.647 ± 0.144 | 53.4 ± 8.8 |
| Gaussian noise, fixed sigma | 5 | 98.13 ± 0.30 | 97.16 ± 0.46 | 98.42 ± 0.27 | 99.22 ± 0.15 | 5.93 ± 1.02 | 0.9435 ± 0.0091 | 99.626 ± 0.130 | 54.0 ± 8.6 |
| No auxiliary head | 5 | 97.98 ± 0.28 | 96.93 ± 0.42 | 98.26 ± 0.15 | 99.19 ± 0.22 | 6.55 ± 0.56 | 0.9388 ± 0.0084 | 99.420 ± 0.234 | 58.4 ± 8.1 |
| No balancing | 5 | 97.95 ± 0.29 | 96.90 ± 0.44 | 98.36 ± 0.27 | 99.05 ± 0.18 | 6.16 ± 1.02 | 0.9381 ± 0.0088 | 99.601 ± 0.173 | 59.2 ± 8.4 |
| No CNN-AE / PLE features | 5 | 97.32 ± 0.58 | 95.94 ± 0.87 | 97.84 ± 0.27 | 98.79 ± 0.50 | 8.12 ± 1.01 | 0.9191 ± 0.0175 | 99.046 ± 0.397 | 77.2 ± 16.7 |
| Neither balancing nor features | 5 | 97.21 ± 0.28 | 95.76 ± 0.43 | 97.73 ± 0.25 | 98.76 ± 0.27 | 8.54 ± 0.92 | 0.9156 ± 0.0085 | 99.067 ± 0.211 | 80.4 ± 8.1 |

Paired differences in macro F1, reference minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| No training noise | -0.03 | -0.29 to +0.24 | 1.000 | -0.27 to +0.25 | 0 / 5 | +0.20 | 0.824 |
| Gaussian noise, fixed sigma | +0.04 | -0.40 to +0.48 | 1.000 | -0.60 to +0.01 | 0 / 5 | -0.26 | 0.453 |
| No auxiliary head | +0.27 | -0.43 to +0.97 | 1.000 | +0.23 to +1.66 | 1 / 5 | -0.88 | 0.629 |
| No balancing | +0.30 | -0.16 to +0.77 | 0.574 | -0.10 to +0.84 | 1 / 5 | -0.49 | 0.597 |
| No CNN-AE / PLE features | +1.26 | -0.37 to +2.89 | 0.492 | +0.16 to +2.11 | 3 / 5 | -2.45 | 0.002 |
| Neither balancing nor features | +1.44 | +0.70 to +2.17 | 0.034 | +0.38 to +2.43 | 5 / 5 | -2.88 | < 0.001 |

## Balancing method with one fixed feature extractor (strict protocol)

The extractor is fitted once on the real training flows and is identical in the four rows.

| Configuration | Seeds | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|---|
| CVAE oversampling | 5 | 98.07 ± 0.21 | 97.08 ± 0.32 | 98.44 ± 0.23 | 99.13 ± 0.19 | 5.86 ± 0.90 | 0.9419 ± 0.0063 | 99.631 ± 0.182 | 55.6 ± 6.1 |
| Random oversampling | 5 | 98.03 ± 0.22 | 97.05 ± 0.33 | 98.76 ± 0.19 | 98.74 ± 0.12 | 4.62 ± 0.72 | 0.9410 ± 0.0066 | 99.579 ± 0.221 | 56.8 ± 6.3 |
| **No balancing** (reference) | 5 | 97.95 ± 0.29 | 96.90 ± 0.44 | 98.36 ± 0.27 | 99.05 ± 0.18 | 6.16 ± 1.02 | 0.9381 ± 0.0088 | 99.601 ± 0.173 | 59.2 ± 8.4 |
| Class weights | 5 | 97.86 ± 0.63 | 96.81 ± 0.92 | 98.71 ± 0.28 | 98.58 ± 0.68 | 4.81 ± 1.03 | 0.9363 ± 0.0182 | 99.599 ± 0.181 | 61.6 ± 18.0 |

Paired differences in macro F1, reference minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| CVAE oversampling | -0.19 | -0.48 to +0.10 | 0.435 | -0.77 to +0.46 | 0 / 5 | +0.29 | 0.728 |
| Random oversampling | -0.16 | -0.60 to +0.29 | 0.778 | -0.71 to +0.25 | 0 / 5 | +1.54 | 0.541 |
| Class weights | +0.09 | -1.37 to +1.54 | 0.879 | -0.80 to -0.17 | 2 / 5 | +1.34 | 0.189 |

## Effect of the federation and of the architecture (strict protocol)

`Centralised` pools the flows of the five clients; `each client alone` is the mean of five models trained on one fifth of the flows. Same number of local epochs everywhere.

| Configuration | Seeds | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|---|
| Same classifier, centralised | 5 | 98.32 ± 0.37 | 97.47 ± 0.56 | 98.67 ± 0.23 | 99.21 ± 0.29 | 4.98 ± 0.88 | 0.9495 ± 0.0112 | 99.672 ± 0.162 | 48.4 ± 10.7 |
| **Proposed (federated classifier)** (reference) | 5 | 98.15 ± 0.30 | 97.20 ± 0.46 | 98.49 ± 0.25 | 99.17 ± 0.17 | 5.67 ± 0.96 | 0.9441 ± 0.0093 | 99.647 ± 0.144 | 53.4 ± 8.8 |
| Federated MLP | 5 | 98.09 ± 0.28 | 97.10 ± 0.41 | 98.33 ± 0.11 | 99.26 ± 0.27 | 6.29 ± 0.42 | 0.9422 ± 0.0083 | 99.412 ± 0.230 | 55.2 ± 8.0 |
| Federated forest | 5 | 97.66 ± 0.27 | 96.41 ± 0.41 | 97.77 ± 0.17 | 99.30 ± 0.23 | 8.45 ± 0.66 | 0.9290 ± 0.0083 | 99.609 ± 0.153 | 67.6 ± 8.0 |
| Same classifier, each client alone | 5 | 97.41 ± 0.21 | 96.08 ± 0.32 | 97.99 ± 0.18 | 98.74 ± 0.15 | 7.56 ± 0.67 | 0.9219 ± 0.0064 | 99.077 ± 0.296 | 74.8 ± 6.1 |

Paired differences in macro F1, reference minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| Same classifier, centralised | -0.27 | -1.14 to +0.61 | 0.819 | -1.09 to +0.10 | 1 / 5 | +0.69 | 0.164 |
| Same classifier, each client alone | +1.12 | +0.48 to +1.76 | 0.033 | +0.66 to +2.00 | 5 / 5 | -1.89 | < 0.001 |
| Federated MLP | +0.10 | -0.21 to +0.41 | 0.819 | -0.12 to +0.91 | 0 / 5 | -0.62 | 1.000 |
| Federated forest | +0.74 | +0.04 to +1.45 | 0.128 | +0.15 to +1.96 | 3 / 5 | -2.65 | 0.040 |

## No pooling of raw flows, and label skew (strict protocol)

`All stages federated` fits the encoders, the CVAE, the CNN-AE and the PLE bins without pooling a flow or a label. `tables/data_access_*.csv` lists who sees what and what each client sends.

| Configuration | Seeds | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|---|
| **Proposed (federated classifier)** (reference) | 5 | 98.15 ± 0.30 | 97.20 ± 0.46 | 98.49 ± 0.25 | 99.17 ± 0.17 | 5.67 ± 0.96 | 0.9441 ± 0.0093 | 99.647 ± 0.144 | 53.4 ± 8.8 |
| All stages federated, IID | 5 | 98.02 ± 0.32 | 96.87 ± 0.51 | 98.29 ± 0.22 | 99.25 ± 0.21 | 6.87 ± 0.91 | 0.9377 ± 0.0102 | 99.538 ± 0.252 | 56.2 ± 9.1 |
| All stages federated, Dirichlet 0.5 | 5 | 97.71 ± 0.54 | 96.44 ± 0.80 | 98.35 ± 0.39 | 98.78 ± 0.62 | 6.50 ± 1.56 | 0.9290 ± 0.0160 | 99.490 ± 0.238 | 65.4 ± 15.4 |
| Classifier federated, Dirichlet 0.1 | 5 | 96.85 ± 0.93 | 95.27 ± 1.36 | 97.84 ± 0.55 | 98.18 ± 1.15 | 8.09 ± 2.11 | 0.9059 ± 0.0274 | 99.111 ± 0.366 | 90.8 ± 26.9 |
| Classifier federated, by host | 5 | 96.84 ± 0.51 | 95.24 ± 0.76 | 97.73 ± 0.55 | 98.28 ± 0.66 | 8.51 ± 2.15 | 0.9051 ± 0.0152 | 98.945 ± 0.208 | 91.0 ± 14.7 |
| All stages federated, Dirichlet 0.1 | 5 | 96.74 ± 1.11 | 94.95 ± 1.70 | 97.55 ± 0.86 | 98.37 ± 0.92 | 9.56 ± 3.42 | 0.8995 ± 0.0338 | 98.820 ± 0.536 | 93.2 ± 31.9 |
| All stages federated, by host | 5 | 96.61 ± 0.49 | 94.75 ± 0.74 | 97.61 ± 0.32 | 98.14 ± 0.39 | 9.36 ± 1.26 | 0.8951 ± 0.0149 | 98.965 ± 0.261 | 96.8 ± 14.1 |

Paired differences in macro F1, reference minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| All stages federated, IID | +0.23 | -0.34 to +0.81 | 0.320 | -0.61 to +0.75 | 1 / 5 | -0.81 | 1.000 |
| All stages federated, Dirichlet 0.5 | +0.69 | -0.06 to +1.44 | 0.253 | -0.53 to +0.62 | 4 / 5 | -0.52 | 0.011 |
| All stages federated, Dirichlet 0.1 | +2.21 | -0.83 to +5.24 | 0.253 | -0.60 to +0.78 | 4 / 5 | -3.67 | < 0.001 |
| All stages federated, by host | +2.36 | +1.69 to +3.03 | 0.004 | +0.67 to +3.12 | 5 / 5 | -3.43 | < 0.001 |
| Classifier federated, Dirichlet 0.1 | +1.93 | -0.26 to +4.11 | 0.253 | -0.22 to +1.47 | 4 / 5 | -2.42 | < 0.001 |
| Classifier federated, by host | +1.96 | +1.08 to +2.85 | 0.018 | +0.32 to +2.31 | 5 / 5 | -2.84 | < 0.001 |

## Aggregation rules (strict protocol, no attack)

| Configuration | Seeds | Accuracy | Macro F1 | Attack precision | Attack recall | FAR | MCC | AUC | Errors |
|---|---|---|---|---|---|---|---|---|---|
| Trimmed Mean | 5 | 98.17 ± 0.27 | 97.23 ± 0.41 | 98.49 ± 0.21 | 99.20 ± 0.15 | 5.67 ± 0.80 | 0.9448 ± 0.0081 | 99.635 ± 0.142 | 52.8 ± 7.7 |
| **Proposed (federated classifier)** (reference) | 5 | 98.15 ± 0.30 | 97.20 ± 0.46 | 98.49 ± 0.25 | 99.17 ± 0.17 | 5.67 ± 0.96 | 0.9441 ± 0.0093 | 99.647 ± 0.144 | 53.4 ± 8.8 |
| FedMedian | 5 | 98.13 ± 0.28 | 97.17 ± 0.44 | 98.48 ± 0.24 | 99.16 ± 0.16 | 5.70 ± 0.92 | 0.9435 ± 0.0087 | 99.631 ± 0.144 | 54.0 ± 8.2 |
| Krum | 5 | 98.12 ± 0.25 | 97.15 ± 0.39 | 98.35 ± 0.27 | 99.28 ± 0.20 | 6.19 ± 1.05 | 0.9432 ± 0.0077 | 99.536 ± 0.183 | 54.2 ± 7.3 |
| FedProx | 5 | 98.04 ± 0.30 | 97.03 ± 0.44 | 98.43 ± 0.14 | 99.09 ± 0.33 | 5.89 ± 0.52 | 0.9408 ± 0.0089 | 99.615 ± 0.142 | 56.6 ± 8.7 |

Paired differences in macro F1, reference minus other (percentage points):

| Other | Difference | 95 % interval over seeds | p (Holm) | 95 % interval over host pairs (first seed) | Seeds whose host-pair interval excludes 0 | FAR difference | McNemar p (median) |
|---|---|---|---|---|---|---|---|
| FedProx | +0.17 | -0.08 to +0.41 | 0.530 | +0.05 to +0.62 | 1 / 5 | -0.23 | 0.503 |
| FedMedian | +0.03 | -0.31 to +0.37 | 1.000 | -0.37 to +0.00 | 0 / 5 | -0.03 | 0.289 |
| Trimmed Mean | -0.03 | -0.24 to +0.18 | 1.000 | -0.26 to +0.00 | 0 / 5 | -0.00 | 0.851 |
| Krum | +0.05 | -0.14 to +0.24 | 1.000 | -0.28 to +0.62 | 0 / 5 | -0.52 | 0.851 |

## Head blend and local memory, on the same trained model

Nothing is retrained between two rows of one protocol.

| Protocol | Inference | Macro F1 | FAR | Errors |
|---|---|---|---|---|
| strict | detection head only | 97.17 ± 0.44 | 5.83 ± 0.81 | 54.0 ± 8.3 |
| strict | blend 0.25 | 97.20 ± 0.46 | 5.70 ± 0.94 | 53.4 ± 8.6 |
| strict | blend 0.5 | 97.21 ± 0.41 | 5.63 ± 0.79 | 53.2 ± 7.8 |
| strict | category head only | 97.21 ± 0.34 | 5.60 ± 0.68 | 53.2 ± 6.5 |
| strict | selected blend, no memory | 97.19 ± 0.46 | 5.70 ± 0.92 | 53.6 ± 8.6 |
| strict | selected blend + selected memory | 97.20 ± 0.46 | 5.67 ± 0.96 | 53.4 ± 8.8 |
| exact | detection head only | 99.57 ± 0.05 | 0.72 ± 0.13 | 60.8 ± 7.5 |
| exact | blend 0.25 | 99.57 ± 0.05 | 0.72 ± 0.13 | 60.6 ± 7.7 |
| exact | blend 0.5 | 99.57 ± 0.06 | 0.71 ± 0.12 | 61.2 ± 8.3 |
| exact | category head only | 99.56 ± 0.06 | 0.70 ± 0.11 | 61.8 ± 7.9 |
| exact | selected blend, no memory | 99.57 ± 0.05 | 0.72 ± 0.13 | 60.8 ± 7.5 |
| exact | selected blend + selected memory | 99.57 ± 0.05 | 0.72 ± 0.14 | 60.4 ± 7.6 |

## Detection at fixed low false alarm rates

`Test ROC`: threshold read on the test curve. `Validation threshold`: threshold fixed on the validation flows, then applied to the test flows, with the false alarm rate that it really gives.

### exact

| Method | Test ROC, FAR 0.1 % | FAR 0.5 % | FAR 1 % | Validation threshold 0.1 %: detection at obtained FAR | 1 % |
|---|---|---|---|---|---|
| All stages federated, IID | 97.50 ± 0.89 | 99.55 ± 0.18 | 99.84 ± 0.04 | 93.90 at 0.03 | 99.78 at 0.99 |
| Random Forest | 97.66 ± 1.54 | 99.66 ± 0.09 | 99.91 ± 0.03 | 58.26 at 0.05 | 99.90 at 0.96 |
| HistGB | 95.69 ± 1.90 | 99.49 ± 0.22 | 99.88 ± 0.03 | 92.70 at 0.06 | 99.84 at 0.87 |
| Logistic Regression | 81.51 ± 12.25 | 98.73 ± 0.41 | 99.64 ± 0.11 | 75.06 at 0.09 | 99.54 at 0.94 |
| Gaussian NB | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 at 0.00 | 0.00 at 0.00 |
| Proposed (federated classifier) | 97.53 ± 1.18 | 99.61 ± 0.16 | 99.88 ± 0.03 | 87.67 at 0.04 | 99.88 at 1.05 |
| HistGB (tuned) | 97.85 ± 1.31 | 99.81 ± 0.09 | 99.93 ± 0.04 | 95.53 at 0.05 | 99.92 at 0.89 |
| MLP | 95.51 ± 2.04 | 99.35 ± 0.14 | 99.84 ± 0.04 | 90.80 at 0.05 | 99.81 at 0.93 |
| Decision Tree | 0.00 ± 0.00 | 0.00 ± 0.00 | 19.95 ± 44.60 | 0.00 at 0.00 | 59.80 at 0.59 |
| Random Forest (tuned) | 98.36 ± 0.87 | 99.72 ± 0.13 | 99.92 ± 0.04 | 58.65 at 0.08 | 99.90 at 0.91 |

### strict

| Method | Test ROC, FAR 0.1 % | FAR 0.5 % | FAR 1 % | Validation threshold 0.1 %: detection at obtained FAR | 1 % |
|---|---|---|---|---|---|
| All stages federated, IID | 60.06 ± 32.20 | 79.00 ± 18.45 | 88.14 ± 6.23 | 86.31 at 0.84 | 93.17 at 1.92 |
| Random Forest | 34.84 ± 47.98 | 88.76 ± 6.07 | 92.85 ± 4.16 | 67.73 at 0.20 | 93.88 at 1.11 |
| HistGB | 57.86 ± 17.21 | 83.53 ± 9.74 | 90.85 ± 3.80 | 76.57 at 0.23 | 92.27 at 1.34 |
| Logistic Regression | 56.46 ± 16.46 | 73.12 ± 15.89 | 84.02 ± 7.96 | 75.55 at 0.79 | 83.00 at 1.11 |
| Gaussian NB | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 at 0.00 | 0.00 at 0.00 |
| Proposed (federated classifier) | 62.23 ± 35.07 | 89.08 ± 3.64 | 91.90 ± 2.70 | 89.47 at 0.75 | 93.68 at 1.70 |
| HistGB (tuned) | 61.09 ± 28.65 | 88.54 ± 5.01 | 93.53 ± 3.77 | 83.08 at 0.33 | 95.99 at 1.51 |
| MLP | 52.38 ± 31.76 | 76.53 ± 17.29 | 89.87 ± 3.35 | 78.92 at 0.56 | 88.33 at 1.05 |
| Decision Tree | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 at 0.00 | 0.00 at 0.00 |
| Random Forest (tuned) | 52.57 ± 48.26 | 91.99 ± 3.78 | 95.65 ± 1.70 | 84.21 at 0.23 | 94.98 at 1.54 |

A detection rate of 0 at a low FAR means that some normal flow gets the highest score of the method (single trees and naive Bayes give many tied scores).

## Normal and attack classes separately

### exact

| Method | Class | Precision | Recall | F1 | Flows |
|---|---|---|---|---|---|
| All stages federated, IID | normal | 99.44 ± 0.08 | 99.18 ± 0.16 | 99.31 ± 0.07 | 4,741 |
| All stages federated, IID | attack | 99.72 ± 0.06 | 99.81 ± 0.03 | 99.76 ± 0.02 | 13,831 |
| Random Forest | normal | 99.71 ± 0.07 | 99.06 ± 0.11 | 99.38 ± 0.07 | 4,768 |
| Random Forest | attack | 99.68 ± 0.04 | 99.90 ± 0.02 | 99.79 ± 0.02 | 13,831 |
| HistGB | normal | 99.58 ± 0.04 | 99.19 ± 0.10 | 99.38 ± 0.06 | 4,768 |
| HistGB | attack | 99.72 ± 0.03 | 99.86 ± 0.01 | 99.79 ± 0.02 | 13,831 |
| Logistic Regression | normal | 99.19 ± 0.11 | 98.82 ± 0.14 | 99.01 ± 0.09 | 4,768 |
| Logistic Regression | attack | 99.59 ± 0.05 | 99.72 ± 0.04 | 99.66 ± 0.03 | 13,831 |
| Gaussian NB | normal | 94.47 ± 0.37 | 93.39 ± 0.36 | 93.93 ± 0.32 | 4,768 |
| Gaussian NB | attack | 97.73 ± 0.12 | 98.11 ± 0.13 | 97.92 ± 0.11 | 13,831 |
| Proposed (federated classifier) | normal | 99.45 ± 0.09 | 99.28 ± 0.14 | 99.37 ± 0.08 | 4,768 |
| Proposed (federated classifier) | attack | 99.75 ± 0.05 | 99.81 ± 0.03 | 99.78 ± 0.03 | 13,831 |
| HistGB (tuned) | normal | 99.68 ± 0.09 | 99.33 ± 0.17 | 99.51 ± 0.13 | 4,768 |
| HistGB (tuned) | attack | 99.77 ± 0.06 | 99.89 ± 0.03 | 99.83 ± 0.04 | 13,831 |
| MLP | normal | 99.35 ± 0.18 | 99.22 ± 0.09 | 99.28 ± 0.09 | 4,768 |
| MLP | attack | 99.73 ± 0.03 | 99.78 ± 0.06 | 99.75 ± 0.03 | 13,831 |
| Decision Tree | normal | 99.13 ± 0.20 | 98.99 ± 0.15 | 99.06 ± 0.15 | 4,768 |
| Decision Tree | attack | 99.65 ± 0.05 | 99.70 ± 0.07 | 99.68 ± 0.05 | 13,831 |
| Random Forest (tuned) | normal | 99.71 ± 0.11 | 99.16 ± 0.10 | 99.44 ± 0.09 | 4,768 |
| Random Forest (tuned) | attack | 99.71 ± 0.03 | 99.90 ± 0.04 | 99.81 ± 0.03 | 13,831 |

### strict

| Method | Class | Precision | Recall | F1 | Flows |
|---|---|---|---|---|---|
| All stages federated, IID | normal | 96.90 ± 0.88 | 93.13 ± 0.91 | 94.97 ± 0.82 | 570 |
| All stages federated, IID | attack | 98.29 ± 0.22 | 99.25 ± 0.21 | 98.77 ± 0.20 | 2,272 |
| Random Forest | normal | 97.83 ± 0.87 | 94.17 ± 0.60 | 95.96 ± 0.64 | 611 |
| Random Forest | attack | 98.45 ± 0.16 | 99.44 ± 0.23 | 98.94 ± 0.17 | 2,273 |
| HistGB | normal | 97.47 ± 1.19 | 94.20 ± 0.82 | 95.81 ± 0.79 | 611 |
| HistGB | attack | 98.46 ± 0.21 | 99.34 ± 0.32 | 98.90 ± 0.21 | 2,273 |
| Logistic Regression | normal | 96.80 ± 0.74 | 92.96 ± 0.72 | 94.84 ± 0.52 | 611 |
| Logistic Regression | attack | 98.13 ± 0.18 | 99.17 ± 0.20 | 98.65 ± 0.14 | 2,273 |
| Gaussian NB | normal | 93.24 ± 4.24 | 82.35 ± 1.98 | 87.38 ± 1.28 | 611 |
| Gaussian NB | attack | 95.40 ± 0.46 | 98.34 ± 1.14 | 96.84 ± 0.42 | 2,273 |
| Proposed (federated classifier) | normal | 96.84 ± 0.66 | 94.33 ± 0.96 | 95.57 ± 0.74 | 611 |
| Proposed (federated classifier) | attack | 98.49 ± 0.25 | 99.17 ± 0.17 | 98.83 ± 0.19 | 2,273 |
| HistGB (tuned) | normal | 98.05 ± 0.75 | 95.12 ± 0.81 | 96.56 ± 0.58 | 611 |
| HistGB (tuned) | attack | 98.70 ± 0.21 | 99.49 ± 0.20 | 99.09 ± 0.15 | 2,273 |
| MLP | normal | 96.90 ± 0.50 | 94.17 ± 0.72 | 95.52 ± 0.59 | 611 |
| MLP | attack | 98.45 ± 0.19 | 99.19 ± 0.13 | 98.82 ± 0.16 | 2,273 |
| Decision Tree | normal | 94.32 ± 1.00 | 93.45 ± 0.93 | 93.88 ± 0.74 | 611 |
| Decision Tree | attack | 98.25 ± 0.24 | 98.49 ± 0.28 | 98.37 ± 0.20 | 2,273 |
| Random Forest (tuned) | normal | 98.23 ± 0.50 | 94.50 ± 0.81 | 96.33 ± 0.62 | 611 |
| Random Forest (tuned) | attack | 98.54 ± 0.21 | 99.54 ± 0.13 | 99.04 ± 0.16 | 2,273 |

The ten-category auxiliary head is a training signal. It is not evaluated as a multi-class detector.

## Correctly classified flows per category (protocol `exact`, all seeds pooled, %)

| Category | Flows | Proposed (federated classifier) | Random Forest (tuned) | HistGB (tuned) | MLP |
|---|---|---|---|---|---|
| backdoor | 1,965 | 99.64 | 99.80 | 99.80 | 99.59 |
| ddos | 11,319 | 99.89 | 99.89 | 99.91 | 99.84 |
| dos | 6,444 | 99.71 | 99.91 | 99.83 | 99.69 |
| injection | 19,783 | 99.85 | 99.94 | 99.92 | 99.85 |
| mitm | 1,035 | 95.94 | 97.58 | 97.78 | 94.88 |
| normal | 23,841 | 99.28 | 99.16 | 99.33 | 99.22 |
| password | 15,240 | 99.97 | 99.98 | 99.97 | 99.93 |
| ransomware | 255 | 98.43 | 98.82 | 98.82 | 98.43 |
| scanning | 4,475 | 99.91 | 100.00 | 99.96 | 99.93 |
| xss | 8,637 | 99.90 | 99.98 | 99.97 | 99.90 |

## Key agreement, attacks and availability (strict protocol)

When every update is rejected, no model is trained: detection metrics do not apply.

| Scenario | Seeds | Mean QBER (%) | Updates accepted | Rounds aggregated | Macro F1 | Returned model |
|---|---|---|---|---|---|---|
| no QKD | 5 | n/a | 625 / 625 | 25.0 / 25 | 97.20 ± 0.46 | selected on validation |
| QKD, no attack | 5 | 1.00 | 624 / 625 | 25.0 / 25 | 97.20 ± 0.46 | selected on validation |
| Full interception, all links | 5 | 25.50 | 0 / 625 | 0.0 / 25 | n/a | untrained initial model |
| 20 % of pulses, all links | 5 | 5.88 | 0 / 625 | 0.0 / 25 | n/a | untrained initial model |
| 5 % of pulses, all links | 5 | 2.22 | 625 / 625 | 25.0 / 25 | 97.20 ± 0.46 | selected on validation |
| Full interception, 1 of 5 links | 5 | 5.90 | 500 / 625 | 25.0 / 25 | 97.15 ± 0.53 | selected on validation |
| No key half of the time | 5 | 1.00 | 305 / 625 | 24.0 / 25 | 97.02 ± 0.52 | selected on validation |
| 30 % of rounds lost | 5 | 0.99 | 440 / 625 | 17.6 / 25 | 97.19 ± 0.47 | selected on validation |
| All stages federated, Dirichlet 0.1, outages | 5 | 0.99 | 315 / 625 | 21.8 / 25 | 94.26 ± 1.33 | selected on validation |
| 1 poisoned client, FedAvg | 5 | 1.00 | 624 / 625 | 25.0 / 25 | 96.92 ± 0.50 | selected on validation |
| 1 poisoned client, Trimmed Mean | 5 | 1.00 | 624 / 625 | 25.0 / 25 | 96.96 ± 0.58 | selected on validation |

## Finite-key analysis of the BB84 simulation

Bound of Tomamichel et al. (Nature Communications 3, 634, 2012), eps_sec = 1e-10, eps_cor = 1e-15, ideal single-photon source. A session must yield 512 bits: 256 for the session key and 256 for authentication.

First version (1,280 pulses, 320 key bits, 320 check bits): **0 provably secret bits**, even without errors.

| Distance (km) | QBER (%) | Key / check bits | Leaked by reconciliation | Secret bits per session | Keys agreed (50 sessions) | Public traffic (kB) |
|---|---|---|---|---|---|---|
| 0 | 0.99 | 19,292 / 19,292 | 1,816 | 6,645 | 50 | 346 |
| 10 | 0.99 | 12,057 / 12,057 | 1,166 | 3,541 | 50 | 218 |
| 20 | 0.99 | 7,516 / 7,516 | 746 | 1,739 | 50 | 138 |
| 50 | n/a | 1,776 / 1,776 | 0 | 0 | 0 | 34 |
| 80 | n/a | 390 / 390 | 0 | 0 | 0 | 9 |

Pulses needed for 512 secret bits with a 3 % tolerance: 0 km: 80,320; 10 km: 127,304; 20 km: 201,760; 50 km: 803,200; 100 km: 8,028,160.

Sessions accepted when Eve intercepts a fraction of the pulses:

| Intercepted (%) | First version, 11 % rule: accepted (%) | ... of which the two keys differ (% of sessions) | Finite-key session, 3 % tolerance: accepted (%) |
|---|---|---|---|
| 0 | 100.0 | 0.0 | 100.0 |
| 2 | 100.0 | 81.5 | 100.0 |
| 5 | 100.0 | 98.0 | 100.0 |
| 10 | 100.0 | 99.5 | 0.0 |
| 20 | 100.0 | 100.0 | 0.0 |
| 30 | 99.0 | 99.0 | 0.0 |
| 40 | 68.5 | 68.5 | 0.0 |
| 50 | 22.5 | 22.5 | 0.0 |
| 100 | 0.0 | 0.0 | 0.0 |

## Measured overhead

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 1 thread. Medians.

| Protection of one model message | Size (MB) | Encrypt + tag (ms) | Verify + decrypt (ms) |
|---|---|---|---|
| SHA-256 keystream + HMAC-SHA256 (paper) | 4.58 | 68.3 | 68.6 |
| AES-256-GCM (standard) | 4.58 | 1.0 | 1.0 |
| ChaCha20-Poly1305 (standard) | 4.58 | 1.3 | 1.4 |

| Agreement of one 256-bit key | Computation (ms) | Quantum transmission (ms, assumed rate) | Public traffic (bytes) | Secrecy of the key rests on |
|---|---|---|---|---|
| BB84 with finite-key post-processing (simulated) | 4.28 | 4.0 | 137,657 | quantum mechanics, ideal single-photon devices, authenticated channel |
| X25519 + HKDF | 0.14 | 0.0 | 64 | elliptic-curve Diffie-Hellman (broken by a large quantum computer) |
| ML-KEM-768 (FIPS 203) | 0.16 | 0.0 | 2,272 | module lattices (believed to resist quantum computers) |

| One round, 5 clients | Broadcast + upload (MB) | Local training (s) | Encryption and authentication (s) | Key agreement, computation (s) | Protection / training (%) |
|---|---|---|---|---|---|
| BB84 with finite-key post-processing (simulated) + SHA-256 keystream + HMAC-SHA256 (paper) | 45.8 | 32.0 | 1.37 | 0.021 | 4.34 |
| X25519 + HKDF + SHA-256 keystream + HMAC-SHA256 (paper) | 45.8 | 32.0 | 1.37 | 0.001 | 4.28 |
| ML-KEM-768 (FIPS 203) + SHA-256 keystream + HMAC-SHA256 (paper) | 45.8 | 32.0 | 1.37 | 0.001 | 4.28 |
| BB84 with finite-key post-processing (simulated) + AES-256-GCM (standard) | 45.8 | 32.0 | 0.02 | 0.021 | 0.13 |
| X25519 + HKDF + AES-256-GCM (standard) | 45.8 | 32.0 | 0.02 | 0.001 | 0.06 |
| ML-KEM-768 (FIPS 203) + AES-256-GCM (standard) | 45.8 | 32.0 | 0.02 | 0.001 | 0.06 |
| BB84 with finite-key post-processing (simulated) + ChaCha20-Poly1305 (standard) | 45.8 | 32.0 | 0.03 | 0.021 | 0.15 |
| X25519 + HKDF + ChaCha20-Poly1305 (standard) | 45.8 | 32.0 | 0.03 | 0.001 | 0.09 |
| ML-KEM-768 (FIPS 203) + ChaCha20-Poly1305 (standard) | 45.8 | 32.0 | 0.03 | 0.001 | 0.09 |

| Detector | Parameters | Stored (MB) | One flow (ms) | Per flow, batch of 1,024 (ms) |
|---|---|---|---|---|
| classifier | 1,140,876 | 4.6 | 0.53 | 0.0250 |
| classifier + local kNN memory | 1,140,876 | 18.5 | 2.98 | 0.1713 |
