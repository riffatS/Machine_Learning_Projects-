# Machine_Learning_Projects-Classification & Regression

Two supervised learning tasks from the CE802 module, each following the same workflow: explore and preprocess the data, compare several models, pick the best one, and use it to fill in the unlabelled last column of a test file.

| Task | Problem | Target | Chosen model |
|------|---------|--------|--------------|
| **Part 2** | Binary classification | `Class` (True / False) | Random Forest |
| **Part 3** | Regression | `Target` (continuous) | Support Vector Regressor (RBF kernel) |

Each task is split into:

- **Part A**: test a number of predictors and choose the one to use.
- **Part B**: apply the chosen model to the test set and save the predictions.

---

## Task 1: Binary Classification (CE802 P2)

**Files:** `CE802_P2_Data.csv` (training), `CE802_P2_Test.csv` (test, last column empty)

### Data and preprocessing
- Features `F1`...`F21` plus a boolean `Class`.
- `F21` has missing values. The script prompts for a handling strategy:

| Input | Method |
|-------|--------|
| `1` | Drop the `F21` column |
| `2` | Mean imputation |
| `3` | Most-frequent imputation |
| `4` | Median imputation |
| other | Falls back to mean imputation |

- A pie chart shows the true/false class balance.
- 70/30 train/test split (`random_state=1`).

### Models compared
1. Decision Tree (tree plot saved to `decistion_tree.png`)
2. Random Forest (100 trees, entropy criterion), **selected**
3. Logistic Regression (`C=1`, `max_iter=700`)

### Evaluation
Accuracy, 10-fold cross-validation accuracy, Cohen's kappa, confusion matrix and classification report (precision, recall, F1).

---

## Task 2: Regression (CE802 P3)

**Files:** `CE802_P3_Data.csv` (training), `CE802_P3_Test.csv` (test, last column empty)

### Data and preprocessing
- Features `F1`...`Fn` plus a continuous `Target`.
- Categorical features `F4` and `F36` are converted with `LabelEncoder`.
- The full dataset is scaled to [0, 1] with `MinMaxScaler`, so predictions are mapped back to the original range using the training target's min and max.
- Exploration: per-feature linear regression correlation (`scipy.stats.linregress`) against the target, and a correlation heatmap.
- 70/30 train/test split (`random_state=42`).

### Models compared
1. Linear Regression
2. Random Forest Regressor (`max_depth=2`)
3. Support Vector Regressor, RBF kernel, **selected**

### Evaluation
Mean squared error, root mean squared error, MAPE, and 10-fold cross-validated negative MSE.

---

## Part B: Producing Predictions (both tasks)

1. Load the test CSV and apply the same preprocessing as in training.
2. Predict with the chosen model (and, for regression, de-normalise the output).
3. Replace the last (empty) column with the predictions and save with `float_format='%.8g'`.
4. An `assert` checks that only the last column changed, by comparing against `*_Test_Predictions.csv`.

## Requirements

- Python 3.8+
- pandas, numpy, scipy
- scikit-learn
- matplotlib, seaborn

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn
```

## Usage

1. Place the data and test CSV files for the task in the project folder.
2. Run the notebook or script for that task (Task 1 will ask you to choose a preprocessing option).
3. The test CSV is updated in place with predictions in its last column.

## Project Structure

```
.
├── CE802_P2_Data.csv
├── CE802_P2_Test.csv
├── CE802_P3_Data.csv
├── CE802_P3_Test.csv
├── CE802_P2_Test_Predictions.csv   # used by the sanity-check assertion
├── CE802_P3_Test_Predictions.csv   # used by the sanity-check assertion
├── ce802_part2_classification.ipynb  # rename to match your files
├── ce802_part3_regression.ipynb
├── decistion_tree.png              # generated
└── README.md
```

## Known Issues / Possible Improvements

**Task 1 (classification)**
- `mostFreqMethod()` takes no arguments but is called with two, so option 3 raises a `TypeError`.
- Option 1 (drop `F21`) breaks Part B, which always imputes `F21`.
- The test set is imputed with its own mean; use the training statistic instead.
- `class_names='Class'` in `plot_tree` should be a list like `['False', 'True']`.

**Task 2 (regression)**
- The pie chart uses `.count()` on both conditions, so both slices equal the row count; use `.sum()` to count negatives and positives.
- `MinMaxScaler` is fit on the whole dataset before the train/test split (data leakage), and in Part B it is **re-fit on the test data** with `fit_transform`. Use `scaler.transform` with the training scaler instead, and likewise reuse the fitted `LabelEncoder`s for `F4` and `F36`.
- MAPE is computed on min-max scaled targets, where values near 0 make it blow up; evaluate on the original scale or use MAE/R².
- The target "normalise then de-normalise" step cancels itself out and can be removed.
- Random Forest with `max_depth=2` is likely underfitting; tune depth and `n_estimators`.
- Scaling features and target together is unnecessary; scale features only and keep the target in original units.

**Both**
- The final assertions reference `*_Test_Predictions.csv` files the scripts never create, and the code overwrites the input test files. Save predictions to a separate output file.
- Use scikit-learn `Pipeline`s so preprocessing happens inside each cross-validation fold.
- Add hyperparameter tuning (`GridSearchCV`) and clean up duplicate imports.

## Author

Add your name, student ID and module information here.
