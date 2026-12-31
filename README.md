# Telco Churn: Logistic Regression vs. Neural Network vs. XGBoost

[![Test customers drawn as dots and sorted by XGBoost result](Images/Web-Dashboard.png)](web/)

**[Explore the interactive version](web/)**: a Next.js dashboard where the trained XGBoost model runs in your browser.

Built by [Colin Maloney](https://resume-site-peach-eight.vercel.app).

### The Mission
The goal of this project is to move beyond "black-box" modeling. I compare a hand-built **Logistic Regression** model, a tuned **Neural Network**, and a tuned **XGBoost** classifier to predict customer churn.

This project spans Courses 1 and 2 of the [Stanford Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) by Andrew Ng — evaluating model complexity against real performance gains on a business problem.

### Business Context
Customer churn is a critical metric for service providers. Identifying at-risk customers before they leave allows for targeted retention strategies. This project asks: does the added complexity of a Neural Network or boosted tree ensemble produce enough lift to justify deployment over a simpler linear model?

### The Dataset
**IBM Telco Customer Churn** — ~7,000 customers, 19 raw features (30 after encoding, 35 with the engineered ones). Target variable: `Churn` (binary). Class imbalance: ~73% stayed, ~27% churned.

---

## Results

### Final Metrics

![Metrics Comparison](Images/Metrics-Comparison.png)

| Metric | Logistic Regression | Neural Network | XGBoost |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 0.7952 | 0.7852 (val) | — |
| **F1-Score** | 0.5472 | 0.6300 | **0.6576** |
| **Cost (J)** | 0.4173 | 0.4679 (val) | — |
| **Training Latency** | 0.75s | 5.67s | **0.10s** |

These numbers, the two screenshots and the [interactive version](web/) all come from one saved run on an Apple M1 Pro, stored in [`web/data/results.json`](web/data/results.json). The Neural Network has no fixed seed, so its scores and training time vary. It was trained 11 times and the run with the median F1 was kept (range 0.615 to 0.659).

**XGBoost wins on F1-Score (+0.028 over NN) while training about 57× faster.** On structured tabular data, gradient boosted trees consistently outperform neural networks at this data scale — capturing non-linear feature interactions without requiring normalization, architecture search, or careful learning rate tuning.

### Error & Confidence Breakdown

![Error Breakdown](Images/Error-Breakdown.png)

The confusion matrices show the progression clearly: Logistic Regression misses the most churners (conservative threshold, more false negatives), the Neural Network improves recall at the cost of more false alarms, and XGBoost achieves the best balance — highest F1 with a well-calibrated confidence distribution. The confidence histograms show how each model scored the two groups and where its threshold falls.

### Neural Network Architecture Sweep

![Model Comparison](Images/Model-Comparison.png)

14 architectures were evaluated across width, depth, and dropout levels. The chart shows each one's median F1 over 12 repeat sweeps. **No architecture is a clear winner:** the medians span only 0.634 to 0.643, while a single architecture moves by 0.02 to 0.05 between sweeps. Nine of the 14 came first in at least one sweep, and the best single score was 0.656. Dropout from 0.00 to 0.30 shows no consistent effect either. The project uses `Churn-128-64-d0.00` (median F1: 0.641) because it is simple and scores as well as the rest. The sweep is a separate test that stops training on the validation set, so that figure differs from the 0.6300 in the results table.

> **Known limitation:** the sweep shares one `EarlyStopping` object, and Keras does not reset its best loss between models. Most networks after the first therefore stop after 15 epochs and go back to their first-epoch weights. Repeating the 12 sweeps with a fresh object per model gave medians of 0.621 to 0.641, again with no clear winner.

---

## Technical Implementation

### 1. Data Engineering & Pre-processing

- **Cleaning:** Empty strings in `TotalCharges` converted to `NaN` and dropped (11 rows).
- **Encoding:** One-Hot Encoding for 15 categorical features (`drop_first=True`).
- **Feature Engineering:** 5 derived features added:

| Feature | Definition | Rationale |
| :--- | :--- | :--- |
| `CoreProductsCount` | Internet + Phone subscriptions | Measures service commitment |
| `InternetAddonsCount` | Sum of 4 internet add-on flags | Higher addons → higher lock-in |
| `Unprotected` | No OnlineSecurity AND no TechSupport | Dissatisfied users are churn-prone |
| `Relationships` | Has Partner OR Dependents | Stable home life correlates with lower churn |
| `IsHighRisk` | High charges + short tenure + no 2yr contract | Composite high-churn-risk flag |

- **Normalization:** Z-score `(x - μ) / σ` for 5 continuous features. Statistics fit on training set only — applied to CV and test sets to prevent leakage.
- **Split:** 80/10/10 train/cv/test (`random_state=817`). CV set used exclusively for hyperparameter tuning; the Logistic Regression and XGBoost models never see the test set before final evaluation. The Neural Network's early stopping monitors the test set in the final comparison (`DEV_MODE = False`), so its scores may be slightly optimistic.

### 2. Model Architectures

**Logistic Regression** — vectorized NumPy implementation with L2 regularization.

**Neural Network** — one of 14 architectures compared in the sweep, which found no clear winner:

```
Input (35 features)
├─ Dense(128, ReLU) + L2(λ=0.001)
├─ Dense(64,  ReLU) + L2(λ=0.001)
└─ Dense(1,   Linear)              ← logits, sigmoid applied post-training
```

> No Dropout — L2 alone is sufficient here. Adding Dropout made no consistent difference to F1.

- **Loss:** `BinaryCrossentropy(from_logits=True)` — numerically more stable than applying sigmoid inside the layer.
- **Optimizer:** Adam (α=0.001)
- **Early Stopping:** `patience=15`, `restore_best_weights=True` — model weights are restored to the best-validation-loss epoch, not the final epoch.
- **Class Weights:** Computed via `sklearn.utils.class_weight.compute_class_weight` to address the 73/27 imbalance.

**XGBoost** — gradient boosted tree ensemble tuned via sequential single-parameter sweeps on CV F1:

```
n_estimators    = 500  (with early stopping)
learning_rate   = 0.05
max_depth       = 5
min_child_weight= 5
subsample       = 0.8
colsample_bytree= 0.8
colsample_bynode= 0.8
reg_lambda      = 1.5   (L2)
reg_alpha       = 0.1   (L1)
gamma           = 0.1
```

- **Early Stopping:** `early_stopping_rounds=50` — training halts when CV loss stops improving, preventing overfitting without manually tuning `n_estimators`.
- **Threshold Tuning:** Prediction threshold swept on CV set (`0.20 → 0.70`) to maximize F1 — the default 0.5 is suboptimal for imbalanced data.
- **Feature Importance:** Ranked by `gain` (average loss reduction per split). Top signals: `IsHighRisk`, `StreamingTV_No internet service`, `Contract_Two year`.

---

## Tuning Log

### Hyperparameters

| Parameter | Logistic Regression | Neural Network | XGBoost |
| :--- | :--- | :--- | :--- |
| **Learning Rate (α)** | 1.0 | 0.001 | 0.05 |
| **Regularization** | λ=0.0001 (L2) | λ=0.001 (L2) | λ=1.5 (L2), α=0.1 (L1) |
| **Iterations / Epochs** | 10,000 | 300 (early stopping, patience=15) | 500 (early stopping, rounds=50) |
| **Classification Threshold** | 0.57 | 0.57 | CV-tuned (0.35) |

### Optimization Decisions (Neural Network)

| Technique | Outcome | Notes |
| :--- | :--- | :--- |
| Raised α: 0.0001 → 0.001 | ✅ Improved | Adam's standard default; previous LR was too low to converge in 300 epochs |
| EarlyStopping (patience=15) | ✅ Improved | Restores best weights; prevents reporting stale last-epoch metrics |
| L2 Regularization (λ=0.001) | ✅ Improved | Penalizes large weights without stochastic noise |
| Dropout reduction 0.3 → 0.0 | ➖ No clear effect | Within run-to-run noise over 12 sweeps; kept at 0.0 for simplicity |
| Feature Engineering | ✅ Improved | +0.01 F1 from service count aggregations and `IsHighRisk` composite flag |
| Z-Score normalization | ✅ Improved | More stable gradient flow than range normalization |
| Threshold tuning (0.5 → 0.57) | ✅ Improved | Reduced false positives (predict churn when customer stayed) |
| ReduceLROnPlateau | ❌ Reverted | Caused model to overtrain past its best checkpoint |
| BatchNormalization | ❌ Reverted | Dataset too small for stable batch statistics; compounded over-regularization |

### Optimization Decisions (XGBoost)

Each parameter was swept independently on CV F1, holding all others fixed. Test set was never consulted during tuning.

| Parameter | Values Tested | Winner | Notes |
| :--- | :--- | :--- | :--- |
| `reg_lambda` | 0.001, 0.01, 0.02, 0.05, 0.1, 0.5, 1, **1.5** | **1.5** | Stronger L2 reduces variance on small tabular dataset |
| `reg_alpha` | 0, 0.01, 0.05, **0.1**, 0.5, 1 | **0.1** | Moderate L1 zeroes out low-signal one-hot features |
| `max_depth` | 3, 4, **5**, 6 | **5** | XGBoost default (6) overfit; churn is a shallow problem |
| `min_child_weight` | 1, 3, **5**, 10, 20 | **5** | Prevents splits on tiny customer groups |
| `gamma` | 0, 0.05, **0.1**, 0.2, 0.5, 1, 2 | **0.1** | Minimum loss gate prunes low-value splits |
| `subsample` | 0.5, 0.6, 0.7, **0.8**, 0.9, 1.0 | **0.8** | Row subsampling for stochastic boosting |
| `colsample_bytree` | 0.5–1.0 | **0.8** | Feature diversity per tree |
| `colsample_bynode` | 0.5–1.0 | **0.8** | Feature diversity per split (random forest-style) |
| `learning_rate` | 0.01, 0.02, **0.05**, 0.1, 0.2 | **0.05** | Lower rates need more trees; pairs with early stopping |

**Additional Techniques**

| Technique | Outcome | Notes |
| :--- | :--- | :--- |
| Threshold sweep on CV set (0.5 → tuned) | ✅ Improved | Sweeping thresholds 0.20–0.70 on CV F1 instead of using the default 0.5 gained ~0.04 F1 — free improvement, no retraining required |
| Removed `scale_pos_weight` | ✅ Improved | `scale_pos_weight` and threshold tuning both compensate for the 73/27 class imbalance — running both doubles up. Removing `scale_pos_weight` and letting the threshold sweep handle imbalance alone improved CV F1 by +0.006 and dropped training from 198 → 81 trees |
| `n_estimators` 100 → 500 | ✅ Marginal | Default 100 hit its ceiling (stopped at tree 92/100); 500 stopped at 198 — small F1 gain, negligible cost |
| Parallel training (`n_jobs=-1`) | ❌ Reverted | Dataset too small relative to thread-spawning overhead — slower than single-threaded |

---

## Key Takeaways

**Data Pre-Processing**
- NaN values propagate silently — must be handled before any modeling.
- Z-Score normalization is preferable to range normalization for neural networks because it standardizes variance, not just scale, giving gradient descent smoother loss contours.
- Normalization statistics must be computed on training data only. Applying them to CV/test before fitting is data leakage.

**Logistic Regression**
- Feature scaling unlocks a much higher learning rate (α=1 vs α=0.001 for NN), reducing the iterations needed to converge.
- Vectorized matrix operations are dramatically faster than per-sample loops.

**Neural Network**
- A learning rate that is too low (0.0001) fails to converge meaningfully in a bounded epoch budget.
- `EarlyStopping(restore_best_weights=True)` is essential — without it, you use the final epoch's weights, not the best ones.
- Dropout and L2 both fight overfitting. With L2 already in place, Dropout from 0.00 to 0.30 made no consistent difference here.
- One training run is not enough to rank similar networks. Repeat the runs and compare medians.
- Not every technique helps every model — ReduceLROnPlateau and BatchNormalization both hurt here. Always measure; never assume.
- Accuracy and F1 measure different things. On imbalanced data, a model can improve accuracy by predicting the majority class more aggressively while simultaneously hurting F1. F1 is the honest metric for churn.
- Threshold tuning is free — adjusting the classification cutoff requires no retraining and directly shifts the precision/recall tradeoff.

**XGBoost / Boosted Tree Ensembles**
- On structured tabular data at this scale (~7K rows), gradient boosted trees outperform neural networks in both F1 and training speed. XGBoost achieved a higher F1 in 0.10s vs. 5.67s for the NN.
- XGBoost does not require feature normalization — tree splits are invariant to monotonic transformations of feature values.
- Early stopping removes the need to manually tune `n_estimators` — set it high and let the CV loss decide.
- The default `max_depth=6` overfit on this dataset. Shallower trees (depth 5) generalized better, confirming that churn is a relatively simple decision boundary.
- Sweeping hyperparameters one at a time on CV F1 (never consulting the test set) is a clean, reproducible tuning protocol that avoids leakage.

**General**
- Change one variable at a time — otherwise you can't isolate what caused an improvement or regression.
- The practical accuracy ceiling for this dataset is ~82–84% for any single model. Gains past ~0.78 come from feature engineering, not architecture tuning.
- Never consult the test set during hyperparameter tuning. The test set exists to report a single honest final number, not to guide decisions.

---

## How to Run

```bash
git clone https://github.com/colinpmaloney/Telco-Customer-Churn.git
cd Telco-Customer-Churn
pip install -r requirements.txt
python3 main.py
```

Output: a single interactive window with two navigable pages (`← →` arrow keys):
- **Page 1** — side-by-side metrics tables
- **Page 2** — confusion matrices and confidence/threshold histograms

Three comparison modes are available in `main.py`:

```python
comparison.neural_xgb_compare()      # Neural Network vs. XGBoost (default)
comparison.logistic_neural_compare()  # Logistic Regression vs. Neural Network
comparison.compare_neural_models()    # Full 14-architecture neural network sweep
```
