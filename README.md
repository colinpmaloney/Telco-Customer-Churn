# Telco Churn: Logistic Regression vs. Neural Network vs. XGBoost

[![Test customers drawn as dots and sorted by XGBoost result](Images/Web-Dashboard.png)](web/)

**[Explore the interactive version](web/)**: a Next.js dashboard where the trained XGBoost model runs in your browser.

### The Mission
The goal of this project is to move beyond "black-box" modeling. I compare a hand-built **Logistic Regression** model, a tuned **Neural Network**, and a tuned **XGBoost** classifier to predict customer churn.

This project spans Courses 1 and 2 of the [Stanford Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) by Andrew Ng — evaluating model complexity against real performance gains on a business problem.

### Business Context
Customer churn is a critical metric for service providers. Identifying at-risk customers before they leave allows for targeted retention strategies. This project asks: does the added complexity of a Neural Network or boosted tree ensemble produce enough lift to justify deployment over a simpler linear model?

### The Dataset
**IBM Telco Customer Churn** — ~7,000 customers, 19 raw features (30 after encoding, 35 with engineered features). Target variable: `Churn` (binary). Class imbalance: ~73% stayed, ~27% churned.

---

## Results

### Final Metrics

![Metrics Comparison](Images/Metrics-Comparison.png)

<!-- metrics:start (written by web/scripts/export_data.py) -->
| Metric | Logistic Regression | Neural Network | XGBoost |
| :--- | :--- | :--- | :--- |
| **F1-Score** (test) | 0.5472 | 0.6326 | **0.6578** |
| **Accuracy** | 0.7952 (test) | 0.7653 (val) | — |
| **Cost (J)** | 0.4173 (test) | 0.5188 (val) | — |
| **Threshold** | 0.57 | 0.57 | 0.33 |
| **Training Latency** | 1.50s | 20.48s | 0.24s |

*Recorded with Python 3.13.18, TensorFlow 2.22.1 and XGBoost 3.5.0. Latency depends on the machine.*
<!-- metrics:end -->

**XGBoost has the highest F1-Score of the three (+0.025 over the NN) and trains in a fraction of the time.** The margin depends on the network, though: the best architecture in the sweep below ties it at 0.658. XGBoost gets there without normalization, architecture search, or careful learning rate tuning.

### Error & Confidence Breakdown

![Error Breakdown](Images/Error-Breakdown.png)

Logistic Regression misses the most churners: at its 0.57 threshold it catches 87 of 199 and raises 32 false alarms. The Neural Network catches 136 with 95 false alarms. XGBoost catches the most, 149, with 105 false alarms, and has the highest F1. The neural network spreads its probabilities toward 0 and 1, while XGBoost's sit lower, which is why its tuned threshold is 0.33.

### Neural Network Architecture Sweep

![Model Comparison](Images/Model-Comparison.png)

<!-- sweep:start (written by web/scripts/export_data.py) -->
| Architecture | F1-Score (test) |
| :--- | :--- |
| `Churn-128-64-d0.1` | 0.6578 |
| `Churn-128-64-d0.20` | 0.6565 |
| `Churn-128-64-d0.05` | 0.6562 |
| `Churn-128-64-d0.02` | 0.6534 |
| `Churn-128-128-d0.05` | 0.6502 |
| `Churn-128-64-d0.15` | 0.6489 |
| `Churn-128-64-d0.30` | 0.6485 |
| `Churn-128-64-32-d0.05` | 0.6459 |
| `Churn-256-128-64-d0.05` | 0.6444 |
| `Churn-64-32-d0.05` | 0.6440 |
| `Churn-128-64-32-d0.02` | 0.6430 |
| `Churn-256-64-d0.05` | 0.6402 |
| `Churn-256-128-d0.05` | 0.6384 |
| `Churn-128-64-d0.00` | 0.6326 |
<!-- sweep:end -->

14 architectures were evaluated across width, depth, and dropout levels, each trained with the same seed. Scores run from 0.633 to 0.658. The default model, `Churn-128-64-d0.00`, uses no dropout and ranks last here, while `Churn-128-64-d0.1` ranks first. Dropout shows no steady trend, and with one seed per architecture, gaps this small do not settle which network is best.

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
- **Split:** 80/10/10 train/cv/test (`random_state=817`). CV set used for early stopping and hyperparameter tuning; reported F1 scores come from the test set.

### 2. Model Architectures

**Logistic Regression** — vectorized NumPy implementation with L2 regularization.

**Neural Network** — default architecture, one of the 14 in the sweep:

```
Input (35 features)
├─ Dense(128, ReLU) + L2(λ=0.001)
├─ Dense(64,  ReLU) + L2(λ=0.001)
└─ Dense(1,   Linear)              ← logits, sigmoid applied post-training
```

> No Dropout in the default model. It led earlier unseeded sweeps, but not the seeded one above.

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
- **Feature Importance:** Ranked by `gain` (average loss reduction per split). Top signals: `IsHighRisk`, `Contract_Two year`, `InternetService_Fiber optic`.

---

## Tuning Log

The outcomes below were recorded while tuning, before the neural network had a fixed seed. Current scores are in [Results](#results).

### Hyperparameters

| Parameter | Logistic Regression | Neural Network | XGBoost |
| :--- | :--- | :--- | :--- |
| **Learning Rate (α)** | 1.0 | 0.001 | 0.05 |
| **Regularization** | λ=0.0001 (L2) | λ=0.001 (L2) | λ=1.5 (L2), α=0.1 (L1) |
| **Iterations / Epochs** | 10,000 | 300 (early stopping, patience=15) | 500 (early stopping, rounds=50) |
| **Classification Threshold** | 0.57 | 0.57 | CV-tuned (0.33) |

### Optimization Decisions (Neural Network)

| Technique | Outcome | Notes |
| :--- | :--- | :--- |
| Raised α: 0.0001 → 0.001 | ✅ Improved | Adam's standard default; previous LR was too low to converge in 300 epochs |
| EarlyStopping (patience=15) | ✅ Improved | Restores best weights; prevents reporting stale last-epoch metrics |
| L2 Regularization (λ=0.001) | ✅ Improved | Penalizes large weights without stochastic noise |
| Dropout reduction 0.3 → 0.0 | ➖ Inconclusive | Improved in early unseeded runs; not confirmed by the seeded sweep |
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
| Removed `scale_pos_weight` | ✅ Improved | `scale_pos_weight` and threshold tuning both compensate for the 73/27 class imbalance — running both doubles up. Removing `scale_pos_weight` and letting the threshold sweep handle imbalance alone improved CV F1 by +0.006 and dropped training from 198 → 81 trees (70 in the current run) |
| `n_estimators` 100 → 500 | ✅ Marginal | Default 100 hit its ceiling (stopped at tree 92/100); 500 stopped at 198 — small F1 gain, negligible cost (+0.26s) |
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
- Dropout and L2 both fight overfitting, so tune them together. In the seeded sweep, adding dropout on top of L2 did not hurt.
- Not every technique helps every model — ReduceLROnPlateau and BatchNormalization both hurt here. Always measure; never assume.
- Accuracy and F1 measure different things. On imbalanced data, a model can improve accuracy by predicting the majority class more aggressively while simultaneously hurting F1. F1 is the honest metric for churn.
- Threshold tuning is free — adjusting the classification cutoff requires no retraining and directly shifts the precision/recall tradeoff.

**XGBoost / Boosted Tree Ensembles**
- On structured tabular data at this scale (~7K rows), XGBoost matched or beat every neural network tested, and trained in 0.24s vs. 20.48s for the default NN on the same machine.
- XGBoost does not require feature normalization — tree splits are invariant to monotonic transformations of feature values.
- Early stopping removes the need to manually tune `n_estimators` — set it high and let the CV loss decide.
- The default `max_depth=6` overfit on this dataset. Shallower trees (depth 5) generalized better, confirming that churn is a relatively simple decision boundary.
- Sweeping hyperparameters one at a time on CV F1 (never consulting the test set) is a clean, reproducible tuning protocol that avoids leakage.

**General**
- Fix the random seed. Without one, the same network's F1 moved by more than 0.02 between runs, about as much as the whole architecture sweep.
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

To regenerate every number, chart and table on this page and in the web app from one run (about 5 minutes):

```bash
python3 web/scripts/export_data.py
```

Output of `main.py`: a single interactive window with two navigable pages (`← →` arrow keys):
- **Page 1** — side-by-side metrics tables
- **Page 2** — confusion matrices and confidence/threshold histograms

Three comparison modes are available in `main.py`:

```python
comparison.neural_xgb_compare()      # Neural Network vs. XGBoost (default)
comparison.logistic_neural_compare()  # Logistic Regression vs. Neural Network
comparison.compare_neural_models()    # Full 14-architecture neural network sweep
```
