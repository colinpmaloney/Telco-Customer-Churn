# Telco Churn: Logistic Regression vs. Neural Network vs. XGBoost

### The Mission
The goal of this project is to move beyond "black-box" modeling. I compare a hand-built **Logistic Regression** model, a tuned **Neural Network**, and a tuned **XGBoost** classifier to predict customer churn — documenting every design decision and its measured impact.

This project spans Courses 1–3 of the [Stanford Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) by Andrew Ng — evaluating model complexity against real performance gains on a business problem.

### Business Context
Customer churn is a critical metric for service providers. Identifying at-risk customers before they leave allows for targeted retention strategies. This project asks: does the added complexity of a Neural Network produce enough lift in recall to justify deployment over a simpler linear model?

### The Dataset
**IBM Telco Customer Churn** — ~7,000 customers, 19 raw features (30 after encoding). Target variable: `Churn` (binary). Class imbalance: ~73% stayed, ~27% churned.

---

## Results

### Final Metrics

![Metrics Comparison](Images/Metrics-Comparison.png)

| Metric | Logistic Regression | Neural Network |
| :--- | :--- | :--- |
| **Accuracy** | 0.7952 | 0.7866 (val) |
| **F1-Score** | 0.5472 | 0.6381 |
| **Cost (J)** | 0.4173 | 0.4670 |
| **Training Latency** | 1.00s | 4.29s |

**The Neural Network wins on F1-Score (+0.09)** — the metric that matters most here because it balances precision and recall on imbalanced churn data. Logistic Regression has marginally higher raw accuracy but misses far more churners (112 false negatives vs. 65).

### Error & Confidence Breakdown

![Error Breakdown](Images/Error-Breakdown.png)

The confusion matrices show the key tradeoff clearly: LR is more conservative (fewer false positives, more missed churners), while the NN catches significantly more actual churners at the cost of more false alarms. The confidence histograms show the NN produces a much better-separated distribution — the blue (stayed) and red (churned) curves diverge more cleanly, which is why F1 is higher.

### Architecture Sweep

![Model Comparison](Images/Model-Comparison.png)

14 architectures were evaluated across width, depth, and dropout levels. **The best model — `Churn-128-64-d0.00` (F1: 0.667) — uses no dropout at all**, relying solely on L2 regularization. This makes sense: at ~7K rows, stochastic dropout introduces more noise than benefit. The dropout sweep (0.00 → 0.30) shows a clear inverse relationship — higher dropout consistently hurts performance on this dataset size.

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
- **Split:** 80/10/10 train/cv/test (`random_state=817`). CV set used exclusively for validation during training; test set held out until final evaluation.

### 2. Model Architectures

**Logistic Regression** — vectorized NumPy implementation with L2 regularization.

**Neural Network** — best architecture from a 14-model sweep:

```
Input (30 features)
├─ Dense(128, ReLU) + L2(λ=0.001)
├─ Dense(64,  ReLU) + L2(λ=0.001)
└─ Dense(1,   Linear)              ← logits, sigmoid applied post-training
```

> No Dropout — on this dataset size, L2 alone is sufficient. Stacking Dropout compounds over-regularization and hurts F1.

- **Loss:** `BinaryCrossentropy(from_logits=True)` — numerically more stable than applying sigmoid inside the layer.
- **Optimizer:** Adam (α=0.001)
- **Early Stopping:** `patience=15`, `restore_best_weights=True` — model weights are restored to the best-validation-loss epoch, not the final epoch.
- **Class Weights:** Computed via `sklearn.utils.class_weight.compute_class_weight` to address the 73/27 imbalance.

---

## Tuning Log

### Hyperparameters

| Parameter | Logistic Regression | Neural Network |
| :--- | :--- | :--- |
| **Learning Rate (α)** | 1.0 | 0.001 |
| **Regularization (λ)** | 0.0001 | 0.001 |
| **Iterations / Epochs** | 10,000 | 300 (early stopping, patience=15) |
| **Classification Threshold** | 0.57 | 0.57 |

### Optimization Decisions (Neural Network)

| Technique | Outcome | Notes |
| :--- | :--- | :--- |
| Raised α: 0.0001 → 0.001 | ✅ Improved | Adam's standard default; previous LR was too low to converge in 300 epochs |
| EarlyStopping (patience=15) | ✅ Improved | Restores best weights; prevents reporting stale last-epoch metrics |
| L2 Regularization (λ=0.001) | ✅ Improved | Penalizes large weights without stochastic noise |
| Dropout reduction 0.3 → 0.0 | ✅ Improved | L2 already regularizes; Dropout added noise on a small dataset |
| Feature Engineering | ✅ Improved | +0.01 F1 from service count aggregations and `IsHighRisk` composite flag |
| Z-Score normalization | ✅ Improved | More stable gradient flow than range normalization |
| Threshold tuning (0.5 → 0.57) | ✅ Improved | Reduced false positives (predict churn when customer stayed) |
| ReduceLROnPlateau | ❌ Reverted | Caused model to overtrain past its best checkpoint |
| BatchNormalization | ❌ Reverted | Dataset too small for stable batch statistics; compounded over-regularization |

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
- Dropout and L2 both fight overfitting, but they compound. On a small dataset, running both at non-trivial values causes underfitting. Tune them together.
- Not every technique helps every model — ReduceLROnPlateau and BatchNormalization both hurt here. Always measure; never assume.
- Accuracy and F1 measure different things. On imbalanced data, a model can improve accuracy by predicting the majority class more aggressively while simultaneously hurting F1. F1 is the honest metric for churn.
- Threshold tuning is free — adjusting the classification cutoff requires no retraining and directly shifts the precision/recall tradeoff.

**General**
- Change one variable at a time — otherwise you can't isolate what caused an improvement or regression.
- The practical accuracy ceiling for this dataset is ~82–84% for any single model. Gains past ~0.78 come from feature engineering, not architecture tuning.

---

## How to Run

```bash
git clone https://github.com/colinpmaloney/Telco-Customer-Churn.git
cd Telco-Customer-Churn
pip install -r requirements.txt
python3 main.py
```

Output: a single interactive window with two navigable pages (`← →` arrow keys):
- **Page 1** — side-by-side metrics tables for LR and NN
- **Page 2** — confusion matrices and confidence/threshold histograms

To run the full architecture sweep instead:
```python
# In comparisons.py __main__ block, replace:
comparison.logistic_neural_compare()
# with:
comparison.compare_neural_models()
```
