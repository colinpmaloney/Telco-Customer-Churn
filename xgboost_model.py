import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import f1_score


def _find_best_threshold(model, X_cv, y_cv):
    """Sweep prediction thresholds on CV set and return the one with best F1."""
    probs = model.predict_proba(X_cv)[:, 1]
    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.2, 0.7, 0.01):
        f1 = f1_score(y_cv, (probs >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return best_thresh, best_f1


def create_xgb_model(X_train, y_train, X_cv, y_cv, feature_names=None, jobs=1):
    pos_class_weight = (len(y_train) - np.sum(y_train)) / np.sum(y_train)

    model = XGBClassifier(
        random_state=817,
        learning_rate=0.05,

        # --- Handle Skewed 70/30 Data Set ---
        scale_pos_weight=pos_class_weight,

        # --- Feature subsampling ---
        colsample_bytree=0.8,
        colsample_bynode=0.8,

        # --- Row subsampling ---
        subsample=0.8,

        # --- Regularization ---
        reg_lambda=1.5,
        reg_alpha=0.1,
        max_depth=5,
        gamma=0.1,
        min_child_weight=5,

        # --- Best Fit ---
        n_estimators=500,
        early_stopping_rounds=50,

        # --- Speed ---
        n_jobs=jobs
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_cv, y_cv)],
        verbose=False,
    )

    best_thresh, cv_f1 = _find_best_threshold(model, X_cv, y_cv)

    print(f"  Best Iteration:    {model.best_iteration}")
    print(f"  Best CV Threshold: {best_thresh:.2f}  (CV F1: {cv_f1:.4f})")

    _print_feature_importance(model, feature_names)

    # Attach threshold so the caller can use it for predictions
    model.best_threshold = best_thresh
    return model


def _print_feature_importance(model, feature_names=None):
    scores = model.get_booster().get_score(importance_type='gain')
    if not scores:
        return

    sorted_features = sorted(
        scores.items(), key=lambda x: x[1], reverse=True)[:8]

    print("\n  Top Features by Gain:")
    for fname, gain in sorted_features:
        col_idx = int(fname[1:])
        label = feature_names[col_idx] if feature_names is not None else fname
        print(f"    {label:<40} gain={gain:.2f}")
