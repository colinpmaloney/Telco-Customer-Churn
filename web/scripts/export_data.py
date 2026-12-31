"""Train the repo's three models and export everything the web app needs.

Run from anywhere:  python web/scripts/export_data.py
Writes JSON into web/data/. The app never invents a number: it all comes from here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "data"
sys.path.insert(0, str(ROOT))

from constants import LR_THRESHOLD, NN_THRESHOLD  # noqa: E402
from data_processing import initialize_data  # noqa: E402
from logistic_regression import gradient_descent_vectorized, sigmoid  # noqa: E402
from neural_network import create_model  # noqa: E402
from xgboost_model import create_xgb_model  # noqa: E402

SEED = 817
THRESHOLDS = np.arange(0.2, 0.7, 0.01)  # same sweep as xgboost_model.py
SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def write(name, payload):
    path = OUT / name
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def load_raw():
    """The same rows, in the same order, that initialize_data() works with."""
    df = pd.read_csv(ROOT / "datasets" / "Telco-Customer-Churn.csv")
    df = df[df["TotalCharges"].str.strip() != ""].reset_index(drop=True)
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    return df


def split(df):
    """Mirror of the 80/10/10 split in data_processing.py."""
    train = df.sample(frac=0.8, random_state=SEED)
    rest = df.drop(train.index)
    cv = rest.sample(frac=0.5, random_state=SEED)
    return train, cv, rest.drop(cv.index)


def export_customers(df):
    def codes(col, order):
        return "".join(str(order.index(v)) for v in df[col])

    write("customers.json", {
        "contract": codes("Contract", ["Month-to-month", "One year", "Two year"]),
        "internet": codes("InternetService", ["No", "DSL", "Fiber optic"]),
        "churn": codes("Churn", ["No", "Yes"]),
        "tenure": df["tenure"].tolist(),
        "monthly": df["MonthlyCharges"].tolist(),
    })


def fit_bill(df):
    """Monthly price is almost a pure function of the services chosen."""
    cols = {"base": np.ones(len(df)),
            "dsl": df["InternetService"] == "DSL",
            "fiber": df["InternetService"] == "Fiber optic"}
    cols |= {s: df[s] == "Yes" for s in SERVICES}
    A = np.column_stack([np.asarray(c, float) for c in cols.values()])
    y = df["MonthlyCharges"].to_numpy()
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - A @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"bill model R2 = {r2:.4f}")
    return {k: round(float(c), 2) for k, c in zip(cols, coef)}


def export_xgb(model, names, train, bill, threshold):
    booster = model.get_booster()[: model.best_iteration + 1]
    raw = json.loads(booster.save_raw("json"))["learner"]
    base = float(raw["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in raw["gradient_booster"]["model"]["trees"]:
        # For a leaf, left is -1 and split_conditions holds the leaf's value.
        trees.append({"f": t["split_indices"], "v": t["split_conditions"],
                      "l": t["left_children"], "r": t["right_children"]})

    df = train.copy()
    df["CoreProductsCount"] = ((df["InternetService"] != "No").astype(int)
                               + (df["PhoneService"] == "Yes"))
    addons = ["OnlineSecurity", "TechSupport", "DeviceProtection", "OnlineBackup"]
    df["InternetAddonsCount"] = (df[addons] == "Yes").sum(axis=1)
    norm = {c: [float(df[c].mean()), float(df[c].std())] for c in
            ["TotalCharges", "MonthlyCharges", "tenure",
             "CoreProductsCount", "InternetAddonsCount"]}
    write("model.json", {"features": names, "norm": norm, "bill": bill,
                         "baseMargin": float(np.log(base / (1 - base))),
                         "threshold": round(float(threshold), 2), "trees": trees})


def tune(y, p):
    return float(max(THRESHOLDS, key=lambda t: f1_score(y, p >= t)))


def main():
    OUT.mkdir(exist_ok=True)
    X_train, y_train, X_cv, y_cv, X_test, y_test, w, b, names = initialize_data()
    raw = load_raw()
    train, _, test = split(raw)
    assert ((test["Churn"] == "Yes").to_numpy() == y_test).all(), "split drifted"

    probs = {}
    w, b = gradient_descent_vectorized(X_train, y_train, w, b)
    probs["lr"] = (sigmoid(X_cv @ w + b), sigmoid(X_test @ w + b))

    # Early stopping watches the CV set, so the test set stays unseen.
    tf.keras.utils.set_random_seed(SEED)
    nn, _ = create_model(X_cv, y_cv, X_train, y_train)
    probs["nn"] = tuple(tf.sigmoid(nn.predict(X, verbose=0)).numpy().ravel()
                        for X in (X_cv, X_test))

    xgb = create_xgb_model(X_train, y_train, X_cv, y_cv, names)
    probs["xgb"] = tuple(xgb.predict_proba(X)[:, 1] for X in (X_cv, X_test))

    names_by_id = {"lr": "Logistic Regression", "nn": "Neural Network", "xgb": "XGBoost"}
    fixed = {"lr": LR_THRESHOLD, "nn": NN_THRESHOLD, "xgb": 0.5}
    resamples = np.random.default_rng(SEED).integers(0, len(y_test), (1000, len(y_test)))
    models, boot = [], {}
    for key, (p_cv, p_test) in probs.items():
        t = tune(y_cv, p_cv)
        boot[key] = np.array([f1_score(y_test[i], p_test[i] >= t) for i in resamples])
        lo, hi = np.percentile(boot[key], [2.5, 97.5])
        models.append({
            "id": key, "name": names_by_id[key], "threshold": round(t, 2),
            "fixedThreshold": fixed[key],
            "f1Fixed": round(f1_score(y_test, p_test >= fixed[key]), 4),
            "f1": round(f1_score(y_test, p_test >= t), 4),
            "f1Low": round(float(lo), 4), "f1High": round(float(hi), 4),
            "auc": round(roc_auc_score(y_test, p_test), 4),
            "accuracy": round(accuracy_score(y_test, p_test >= t), 4),
            "probs": [round(float(p), 4) for p in p_test],
        })
        print({k: v for k, v in models[-1].items() if k != "probs"})
    gap = np.percentile(boot["xgb"] - boot["lr"], [2.5, 97.5]).round(4).tolist()
    print("XGB - LR F1 gap, 95% interval:", gap)
    for lo in np.arange(0, 1, 0.2):
        m = (probs["xgb"][1] >= lo) & (probs["xgb"][1] < lo + 0.2)
        if m.any():
            print(f"calibration {lo:.1f}-{lo + .2:.1f}: n={m.sum()} "
                  f"predicted={probs['xgb'][1][m].mean():.2f} actual={y_test[m].mean():.2f}")

    export_customers(raw)
    export_xgb(xgb, names, train, fit_bill(raw), xgb.best_threshold)
    write("evaluation.json", {"churned": "".join(map(str, y_test)), "gap": gap,
                              "monthly": test["MonthlyCharges"].tolist(),
                              "models": models})

    # Golden rows: the TypeScript port must reproduce these exactly.
    cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            *SERVICES, "InternetService", "Contract", "PaperlessBilling",
            "PaymentMethod", "MonthlyCharges", "TotalCharges"]
    (ROOT / "web" / "tests" / "golden.json").write_text(json.dumps([
        {"input": row, "p": float(p)}
        for row, p in zip(test[cols].to_dict("records"), probs["xgb"][1])
    ], separators=(",", ":")))


if __name__ == "__main__":
    main()
