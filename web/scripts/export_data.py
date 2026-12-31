"""Run the repo's own comparisons and record what they produce, for the web app.

    python web/scripts/export_data.py

main.py ends by handing its results to visualize_data(). This script calls the same
comparison methods and records those arguments instead of opening a window, so every
number in the app is one the original code computed. Nothing is tuned or scored here.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))

import comparisons  # noqa: E402

# main.py sets no seed, so the neural network differs a little on every run.
# Fixing one here only makes this export repeatable.
SEED = 817
RAW = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
       "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
       "TechSupport", "StreamingTV", "StreamingMovies", "InternetService", "Contract",
       "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]


def write(path, payload):
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def load_raw():
    """The rows initialize_data() keeps, before encoding, tagged with its split."""
    df = pd.read_csv(ROOT / "datasets" / "Telco-Customer-Churn.csv")
    df = df[df["TotalCharges"].str.strip() != ""].reset_index(drop=True)
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    train = df.sample(frac=0.8, random_state=817)
    rest = df.drop(train.index)
    cv = rest.sample(frac=0.5, random_state=817)
    df["split"] = 2
    df.loc[train.index, "split"] = 0
    df.loc[cv.index, "split"] = 1
    return df


def result(model_id, name, probs, threshold, metrics):
    return {
        "id": model_id, "name": name, "threshold": round(float(threshold), 2),
        "metrics": {k: f"{v:.4f}" if isinstance(v, float) else str(v)
                    for k, v in metrics.items()},
        "probs": [round(float(p), 5) for p in np.ravel(probs)],
    }


def export_model(model, names, train):
    booster = model.get_booster()[: model.best_iteration + 1]
    raw = json.loads(booster.save_raw("json"))["learner"]
    base = float(raw["learner_model_param"]["base_score"].strip("[]"))
    # For a leaf, left is -1 and split_conditions holds the leaf's value.
    trees = [{"f": t["split_indices"], "v": t["split_conditions"],
              "l": t["left_children"], "r": t["right_children"]}
             for t in raw["gradient_booster"]["model"]["trees"]]

    df = train.copy()
    df["CoreProductsCount"] = ((df["InternetService"] != "No").astype(int)
                               + (df["PhoneService"] == "Yes"))
    addons = ["OnlineSecurity", "TechSupport", "DeviceProtection", "OnlineBackup"]
    df["InternetAddonsCount"] = (df[addons] == "Yes").sum(axis=1)
    norm = {c: [float(df[c].mean()), float(df[c].std())] for c in
            ["TotalCharges", "MonthlyCharges", "tenure",
             "CoreProductsCount", "InternetAddonsCount"]}

    # The same ranking xgboost_model.py prints after training.
    gain = model.get_booster().get_score(importance_type="gain")
    top = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:8]
    write(WEB / "data" / "model.json", {
        "features": names, "norm": norm, "baseMargin": float(np.log(base / (1 - base))),
        "threshold": round(float(model.best_threshold), 2), "trees": trees,
        "importance": [{"feature": names[int(f[1:])], "gain": round(g, 2)} for f, g in top],
    })


def main():
    shown, trained = {}, {}
    original = comparisons.create_xgb_model

    def record_xgb(*args, **kwargs):
        trained["xgb"] = original(*args, **kwargs)
        return trained["xgb"]

    comparisons.create_xgb_model = record_xgb
    comparisons.visualize_data = lambda y, *preds, **kw: shown.update(
        y=y, one=preds[0] if preds else kw["one_predictions"],
        two=preds[1] if preds else kw["two_predictions"], **kw)

    # main.py's default comparison: neural network vs. XGBoost.
    tf.keras.utils.set_random_seed(SEED)
    comparison = comparisons.MachineLearningComparison()
    comparison.neural_xgb_compare()
    nn = result("nn", "Neural Network", shown["one"], shown["one_threshold"], shown["one_metrics"])
    xgb = result("xgb", "XGBoost", shown["two"], shown["two_threshold"], shown["two_metrics"])

    # The logistic regression half of the other comparison. Its closing call to
    # visualize_data() uses argument names that function no longer has; recording
    # the arguments sidesteps that.
    comparison.logistic_neural_compare()
    lr = result("lr", "Logistic Regression", shown["one"], shown["lr_threshold"], shown["lr_metrics"])

    raw = load_raw()
    test = raw[raw["split"] == 2]
    assert ((test["Churn"] == "Yes").to_numpy() == comparison.y_set).all(), "split drifted"

    write(WEB / "data" / "customers.json", {
        "split": "".join(map(str, raw["split"])),
        "churn": "".join("1" if c == "Yes" else "0" for c in raw["Churn"]),
        "contract": "".join(str(["Month-to-month", "One year", "Two year"].index(c)) for c in raw["Contract"]),
        "internet": "".join(str(["No", "DSL", "Fiber optic"].index(c)) for c in raw["InternetService"]),
        "tenure": raw["tenure"].tolist(), "monthly": raw["MonthlyCharges"].tolist(),
    })
    write(WEB / "data" / "results.json", {"models": [lr, nn, xgb]})
    write(WEB / "data" / "test-customers.json", {"columns": RAW, "rows": test[RAW].values.tolist()})
    export_model(trained["xgb"], comparison.feature_names, raw[raw["split"] == 0])


if __name__ == "__main__":
    main()
