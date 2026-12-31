"""The single source for every published number: one run feeds the app and the README.

    python web/scripts/export_data.py

Runs the comparisons in comparisons.py and records what they pass to visualize_data()
and compare_models(). From that one run it writes web/data/*.json for the app, the
charts in Images/ and the results tables in README.md. Nothing is scored here.
"""
import json
import platform
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xgboost  # noqa: E402
from matplotlib.backend_bases import KeyEvent  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))

import comparisons  # noqa: E402
import visualization  # noqa: E402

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


def save_charts(pages):
    """Draw with visualization.py as usual, saving each page instead of showing it."""
    def save():
        fig = plt.gcf()
        for i, name in enumerate(pages):
            if i:
                fig.canvas.callbacks.process(
                    "key_press_event", KeyEvent("key_press_event", fig.canvas, "right"))
            fig.savefig(ROOT / "Images" / name, dpi=150 if len(pages) > 1 else 110)
        plt.close(fig)
    visualization.plt.show = save


def table(header, rows):
    lines = [header, [":---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def update_readme(models, sweep, versions):
    lr, nn, xgb = (m["metrics"] for m in models)
    best = max(models, key=lambda m: float(m["metrics"]["F1-Score"]))["id"]
    f1 = [f"**{m['metrics']['F1-Score']}**" if m["id"] == best else m["metrics"]["F1-Score"]
          for m in models]
    metrics = table(["Metric", "Logistic Regression", "Neural Network", "XGBoost"], [
        ["**F1-Score** (test)", *f1],
        ["**Accuracy**", f"{lr['Accuracy']} (test)", f"{nn['Val Accuracy']} (val)", "—"],
        ["**Cost (J)**", f"{lr['Cost (J)']} (test)", f"{nn['Val Cost (J)']} (val)", "—"],
        ["**Threshold**", *(f"{m['threshold']:.2f}" for m in models)],
        ["**Training Latency**", lr["Latency"], nn["Latency"], xgb["Latency"]],
    ])
    metrics += f"\n\n*Recorded with {versions}. Latency depends on the machine.*"
    blocks = {"metrics": metrics,
              "sweep": table(["Architecture", "F1-Score (test)"],
                             [[f"`{m['name']}`", f"{m['f1']:.4f}"] for m in sweep])}

    path = ROOT / "README.md"
    text = path.read_text()
    for name, block in blocks.items():
        text, found = re.subn(rf"(<!-- {name}:start.*?-->\n).*?(\n<!-- {name}:end -->)",
                              lambda m: m[1] + block + m[2], text, flags=re.S)
        assert found == 1, f"README.md is missing its {name} markers"
    path.write_text(text)
    print("updated README.md")


def main():
    shown, trained, sweep = {}, {}, []
    train_xgb, draw, draw_sweep = (
        comparisons.create_xgb_model, visualization.visualize_data, visualization.compare_models)

    def record_xgb(*args, **kwargs):
        trained["xgb"] = train_xgb(*args, **kwargs)
        return trained["xgb"]

    def record_and_draw(y, **kw):
        shown.update(kw)
        save_charts(["Metrics-Comparison.png", "Error-Breakdown.png"])
        draw(y, **kw)

    def record_sweep(models, scores):
        sweep.extend({"name": m.name, "f1": round(float(s), 4)} for m, s in zip(models, scores))
        save_charts(["Model-Comparison.png"])
        draw_sweep(models, scores)

    comparisons.create_xgb_model = record_xgb
    comparison = comparisons.MachineLearningComparison()

    # main.py's default comparison: neural network vs. XGBoost.
    comparisons.visualize_data = record_and_draw
    comparison.neural_xgb_compare()
    nn = result("nn", "Neural Network", shown["one_predictions"], shown["one_threshold"], shown["one_metrics"])
    xgb = result("xgb", "XGBoost", shown["two_predictions"], shown["two_threshold"], shown["two_metrics"])

    # Logistic regression comes from the other comparison. Only record this one:
    # it passes argument names that visualize_data() does not accept.
    comparisons.visualize_data = lambda y, one, two, **kw: shown.update(lr=one, **kw)
    comparison.logistic_neural_compare()
    lr = result("lr", "Logistic Regression", shown["lr"], shown["lr_threshold"], shown["lr_metrics"])

    comparisons.compare_models = record_sweep
    comparison.compare_neural_models()
    sweep.sort(key=lambda m: -m["f1"])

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
    versions = (f"Python {platform.python_version()}, TensorFlow {tf.__version__} "
                f"and XGBoost {xgboost.__version__}")
    write(WEB / "data" / "results.json", {"models": [lr, nn, xgb], "sweep": sweep})
    update_readme([lr, nn, xgb], sweep, versions)
    write(WEB / "data" / "test-customers.json", {"columns": RAW, "rows": test[RAW].values.tolist()})
    export_model(trained["xgb"], comparison.feature_names, raw[raw["split"] == 0])


if __name__ == "__main__":
    main()
