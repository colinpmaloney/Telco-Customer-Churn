import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Model


def visualize_data_individually(y_test, predictions, model_name, threshold=0.5):
    y_hat = np.where(predictions >= threshold, 1, 0)

    fig, ax = plt.subplots(2, 1, figsize=(12, 5))
    fig.canvas.manager.set_window_title(f"Telco Churn Rate - {model_name}")
    cm = confusion_matrix(y_test, y_hat)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0],
                xticklabels=['Stayed (0)', 'Churned (1)'],
                yticklabels=['Stayed (0)', 'Churned (1)'])
    ax[0].set_title(
        f"Confusion Matrix (Error Breakdown) - {model_name}", fontsize=16)
    ax[0].set_xlabel("Predicted Label", fontsize=12)
    ax[0].set_ylabel("True Label", fontsize=12)

    sns.histplot(x=predictions.flatten(), hue=y_test, element="step", stat="density",
                 common_norm=False, kde=True, ax=ax[1], palette=['blue', 'red'])
    ax[1].axvline(x=threshold, color='black', linestyle='--',
                  linewidth=2, label=f'Threshold ({threshold})')
    ax[1].set_title(
        f"Network Confidence & Threshold Analysis - {model_name}", fontsize=16)
    ax[1].set_xlabel("Sigmoid Output Probability ($P(Y=1|X)$)", fontsize=12)
    ax[1].set_ylabel("Density", fontsize=12)
    ax[1].legend(['Threshold', 'Actually Churned (1)', 'Actually Stayed (0)'])

    plt.tight_layout()
    plt.show()


def visualize_data(y_test, log_predictions, nn_predictions,
                   lr_metrics: dict, nn_metrics: dict,
                   lr_threshold=0.5, nn_threshold=0.5):
    # Figure 1: Metrics tables
    fig1, ax1 = plt.subplots(1, 2, figsize=(14, 5))
    fig1.canvas.manager.set_window_title("Telco Churn Rate — Metrics  [← →] to switch")
    plot_metrics(lr_metrics, "Logistic Regression", ax1[0])
    plot_metrics(nn_metrics, "Neural Network", ax1[1])
    plt.tight_layout()

    # Figure 2: Confusion matrices + confidence histograms
    log_y_hat = np.where(log_predictions >= lr_threshold, 1, 0)
    nn_y_hat = np.where(nn_predictions >= nn_threshold, 1, 0)

    fig2, ax2 = plt.subplots(2, 2, figsize=(14, 9))
    fig2.canvas.manager.set_window_title("Telco Churn Rate — Charts  [← →] to switch")
    plot_error_confidence(y_test, log_predictions,
                          log_y_hat, lr_threshold, "LR", ax2, 0)
    plot_error_confidence(y_test, nn_predictions,
                          nn_y_hat, nn_threshold, "NN", ax2, 1)
    plt.tight_layout()

    # Arrow-key navigation between the two windows
    figures = [fig1, fig2]
    idx = [0]

    def on_key(event):
        if event.key == 'right':
            idx[0] = (idx[0] + 1) % len(figures)
        elif event.key == 'left':
            idx[0] = (idx[0] - 1) % len(figures)
        else:
            return
        target = figures[idx[0]]
        try:
            target.canvas.manager.window.tkraise()        # TkAgg (macOS default)
        except AttributeError:
            try:
                target.canvas.manager.window.raise_()     # Qt backends
            except AttributeError:
                target.canvas.manager.show()              # other backends

    for fig in figures:
        fig.canvas.mpl_connect('key_press_event', on_key)

    plt.show()


def plot_metrics(metrics: dict, title: str, ax):
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    rows = [[k, f"{v:.4f}" if isinstance(v, float) else str(v)]
            for k, v in metrics.items()]

    table = ax.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        cellLoc="center",
        loc="center",
        bbox=[0.1, 0.0, 0.8, 1.0]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if row == 0:
            cell.set_facecolor("#2c7bb6")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f0f4f8")
        else:
            cell.set_facecolor("#ffffff")


def plot_error_confidence(y_test, predictions, y_hat, threshold, model_name, ax, col):
    cm = confusion_matrix(y_test, y_hat)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0][col],
                xticklabels=['Stayed (0)', 'Churned (1)'],
                yticklabels=['Stayed (0)', 'Churned (1)'])
    ax[0][col].set_title(
        f"Confusion Matrix (Error Breakdown) - {model_name}", fontsize=14)
    ax[0][col].set_xlabel("Predicted Label", fontsize=12)
    ax[0][col].set_ylabel("True Label", fontsize=12)

    sns.histplot(x=predictions.flatten(), hue=y_test, element="step", stat="density",
                 common_norm=False, kde=True, ax=ax[1][col], palette=['blue', 'red'])
    ax[1][col].axvline(x=threshold, color='black', linestyle='--',
                       linewidth=2, label=f'Threshold ({threshold})')
    ax[1][col].set_title(
        f"Network Confidence & Threshold Analysis - {model_name}", fontsize=14)
    ax[1][col].set_xlabel(
        "Sigmoid Output Probability ($P(Y=1|X)$)", fontsize=12)
    ax[1][col].set_ylabel("Density", fontsize=12)
    ax[1][col].legend(
        ['Threshold', 'Actually Churned (1)', 'Actually Stayed (0)'])


def compare_models(models: list[Model], f1_scores: list[float]):
    sorted_data = sorted(zip(models, f1_scores), key=lambda x: x[1])
    models, f1_scores = zip(*sorted_data)

    model_indexes = range(len(models))
    model_names = [model.name for model in models]

    bar_graph = plt.bar(model_indexes, f1_scores)
    plt.bar_label(bar_graph, fmt="%.3f", padding=3)

    plt.xticks(model_indexes, model_names, rotation=45, ha="right")
    plt.axhline(max(f1_scores), linestyle="--", alpha=0.5)
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    pad = 0.02
    y_min = max(0, min(f1_scores) - pad)
    y_max = min(1, max(f1_scores) + pad)
    plt.ylim(y_min, y_max)

    plt.xlabel("Model")
    plt.ylabel("F1-Score")

    plt.tight_layout()
    plt.show()
