import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from data_processing import initialize_data
from logistic_regression import gradient_descent_vectorized, sigmoid, cost_function_vectorized
from neural_network import create_model
from tensorflow import nn
from visualization import compare_models, visualize_data

from constants import LR_THRESHOLD, NN_THRESHOLD, DEV_MODE
from models import models


if __name__ == "__main__":
    X_train, y_train, X_cv, y_cv, X_test, y_test, w, b = initialize_data()
    X_set = X_cv if DEV_MODE else X_test
    y_set = y_cv if DEV_MODE else y_test

    # # --- Logistic Regression ---
    # lr_start = time.time()
    # w, b = gradient_descent_vectorized(X_train, y_train, w, b)
    # lr_latency = time.time() - lr_start

    # log_predictions = sigmoid(np.dot(X_set, w) + b)
    # log_y_hat = (log_predictions >= LR_THRESHOLD).astype(int)
    # lr_accuracy = accuracy_score(y_set, log_y_hat)
    # lr_f1 = f1_score(y_set, log_y_hat)
    # lr_cost_j = cost_function_vectorized(X_set, y_set, w, b)

    # print("\n========== Logistic Regression Metrics ==========")
    # print(f"  Accuracy:          {lr_accuracy:.4f}")
    # print(f"  F1-Score:          {lr_f1:.4f}")
    # print(f"  Training Latency:  {lr_latency:.2f}s")
    # print(f"  Model Cost (J):    {lr_cost_j:.4f}")
    # print("==================================================\n")

    # --- Neural Network ---
    trained_models = [None] * len(models)
    f1_scores = [0.] * len(models)

    for i, model in enumerate(models):
        nn_start = time.time()
        model, history = create_model(
            X_cv, y_cv, X_train, y_train, model=model)
        nn_latency = time.time() - nn_start

        best_epoch = int(np.argmin(history.history["val_loss"]))
        nn_cost_j = history.history["val_loss"][best_epoch]
        nn_train_acc = history.history["accuracy"][best_epoch]
        nn_val_acc = history.history["val_accuracy"][best_epoch]

        nn_predictions = model.predict(X_set)
        nn_predictions_p = nn.sigmoid(nn_predictions).numpy()
        nn_y_hat = (nn_predictions_p >= NN_THRESHOLD).astype(int)
        nn_f1 = f1_score(y_set, nn_y_hat)

        print(f"\n  [{model.name}]")
        print(f"  Best Epoch:        {best_epoch + 1} / {len(history.history['val_loss'])}")
        print(f"  Train Accuracy:    {nn_train_acc:.4f}")
        print(f"  Val Accuracy:      {nn_val_acc:.4f}")
        print(f"  Val Cost (J):      {nn_cost_j:.4f}")
        print(f"  F1-Score:          {nn_f1:.4f}")
        print(f"  Latency:           {nn_latency:.2f}s")

        f1_scores[i] = nn_f1
        trained_models[i] = model

    compare_models(trained_models, f1_scores)

    # print("\n========== Neural Network Metrics ==========")
    # print(f"  Accuracy:          {nn_accuracy:.4f}")
    # print(f"  F1-Score:          {nn_f1:.4f}")
    # print(f"  Training Latency:  {nn_latency:.2f}s")
    # print(f"  Model Cost (J):    {nn_cost_j:.4f}")
    # print("============================================\n")

    # visualize_data(y_set, log_predictions, nn_predictions,
    #                lr_threshold=LR_THRESHOLD, nn_threshold=NN_THRESHOLD)
