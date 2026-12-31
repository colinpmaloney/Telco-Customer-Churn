import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from data_processing import initialize_data
from logistic_regression import gradient_descent_vectorized, sigmoid, cost_function_vectorized
from neural_network import create_model
from xgboost_model import create_xgb_model
from tensorflow import nn
from visualization import visualize_data, compare_models

from constants import LR_THRESHOLD, NN_THRESHOLD, DEV_MODE
from nn_architectures import models


class MachineLearningComparison:
    def __init__(self):
        (self.X_train, self.y_train,
         self.X_cv, self.y_cv,
         X_test, y_test,
         self.w, self.b,
         self.feature_names,
         ) = initialize_data()
        self.X_set = self.X_cv if DEV_MODE else X_test
        self.y_set = self.y_cv if DEV_MODE else y_test

    def logistic_neural_compare(self):
        # --- Logistic Regression ---
        lr_start = time.time()
        w, b = gradient_descent_vectorized(
            self.X_train, self.y_train, self.w, self.b
        )
        lr_latency = time.time() - lr_start

        log_predictions = sigmoid(np.dot(self.X_set, w) + b)
        log_y_hat = (log_predictions >= LR_THRESHOLD).astype(int)
        lr_accuracy = accuracy_score(self.y_set, log_y_hat)
        lr_f1 = f1_score(self.y_set, log_y_hat)
        lr_cost_j = cost_function_vectorized(self.X_set, self.y_set, w, b)

        lr_metrics = {
            "Accuracy":  lr_accuracy,
            "F1-Score":  lr_f1,
            "Cost (J)":  lr_cost_j,
            "Latency":   f"{lr_latency:.2f}s",
        }

        print("\n========== Logistic Regression Metrics ==========")
        print(f"  Accuracy:          {lr_accuracy:.4f}")
        print(f"  F1-Score:          {lr_f1:.4f}")
        print(f"  Training Latency:  {lr_latency:.2f}s")
        print(f"  Model Cost (J):    {lr_cost_j:.4f}")
        print("==================================================\n")

        # --- Neural Network ---
        nn_start = time.time()
        model, history = create_model(
            self.X_set, self.y_set, self.X_train, self.y_train)
        nn_latency = time.time() - nn_start

        best_epoch = int(np.argmin(history.history["val_loss"]))
        nn_cost_j = history.history["val_loss"][best_epoch]
        nn_train_acc = history.history["accuracy"][best_epoch]
        nn_val_acc = history.history["val_accuracy"][best_epoch]

        nn_predictions = model.predict(self.X_set)
        nn_predictions_p = nn.sigmoid(nn_predictions).numpy()
        nn_y_hat = (nn_predictions_p >= NN_THRESHOLD).astype(int)
        nn_f1 = f1_score(self.y_set, nn_y_hat)

        nn_metrics = {
            "Model":          model.name,
            "Best Epoch":     f"{best_epoch + 1} / {len(history.history['val_loss'])}",
            "Train Accuracy": nn_train_acc,
            "Val Accuracy":   nn_val_acc,
            "Val Cost (J)":   nn_cost_j,
            "F1-Score":       nn_f1,
            "Latency":        f"{nn_latency:.2f}s",
        }

        print(f"\n========== Neural Network: {model.name} ==========")
        print(
            f"  Best Epoch:        {best_epoch + 1} / {len(history.history['val_loss'])}")
        print(f"  Train Accuracy:    {nn_train_acc:.4f}")
        print(f"  Val Accuracy:      {nn_val_acc:.4f}")
        print(f"  Val Cost (J):      {nn_cost_j:.4f}")
        print(f"  F1-Score:          {nn_f1:.4f}")
        print(f"  Latency:           {nn_latency:.2f}s")
        print("====================================================\n")

        visualize_data(self.y_set,
                       one_predictions=log_predictions,
                       two_predictions=nn_predictions_p,
                       one_metrics=lr_metrics, two_metrics=nn_metrics,
                       one_title="Logistic Regression",
                       two_title="Neural Network",
                       one_threshold=LR_THRESHOLD,
                       two_threshold=NN_THRESHOLD,
                       )

    def neural_xgb_compare(self):
        # --- Neural Network ---
        nn_start = time.time()
        model, history = create_model(
            self.X_set, self.y_set, self.X_train, self.y_train)
        nn_latency = time.time() - nn_start

        best_epoch = int(np.argmin(history.history["val_loss"]))
        nn_cost_j = history.history["val_loss"][best_epoch]
        nn_train_acc = history.history["accuracy"][best_epoch]
        nn_val_acc = history.history["val_accuracy"][best_epoch]

        nn_predictions = model.predict(self.X_set)
        nn_predictions_p = nn.sigmoid(nn_predictions).numpy()
        nn_y_hat = (nn_predictions_p >= NN_THRESHOLD).astype(int)
        nn_f1 = f1_score(self.y_set, nn_y_hat)

        nn_metrics = {
            "Model":          model.name,
            "Best Epoch":     f"{best_epoch + 1} / {len(history.history['val_loss'])}",
            "Train Accuracy": nn_train_acc,
            "Val Accuracy":   nn_val_acc,
            "Val Cost (J)":   nn_cost_j,
            "F1-Score":       nn_f1,
            "Latency":        f"{nn_latency:.2f}s",
        }

        print(f"\n========== Neural Network: {model.name} ==========")
        print(
            f"  Best Epoch:          {best_epoch + 1} / {len(history.history['val_loss'])}")
        print(f"  Train Accuracy:    {nn_train_acc:.4f}")
        print(f"  Val Accuracy:      {nn_val_acc:.4f}")
        print(f"  Val Cost (J):      {nn_cost_j:.4f}")
        print(f"  F1-Score:          {nn_f1:.4f}")
        print(f"  Latency:           {nn_latency:.2f}s")
        print("====================================================\n")

        # --- Decision Tree (XGBoost) ---
        dt_start = time.time()
        model = create_xgb_model(self.X_train, self.y_train, self.X_cv, self.y_cv, self.feature_names)
        dt_latency = time.time() - dt_start

        xgb_probs = model.predict_proba(self.X_set)[:, 1]
        xgb_threshold = model.best_threshold
        dt_y_hat = (xgb_probs >= xgb_threshold).astype(int)
        dt_f1 = f1_score(self.y_set, dt_y_hat)

        dt_metrics = {
            "Model":            "XGBoost",
            "Best Iteration":   model.best_iteration,
            "Threshold":        f"{xgb_threshold:.2f}",
            "F1-Score":         dt_f1,
            "Latency":          f"{dt_latency:.2f}s",
        }

        print("\n========== XGBoost ==========")
        print(f"  F1-Score:          {dt_f1:.4f}")
        print(f"  Latency:           {dt_latency:.2f}s")
        print("====================================================\n")

        visualize_data(self.y_set,
                       one_predictions=nn_predictions_p,
                       two_predictions=xgb_probs,
                       one_metrics=nn_metrics, two_metrics=dt_metrics,
                       one_title="Neural Network",
                       two_title="Decision Tree (XGBoost)",
                       one_threshold=NN_THRESHOLD,
                       two_threshold=xgb_threshold,
                       )

    def compare_neural_models(self):
        trained_models = [None] * len(models)
        f1_scores = [0.] * len(models)

        for i, model in enumerate(models):
            nn_start = time.time()
            model, history = create_model(
                self.X_cv, self.y_cv, self.X_train, self.y_train, model=model)
            nn_latency = time.time() - nn_start
            best_epoch = int(np.argmin(history.history["val_loss"]))
            nn_cost_j = history.history["val_loss"][best_epoch]
            nn_train_acc = history.history["accuracy"][best_epoch]
            nn_val_acc = history.history["val_accuracy"][best_epoch]

            nn_predictions = model.predict(self.X_set)
            nn_predictions_p = nn.sigmoid(nn_predictions).numpy()
            nn_y_hat = (nn_predictions_p >= NN_THRESHOLD).astype(int)
            nn_f1 = f1_score(self.y_set, nn_y_hat)

            print(f"\n  [{model.name}]")
            print(
                f"  Best Epoch:        {best_epoch + 1} / {len(history.history['val_loss'])}")
            print(f"  Train Accuracy:    {nn_train_acc:.4f}")
            print(f"  Val Accuracy:      {nn_val_acc:.4f}")
            print(f"  Val Cost (J):      {nn_cost_j:.4f}")
            print(f"  F1-Score:          {nn_f1:.4f}")
            print(f"  Latency:           {nn_latency:.2f}s")

            f1_scores[i] = nn_f1
            trained_models[i] = model

        compare_models(trained_models, f1_scores)
