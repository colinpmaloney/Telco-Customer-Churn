from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2

from constants import NN_LAMBDA

models = [
    # --- Baseline ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.05"),

    # --- Width: scale up ---
    Sequential([
        Dense(units=256, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-256-128-d0.05"),

    # --- Width: scale down ---
    Sequential([
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-64-32-d0.05"),

    # --- Depth: add a third hidden layer ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-32-d0.05"),

    # --- Depth: wider and deeper ---
    Sequential([
        Dense(units=256, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-256-128-64-d0.05"),

    # --- Dropout: reduce to near-zero ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.02"),

    # --- Dropout: increase ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.1"),

    # --- Shape: aggressive compression (big → small in one jump) ---
    Sequential([
        Dense(units=256, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-256-64-d0.05"),

    # --- Shape: constant width (no compression between layers) ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-128-d0.05"),

    # --- Depth + less dropout ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-32-d0.02"),

    # --- Dropout: none (rely on L2 alone) ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.00"),

    # --- Dropout: moderate-low ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.15),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.15),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.15"),

    # --- Dropout: moderate ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.2),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.2),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.20"),

    # --- Dropout: high (aggressive regularization) ---
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.3),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.3),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-d0.30"),
]