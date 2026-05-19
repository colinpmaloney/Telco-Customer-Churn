from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2

from constants import NN_LAMBDA

models = [
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.02),
        Dense(units=1, activation="linear"),
    ], name="Churn-128-64-32-d0.02"),
]
