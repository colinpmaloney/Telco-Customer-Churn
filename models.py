import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2

from constants import NN_LAMBDA

models = [
    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-128-64-d0.1"
    ),

    Sequential([
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-64-32-d0.1"
    ),

    Sequential([
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=16, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.1),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-32-16-d0.1"
    ),

    Sequential([
        Dense(units=128, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-128-64-d0.05"
    ),

    Sequential([
        Dense(units=64, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-64-32-d0.05"
    ),

    Sequential([
        Dense(units=32, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=16, activation="relu", kernel_regularizer=l2(NN_LAMBDA)),
        Dropout(0.05),
        Dense(units=1, activation="linear"),
    ],
        name="Churn-32-16-d0.05"
    ),
]
