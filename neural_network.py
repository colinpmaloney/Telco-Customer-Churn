import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

from nn_architectures import models
from constants import NN_ITERS, NN_ALPHA, SEED


early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)


def create_model(X_cv, y_cv, X_train, y_train, epochs=NN_ITERS, alpha=NN_ALPHA, model=None):
    if model is None:
        model = models[10]

    # Seed, then rebuild with fresh weights, so a model scores the same on every
    # run and wherever it falls in a comparison.
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.models.clone_model(model)

    model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        optimizer=tf.keras.optimizers.Adam(alpha),
        metrics=["accuracy"]
    )

    # Calculate weights based on actual class distributions
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight='balanced', classes=classes, y=y_train.flatten())
    class_weight_dict = dict(zip(classes, weights))

    history = model.fit(
        X_train, y_train, epochs=epochs,
        validation_data=(X_cv, y_cv),
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=False
    )

    return model, history
