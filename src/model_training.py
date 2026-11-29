"""Train the Iris classifier and save it as one .keras file.

The scaling step lives inside the model (a Normalization
layer), so the server can send raw centimetre values.
"""
import os
import sys

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from tensorflow import keras

SEED = 42
MODEL_PATH = os.environ.get("MODEL_PATH", "model/iris.keras")
MIN_TEST_ACC = float(os.environ.get("MIN_TEST_ACC", "0.90"))


def load_splits():
    X, y = datasets.load_iris(return_X_y=True)
    X = X.astype("float32")
    # 60% train, 20% validation, 20% test
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp,
        random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(X_train):
    norm = keras.layers.Normalization()
    norm.adapt(X_train)  # learns mean/std from train only
    model = keras.Sequential([
        keras.Input(shape=(4,)),
        norm,
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.01),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    keras.utils.set_random_seed(SEED)
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    model = build_model(X_train)

    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20,
        restore_best_weights=True)
    model.fit(X_train, y_train, epochs=300, verbose=0,
              validation_data=(X_val, y_val), callbacks=[stop])

    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.3f}")
    if test_acc < MIN_TEST_ACC:
        print(f"FAIL: below {MIN_TEST_ACC:.2f}, model not saved")
        sys.exit(1)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)

    # Reload and check raw cm input works end to end
    reloaded = keras.models.load_model(MODEL_PATH)
    setosa = np.array([[5.1, 3.5, 1.4, 0.2]], dtype="float32")
    pred = int(np.argmax(reloaded.predict(setosa, verbose=0)))
    assert pred == 0, f"sanity check failed: got class {pred}"
    print(f"Saved {MODEL_PATH} (sanity check passed)")


if __name__ == "__main__":
    main()
