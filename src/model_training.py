"""Train the Iris classifier and save it as one .keras file.

The scaling step lives inside the model (a Normalization
layer), so the server can send raw centimetre values.
Writes iris.keras (full model) and iris.tflite (what the
server runs with the small LiteRT runtime).
"""
import os
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from sklearn import datasets
from sklearn.model_selection import train_test_split
from tensorflow import keras

SEED = 42
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
KERAS_PATH = os.path.join(MODEL_DIR, "iris.keras")
TFLITE_PATH = os.path.join(MODEL_DIR, "iris.tflite")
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


def tflite_probs(X):
    """Run rows through the .tflite file, as the server will."""
    it = Interpreter(model_path=TFLITE_PATH)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    out = it.get_output_details()[0]["index"]
    rows = []
    for row in X:
        it.set_tensor(inp, row[None, :])
        it.invoke()
        rows.append(it.get_tensor(out)[0])
    return np.array(rows)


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

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(KERAS_PATH)
    model.export(TFLITE_PATH, format="litert")

    # The served file must agree with Keras on every test row
    lite = tflite_probs(X_test).argmax(axis=1)
    full = model.predict(X_test, verbose=0).argmax(axis=1)
    assert (lite == full).all(), "tflite disagrees with keras"

    # Raw cm values for a known Setosa must come back Setosa
    setosa = np.array([[5.1, 3.5, 1.4, 0.2]], dtype="float32")
    assert tflite_probs(setosa).argmax() == 0, "sanity check failed"
    print(f"Saved {TFLITE_PATH} (matches Keras, sanity check passed)")

if __name__ == "__main__":
    main()
