from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import layers, models


DATA_PATH = Path("data/hand_landmarks.csv")
MODEL_PATH = Path("models/gesture_mlp_model.h5")
LABEL_MAP_PATH = Path("models/label_map.json")
PLOT_PATH = Path("assets/training_curves.png")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} was not found. Run src/collect_landmarks.py first."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_PATH)
    x = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = list(label_encoder.classes_)

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y_encoded,
        test_size=0.2,
        random_state=123,
        stratify=y_encoded,
    )

    model = models.Sequential(
        [
            layers.Input(shape=(x_train.shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(len(class_names), activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=20,
        batch_size=16,
    )

    model.save(MODEL_PATH)
    LABEL_MAP_PATH.write_text(
        json.dumps({str(i): name for i, name in enumerate(class_names)}, indent=2),
        encoding="utf-8",
    )

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train accuracy")
    plt.plot(history.history["val_accuracy"], label="validation accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="validation loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=160)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Label map saved to {LABEL_MAP_PATH}")
    print(f"Training plot saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
