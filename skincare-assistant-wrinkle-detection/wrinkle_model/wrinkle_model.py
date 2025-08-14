# wrinkle_model.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def predict_score(model, image_path, target_size=(224, 224)):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)

    score = model.predict(image)[0][0]
    return float(round(score, 1))


def load_regression_dataset(csv_file, batch_size=16, image_size=(224, 224)):
    df = pd.read_csv(csv_file)

    def process_row(image_path, label):
        image = tf.io.read_file(image_path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.cast(label, tf.float32)

    paths = df["image_path"].values
    scores = df["score"].values

    dataset = tf.data.Dataset.from_tensor_slices((paths, scores))
    dataset = dataset.map(
        lambda x, y: process_row(x, y), num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.shuffle(200).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return dataset


def build_wrinkle_model(input_shape=(224, 224, 3)):
    base_model = MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    model = models.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="linear"),  # Regression output
        ]
    )

    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
    return model


def train_model(model, train_dataset, val_dataset, epochs=10):
    history = model.fit(train_dataset, validation_data=val_dataset, epochs=epochs)
    return model, history


def evaluate_model(model, test_dataset):
    loss, mae = model.evaluate(test_dataset)
    print(f"Test MAE: {mae:.2f}")
    return mae


def plot_training_history(history):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss", marker="o")
    plt.plot(history.history["val_loss"], label="Val Loss", marker="o")
    plt.title("Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["mae"], label="Train MAE", marker="o")
    plt.plot(history.history["val_mae"], label="Val MAE", marker="o")
    plt.title("Training vs. Validation MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
